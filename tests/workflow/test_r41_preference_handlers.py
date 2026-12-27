"""R41 D1/D2 production DAG handler contract tests (CPU only, offline, no GPU).

D1 uses real startup-bound multilingual FIT admission credentials, a frozen CPU student
(with J adapter pins), anonymized blind review packets and C-pool isolation. D2 proves
R41 parameter mapping/consumption, long-budget refusal and CUDA fail-closed admission.
"""
from __future__ import annotations

import copy
import inspect
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from xmodel_ext.adapters.training import native_hf as nh
from xmodel_ext.adapters.training.preference_trl import (
    PreferenceTrainError,
    PreferenceTrainSpec,
    check_preference_cuda_admission,
    compile_d2_specs,
)
from xmodel_ext.contracts import canonical, digest
from xmodel_ext.contracts.studio import StartRef
from xmodel_ext.data.processing.preference import (
    BlindReviewPolicy,
    PreferenceContractError,
    PreferenceView,
    mine_fit_errors,
)
from xmodel_ext.workflow import r41_preference
from xmodel_ext.workflow.df13_arms import student_ref
from xmodel_ext.workflow.df13_cuda import run_queue_idle_probe_once
from xmodel_ext.workflow.engine import TaskContext


PID = "proj-r41-pref-handler"
LOCAL_TMP_ROOT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")


def _tmpdir(prefix):
    parent = str(LOCAL_TMP_ROOT) if LOCAL_TMP_ROOT.is_dir() else None
    return tempfile.TemporaryDirectory(prefix=prefix, dir=parent)


def _ctx(**kw):
    base = {
        "run_id": "run-r41-1", "task_id": "D1", "attempt": 1,
        "node": {}, "parameters": {}, "inputs": {}, "upstream": {},
        "facts": {}, "plan_digest": "a" * 64, "run_dir": None, "check": None,
    }
    base.update(kw)
    return TaskContext(**base)


def _selection(project_id=PID):
    return {
        "type": "SelectionDecision", "port_type": "SelectionDecision",
        "project_id": project_id, "decision": "RETAIN_J_AND_TRIGGER_D",
        "winner": "J@3200", "digest_ref": "fixture-only",
    }


def _blind_ref_reviewer(ref_by_source, calls=None, verdict="REF"):
    def review(packet):
        if calls is not None:
            calls.append(packet)
        assert set(packet) == {
            "schema", "packet_id", "direction", "source", "option_a", "option_b", "packet_digest"
        }, f"non-blind packet keys: {sorted(packet)}"
        ref = ref_by_source[packet["source"]]
        if verdict == "REF":
            v = "A_BETTER" if packet["option_a"] == ref else "B_BETTER"
        else:
            v = verdict
        return {
            "packet_digest": packet["packet_digest"], "verdict": v,
            "reviewer_id": "blind-reviewer-r41", "error_types": ["number_amount"],
        }
    return review


class TestD2ParameterMappingAndCudaGate(unittest.TestCase):
    def test_full_r41_and_preference_parameters_are_mapped_and_consumed(self):
        params = {
            "preference_steps": 32, "effective_batch_size": 4,
            "per_device_train_batch_size": 2, "gradient_accumulation_steps": 2,
            "learning_rate": 2.5e-4, "warmup_steps": 3,
            "schedule": "cosine", "max_length": 192,
            "max_grad_norm": 0.5, "weight_decay": 0.03,
            "rank": 4, "alpha": 8, "dropout": 0.0, "targets": "attention",
            "seed": 0, "device": "cpu", "beta": 0.25, "cpo_alpha": 0.75,
        }
        c = compile_d2_specs(params)
        sft, cpo = c["sft_spec"], c["cpo_spec"]
        self.assertEqual(sft.max_steps, 32)
        self.assertEqual(cpo.max_steps, 32)
        self.assertEqual(sft.effective_batch_size, 4)
        self.assertEqual(sft.per_device_train_batch_size, 2)
        self.assertEqual(sft.gradient_accumulation_steps, 2)
        self.assertEqual(sft.learning_rate, 2.5e-4)
        self.assertEqual(cpo.learning_rate, 2.5e-4)
        self.assertEqual(sft.warmup_steps, 3)
        self.assertEqual(sft.lr_scheduler_type, "cosine")
        self.assertEqual(sft.max_length, 192)
        self.assertEqual(sft.max_grad_norm, 0.5)
        self.assertEqual(sft.weight_decay, 0.03)
        self.assertEqual(sft.rank, 4)
        self.assertEqual(sft.lora_alpha, 8)
        self.assertEqual(sft.lora_dropout, 0.0)
        self.assertEqual(sorted(sft.target_modules), sorted(nh.TARGET_GROUPS["attention"]))
        self.assertEqual(sft.seed, 0)
        self.assertEqual(sft.device, "cpu")
        self.assertEqual(cpo.beta, 0.25)
        self.assertEqual(cpo.cpo_alpha, 0.75)
        self.assertIsNone(sft.beta)
        # D2 800-step J budget never leaks into D2 when R41 C/J settings are present.
        c_j = compile_d2_specs({"preference_steps": 16}, r41_settings={
            "steps": 800, "peak_lr": 1e-4, "warmup_steps": 2, "decay": "linear",
            "clip": 0.8, "alpha": 64, "rank": 32, "dropout": 0.0, "weight_decay": 0.0, "seed": 0,
        })
        self.assertEqual(c_j["sft_spec"].max_steps, 16)
        self.assertEqual(c_j["sft_spec"].learning_rate, 1e-4)
        self.assertEqual(c_j["sft_spec"].warmup_steps, 2)
        self.assertEqual(c_j["sft_spec"].lr_scheduler_type, "linear")
        self.assertEqual(c_j["sft_spec"].max_grad_norm, 0.8)

    def test_unconsumed_unknown_conflict_and_long_budget_parameters_refused(self):
        cases = [
            ({"unknown_knob": 1}, "UNKNOWN_PARAMETER"),
            ({"preference_steps": 16, "max_steps": 8}, "AMBIGUOUS_PARAMETER"),
            ({"alpha": 16, "lora_alpha": 32}, "AMBIGUOUS_PARAMETER"),
            ({"schedule": "cosine", "lr_scheduler_type": "linear"}, "AMBIGUOUS_PARAMETER"),
            ({"simpo_gamma": 0.5}, "UNCONSUMED_PARAMETER"),
            ({"label_smoothing": 0.1}, "UNSUPPORTED_LOSS_VARIANT"),
            ({"allow_sample_repeat": True}, "D2_SAMPLE_REPEAT_REFUSED"),
            ({"preference_steps": 800}, "LONG_TRAINING_BUDGET_REFUSED"),
            ({"preference_steps": 65}, "LONG_TRAINING_BUDGET_REFUSED"),
            ({"preference_steps": 64, "effective_batch_size": 16}, "LONG_TRAINING_BUDGET_REFUSED"),
        ]
        for params, code in cases:
            with self.subTest(params=params):
                with self.assertRaises(PreferenceTrainError) as cm:
                    compile_d2_specs(params)
                self.assertEqual(cm.exception.code, code, params)
        with self.assertRaises(PreferenceTrainError) as cm_sft:
            compile_d2_specs({"preference_steps": 8}, sft_overrides={"beta": 0.2})
        self.assertEqual(cm_sft.exception.code, "UNCONSUMED_PARAMETER")
        with self.assertRaises(PreferenceTrainError) as cm_mm:
            compile_d2_specs({"preference_steps": 8, "learning_rate": 1e-4},
                             sft_overrides={"learning_rate": 2e-4})
        self.assertEqual(cm_mm.exception.code, "MATCHED_BUDGET_MISMATCH")
        # Explicit steps=800 from C settings must never be accepted as a D2 alias.
        # Pair methods pin disable_dropout=True (module dropout zeroed by TRL): lora_dropout>0 is unconsumed.
        with self.assertRaises(PreferenceTrainError) as cm_ld:
            compile_d2_specs({"preference_steps": 8, "dropout": 0.1})
        self.assertEqual(cm_ld.exception.code, "UNCONSUMED_PARAMETER")
        self.assertEqual(PreferenceTrainSpec(method="chosen_only_sft", lora_dropout=0.1).lora_dropout, 0.1)

        with self.assertRaises(PreferenceTrainError) as cm_steps:
            compile_d2_specs({"steps": 800})
        self.assertEqual(cm_steps.exception.code, "UNKNOWN_PARAMETER")

    def test_cuda_requires_explicit_approval_queue_idle_and_live_admission_never_fakes(self):
        # 1) Missing explicit approval.
        with self.assertRaises(PreferenceTrainError) as cm:
            check_preference_cuda_admission("cuda", approve_gpu=False)
        self.assertEqual(cm.exception.code, "EXPLICIT_GPU_APPROVAL_REQUIRED")

        # 2) Approval without queue idle evidence.
        with self.assertRaises(PreferenceTrainError) as cm:
            check_preference_cuda_admission("cuda", approve_gpu=True)
        self.assertEqual(cm.exception.code, "QUEUE_IDLE_PROBE_REQUIRED")

        # 3) Busy queue (probe executed exactly once, read-only).
        calls = []

        def busy_probe():
            calls.append(1)
            return {"idle": False, "running": 1}

        with self.assertRaises(PreferenceTrainError) as cm:
            check_preference_cuda_admission("cuda", approve_gpu=True, queue_idle_probe=busy_probe)
        self.assertEqual(cm.exception.code, "GPU_QUEUE_NOT_IDLE")
        self.assertEqual(len(calls), 1)

        # 4) Ambiguous evidence refused before probe call.
        with self.assertRaises(PreferenceTrainError) as cm:
            check_preference_cuda_admission(
                "cuda", approve_gpu=True,
                queue_idle_probe=lambda: {"idle": True}, queue_idle_receipt={"x": 1})
        self.assertEqual(cm.exception.code, "AMBIGUOUS_QUEUE_IDLE_EVIDENCE")

        # 5) Idle queue but no explicit live admission evidence.
        with self.assertRaises(PreferenceTrainError) as cm:
            check_preference_cuda_admission(
                "cuda", approve_gpu=True, queue_idle_probe=lambda: {"idle": True})
        self.assertEqual(cm.exception.code, "LIVE_GPU_ADMISSION_REQUIRED")

        # 6) Even with explicit queue-idle + LIVE_OBSERVED admission, unproven TRL CUDA
        #    execution stays BLOCKED with machine code CUDA_NOT_ADMITTED (never run/claim).
        with self.assertRaises(PreferenceTrainError) as cm:
            check_preference_cuda_admission(
                "cuda", approve_gpu=True, queue_idle_probe=lambda: {"idle": True},
                live_admission_fn=lambda dtype: {
                    "source": "LIVE_OBSERVED", "run_confirmation_allowed": True,
                })
        self.assertEqual(cm.exception.code, "CUDA_NOT_ADMITTED")
        self.assertIs(cm.exception.details.get("admission_verified"), True)
        self.assertEqual(cm.exception.details.get("gpu_status"), "NOT_RUN")

        # CPU route does not need GPU evidence and rejects approve_gpu=True.
        ok_cpu = check_preference_cuda_admission("cpu", approve_gpu=False)
        self.assertEqual(ok_cpu["device"], "cpu")
        with self.assertRaises(PreferenceTrainError) as cm_cpu:
            check_preference_cuda_admission("cpu", approve_gpu=True)
        self.assertEqual(cm_cpu.exception.code, "GPU_APPROVAL_ON_CPU_ROUTE_REFUSED")

    def test_precomputed_queue_receipt_binding_and_stale_receipt_refused(self):
        binding = r41_preference.cuda_queue_binding(
            preference_spec_digest="b" * 64, project_id=PID,
            start_ref_digest="c" * 64, model_dir=None, output_dir=None)
        receipt = run_queue_idle_probe_once(
            lambda: {"idle": True, "queue_id": "test-offline-queue"}, binding=binding,
            queue_id="test-offline-queue")
        # Valid queue receipt, but live admission missing -> LIVE_GPU_ADMISSION_REQUIRED.
        with self.assertRaises(PreferenceTrainError) as cm:
            check_preference_cuda_admission(
                "cuda", approve_gpu=True, queue_idle_receipt=receipt,
                queue_idle_binding=binding)
        self.assertEqual(cm.exception.code, "LIVE_GPU_ADMISSION_REQUIRED")

        # Wrong binding -> machine-coded binding mismatch, never silently accepted.
        with self.assertRaises(PreferenceTrainError) as cm2:
            check_preference_cuda_admission(
                "cuda", approve_gpu=True, queue_idle_receipt=receipt,
                queue_idle_binding=dict(binding, project_id="other-project"))
        self.assertIn(cm2.exception.code, ("QUEUE_PROBE_BINDING_MISMATCH", "QUEUE_IDLE_EVIDENCE_INVALID"))


class TestR41HandlerRegistrationAndContracts(unittest.TestCase):
    def test_handlers_register_and_handler_contract_are_explicit_and_sync(self):
        h = r41_preference.handlers()
        self.assertIn(r41_preference.D1_HANDLER_NAME, h)
        self.assertIn(r41_preference.D2_HANDLER_NAME, h)
        for fn in h.values():
            self.assertTrue(callable(fn))
            self.assertFalse(inspect.iscoroutinefunction(fn))

        target = {}
        out = r41_preference.register(target)
        self.assertIn(r41_preference.D1_HANDLER_NAME, target)
        self.assertIn(r41_preference.D2_HANDLER_NAME, target)
        self.assertIn("handlers", out)
        self.assertIn("handler_bindings", out)
        self.assertEqual(out["handler_bindings"]["D1"], r41_preference.D1_HANDLER_NAME)
        self.assertEqual(out["handler_bindings"]["D2"], r41_preference.D2_HANDLER_NAME)

        class Registrar:
            def __init__(self):
                self.seen = {}

            def register_handler(self, name, fn):
                self.seen[name] = fn

        reg = Registrar()
        r41_preference.register(reg)
        self.assertIn(r41_preference.D1_HANDLER_NAME, reg.seen)
        self.assertIn(r41_preference.D2_HANDLER_NAME, reg.seen)

        contract = r41_preference.handler_contract()
        canonical(contract)
        self.assertEqual(contract, r41_preference.HANDLER_CONTRACT)
        self.assertIs(contract["synchronous"], True)
        self.assertIs(contract["autostart"], False)
        self.assertIs(contract["training_authorized"], False)
        self.assertEqual(contract["handlers"]["D1"]["capability"], "data.mine_fit_errors")
        self.assertEqual(contract["handlers"]["D2"]["capability"], "training.preference_pair")
        self.assertIn("code", contract["d1"]["independent_fit_refusal"])
        self.assertIn("cuda_fail_closed_codes", contract["d2"])


class TestD1D2HandlersWithTinyFrozenJ(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        cls._tmp_cls = _tmpdir("r41-h-cls-")
        cls.root = Path(cls._tmp_cls.name)
        # Reuse proven tiny tokenizer/base fixture builders (pure local files, no training).
        import importlib.util
        helper_path = Path(__file__).resolve().parents[1] / "adapters" / "training" / "test_r6_preference_trl.py"
        spec = importlib.util.spec_from_file_location("_p_trl_fixture_helper", str(helper_path))
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        cls.helper = helper
        cls.tok = helper._make_tokenizer()
        cls.model_dir = str(helper._write_tiny_base(cls.root / "base", cls.tok, seed=77))

        # Save an untrained tiny LoRA J adapter (no optimizer step) and pin StartRef by real hashes.
        import torch
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(99)
        base = nh.load_native_hf_base(
            cls.model_dir, dtype="float32", load_quantization="none",
            device="cpu", check_profile_size=False)
        lcfg = LoraConfig(
            r=4, lora_alpha=8, lora_dropout=0.0,
            target_modules=list(nh.TARGET_GROUPS["all"]), task_type="CAUSAL_LM")
        peft_model = get_peft_model(base, lcfg)
        cls.adapter_dir = str(cls.root / "j_adapter")
        peft_model.save_pretrained(cls.adapter_dir, safe_serialization=True)
        cls.adapter_info = nh.inspect_start_adapter(cls.adapter_dir)
        cls.base_digest = student_ref(cls.model_dir).content_digest
        cls.tok_digest = nh._tokenizer_obj_digest(cls.tok)
        cls.start_ref = StartRef(
            project_id=PID, label="J", step=3200,
            content_digest=cls.adapter_info["dir_digest"],
            base_digest=cls.base_digest, tokenizer_digest=cls.tok_digest,
            adapter=nh.ADAPTER_MODE_WARM, kind="checkpoint")

        # Real startup-bound multilingual FIT registry with HMAC credentials.
        cls.reg, cls.fit_creds, cls.c_fit_creds = cls._build_registry(cls.root / "registry")

    @classmethod
    def tearDownClass(cls):
        cls._tmp_cls.cleanup()

    @classmethod
    def _build_registry(cls, root):
        import importlib.util
        from xmodel_ext.data.registry import DatasetImportRegistry
        from xmodel_ext.data.typed_registry import (
            IsolationCredentialVerifier, TrainingAdmissionVerifier,
            configure_multilingual_admission,
        )
        helper_path = Path(__file__).resolve().parents[1] / "data" / "test_r6_multilingual_admission.py"
        spec = importlib.util.spec_from_file_location("_ml_adm_helper_r41", str(helper_path))
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        reg = DatasetImportRegistry(root / "reg", approved_roots=[root])
        fv = TrainingAdmissionVerifier(helper.FIT_KEY, authorities=[helper.FIT_AUTHORITY])
        iv = IsolationCredentialVerifier(helper.ISO_KEY, authorities=[helper.ISO_AUTHORITY])
        configure_multilingual_admission(reg, fit_verifier=fv, isolation_verifier=iv)
        units = [helper.make_unit(f"u{i}", f"uf{i}", helper.clean_texts(i), split="train")
                 for i in range(1, 45)]
        rev = reg.register_multilingual_master(PID, helper.raw_jsonl(units), dataset_id="mld-r41", name="R41 fit")
        res = reg.project_multilingual_view(
            PID, rev, ["zh-my", "my-zh"], "FIT",
            family_namespace=helper.FAMILY_NS, domain="business")
        creds = []
        for d, vr in sorted(res.view_refs.items()):
            subj = reg.get_view_admission_subject(PID, vr)
            cred = fv.issue(**subj, authority=helper.FIT_AUTHORITY, credential_id=f"fc-{d}")
            creds.append({"view_ref": vr, "credential": cred})

        # Distinct second FIT partition for D1 so C FIT and D1 FIT are separate source pools.
        units_d1 = [helper.make_unit(f"d1u{i}", f"d1uf{i}", helper.clean_texts(100 + i), split="train")
                    for i in range(1, 45)]
        rev_d1 = reg.register_multilingual_master(PID, helper.raw_jsonl(units_d1), dataset_id="mld-r41-d1", name="D1 fit")
        res_d1 = reg.project_multilingual_view(
            PID, rev_d1, ["zh-my", "my-zh"], "FIT",
            family_namespace=helper.FAMILY_NS, domain="business")
        d1_creds = []
        for d, vr in sorted(res_d1.view_refs.items()):
            subj = reg.get_view_admission_subject(PID, vr)
            cred = fv.issue(**subj, authority=helper.FIT_AUTHORITY, credential_id=f"d1-fc-{d}")
            d1_creds.append({"view_ref": vr, "credential": cred})
        return reg, d1_creds, creds

    def _ref_map(self, creds):
        out = {}
        for entry in creds:
            loaded = self.reg.load_multilingual_for_training(PID, entry["view_ref"], credential=entry["credential"])
            for r in loaded["rows"]:
                out[r["source"]] = r["target"]
        return out

    def _d1_bindings(self, reviewer, **over):
        b = {
            "model_dir": self.model_dir, "adapter_dir": self.adapter_dir,
            "start_ref": self.start_ref, "registry": self.reg,
            "d1_fit_credentials": self.fit_creds, "reviewer": reviewer,
            "policy": BlindReviewPolicy(seed=3, use_chrf_prefilter=False),
            "allow_cpu_fixture": False,
        }
        b.update(over)
        return b

    def test_d1_handler_enforces_independent_fit_blind_review_frozen_student_and_lineage(self):
        refs = self._ref_map(self.fit_creds)
        calls = []
        reviewer = _blind_ref_reviewer(refs, calls)

        # C FIT pool overlap: exclude C pool rows and forbid same source identity.
        c_rows = []
        for entry in self.c_fit_creds:
            loaded = self.reg.load_multilingual_for_training(PID, entry["view_ref"], credential=entry["credential"])
            c_rows.extend(loaded["rows"])
        c_logical = self.reg.load_multilingual_for_training(
            PID, self.c_fit_creds[0]["view_ref"], credential=self.c_fit_creds[0]["credential"])["asset"].logical_digest

        h = r41_preference.make_d1_handler(self._d1_bindings(
            reviewer, c_fit_exclusions=[c_rows], c_fit_source_digests=[c_logical]))
        with _tmpdir("r41-d1-run-") as td:
            ctx = _ctx(
                run_dir=td, task_id="D1",
                inputs={"fit": "input.fit", "selection": "C_select.decision"},
                upstream={"C_select": {"status": "SUCCEEDED", "outputs": {"decision": _selection()}}},
                parameters={"max_fit_per_direction": 40, "target_pairs_per_direction": 3})
            out = h(ctx)
        self.assertEqual(out["status"], "READY")
        self.assertIs(out["training_authorized"], False)
        self.assertIs(out["runnable"], False)
        self.assertTrue(calls, "blind reviewer was never called")
        view = PreferenceView.from_dict(out["preference_view"])
        self.assertEqual(view.digest, out["view_digest"])
        self.assertEqual(out["pairs"]["view_digest"], view.digest)
        self.assertEqual(out["pairs"]["port_type"], "PreferenceView")
        self.assertIs(view.verified_admission, True)
        self.assertEqual(view.admission_mode, "MULTILINGUAL_VIEW_REGISTRY")
        self.assertEqual(view.start_weights_digest, self.adapter_info["dir_digest"])
        self.assertEqual(view.start_ref_digest, self.start_ref.digest)
        self.assertIsNotNone(view.selection_digest)
        self.assertEqual(out["provenance"]["weights_verified_during_mining"], True)
        self.assertEqual(out["provenance"]["model_weights_unchanged"], True)
        # No mined pair came from C FIT rows, and reviewer packets were strictly 7-field blind.
        c_ids = {r["id"] for r in c_rows}
        self.assertFalse({r["fit_row_id"] for r in view.rows} & c_ids)
        self.assertEqual(view.counts_by_direction, {"my-zh": 3, "zh-my": 3})
        canonical(out)

        # Same-pool C FIT identity refused BEFORE generation/review (no silent C-pool reuse).
        c_only_rows = self.reg.load_multilingual_for_training(
            PID, self.c_fit_creds[0]["view_ref"], credential=self.c_fit_creds[0]["credential"])["asset"].logical_digest
        d1_logical = self.reg.load_multilingual_for_training(
            PID, self.fit_creds[0]["view_ref"], credential=self.fit_creds[0]["credential"])["asset"].logical_digest
        reviewer_calls = []
        h_same = r41_preference.make_d1_handler(self._d1_bindings(
            _blind_ref_reviewer(refs, reviewer_calls),
            d1_fit_credentials=[self.c_fit_creds[0]],
            c_fit_source_digests=[c_only_rows]))
        with self.assertRaises(Exception) as cm:
            h_same(_ctx(run_dir=self.root / "same-pool-should-not-run", inputs={"selection": _selection()}))
        self.assertEqual(getattr(cm.exception, "code", None), "FIT_POOL_NOT_INDEPENDENT")
        self.assertEqual(reviewer_calls, [])
        self.assertNotEqual(c_only_rows, d1_logical)

    def test_d1_handler_refuses_c_pool_fallback_missing_admission_bad_start_and_self_review(self):
        refs = self._ref_map(self.fit_creds)
        calls = []
        reviewer = _blind_ref_reviewer(refs, calls)

        # 1) Only C FIT input (input.fit) supplied -> never mine C pool.
        h1 = r41_preference.make_d1_handler(self._d1_bindings(
            reviewer, d1_fit_credentials=None))
        with self.assertRaises(Exception) as cm1:
            h1(_ctx(run_dir=str(self.root / "no-d1-fit"), inputs={
                "fit": {"role": "FIT", "view": "FIT_SOURCE_MANIFEST"},
                "selection": _selection()}))
        self.assertEqual(getattr(cm1.exception, "code", None), "D1_INDEPENDENT_FIT_REQUIRED")
        self.assertEqual(calls, [])

        # 2) Unadmitted raw rows refused without server fixture opt-in (reviewer untouched).
        raw_rows = [{"id": f"r{i}", "group": f"g{i}", "role": "FIT", "direction": d,
                     "source": f"s{i}{d}", "target": f"t{i}{d}"}
                    for i in range(6) for d in ("zh-my", "my-zh")]
        h2 = r41_preference.make_d1_handler(self._d1_bindings(
            reviewer, d1_fit_credentials=None, fit_rows=raw_rows, allow_cpu_fixture=False))
        with self.assertRaises(Exception) as cm2:
            h2(_ctx(run_dir=str(self.root / "unadmitted"), inputs={"selection": _selection()}))
        self.assertEqual(getattr(cm2.exception, "code", None), "FIT_ADMISSION_REQUIRED")
        self.assertEqual(calls, [])

        # 3) Wrong StartRef pin -> refused before student generation / blind review.
        bad_sr = StartRef(
            project_id=PID, label="J", step=3200, content_digest="0" * 64,
            base_digest=self.base_digest, tokenizer_digest=self.tok_digest,
            adapter=nh.ADAPTER_MODE_WARM)
        h3 = r41_preference.make_d1_handler(self._d1_bindings(reviewer, start_ref=bad_sr))
        with self.assertRaises(Exception) as cm3:
            h3(_ctx(run_dir=str(self.root / "bad-sr"), inputs={"selection": _selection()}))
        self.assertIn(getattr(cm3.exception, "code", None), ("WRONG_START_J", "START_REF_UNVERIFIED"))
        self.assertEqual(calls, [])

        # 4) Self-review policy refused; missing reviewer refused; missing selection refused.
        h4 = r41_preference.make_d1_handler(self._d1_bindings(
            reviewer, policy={"reviewer_source": "TEACHER_SELF_REVIEW"}))
        with self.assertRaises(Exception) as cm4:
            h4(_ctx(run_dir=str(self.root / "self-review"), inputs={"selection": _selection()}))
        self.assertEqual(getattr(cm4.exception, "code", None), "SELF_REVIEW_NOT_BLIND")
        self.assertEqual(calls, [])

        h5 = r41_preference.make_d1_handler(self._d1_bindings(None))
        with self.assertRaises(Exception) as cm5:
            h5(_ctx(run_dir=str(self.root / "no-reviewer"), inputs={"selection": _selection()}))
        self.assertEqual(getattr(cm5.exception, "code", None), "REVIEWER_REQUIRED")

        h6 = r41_preference.make_d1_handler(self._d1_bindings(reviewer))
        with self.assertRaises(Exception) as cm6:
            h6(_ctx(run_dir=str(self.root / "no-selection"), inputs={}))
        self.assertEqual(getattr(cm6.exception, "code", None), "SELECTION_DECISION_REQUIRED")
        self.assertEqual(calls, [])

        # 5) All-equivalent blind review -> INSUFFICIENT_PAIRS never padded or passed to D2.
        h7 = r41_preference.make_d1_handler(self._d1_bindings(
            _blind_ref_reviewer(refs, verdict="EQUIVALENT")))
        with self.assertRaises(Exception) as cm7:
            h7(_ctx(run_dir=str(self.root / "insufficient"), inputs={"selection": _selection()},
                    parameters={"max_fit_per_direction": 8, "target_pairs_per_direction": 2}))
        self.assertEqual(getattr(cm7.exception, "code", None), "INSUFFICIENT_PREFERENCE_PAIRS")

    def _make_j_bound_view(self, root, *, n_per_dir=6):
        rows = self.helper._fit_rows(n_per_dir)
        refs = {r["source"]: r["target"] for r in rows}
        res = mine_fit_errors(
            project_id=PID, fit_rows=rows, allow_cpu_fixture=True,
            student_candidates=[
                {"id": r["id"], "text": f"student wrong output {i} {r['id']}", "status": "COMPLETE"}
                for i, r in enumerate(rows)],
            student_model_digest=self.start_ref.content_digest,
            reviewer=_blind_ref_reviewer(refs),
            policy=BlindReviewPolicy(seed=0, use_chrf_prefilter=False),
            start_adapter=self.adapter_dir, start_ref=self.start_ref,
            target_pairs_per_direction=max(4, n_per_dir - 2), max_fit_per_direction=1000)
        self.assertEqual(res.status, "READY", res.shortfall_by_direction)
        return res.view

    def test_d2_handler_tiny_cpu_consumes_all_mapped_parameters_and_binds_j_chain(self):
        with _tmpdir("r41-d2-cpu-") as td:
            view = self._make_j_bound_view(td, n_per_dir=6)
            bindings = {
                "model_dir": self.model_dir, "adapter_dir": self.adapter_dir,
                "start_ref": self.start_ref, "allow_cpu_fixture": True,
            }
            h = r41_preference.make_d2_handler(bindings)
            params = {
                "preference_steps": 2, "effective_batch_size": 2,
                "per_device_train_batch_size": 1, "gradient_accumulation_steps": 2,
                "learning_rate": 3e-4, "warmup_steps": 1,
                "lr_scheduler_type": "cosine", "max_length": 192,
                "max_grad_norm": 0.7, "weight_decay": 0.02,
                "rank": 4, "alpha": 8, "dropout": 0.0, "seed": 11,
                "device": "cpu", "beta": 0.2, "cpo_alpha": 0.8,
            }
            ctx = _ctx(
                run_dir=td, task_id="D2",
                inputs={"data": "D1.pairs", "model": self.start_ref.to_dict()},
                upstream={"D1": {"status": "SUCCEEDED", "outputs": {
                    "pairs": view.to_consumer_view(), "preference_view": view.to_dict(),
                    "view_digest": view.digest,
                }}},
                parameters=params)
            out = h(ctx)
            canonical(out)
            report = out["report"]
            self.assertEqual(report["report_type"], "ComparisonReport")
            self.assertEqual(report["gpu_status"], "NOT_RUN")
            self.assertEqual(report["execution_device"], "cpu")
            self.assertIsNone(report["winner_model"])
            self.assertIs(report["training_authorized"], False)
            self.assertEqual(report["adoption"], "NOT_DETERMINED")

            expected = compile_d2_specs(params)
            sr = report["arms"]["chosen_only_sft"]["receipt"]
            cr = report["arms"]["cpo"]["receipt"]
            self.assertEqual(sr["spec_digest"], expected["sft_spec"].digest)
            self.assertEqual(cr["spec_digest"], expected["cpo_spec"].digest)
            for rec in (sr, cr):
                self.assertEqual(rec["state"], "COMPLETE")
                self.assertEqual(rec["max_steps"], 2)
                self.assertEqual(rec["effective_batch_size"], 2)
                self.assertEqual(rec["per_device_train_batch_size"], 1)
                self.assertEqual(rec["gradient_accumulation_steps"], 2)
                self.assertEqual(rec["learning_rate"], 3e-4)
                self.assertEqual(rec["warmup_steps"], 1)
                self.assertEqual(rec["lr_scheduler_type"], "cosine")
                self.assertEqual(rec["max_length"], 192)
                self.assertEqual(rec["max_grad_norm"], 0.7)
                self.assertEqual(rec["consumption"]["consumed_parameters"]["weight_decay"], 0.02)
                self.assertEqual(rec["consumption"]["native_config"]["weight_decay"], 0.02)
                self.assertEqual(rec["lora_alpha"], 8)
                self.assertEqual(rec["lora_dropout"], 0.0)
                self.assertEqual(rec["consumption"]["native_config"]["lora_dropout_modules"], [0.0])
                self.assertEqual(rec["seed"], 11)
                self.assertEqual(rec["view_digest"], view.digest)
                self.assertEqual(rec["start_ref_digest"], self.start_ref.digest)
                self.assertEqual(rec["start_weights_digest"], self.adapter_info["dir_digest"])
                self.assertEqual(rec["start_mode"], "warm_start")
                self.assertEqual(rec["parent_step"], 3200)
                self.assertEqual(rec["global_step"], 3202)
                self.assertTrue(rec["consumption"]["consumption_verified"])
                self.assertEqual(rec["gpu_status"], "NOT_RUN")
            self.assertEqual(cr["beta"], 0.2)
            self.assertEqual(cr["cpo_alpha"], 0.8)
            self.assertEqual(sr["consumed_pair_ids"], cr["consumed_pair_ids"])
            self.assertEqual(report["separate_method_status"]["simpo"]["run_status"], "NOT_RUN")

    def test_d2_handler_refusals_never_call_model_loader_or_create_output_dir(self):
        with _tmpdir("r41-d2-refuse-") as td:
            view = self._make_j_bound_view(td, n_per_dir=6)
            for idx, (params, expected_code) in enumerate((
                ({"unknown_param": 1}, "UNKNOWN_PARAMETER"),
                ({"preference_steps": 800}, "LONG_TRAINING_BUDGET_REFUSED"),
                ({"preference_steps": 8, "max_steps": 4}, "AMBIGUOUS_PARAMETER"),
                ({"device": "cuda"}, "EXPLICIT_GPU_APPROVAL_REQUIRED"),
                ({"device": "cuda", "approve_gpu": True}, "UNKNOWN_PARAMETER"),
            )):
                calls = []

                def loader_spy():
                    calls.append(1)
                    raise AssertionError("model loader must not be called on refused D2")

                b = {"model_dir": self.model_dir, "adapter_dir": self.adapter_dir,
                     "start_ref": self.start_ref, "allow_cpu_fixture": True,
                     "base_loader": loader_spy}
                # approve_gpu is a server authority flag and is refused as unknown in node parameters.
                h = r41_preference.make_d2_handler(b)
                run_dir = Path(td) / f"case-{idx}-{expected_code}"
                with self.assertRaises(Exception) as cm:
                    h(_ctx(run_dir=str(run_dir), task_id="D2", inputs={"data": view.to_dict()}, parameters=params))
                self.assertEqual(getattr(cm.exception, "code", None), expected_code, params)
                self.assertEqual(calls, [], f"model loaded on refusal: {params}")
                self.assertFalse((run_dir / "r41-preference-d2").exists(), f"output created on refusal: {params}")

        # Server approve_gpu=True with missing queue-idle evidence also fails before loader/output.
        calls_q = []
        bq = {"model_dir": self.model_dir, "adapter_dir": self.adapter_dir,
              "start_ref": self.start_ref, "allow_cpu_fixture": True, "approve_gpu": True,
              "base_loader": lambda: calls_q.append(1)}
        hq = r41_preference.make_d2_handler(bq)
        with self.assertRaises(Exception) as cmq:
            hq(_ctx(run_dir=str(Path(td) / "cuda-no-queue"), task_id="D2",
                    inputs={"data": view.to_dict()}, parameters={"device": "cuda", "preference_steps": 2}))
        self.assertEqual(getattr(cmq.exception, "code", None), "QUEUE_IDLE_PROBE_REQUIRED")
        self.assertEqual(calls_q, [])
        self.assertFalse((Path(td) / "cuda-no-queue" / "r41-preference-d2").exists())

        # Full CUDA chain with idle probe + live admission still BLOCKED, zero loader calls.
        calls = []
        b = {"model_dir": self.model_dir, "adapter_dir": self.adapter_dir,
             "start_ref": self.start_ref, "allow_cpu_fixture": True,
             "approve_gpu": True, "queue_idle_probe": lambda: {"idle": True},
             "live_admission_fn": lambda dtype: {"source": "LIVE_OBSERVED", "run_confirmation_allowed": True},
             "base_loader": lambda: calls.append(1)}
        h = r41_preference.make_d2_handler(b)
        with self.assertRaises(Exception) as cm:
            h(_ctx(run_dir=str(Path(self.root) / "cuda-blocked-proof"), task_id="D2",
                   inputs={"data": view.to_dict()}, parameters={"device": "cuda", "preference_steps": 2}))
        self.assertEqual(getattr(cm.exception, "code", None), "CUDA_NOT_ADMITTED")
        self.assertEqual(calls, [])

        # Precomputed queue receipt from another job/output_root cannot be replayed here.
        fake_view_digest = view.digest
        wrong_binding = r41_preference.d2_job_queue_binding(
            {"device": "cuda", "preference_steps": 2}, view_digest=fake_view_digest,
            project_id=PID, start_ref_digest=self.start_ref.digest,
            model_dir=self.model_dir, output_root=str(Path(self.root) / "other-attempt"))
        other_receipt = run_queue_idle_probe_once(
            lambda: {"idle": True}, binding=wrong_binding, queue_id="test-offline-queue")
        calls_r = []
        br = {
            "model_dir": self.model_dir, "adapter_dir": self.adapter_dir,
            "start_ref": self.start_ref, "allow_cpu_fixture": True, "approve_gpu": True,
            "queue_idle_receipt": other_receipt,
            "live_admission_fn": lambda dtype: {"source": "LIVE_OBSERVED", "run_confirmation_allowed": True},
            "base_loader": lambda: calls_r.append(1),
        }
        hr = r41_preference.make_d2_handler(br)
        with self.assertRaises(Exception) as cmr:
            hr(_ctx(run_dir=str(Path(self.root) / "replay-target-attempt"), task_id="D2",
                    inputs={"data": view.to_dict()}, parameters={"device": "cuda", "preference_steps": 2}))
        self.assertEqual(getattr(cmr.exception, "code", None), "QUEUE_PROBE_BINDING_MISMATCH")
        self.assertEqual(calls_r, [])

    def test_d2_device_dict_mapping_normalizes_to_device_string(self):
        c = compile_d2_specs({"preference_steps": 4, "device": {"device_type": "cpu"}})
        self.assertEqual(c["sft_spec"].device, "cpu")
        self.assertEqual(c["cpo_spec"].device, "cpu")
        # The default warmup is derived against the small step budget and reported,
        # while an explicit out-of-range warmup is still refused unchanged.
        self.assertEqual(c["sft_spec"].warmup_steps, 0)
        self.assertEqual(c["budget"]["warmup_steps"], 0)
        self.assertIs(c["budget"]["warmup_steps_derived"], True)
        self.assertEqual(compile_d2_specs({"preference_steps": 64})["sft_spec"].warmup_steps, 4)
        explicit = compile_d2_specs({"preference_steps": 64, "warmup_steps": 3})
        self.assertEqual(explicit["sft_spec"].warmup_steps, 3)
        self.assertIs(explicit["budget"]["warmup_steps_derived"], False)
        with self.assertRaises(PreferenceTrainError) as cm:
            compile_d2_specs({"preference_steps": 4, "warmup_steps": 4})
        self.assertEqual(cm.exception.code, "INVALID_PARAMETER")

    def test_d1_and_d2_reject_unverified_candidate_source_and_holdout_roles(self):
        with self.assertRaises(PreferenceContractError) as cm:
            mine_fit_errors(
                project_id=PID, fit_rows=self.helper._fit_rows(6), allow_cpu_fixture=True,
                student_candidates=[{"id": r["id"], "text": "wrong"} for r in self.helper._fit_rows(6)],
                student_model_digest="a" * 64, reviewer=lambda p: {}, require_weights_verified=True)
        self.assertEqual(cm.exception.code, "FROZEN_STUDENT_UNVERIFIED")

        # student_model_digest mismatch with actual state digest fails closed.
        model = nh.load_native_hf_base(
            self.model_dir, dtype="float32", load_quantization="none", device="cpu", check_profile_size=False)
        with self.assertRaises(PreferenceContractError) as cm2:
            mine_fit_errors(
                project_id=PID, fit_rows=self.helper._fit_rows(6), allow_cpu_fixture=True,
                student_model=model, tokenizer=self.tok, student_model_digest="0" * 64,
                reviewer=lambda p: {})
        self.assertEqual(cm2.exception.code, "STUDENT_MODEL_DIGEST_MISMATCH")


if __name__ == "__main__":
    unittest.main()
