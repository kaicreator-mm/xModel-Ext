"""R6 10B vertical acceptance: non-GPU, non-training contract and refusal tests.

Bound to exact commit under test. Never launches GPU work, never runs an optimizer
step, never downloads models, and never reads holdout/Test/INDEPENDENT_EVAL bodies.
Real asset tests activate only when XMODEL_10B_BASE_MODEL / XMODEL_10B_J_ADAPTER are set.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient
from safetensors.torch import save_file
import torch

from xmodel_ext.adapters.training.config import TRAINING_BACKENDS, compile_effective_config
from xmodel_ext.adapters.training.native_hf import (
    NativeHFContractError, StartRefVerificationError, _tokenizer_obj_digest,
    execute_native_hf_attempt, inspect_start_adapter, resolve_hymt_params,
    verify_start_ref_pins,
)
from xmodel_ext.adapters.training.preference_trl import (
    PreferenceTrainError, PreferenceTrainSpec, compile_preference_spec,
)
from xmodel_ext.contracts.builtin import BUILTIN_R41_JSON
from xmodel_ext.contracts.studio import StartRef
from xmodel_ext.contracts.template_graph import template_from_r41
from xmodel_ext.data.processing.preference import PreferenceContractError, mine_fit_errors
from xmodel_ext.workflow.engine import default_cpu_engineering_handlers, _resolve_task_handler
from xmodel_ext.workflow.hymt import (
    make_dag_handler, parse_r41_hymt_settings, compile_hymt_effective_config,
)
from xmodel_ext.workflow.service import ApplicationService, _06a_validate_handler_bindings
from xmodel_ext.api import create_app


def _small_r41_settings(steps=4):
    s = dict(json.loads(BUILTIN_R41_JSON)["settings"])
    s["steps"] = steps
    s["warmup_steps"] = 1
    s["snapshots"] = [2]
    return s


def _write_tiny_model(d: Path):
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers

    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 16,
        "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 2, "vocab_size": 16, "eos_token_id": 2, "bos_token_id": 1,
        "pad_token_id": 0,
    }), encoding="utf-8")
    save_file({"model.embed_tokens.weight": torch.zeros(16, 16)}, str(d / "model.safetensors"))
    (d / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n", encoding="utf-8")
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5, "c": 6, "d": 7,
             "e": 8, "f": 9, "g": 10, "h": 11, "i": 12, "j": 13, "k": 14, "l": 15}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    tok.chat_template = (
        "{% for m in messages %}{{ m['role'] + ':' + m['content'] + '</s>' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}")
    tok.save_pretrained(str(d))
    return tok


class TestR6TenBNonGpuParametersAndRefusals(unittest.TestCase):
    def test_01_r41_settings_itemized_to_effective_config_and_native_loop(self):
        raw_s = json.loads(BUILTIN_R41_JSON)["settings"]
        self.assertEqual(json.loads(BUILTIN_R41_JSON)["base"], "J@3200")
        dev = {"device_type": "cuda", "name": "Tesla V100-SXM2-16GB", "compute_capability": [7, 0]}
        expected_common = {
            "rank": raw_s["rank"], "alpha": raw_s["alpha"], "learning_rate": raw_s["peak_lr"],
            "max_steps": raw_s["steps"], "warmup_steps": raw_s["warmup_steps"],
            "max_grad_norm": raw_s["clip"], "dropout": raw_s["dropout"],
            "weight_decay": raw_s["weight_decay"], "lr_scheduler_type": raw_s["decay"],
            "end_lr": raw_s["end_lr"], "loss_weights": raw_s["loss_weights"],
            "per_direction_per_step": raw_s["per_direction_per_step"],
            "gradient_accumulation_steps": 2 * raw_s["per_direction_per_step"],
            "seed": raw_s["seed"], "targets": "all",
        }
        for profile, lq, min_gib, route in (
            ("1.8b", "none", 8, "fp16-lora"), ("7b", "nf4", 12, "nf4-double-fp16-qlora"),
        ):
            parsed = parse_r41_hymt_settings(raw_s, profile=profile, device=dev, project_id="p10b")
            eff = parsed["effective_config"]
            eff_d = eff.to_dict() if hasattr(eff, "to_dict") else eff
            rp = resolve_hymt_params(eff)
            self.assertEqual(eff_d["route"], route)
            self.assertEqual(eff_d["config"]["model_loading"], {"dtype": "float16", "load_quantization": lq})
            for k, v in expected_common.items():
                self.assertEqual(eff_d["parameters"].get(k), v, f"{profile} eff.parameters[{k}]")
                self.assertEqual(rp.get(k), v if k not in ("max_grad_norm", "dropout", "weight_decay", "learning_rate", "end_lr") else float(v) if k not in ("rank", "alpha", "max_steps", "warmup_steps", "per_direction_per_step", "gradient_accumulation_steps") else v,
                                 f"{profile} loop[{k}]")
            self.assertEqual(sorted(rp["target_modules"]), sorted([
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
            self.assertEqual(rp["minimum_free_gib"], min_gib)
            self.assertEqual(rp["micro_batch_size"], 4)
            self.assertEqual(rp["max_supervised_tokens_per_microbatch"], 512)
            # R41 settings whose values are carried outside EffectiveConfig.parameters:
            self.assertEqual(parsed["adapter_mode"], raw_s["adapter"])
            self.assertEqual(parsed["snapshot_steps"], sorted(raw_s["snapshots"]))
            self.assertNotIn("adapter", eff_d["parameters"])
            self.assertNotIn("snapshots", eff_d["parameters"])
            self.assertEqual(eff_d.get("non_training_parameters"), {})
            # seed=0 preserved, never treated as missing/falsy.
            self.assertIs(type(eff_d["parameters"]["seed"]), int)
            self.assertEqual(eff_d["parameters"]["seed"], 0)
            # Small engineering step override keeps all other R41 parameters intact.
            small = parse_r41_hymt_settings(_small_r41_settings(4), profile=profile, device=dev, project_id="p10b")
            srp = resolve_hymt_params(small["effective_config"])
            self.assertEqual(srp["max_steps"], 4)
            self.assertEqual(srp["warmup_steps"], 1)
            self.assertEqual(small["snapshot_steps"], [2])
            for k in ("rank", "alpha", "learning_rate", "end_lr", "loss_weights", "per_direction_per_step", "seed"):
                self.assertEqual(small["effective_config"].parameters[k], eff_d["parameters"][k])

    def test_02_d2_template_params_and_preference_backend_boundaries(self):
        tpl = template_from_r41(json.loads(BUILTIN_R41_JSON), project_id="p10b")
        d2_node = next(n for n in tpl.nodes if n["id"] == "D2")
        resolved = {}
        defaults = {k: v.get("default") for k, v in tpl.parameters.items()}
        for pk, pv in (d2_node.get("parameters") or {}).items():
            resolved[pk] = defaults[pv.split(".", 1)[1]] if isinstance(pv, str) and pv.startswith("param.") else pv
        self.assertIn("effective_batch_size", resolved)
        self.assertEqual(resolved["effective_batch_size"], 8)
        canonical_spec = compile_preference_spec("cpo", {"max_steps": 64, "effective_batch_size": 8})
        self.assertEqual(canonical_spec.max_steps, 64)
        self.assertEqual(canonical_spec.learning_rate, 5e-6)
        self.assertEqual(canonical_spec.warmup_steps, 4)
        self.assertEqual(canonical_spec.lr_scheduler_type, "linear")
        self.assertEqual(canonical_spec.max_length, 256)
        alias_supported = False
        try:
            alias_spec = compile_preference_spec("cpo", resolved)
            alias_supported = True
            self.assertIn("preference_steps", resolved)
            self.assertEqual(alias_spec.max_steps, resolved["preference_steps"])
        except PreferenceTrainError as exc:
            self.assertFalse(alias_supported)
            # Pre-2575e1a behavior: R41 node parameter name rejected.
            self.assertEqual(getattr(exc, "code", None), "UNKNOWN_PARAMETER")
            self.assertIn("preference_steps", str(getattr(exc, "details", None)))
        # Explicit conflict and bad-type handling if alias exists.
        if alias_supported:
            with self.assertRaises(PreferenceTrainError) as cm:
                compile_preference_spec("cpo", {"max_steps": 32, "preference_steps": 64})
            self.assertEqual(getattr(cm.exception, "code", None), "AMBIGUOUS_PARAMETER")
        with self.assertRaises(PreferenceTrainError) as cm2:
            PreferenceTrainSpec(method="cpo", device="cuda")
        self.assertEqual(getattr(cm2.exception, "code", None), "CUDA_NOT_ADMITTED")
        self.assertNotIn("trl_preference", TRAINING_BACKENDS)
        # D1 budget parameter names match mine_fit_errors keyword names.
        d1_node = next(n for n in tpl.nodes if n["id"] == "D1")
        d1_keys = {defaults[v.split(".", 1)[1]] if isinstance(v, str) and v.startswith("param.") else v
                   for v in (d1_node.get("parameters") or {}).values()}
        self.assertEqual(d1_keys, {1000, 256})
        self.assertEqual(set(d1_node.get("parameters", {}).keys()), {"max_fit_per_direction", "target_pairs_per_direction"})

    def test_03_gpu_preflight_refusals_before_model_or_output_dir(self):
        cuda_dev = {"device_type": "cuda", "name": "Tesla V100-SXM2-16GB", "compute_capability": [7, 0]}
        eff_dict = compile_hymt_effective_config(
            {"profile": "1.8b", "rank": 32, "alpha": 64, "dtype": "float16"},
            device=cuda_dev, profile="1.8b", project_id="p10b").to_dict()
        fit_rows = [
            {"role": "FIT", "split": "fit", "direction": d, "source": "a", "target": "b"}
            for d in ("zh-my", "my-zh") for _ in range(2)
        ]
        with tempfile.TemporaryDirectory(prefix="r6-10b-pf-") as td:
            root = Path(td)
            model_dir = root / "model"
            _write_tiny_model(model_dir)
            svc = ApplicationService(root / "state", approved_roots=[root])

            def forbid_env(*a, **k):
                raise AssertionError("environment/GPU probe must not be called")

            svc.environment_probe = forbid_env
            svc.plan_preflight = forbid_env
            svc.environments.probe = forbid_env

            # 1) Missing explicit approve_gpu refuses before touching anything.
            out1 = root / "out-missing-approve"
            with self.assertRaises(NativeHFContractError) as c1:
                execute_native_hf_attempt(eff_dict, model_dir=str(model_dir), fit_rows=fit_rows,
                                          output_dir=str(out1), approve_gpu=False)
            self.assertEqual(c1.exception.code, "EXPLICIT_GPU_APPROVAL_REQUIRED")
            self.assertFalse(out1.exists())

            # 2) Raw fit_rows on CUDA route refused before FIT load / model load.
            out2 = root / "out-raw-fit"
            with self.assertRaises(NativeHFContractError) as c2:
                execute_native_hf_attempt(eff_dict, model_dir=str(model_dir), fit_rows=fit_rows,
                                          output_dir=str(out2), approve_gpu=True, service=svc)
            self.assertEqual(c2.exception.code, "FIT_ROWS_REQUIRE_ADMISSION")
            self.assertFalse(out2.exists())

            # 3) Non-empty fit_credentials still fail closed when startup verifier missing;
            #    base model loader spy must never run and output_dir must not exist.
            out3 = root / "out-fit-cred"
            loader_called = []
            real_loader = __import__(
                "xmodel_ext.adapters.training.native_hf", fromlist=["load_native_hf_base"]).load_native_hf_base

            def spy_loader(*a, **k):
                loader_called.append(True)
                return real_loader(*a, **k)

            with patch("xmodel_ext.adapters.training.native_hf.load_native_hf_base", side_effect=spy_loader):
                with self.assertRaises(Exception) as c3:
                    execute_native_hf_attempt(
                        eff_dict, model_dir=str(model_dir), fit_credentials=[{"vid": "0" * 64}],
                        output_dir=str(out3), approve_gpu=True, service=svc)
            self.assertEqual(loader_called, [], "base model weights loaded before FIT admission refusal")
            self.assertFalse(out3.exists())
            self.assertIsInstance(c3.exception, Exception)

    def test_04_engine_allowlist_and_cuda_worker_job_capture(self):
        handlers = default_cpu_engineering_handlers()
        self.assertEqual(set(handlers), {"engineering.pass", "engineering.merge", "engineering.cpu_scripted"})
        with self.assertRaises(ValueError):
            _06a_validate_handler_bindings({"training.j_continue": "native_hf.train"})
        clean_hb = _06a_validate_handler_bindings({"training.j_continue": "engineering.pass"})
        self.assertEqual(clean_hb, {"training.j_continue": "engineering.pass"})
        node = {"id": "C0", "capability": "training.j_continue"}
        self.assertEqual(_resolve_task_handler(node, handlers, {}), (None, None))

        # Capture the JSON-serializable job built for CUDA subprocess without launching it.
        eff_dict = compile_hymt_effective_config(
            {"profile": "1.8b", "rank": 32, "alpha": 64, "dtype": "float16"},
            device={"device_type": "cuda", "name": "V100", "compute_capability": [7, 0]},
            profile="1.8b", project_id="p10b").to_dict()
        captured = []

        def fake_launch(job, **kwargs):
            captured.append(job)
            return {"ok": False, "status": "CAPTURED_ONLY_NO_LAUNCH", "log_path": "none"}

        with tempfile.TemporaryDirectory(prefix="r6-10b-capture-") as td:
            h = make_dag_handler(
                {"effective_config": eff_dict, "allow_cpu_fixture": False, "approve_gpu": True,
                 "state_root": td, "queue_idle_probe": lambda: {"idle": True}},
                launch_fn=fake_launch)
            with self.assertRaises(RuntimeError) as cm:
                h({"run_id": "r1", "task_id": "C0", "attempt": 1, "run_dir": str(Path(td) / "run"),
                   "parameters": {}, "inputs": {}, "check": None})
            self.assertIn("CAPTURED_ONLY_NO_LAUNCH", str(cm.exception))
        self.assertEqual(len(captured), 1)
        job = captured[0]
        json.dumps(job)
        self.assertNotIn("queue_idle_probe", job, "raw callable must never be serialized into job")

    def test_05_model_import_http_contracts_and_refusals(self):
        with tempfile.TemporaryDirectory(prefix="r6-10b-imp-") as td:
            root = Path(td)
            mdir = root / "models" / "tiny"
            _write_tiny_model(mdir)
            # Two-shard model complete and with missing shard 2.
            for label, complete in (("sharded-ok", True), ("sharded-missing", False)):
                sd = root / "models" / label
                sd.mkdir(parents=True)
                save_file({"w": torch.ones(2, 2)}, str(sd / "model-00001-of-00002.safetensors"))
                if complete:
                    save_file({"w2": torch.ones(2, 2)}, str(sd / "model-00002-of-00002.safetensors"))
                (sd / "model.safetensors.index.json").write_text(json.dumps({
                    "weight_map": {"w": "model-00001-of-00002.safetensors",
                                   "w2": "model-00002-of-00002.safetensors"}}), encoding="utf-8")
                (sd / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
                                                encoding="utf-8")

            svc = ApplicationService(root / "state", approved_roots=[root / "models"])
            app = create_app(svc)
            with TestClient(app, base_url="http://127.0.0.1") as hc:
                r = hc.post("/api/v1/projects", json={"name": "p-imp", "domain": "translation"})
                self.assertIn(r.status_code, (200, 201))
                pid = r.json()["id"]
                pb = f"/api/v1/projects/{pid}"

                pv = hc.post(pb + "/imports/preview", json={"kind": "model", "source": str(mdir)})
                self.assertEqual(pv.status_code, 200, pv.text)
                pvb = pv.json()
                self.assertTrue(pvb["usable"])
                self.assertEqual(pvb["acquisition_policy"], "NEVER")
                self.assertIs(pvb["download_authorized"], False)
                cm = hc.post(pb + "/imports/commit", json={"kind": "model", "preview_digest": pvb["preview_digest"],
                                                           "request_key": "10b-imp-1"})
                self.assertEqual(cm.status_code, 200, cm.text)
                cmb = cm.json()
                self.assertEqual(cmb["state"], "REGISTERED")
                self.assertIs(cmb["training_authorized"], False)
                lst = hc.get(pb + "/models").json()["items"]
                self.assertEqual(len(lst), 1)
                det = hc.get(pb + f"/models/{cmb['id']}").json()
                self.assertEqual(det["ref"]["digest"], cmb["digest"])

                # GitHub URL is code clue only, never usable weights, and excluded from model list.
                gh = hc.post(pb + "/imports/preview", json={
                    "kind": "model", "source": "https://github.com/example-org/some-code-repo",
                    "revision": "893e3f88085fa8cdd45cc47e070bcea706508cb7"})
                self.assertEqual(gh.status_code, 200, gh.text)
                ghb = gh.json()
                self.assertIs(ghb["clue_only"], True)
                self.assertIs(ghb["usable"], False)
                gh_commit = hc.post(pb + "/imports/commit", json={
                    "kind": "model", "preview_digest": ghb["preview_digest"], "request_key": "10b-gh-1"})
                self.assertIn(gh_commit.status_code, (200, 201), gh_commit.text)
                self.assertEqual(len(hc.get(pb + "/models").json()["items"]), 1)

                # Missing shard refused.
                sm = hc.post(pb + "/imports/preview", json={
                    "kind": "model", "source": str(root / "models" / "sharded-missing")}).json()
                self.assertIs(sm["usable"], False)
                self.assertIn("MISSING_SHARDS", sm["errors"])
                self.assertTrue(sm["missing_shards"])
                csm = hc.post(pb + "/imports/commit", json={"kind": "model", "preview_digest": sm["preview_digest"]})
                self.assertGreaterEqual(csm.status_code, 400)

                # Partial selection cannot hide a missing shard in a complete directory.
                files_ok = ["config.json", "model-00001-of-00002.safetensors", "model.safetensors.index.json"]
                sel = hc.post(pb + "/imports/preview", json={
                    "kind": "model", "source": str(root / "models" / "sharded-ok"),
                    "selection": {"files": files_ok}}).json()
                self.assertIs(sel["usable"], False)
                self.assertIn("model-00002-of-00002.safetensors", sel["missing_shards"])

                # TOCTOU drift between preview and commit -> 409 conflict.
                pv2 = hc.post(pb + "/imports/preview", json={"kind": "model", "source": str(mdir)}).json()
                cfgp = mdir / "config.json"
                orig = cfgp.read_text(encoding="utf-8")
                try:
                    cfgp.write_text(orig + "\n", encoding="utf-8")
                    cm2 = hc.post(pb + "/imports/commit", json={"kind": "model", "preview_digest": pv2["preview_digest"]})
                    self.assertEqual(cm2.status_code, 400, cm2.text)
                    self.assertIn("re-preview required", str(cm2.json().get("detail")))
                finally:
                    cfgp.write_text(orig, encoding="utf-8")

    def test_06_unadmitted_memory_fit_refused_before_blind_review(self):
        calls = []

        def reviewer(packet):
            calls.append(packet)
            return {"verdict": "A_BETTER", "packet_digest": packet["packet_digest"], "reviewer_id": "r"}

        fit_rows = [{"id": f"r-{i}", "group": f"g-{i}", "role": "FIT", "split": "fit",
                     "direction": d, "source": f"src-{i}", "target": f"tgt-{i}"}
                    for i in range(4) for d in ("zh-my", "my-zh")]
        with self.assertRaises(PreferenceContractError) as cm:
            mine_fit_errors(project_id="p10b", reviewer=reviewer, fit_rows=fit_rows,
                            student_model_digest="0" * 64, max_fit_per_direction=4,
                            target_pairs_per_direction=2)
        self.assertEqual(getattr(cm.exception, "code", None), "FIT_ADMISSION_REQUIRED")
        self.assertEqual(calls, [], "blind reviewer must not be called for unadmitted FIT")


@unittest.skipUnless(os.environ.get("XMODEL_10B_BASE_MODEL") and os.environ.get("XMODEL_10B_J_ADAPTER"),
                     "set XMODEL_10B_BASE_MODEL and XMODEL_10B_J_ADAPTER for real model/J non-GPU checks")
class TestR6TenBRealHyMTJNonGpu(unittest.TestCase):
    def test_real_j_start_pins_and_external_checkpoint_resume_refusal(self):
        from transformers import AutoTokenizer
        from xmodel_ext.workflow.df13_arms import student_ref
        from xmodel_ext.adapters.training.native_hf import (
            SnapshotCorruptionError, _preflight_native_hf,
        )

        base_dir = os.environ["XMODEL_10B_BASE_MODEL"]
        j_dir = os.environ["XMODEL_10B_J_ADAPTER"]
        base_digest = student_ref(base_dir).content_digest
        tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
        tok_dg = _tokenizer_obj_digest(tok)
        info = inspect_start_adapter(j_dir)
        self.assertEqual(info["adapter_config"]["r"], 32)
        self.assertEqual(info["adapter_config"]["lora_alpha"], 64)
        self.assertEqual(len(info["target_modules"]), 7)
        # External J adapter has no 06C adapter-binding.json -> global_step stays None.
        self.assertIsNone(info["global_step"])

        cuda_dev = {"device_type": "cuda", "name": "Tesla V100-SXM2-16GB", "compute_capability": [7, 0]}
        eff = compile_hymt_effective_config(
            {"profile": "1.8b", "rank": 32, "alpha": 64, "dtype": "float16"},
            device=cuda_dev, profile="1.8b", project_id="p10b-j").to_dict()
        s_eff = _small_r41_settings(4)
        parsed = parse_r41_hymt_settings(s_eff, profile="1.8b", device=cuda_dev, project_id="p10b-j")
        eff_small = parsed["effective_config"].to_dict()
        fit_rows = [{"role": "FIT", "direction": d, "source": "你好世界", "target": "မင်္ဂလာပါ"}
                    for d in ("zh-my", "my-zh")]

        # Positive: strong content_digest pin verifies step=3200 even without embedded adapter global_step.
        sr = StartRef(project_id="p10b-j", label="J@3200", step=3200,
                      content_digest=info["dir_digest"], base_digest=base_digest,
                      tokenizer_digest=tok_dg, adapter="continue_J_weights_reset_optimizer")
        pre = _preflight_native_hf(
            eff_small, sr.to_dict(), model_dir=base_dir, fit_rows=fit_rows, fit_credentials=None,
            adapter_dir=j_dir, start_checkpoint=None, resume_from=None,
            output_dir=str(Path(tempfile.gettempdir()) / "nonexistent-10b-pre-out-check"),
            run_id="pre-only-10b", namespace=None, approve_gpu=False, allow_cpu_fixture=True,
            zero_update=False, adapter_mode="continue_J_weights_reset_optimizer",
            expected_base_digest=base_digest, project_id="p10b-j", service=None, store=None,
            base_model_obj=None, base_loader=None, tokenizer=tok, tokenizer_loader=None,
            snapshot_steps=[2], snapshot_every=None, stop_after_steps=None, max_repeats_per_row=None,
            stratum_key=None)
        self.assertEqual(pre["start_mode"], "warm_start")
        self.assertEqual(pre["parent_step"], 3200)
        self.assertTrue(pre["start_ref_verification"]["verified"])

        # Negative: wrong base_digest pin -> WRONG_BASE.
        bad_sr = StartRef(project_id="p10b-j", label="J@3200", step=3200,
                          content_digest=info["dir_digest"], base_digest="1" * 64,
                          tokenizer_digest=tok_dg, adapter="continue_J_weights_reset_optimizer")
        with self.assertRaises(StartRefVerificationError) as cb:
            verify_start_ref_pins(bad_sr, base_digest=base_digest, tokenizer_digest=tok_dg,
                                  adapter_info=info, adapter_decl="continue_J_weights_reset_optimizer")
        self.assertEqual(cb.exception.code, "WRONG_BASE")

        # Negative: LoRA rank mismatch between submitted EffectiveConfig and J adapter -> preflight refuses.
        bad_rank = compile_hymt_effective_config(
            {"profile": "1.8b", "rank": 16, "alpha": 32, "dtype": "float16"},
            device=cuda_dev, profile="1.8b", project_id="p10b-j").to_dict()
        out_bad = Path(tempfile.gettempdir()) / "nonexistent-10b-rank-mismatch"
        if out_bad.exists():
            import shutil
            shutil.rmtree(out_bad)
        with self.assertRaises(NativeHFContractError) as cr:
            _preflight_native_hf(
                bad_rank, None, model_dir=base_dir, fit_rows=fit_rows, fit_credentials=None,
                adapter_dir=j_dir, start_checkpoint=None, resume_from=None, output_dir=str(out_bad),
                run_id="pre-rank-mismatch", namespace=None, approve_gpu=False, allow_cpu_fixture=True,
                zero_update=False, adapter_mode="continue_J_weights_reset_optimizer",
                expected_base_digest=None, project_id="p10b-j", service=None, store=None,
                base_model_obj=None, base_loader=None, tokenizer=tok, tokenizer_loader=None,
                snapshot_steps=[], snapshot_every=None, stop_after_steps=None, max_repeats_per_row=None,
                stratum_key=None)
        self.assertEqual(cr.exception.code, "ADAPTER_CONFIG_MISMATCH")

        # Negative: external J checkpoint.pt (non-native snapshot) cannot serve as 06C resume_from.
        j_train = str(Path(j_dir).parent)
        out_res = Path(tempfile.gettempdir()) / f"nonexistent-10b-ext-resume-{os.getpid()}"
        if out_res.exists():
            import shutil
            shutil.rmtree(out_res)
        with self.assertRaises(SnapshotCorruptionError):
            execute_native_hf_attempt(
                eff_small, model_dir=base_dir, fit_rows=fit_rows, allow_cpu_fixture=True,
                resume_from=j_train, output_dir=str(out_res), tokenizer=tok)
        self.assertFalse(out_res.exists())


if __name__ == "__main__":
    unittest.main()
