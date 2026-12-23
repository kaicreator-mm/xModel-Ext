"""R4.5 T02B unified model/backend preflight tests (CPU only, no training).

Real tiny Qwen3 safetensors checkpoints, real tokenizer files, real toy fast
tokenizers and real df13_arms.build_plan plans are used. Caller-supplied device
snapshots (e.g. a V100 SM70 descriptor) are environment observations only: tests
assert that preflight NEVER reports them as live GPU validation or run authority
(runnable/verified_runnable/training_authorized/gpu_validated stay False).
"""
import copy
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from xmodel_ext.contracts import canonical, digest, loads
from xmodel_ext.contracts.studio import resolve_template
from xmodel_ext.models.inspector import inspect_structure, inspect_tokenizer_contract
from xmodel_ext.workflow.df13_arms import build_plan, train_route
from xmodel_ext.workflow.df13_cuda import cuda_preflight
from xmodel_ext.workflow.service import (
    ApplicationService,
    evaluate_plan_preflight,
    evaluate_preflight_freshness,
)

NS = "engineering_fixture"
V100 = {
    "name": "Tesla V100S-PCIE-16GB", "capability": [7, 0],
    "total_memory_bytes": 16 * 1024**3, "free_memory_bytes": 15 * 1024**3,
    "device_count": 1, "torch_version": "2.10.0", "cuda_version": "12.1",
}
SM80 = dict(V100, name="NVIDIA A100 40GB", capability=[8, 0], total_memory_bytes=40 * 1024**3,
            free_memory_bytes=39 * 1024**3)
ENV_V100 = {"cuda": V100, "available_ram_bytes": 64 * 1024**3,
            "free_disk_bytes": 100 * 1024**3}


def make_toy_tokenizer(*, vocab_extra=None, eos_token="[EOS]", pad_token="[PAD]", chat_template=None):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2}
    for i in range(16):
        vocab[f"x{i}"] = len(vocab)
        vocab[f"y{i}"] = len(vocab)
    vocab["[zh-my]"] = len(vocab)
    vocab["[my-zh]"] = len(vocab)
    if vocab_extra:
        for k, v in vocab_extra.items():
            vocab[k] = v
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]",
                                  pad_token=pad_token, eos_token=eos_token)
    if chat_template is not None:
        tok.chat_template = chat_template
    return tok


def arm_rows(groups=4):
    rows = []
    for g in range(groups):
        rows.append(dict(id=f"g{g}-zh", group=f"scenario-{g}", role="FIT", origin="fixture",
                         direction="zh-my", source=f"x{g}", target=f"y{g}"))
        rows.append(dict(id=f"g{g}-my", group=f"scenario-{g}", role="FIT", origin="fixture",
                         direction="my-zh", source=f"y{g}", target=f"x{g}"))
    return rows


def eval_rows(role):
    return [dict(id=f"{role.lower()}-0-zh", group=f"{role.lower()}-0", role=role,
                 origin="fixture", direction="zh-my", source="x0", target="y0")]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def write_pilot(root):
    root.mkdir(parents=True, exist_ok=True)
    fit, dev, ret = arm_rows(4), eval_rows("DEV_SELECTION"), eval_rows("RETENTION")
    write_jsonl(root / "fit.candidate.jsonl", fit)
    write_jsonl(root / "dev_selection.candidate.jsonl", dev)
    write_jsonl(root / "retention.candidate.jsonl", ret)
    (root / "independent_eval.candidate.jsonl").write_text(
        '{"id":"SEALED-MARKER"}\n', encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({"row_counts": {
        "FIT": len(fit), "DEV_SELECTION": len(dev), "RETENTION": len(ret),
        "INDEPENDENT_EVAL": 1}}), encoding="utf-8")
    return root


def write_student(root, *, tokenizer=None):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    root.mkdir(parents=True, exist_ok=True)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                      max_position_embeddings=128, pad_token_id=1, eos_token_id=2,
                      use_cache=False, tie_word_embeddings=False)
    Qwen3ForCausalLM(cfg).save_pretrained(root)
    (tokenizer or make_toy_tokenizer()).save_pretrained(root)
    return root


def build_df13(student, pilot, *, dtype="float16", rank=4, max_steps=4, max_length=32):
    return build_plan(str(student), str(pilot), project="df13", namespace_id=NS, seed=7,
                      rank=rank, learning_rate=1e-4, max_steps=max_steps, max_length=max_length,
                      row_budget=4, near_threshold=.85, check_language=False, dtype=dtype)


def assert_never_authorizes_run(tc, receipt):
    tc.assertIs(receipt["runnable"], False)
    tc.assertIs(receipt["verified_runnable"], False)
    tc.assertIs(receipt["training_authorized"], False)
    tc.assertIs(receipt["run_authorized"], False)
    tc.assertIs(receipt["gpu_validated"], False)
    tc.assertIs(receipt["gpu_allocated"], False)
    tc.assertEqual(receipt["runnability_status"], "UNVERIFIED_OBSERVATION_ONLY")
    tc.assertEqual(receipt["acquisition_policy"], "NEVER")
    tc.assertIs(receipt["auto_download"], False)
    tc.assertEqual(receipt["paid_calls"], "NONE")
    tc.assertIs(receipt["arbitrary_backend_execution"], False)


class BasePreflightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._base_tmp = tempfile.TemporaryDirectory()
        base = Path(cls._base_tmp.name)
        cls.base_student = write_student(base / "base_student")
        cls.pilot_dir = write_pilot(base / "pilot")
        cls.built_fp16 = build_df13(cls.base_student, cls.pilot_dir, dtype="float16")

    @classmethod
    def tearDownClass(cls):
        cls._base_tmp.cleanup()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.student = Path(shutil.copytree(self.base_student, self.root / "student"))
        self.svc = ApplicationService(self.root / "state")
        self.pid = self.svc.create_project("preflight", "translation")["id"]


class ColdStartAndDependencyTests(BasePreflightTest):
    def test_cold_start_without_any_native_imports_and_structured_hold(self):
        src_dir = str(Path(__file__).resolve().parents[2] / "src")
        code = "import sys\nsys.path.insert(0, " + repr(src_dir) + ")\n" + r'''
import json, tempfile
from pathlib import Path
class Blocker:
    NAMES = {"torch", "transformers", "trl", "peft", "accelerate", "datasets", "tokenizers", "safetensors"}
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.NAMES:
            raise ImportError("blocked native dependency: " + fullname)
        return None
sys.meta_path.insert(0, Blocker())
from xmodel_ext.workflow import service as svc_mod
from xmodel_ext.models import inspector as insp
loaded_heavy = sorted(m for m in sys.modules if m.split(".")[0] in Blocker.NAMES)
with tempfile.TemporaryDirectory() as d:
    student = Path(d) / "student"; student.mkdir()
    (student / "config.json").write_text(json.dumps({"model_type": "llama"}))
    r = svc_mod.evaluate_plan_preflight({"parameters": {"rank": 4, "max_steps": 4}},
                                       model_path=str(student), environment={"cuda": None})
    s = svc_mod.ApplicationService(Path(d) / "state")
    print("COLD_RESULT:" + json.dumps({"heavy": loaded_heavy, "state": r["state"],
        "deps": r["fields"]["dependencies"]["state"], "dep_reasons": r["fields"]["dependencies"]["reasons"],
        "tokenizer_state": r["fields"]["tokenizer"]["state"], "runnable": r["runnable"],
        "training_authorized": r["training_authorized"], "json_ok": bool(json.dumps(r)),
        "inspect_loaded": insp.VERSION is not None}))
'''
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"))
        proc = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True,
                              text=True, env=env, timeout=60, cwd=str(self.root))
        self.assertEqual(proc.returncode, 0, msg=proc.stderr[-2000:])
        lines = [l for l in proc.stdout.splitlines() if l.startswith("COLD_RESULT:")]
        self.assertTrue(lines, msg=proc.stdout[-1000:] + proc.stderr[-1000:])
        data = json.loads(lines[-1].split(":", 1)[1])
        self.assertEqual(data["heavy"], [])
        self.assertEqual(data["state"], "HOLD")
        self.assertEqual(data["deps"], "HOLD")
        self.assertIn("NATIVE_DEPENDENCY_MISSING", data["dep_reasons"])
        self.assertEqual(data["tokenizer_state"], "HOLD")
        self.assertFalse(data["runnable"])
        self.assertFalse(data["training_authorized"])
        self.assertTrue(data["json_ok"])

    def test_missing_dependency_snapshot_and_version_matrix(self):
        env = dict(ENV_V100, packages={"trl": None, "bitsandbytes": None})
        r = self.svc.plan_preflight(self.built_fp16, project_id=self.pid, environment=env)
        assert_never_authorizes_run(self, r)
        self.assertEqual(r["state"], "HOLD")
        self.assertFalse(r["plannable"])
        dep = r["fields"]["dependencies"]
        self.assertEqual(dep["state"], "HOLD")
        self.assertIn("NATIVE_DEPENDENCY_MISSING", dep["reasons"])
        self.assertEqual(dep["required_missing"], ["trl"])
        self.assertIn("trl", r["dependency_matrix"]["required_missing"])
        # bitsandbytes is optional for lora_sft: absent does not HOLD its own entry.
        self.assertFalse(dep["packages"]["bitsandbytes"]["required"])
        self.assertNotEqual(dep["packages"]["bitsandbytes"]["state"], "HOLD")
        self.assertIs(dep["packages"]["trl"]["installed"], False)
        self.assertTrue(dep["correction"])

        old_env = dict(ENV_V100, packages={"transformers": "4.30.0"})
        r2 = self.svc.plan_preflight(self.built_fp16, project_id=self.pid, environment=old_env)
        self.assertEqual(r2["state"], "HOLD")
        self.assertIn("NATIVE_DEPENDENCY_VERSION_TOO_OLD", r2["fields"]["dependencies"]["reasons"])
        self.assertEqual(r2["fields"]["dependencies"]["version_mismatches"], ["transformers"])
        self.assertEqual(r2["fields"]["dependencies"]["packages"]["transformers"]["version_ok"], False)
        self.assertEqual(r2["fields"]["dependencies"]["packages"]["transformers"]["minimum_version"], "4.44")

    def test_real_missing_import_via_sys_modules_none_is_hold_not_crash(self):
        with patch.dict(sys.modules, {"trl": None, "transformers": None}):
            r = self.svc.plan_preflight(self.built_fp16, project_id=self.pid,
                                        environment={"cuda": V100})
        self.assertEqual(r["state"], "HOLD")
        self.assertEqual(r["fields"]["dependencies"]["state"], "HOLD")
        self.assertIn("trl", r["fields"]["dependencies"]["required_missing"])
        self.assertIn("transformers", r["fields"]["dependencies"]["required_missing"])
        self.assertEqual(r["fields"]["tokenizer"]["state"], "HOLD")
        assert_never_authorizes_run(self, r)
        json.dumps(r)


class DevicePrecisionAndPlannabilityTests(BasePreflightTest):
    def test_no_gpu_hold_for_cuda_route_and_live_cpu_route_plannable(self):
        r = self.svc.plan_preflight(self.built_fp16, project_id=self.pid, environment={"cuda": None})
        assert_never_authorizes_run(self, r)
        self.assertEqual(r["state"], "HOLD")
        self.assertEqual(r["fields"]["device"]["state"], "HOLD")
        self.assertIn("CUDA_UNAVAILABLE", r["fields"]["device"]["reasons"])
        self.assertEqual(r["cuda_preflight"]["state"], "HOLD")
        # Non-hardware fields were still really checked and passed.
        self.assertEqual(r["fields"]["model.files"]["state"], "PASS")
        self.assertEqual(r["fields"]["lora.modules"]["state"], "PASS")
        self.assertEqual(r["fields"]["tokenizer.label_mask"]["state"], "PASS")
        self.assertEqual(r["plan_digest"], self.built_fp16["plan_id"])
        self.assertIs(r["fresh_preflight_required"], True)
        self.assertTrue(r["plan_preserved"])

        # Live observation (no environment override): truthful about real host.
        live = self.svc.plan_preflight(self.built_fp16, project_id=self.pid)
        self.assertEqual(live["environment"]["source"], "LIVE_OBSERVED")
        import torch
        if not torch.cuda.is_available():
            self.assertEqual(live["state"], "HOLD")
            self.assertIn("CUDA_UNAVAILABLE", live["fields"]["device"]["reasons"])
            self.assertIs(live["environment"]["gpu_live_observed"], False)
        else:
            self.assertIs(live["environment"]["gpu_live_observed"], True)

        # Genuine live CPU route on host CPU RAM (no environment mocks).
        cpu = self.svc.plan_preflight(self.built_fp16, project_id=self.pid,
                                      route="trl-peft-cpu-v1", dtype="float32")
        self.assertEqual(cpu["state"], "PLANNABLE", cpu["reasons"])
        self.assertIs(cpu["plannable"], True)
        self.assertTrue(cpu["fields"]["memory.vram"]["not_applicable"])
        assert_never_authorizes_run(self, cpu)
        self.assertIs(cpu["confirmation_required"], True)

    def test_sm70_bf16_rejection_and_fp32_acceptance_observation_only(self):
        bf16_env = dict(ENV_V100)
        r_bf16 = self.svc.plan_preflight(template_id="teacher-assisted-lora",
            overrides={"rank": 4, "max_steps": 4}, model_path=str(self.student),
            dtype="bfloat16", project_id=self.pid, environment=bf16_env)
        assert_never_authorizes_run(self, r_bf16)
        self.assertEqual(r_bf16["state"], "HOLD")
        self.assertEqual(r_bf16["fields"]["device"]["state"], "PASS")
        self.assertEqual(r_bf16["fields"]["precision"]["state"], "HOLD")
        self.assertIn("DTYPE_CAPABILITY_NOT_MET", r_bf16["fields"]["precision"]["reasons"])
        self.assertIn("DTYPE_CAPABILITY_NOT_MET", r_bf16["reasons"])
        self.assertIn("SM80", r_bf16["fields"]["precision"]["correction"])
        expected_cp = cuda_preflight(V100, dtype="bfloat16")
        self.assertEqual(r_bf16["cuda_preflight"]["reasons"], expected_cp["reasons"])
        self.assertEqual(r_bf16["cuda_preflight"]["required_capability"], [8, 0])

        # SM70 fp32 and fp16 pass precision; still never verified-runnable or authorized.
        for dtype in ("float32", "float16"):
            built = build_df13(self.student, self.pilot_dir, dtype=dtype)
            r_ok = self.svc.plan_preflight(built, project_id=self.pid, environment=bf16_env)
            self.assertEqual(r_ok["state"], "PLANNABLE", r_ok["reasons"])
            self.assertEqual(r_ok["plan_digest"], built["plan_id"])
            self.assertEqual(r_ok["fields"]["precision"]["state"], "PASS")
            self.assertEqual(r_ok["fields"]["device"]["state"], "PASS")
            self.assertEqual(r_ok["cuda_preflight"]["state"], "READY_FOR_EXPLICIT_GPU_RUN")
            self.assertIs(r_ok["environment"]["gpu_live_observed"], False)
            self.assertEqual(r_ok["environment"]["source"], "CALLER_SUPPLIED_SNAPSHOT")
            assert_never_authorizes_run(self, r_ok)

        # SM80 bfloat16 is supported by capability matrix (still observation only).
        r80 = self.svc.plan_preflight(template_id="teacher-assisted-lora",
            overrides={"rank": 4, "max_steps": 4}, model_path=str(self.student),
            dtype="bfloat16", project_id=self.pid, environment={"cuda": SM80})
        self.assertEqual(r80["state"], "PLANNABLE", r80["reasons"])
        assert_never_authorizes_run(self, r80)

        # Unsupported dtype never crashes and never runs a backend.
        r_bad = self.svc.plan_preflight({"parameters": {"rank": 4, "max_steps": 4, "dtype": "int8"}},
            model_path=str(self.student), project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_bad["state"], "HOLD")
        self.assertFalse(r_bad["plannable"])

    def test_unknown_route_and_renderer_hold_with_editable_plan_and_no_backend_or_network(self):
        with patch("xmodel_ext.workflow.df13_cuda.train_cuda", side_effect=AssertionError("train_cuda called")), \
             patch("xmodel_ext.workflow.df13_arms.execute_run", side_effect=AssertionError("execute_run called")), \
             patch("socket.socket.connect", side_effect=AssertionError("network connect attempted in preflight")):
            r = self.svc.plan_preflight(self.built_fp16, project_id=self.pid,
                                        route="custom-arbitrary-backend", environment=ENV_V100)
            self.assertEqual(r["state"], "HOLD")
            self.assertIn("UNSUPPORTED_BACKEND_ROUTE", r["fields"]["route"]["reasons"])
            self.assertIn("UNSUPPORTED_BACKEND_ROUTE", r["reasons"])
            self.assertIs(r["editable"], True)
            self.assertIs(r["plan_preserved"], True)
            self.assertTrue(r["fields"]["route"]["correction"])
            assert_never_authorizes_run(self, r)

            r2 = self.svc.plan_preflight(self.built_fp16, project_id=self.pid,
                                         renderer="unknown-chat-magic", environment=ENV_V100)
            self.assertEqual(r2["state"], "HOLD")
            self.assertIn("RENDERER_UNSUPPORTED", r2["reasons"])
            self.assertIs(r2["editable"], True)

            # A PLANNABLE preflight must also complete without touching the network or backends.
            r3 = self.svc.plan_preflight(self.built_fp16, project_id=self.pid, environment=ENV_V100)
            self.assertEqual(r3["state"], "PLANNABLE", r3["reasons"])
            assert_never_authorizes_run(self, r3)

    def test_no_paid_teacher_invocation_during_preflight(self):
        with patch("xmodel_ext.data.generation.builder.configured_teacher",
                   side_effect=AssertionError("teacher configuration touched")):
            r = self.svc.plan_preflight(self.built_fp16, project_id=self.pid, environment=ENV_V100)
            self.assertEqual(r["state"], "PLANNABLE", r["reasons"])
            self.assertEqual(r["paid_calls"], "NONE")


class LoraModulesAndParameterTests(BasePreflightTest):
    def test_full_module_names_and_trainable_counts_match_build_plan(self):
        r = self.svc.plan_preflight(self.built_fp16, project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r["state"], "PLANNABLE", r["reasons"])
        mods = r["fields"]["lora.modules"]
        self.assertEqual(mods["matched_module_count"], 14)
        self.assertEqual(len(mods["matched_modules"]), 14)
        self.assertIn("model.layers.0.self_attn.q_proj", mods["matched_modules"])
        self.assertIn("model.layers.1.mlp.down_proj", mods["matched_modules"])
        self.assertTrue(all(not m.endswith(".weight") for m in mods["matched_modules"]))
        self.assertEqual(mods["target_match_counts"]["q_proj"], 2)
        self.assertEqual(mods["unmatched_targets"], [])
        self.assertEqual(mods["layout_basis"], "PEFT_META_LAYOUT")

        tp = r["fields"]["lora.trainable_parameters"]
        self.assertEqual(tp["trainable_parameters"], self.built_fp16["plan"]["trainable_parameters"])
        self.assertEqual(tp["expected_trainable_parameters"], self.built_fp16["plan"]["trainable_parameters"])
        self.assertEqual(tp["trainable_parameters_digest"],
                         self.built_fp16["plan"]["controls"]["trainable_parameters_digest"])
        self.assertTrue(tp["trainable_parameter_names"])
        self.assertTrue(all("lora_" in n for n in tp["trainable_parameter_names"]))
        self.assertEqual(tp["total_parameters"], r["fields"]["model.layout"]["base_parameters"])
        self.assertGreater(tp["total_parameters"], tp["trainable_parameters"])
        self.assertTrue(0 < tp["trainable_fraction"] < 1)

        for p in ("rank", "learning_rate", "max_steps", "max_length"):
            self.assertEqual(r["fields"]["parameters." + p]["state"], "PASS")
        self.assertEqual(r["fields"]["tokenizer.label_mask"]["token_budget_crosscheck"]["reference"]["match"], True)

    def test_zero_module_match_partial_match_and_invalid_target_names(self):
        r0 = self.svc.plan_preflight(self.built_fp16, project_id=self.pid,
                                     target_modules=["no_such_linear_module"], environment=ENV_V100)
        assert_never_authorizes_run(self, r0)
        self.assertEqual(r0["state"], "HOLD")
        self.assertEqual(r0["fields"]["lora.modules"]["state"], "HOLD")
        self.assertIn("LORA_TARGET_ZERO_MATCH", r0["fields"]["lora.modules"]["reasons"])
        self.assertEqual(r0["fields"]["lora.modules"]["matched_module_count"], 0)
        self.assertEqual(r0["fields"]["lora.modules"]["matched_modules"], [])
        self.assertIn("q_proj", r0["fields"]["lora.modules"]["available_linear_suffixes"])
        self.assertTrue(r0["fields"]["lora.modules"]["correction"])

        r_partial = self.svc.plan_preflight(self.built_fp16, project_id=self.pid,
            target_modules=["q_proj", "also_missing_proj"], environment=ENV_V100)
        self.assertEqual(r_partial["state"], "HOLD")
        self.assertIn("LORA_PARTIAL_TARGET_ZERO_MATCH", r_partial["fields"]["lora.modules"]["reasons"])
        self.assertEqual(r_partial["fields"]["lora.modules"]["unmatched_targets"], ["also_missing_proj"])
        self.assertEqual(r_partial["fields"]["lora.modules"]["matched_module_count"], 2)
        self.assertTrue(all(m.endswith(".q_proj") for m in r_partial["fields"]["lora.modules"]["matched_modules"]))

        r_invalid = self.svc.plan_preflight(self.built_fp16, project_id=self.pid,
            target_modules=[".* arbitrary regex"], environment=ENV_V100)
        self.assertEqual(r_invalid["state"], "HOLD")
        self.assertIn("INVALID_TARGET_MODULES", r_invalid["fields"]["lora.modules"]["reasons"])

    def test_unknown_encoder_decoder_and_missing_layout_basis_fail_closed(self):
        from xmodel_ext.models.inspector import inspect_lora_layout
        # Real safetensors 2D weights exist, but config carries no architecture kind and
        # native meta layout is unavailable -> is_encoder_decoder must remain None (not False).
        s_unknown = self.root / "cfg_empty_student"
        write_student(s_unknown)
        (s_unknown / "config.json").write_text("{}", encoding="utf-8")
        with patch.dict(sys.modules, {"torch": None, "transformers": None, "accelerate": None}):
            l_direct = inspect_lora_layout(s_unknown, rank=4)
            self.assertIsNone(l_direct["is_encoder_decoder"])
            self.assertFalse(l_direct["ok"])
            self.assertIn("ENCODER_DECODER_UNKNOWN", l_direct["layout_reasons"])

            r_hold = self.svc.plan_preflight(self.built_fp16, model_path=str(s_unknown),
                                             project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_hold["state"], "HOLD")
        self.assertFalse(r_hold["plannable"])
        self.assertIs(r_hold["runnable"], False)
        self.assertIs(r_hold["training_authorized"], False)

        # With a plan that does not already HOLD on model.files (no stale base_digest),
        # the model.layout field itself must fail closed via lora.ok=False.
        with patch.dict(sys.modules, {"torch": None, "transformers": None, "accelerate": None}):
            r_layout_hold = self.svc.plan_preflight(
                template_id="teacher-assisted-lora", overrides={"rank": 4, "max_steps": 4},
                model_path=str(s_unknown), project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_layout_hold["state"], "HOLD")
        self.assertEqual(r_layout_hold["fields"]["model.layout"]["state"], "HOLD")
        self.assertIn("MODEL_LAYOUT_UNVERIFIABLE", r_layout_hold["fields"]["model.layout"]["reasons"])
        self.assertIs(r_layout_hold["fields"]["model.layout"]["is_encoder_decoder"], None)

        # Exact both-None case: layout_basis is None AND is_encoder_decoder is None.
        s_1d = self.root / "only_1d_weights"
        write_student(s_1d)
        (s_1d / "config.json").write_text("{}", encoding="utf-8")
        import torch
        from safetensors.torch import save_file
        for w in s_1d.glob("*.safetensors"):
            w.unlink()
        save_file({"model.norm.weight": torch.zeros(32, dtype=torch.float16)},
                  str(s_1d / "model.safetensors"))
        with patch.dict(sys.modules, {"torch": None, "transformers": None, "accelerate": None}):
            l_both = inspect_lora_layout(s_1d, rank=4)
            self.assertIsNone(l_both["layout_basis"])
            self.assertIsNone(l_both["is_encoder_decoder"])
            self.assertFalse(l_both["ok"])
            self.assertIn("ENCODER_DECODER_UNKNOWN", l_both["layout_reasons"])
            self.assertIn("LORA_LAYOUT_BASIS_UNAVAILABLE", l_both["layout_reasons"])
            r_both = self.svc.plan_preflight(
                template_id="teacher-assisted-lora", overrides={"rank": 4, "max_steps": 4},
                model_path=str(s_1d), project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_both["state"], "HOLD")
        self.assertEqual(r_both["fields"]["model.layout"]["state"], "HOLD")
        self.assertIs(r_both["runnable"], False)

        # Positive control: real causal config with working meta layout still verifies.
        l_ok = inspect_lora_layout(self.student, rank=4)
        self.assertIs(l_ok["is_encoder_decoder"], False)
        self.assertEqual(l_ok["layout_basis"], "PEFT_META_LAYOUT")
        self.assertTrue(l_ok["ok"], l_ok.get("layout_reasons"))

    def test_parameter_ranges_and_t01_template_contract_consumption(self):
        r_bad = self.svc.plan_preflight(self.built_fp16, project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_bad["state"], "PLANNABLE")

        r_rank = self.svc.plan_preflight({"parameters": {"rank": 0, "learning_rate": 1e-4, "max_steps": 4}},
            model_path=str(self.student), project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_rank["state"], "HOLD")
        self.assertEqual(r_rank["fields"]["parameters.rank"]["state"], "HOLD")
        self.assertIn("RANK_OUT_OF_RANGE", r_rank["fields"]["parameters.rank"]["reasons"])
        self.assertEqual(r_rank["fields"]["parameters.rank"]["range"]["maximum"], 64)

        r_ml = self.svc.plan_preflight({"parameters": {"rank": 4, "learning_rate": 1e-4, "max_steps": 4},
                                        "max_length": 4},
            model_path=str(self.student), project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_ml["state"], "HOLD")
        self.assertEqual(r_ml["fields"]["parameters.max_length"]["state"], "HOLD")

        # T01 template FieldError path -> structured field-level HOLD, never raises or authorizes.
        r_t01_err = self.svc.plan_preflight(template_id="teacher-assisted-lora",
            overrides={"rank": 0}, model_path=str(self.student), project_id=self.pid, environment=ENV_V100)
        assert_never_authorizes_run(self, r_t01_err)
        self.assertEqual(r_t01_err["state"], "HOLD")
        self.assertEqual(r_t01_err["fields"]["parameters.rank"]["state"], "HOLD")
        self.assertIn("PARAMETER_OUT_OF_RANGE", r_t01_err["fields"]["parameters.rank"]["reasons"])
        self.assertTrue(len(r_t01_err["plan_digest"]) == 64)

        r_ro = self.svc.plan_preflight(template_id="teacher-assisted-lora",
            overrides={"alpha": 32}, model_path=str(self.student), project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_ro["state"], "HOLD")
        codes = [e["code"] for e in r_ro["field_errors"]]
        self.assertIn("READ_ONLY_PARAMETER", codes)
        self.assertTrue(r_ro["editable"])

    def test_t01_run_spec_and_resolved_template_build_plan_integration(self):
        from xmodel_ext.contracts import (DatasetManifest, EvaluationProtocol, ModelRef,
                                          SelectionReceipt, loads as c_loads)
        ns = "application"
        h, t = "a" * 64, "b" * 64
        inputs = {
            "teacher": ModelRef("t", t, h, "teacher"),
            "student": ModelRef("s", h, h, "student"),
            "fit": DatasetManifest(h, "FIT", "FIT_SOURCE_MANIFEST", ns),
            "dev": DatasetManifest(h, "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY", ns),
            "evaluation_protocol": EvaluationProtocol(h, "DEV_SELECTION"),
            "selection": SelectionReceipt(ns, t, h, h, h, h),
        }
        res = resolve_template("teacher-assisted-lora", {"rank": 4, "max_steps": 6})
        adapters = {s["capability"]: "1" for s in c_loads(res.recipe.canonical_json)["stages"]}
        rs = res.build_plan(self.pid, ns, inputs, adapters)

        r_spec = self.svc.plan_preflight(rs, project_id=self.pid, model_path=str(self.student),
                                         environment=ENV_V100)
        self.assertEqual(r_spec["state"], "PLANNABLE", r_spec["reasons"])
        self.assertEqual(r_spec["plan_digest"], rs.identity)
        self.assertEqual(r_spec["plan_digest_basis"], "RUN_SPEC_IDENTITY")
        self.assertEqual(r_spec["plan_summary"]["parameters"]["rank"], 4)
        assert_never_authorizes_run(self, r_spec)

        r_rt = self.svc.plan_preflight(res, project_id=self.pid, model_path=str(self.student),
            inputs=inputs, adapters=adapters, environment=ENV_V100)
        self.assertEqual(r_rt["plan_digest"], rs.identity)
        self.assertEqual(r_rt["state"], "PLANNABLE", r_rt["reasons"])

        # Cross-project typed RunSpec rejected by service preflight.
        other_pid = self.svc.create_project("other", "translation")["id"]
        r_cross = self.svc.plan_preflight(rs, project_id=other_pid, model_path=str(self.student),
                                          environment=ENV_V100)
        self.assertEqual(r_cross["state"], "HOLD")
        self.assertIn("CROSS_PROJECT_PLAN", r_cross["fields"]["plan"]["reasons"])
        with self.assertRaises(KeyError):
            self.svc.plan_preflight(rs, project_id="nonexistent-project",
                                    model_path=str(self.student), environment=ENV_V100)

    def test_approved_roots_enforced_on_service_preflight(self):
        restricted_root = self.root / "approved"
        restricted_root.mkdir()
        outside_student = self.root / "outside_student"
        shutil.copytree(self.base_student, outside_student)
        svc = ApplicationService(self.root / "state_restricted", approved_roots=[restricted_root])
        pid = svc.create_project("restricted", "translation")["id"]
        r = svc.plan_preflight({"parameters": {"rank": 4, "max_steps": 4}},
                               model_path=str(outside_student), project_id=pid, environment=ENV_V100)
        self.assertEqual(r["state"], "HOLD")
        self.assertEqual(r["fields"]["model.files"]["state"], "HOLD")
        self.assertIn("MODEL_PATH_NOT_APPROVED", r["fields"]["model.files"]["reasons"])
        assert_never_authorizes_run(self, r)


class MemoryAndStorageTests(BasePreflightTest):
    def test_vram_pressure_hold_and_estimated_measured_separation(self):
        small_free = 256 * 1024**2
        env = dict(ENV_V100, cuda=dict(V100, free_memory_bytes=small_free))
        r = self.svc.plan_preflight(self.built_fp16, project_id=self.pid, environment=env)
        assert_never_authorizes_run(self, r)
        self.assertEqual(r["state"], "HOLD")
        mv = r["fields"]["memory.vram"]
        self.assertEqual(mv["state"], "HOLD")
        self.assertIn("VRAM_INSUFFICIENT", mv["reasons"])
        self.assertEqual(mv["available_vram_bytes"], small_free)
        self.assertGreater(mv["estimated_vram_bytes"], small_free)
        self.assertEqual(mv["shortfall_bytes"], mv["estimated_vram_bytes"] - small_free)
        self.assertTrue(mv["correction"])

        est, meas = r["resources"]["estimated"], r["resources"]["measured"]
        self.assertEqual(est["kind"], "ESTIMATE")
        self.assertIs(est["measured"], False)
        self.assertEqual(meas["kind"], "MEASURED_OBSERVATION")
        self.assertIs(meas["measured"], True)
        self.assertEqual(meas["free_vram_bytes"], small_free)
        self.assertIsNone(meas["measured_peak_bytes"])
        self.assertIsNone(meas["measured_peak_vram_bytes"])
        self.assertIs(meas["gpu_allocated"], False)
        self.assertTrue(est["assumptions"])

        # Free VRAM unknown: memory.vram reports UNKNOWN (not measured PASS), non-blocking for PLANNABLE.
        peek_no_free = {k: v for k, v in V100.items() if k != "free_memory_bytes"}
        r_unknown = self.svc.plan_preflight(self.built_fp16, project_id=self.pid,
                                            environment=dict(ENV_V100, cuda=peek_no_free))
        self.assertEqual(r_unknown["fields"]["memory.vram"]["state"], "UNKNOWN")
        self.assertEqual(r_unknown["state"], "PLANNABLE")
        assert_never_authorizes_run(self, r_unknown)

    def test_ram_and_disk_pressure_hold(self):
        r_ram = self.svc.plan_preflight(self.built_fp16, project_id=self.pid,
                                        available_ram_bytes=32 * 1024**2, environment=ENV_V100)
        self.assertEqual(r_ram["state"], "HOLD")
        self.assertIn("RAM_INSUFFICIENT", r_ram["fields"]["memory.ram"]["reasons"])
        self.assertEqual(r_ram["resources"]["measured"]["available_ram_bytes"], 32 * 1024**2)

        r_disk = self.svc.plan_preflight(self.built_fp16, project_id=self.pid,
                                         free_disk_bytes=1024, environment=ENV_V100)
        self.assertEqual(r_disk["state"], "HOLD")
        self.assertIn("DISK_SPACE_INSUFFICIENT", r_disk["fields"]["storage.disk"]["reasons"])
        self.assertEqual(r_disk["resources"]["measured"]["free_disk_bytes"], 1024)
        assert_never_authorizes_run(self, r_disk)

    def test_memory_pressure_invalidates_prior_fresh_receipt_without_env_identity_change(self):
        r0 = self.svc.plan_preflight(self.built_fp16, project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r0["state"], "PLANNABLE")
        pressured_env = dict(ENV_V100, cuda=dict(V100, free_memory_bytes=128 * 1024**2))
        v = self.svc.verify_plan_preflight(r0, project_id=self.pid, plan=self.built_fp16,
                                           environment=pressured_env)
        self.assertIs(v["valid"], False)
        self.assertIs(v["fresh_preflight_required"], True)
        self.assertIn("VRAM_INSUFFICIENT", v["reasons"])
        self.assertNotIn("ENVIRONMENT_CHANGED", v["reasons"])
        self.assertIs(v["training_authorized"], False)


class ModelMutationAndPlanDriftTests(BasePreflightTest):
    def test_weight_payload_byte_mutation_and_layout_mutation_invalidate_preflight(self):
        r0 = self.svc.plan_preflight(self.built_fp16, model_path=str(self.student),
                                     project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r0["state"], "PLANNABLE")

        # Flip one payload byte past the safetensors header: header-only digests would miss it.
        wpath = self.student / "model.safetensors"
        raw = bytearray(wpath.read_bytes())
        header_len = struct.unpack("<Q", bytes(raw[:8]))[0]
        pos = 8 + header_len + 8
        raw[pos] ^= 0xFF
        wpath.write_bytes(bytes(raw))

        v = self.svc.verify_plan_preflight(r0, project_id=self.pid, plan=self.built_fp16,
                                           model_path=str(self.student), environment=ENV_V100)
        self.assertIs(v["valid"], False)
        self.assertIs(v["fresh_preflight_required"], True)
        self.assertIn("MODEL_FILES_CHANGED", v["reasons"])
        self.assertIs(v["model_changed"], True)
        self.assertIs(v["model_layout_changed"], False)
        self.assertIn("model.safetensors", v["changed_files"]["modified"])
        self.assertIs(v["training_authorized"], False)

        # Re-running preflight on the SAME df13 plan catches budget base_digest mismatch -> HOLD.
        r_new = self.svc.plan_preflight(self.built_fp16, model_path=str(self.student),
                                        project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_new["state"], "HOLD")
        self.assertIn("MODEL_FILES_CHANGED", r_new["fields"]["model.files"]["reasons"])

        # Layout mutation: alter tensor metadata (extra tensor in safetensors).
        student2 = Path(shutil.copytree(self.base_student, self.root / "student_layout"))
        r_layout0 = self.svc.plan_preflight(self.built_fp16, model_path=str(student2),
                                            project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_layout0["state"], "PLANNABLE", r_layout0["reasons"])
        from safetensors.torch import load_file, save_file
        import torch
        tensors = load_file(str(student2 / "model.safetensors"))
        tensors["extra_layout_probe.weight"] = torch.zeros((2, 2), dtype=torch.float16)
        save_file(tensors, str(student2 / "model.safetensors"))
        v_layout = self.svc.verify_plan_preflight(r_layout0, plan=self.built_fp16,
                                                  model_path=str(student2), environment=ENV_V100)
        self.assertIs(v_layout["valid"], False)
        self.assertIn("MODEL_LAYOUT_CHANGED", v_layout["reasons"])
        self.assertIs(v_layout["model_layout_changed"], True)

    def test_tokenizer_and_added_file_mutation_detected(self):
        r0 = self.svc.plan_preflight(self.built_fp16, model_path=str(self.student),
                                     project_id=self.pid, environment=ENV_V100)
        tpath = self.student / "tokenizer_config.json"
        tcfg = json.loads(tpath.read_text())
        tcfg["model_max_length"] = 999
        tpath.write_text(json.dumps(tcfg))
        (self.student / "extra_shard_index_note.json").write_text("{}")
        v = self.svc.verify_plan_preflight(r0, project_id=self.pid, model_path=str(self.student),
                                           environment=ENV_V100)
        self.assertIs(v["valid"], False)
        self.assertIn("MODEL_FILES_CHANGED", v["reasons"])
        self.assertIn("TOKENIZER_FILES_CHANGED", v["reasons"])
        self.assertIs(v["tokenizer_changed"], True)
        self.assertIn("tokenizer_config.json", v["changed_files"]["modified"])
        self.assertIn("extra_shard_index_note.json", v["changed_files"]["added"])

        r_new = self.svc.plan_preflight(self.built_fp16, model_path=str(self.student),
                                        project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_new["state"], "HOLD")
        self.assertIn("TOKENIZER_FILES_CHANGED", r_new["fields"]["tokenizer"]["reasons"])

    def test_plan_drift_expected_digests_and_receipt_tamper_detection(self):
        built_a = self.built_fp16
        built_b = build_df13(self.student, self.pilot_dir, dtype="float16", max_steps=6, rank=8)
        r_a = self.svc.plan_preflight(built_a, project_id=self.pid, environment=ENV_V100)
        r_b = self.svc.plan_preflight(built_b, project_id=self.pid, environment=ENV_V100)
        self.assertNotEqual(r_a["plan_digest"], r_b["plan_digest"])
        self.assertEqual(r_a["plan_digest"], built_a["plan_id"])
        self.assertEqual(r_b["plan_digest"], built_b["plan_id"])

        v_drift = self.svc.verify_plan_preflight(r_a, plan=built_b, project_id=self.pid,
                                                 environment=ENV_V100)
        self.assertIs(v_drift["valid"], False)
        self.assertIs(v_drift["plan_changed"], True)
        self.assertIs(v_drift["plan_drift"], True)
        self.assertIs(v_drift["requires_reconfirmation"], True)
        self.assertIn("PLAN_DIGEST_CHANGED", v_drift["reasons"])

        r_expected_bad = self.svc.plan_preflight(built_b, project_id=self.pid,
            expected_plan_digest=r_a["plan_digest"], environment=ENV_V100)
        self.assertEqual(r_expected_bad["state"], "HOLD")
        self.assertIn("PLAN_DIGEST_MISMATCH", r_expected_bad["fields"]["plan"]["reasons"])

        r_expected_ok = self.svc.plan_preflight(built_a, project_id=self.pid,
            expected_plan_digest=r_a["plan_digest"], environment=ENV_V100)
        self.assertEqual(r_expected_ok["state"], "PLANNABLE")
        self.assertEqual(r_expected_ok["preflight_digest"], r_a["preflight_digest"])

        r_pre_bad = self.svc.plan_preflight(built_a, project_id=self.pid,
            expected_preflight_digest="0" * 64, environment=ENV_V100)
        self.assertEqual(r_pre_bad["state"], "HOLD")
        self.assertIn("PREFLIGHT_DIGEST_MISMATCH", r_pre_bad["reasons"])
        self.assertEqual(r_pre_bad["preflight_digest"],
                         digest({k: val for k, val in r_pre_bad.items() if k != "preflight_digest"}))

        # Tampered embedded plan_id fails internal integrity.
        bad_plan = copy.deepcopy(built_a["plan"])
        bad_plan["controls"]["rank"] = 16
        r_tampered_plan = self.svc.plan_preflight({"plan": bad_plan, "plan_id": built_a["plan_id"]},
            model_path=str(self.student), project_id=self.pid, environment=ENV_V100)
        self.assertEqual(r_tampered_plan["state"], "HOLD")
        self.assertIn("PLAN_ID_DIGEST_MISMATCH", r_tampered_plan["fields"]["plan"]["reasons"])

        # Receipt mutated after issuance fails self-digest verification.
        tampered_receipt = copy.deepcopy(r_a)
        tampered_receipt["plan_digest"] = "f" * 64
        v_tamper = self.svc.verify_plan_preflight(tampered_receipt, project_id=self.pid, environment=ENV_V100)
        self.assertIs(v_tamper["receipt_digest_valid"], False)
        self.assertIn("PREFLIGHT_RECEIPT_TAMPERED", v_tamper["reasons"])
        self.assertIs(v_tamper["valid"], False)


class TokenizerEosLabelAndChatTemplateTests(BasePreflightTest):
    def preflight_model(self, student_dir, **kw):
        args = dict(template_id="teacher-assisted-lora", overrides={"rank": 4, "max_steps": 4},
                    model_path=str(student_dir), project_id=self.pid, environment=ENV_V100)
        args.update(kw)
        return self.svc.plan_preflight(**args)

    def test_missing_and_corrupt_tokenizer_files_hold(self):
        s_missing = self.root / "no_tok_model"
        write_student(s_missing)
        for f in ("tokenizer.json", "tokenizer_config.json"):
            (s_missing / f).unlink()
        r = self.preflight_model(s_missing, sample_rows=[{"prompt": "x0\n", "completion": "y0"}])
        self.assertEqual(r["state"], "HOLD")
        self.assertEqual(r["fields"]["tokenizer"]["state"], "HOLD")
        self.assertIn("TOKENIZER_FILES_MISSING", r["fields"]["tokenizer"]["reasons"])
        assert_never_authorizes_run(self, r)

        s_bad = self.root / "bad_tok_model"
        write_student(s_bad)
        (s_bad / "tokenizer.json").write_text("{not-valid-json")
        r2 = self.preflight_model(s_bad, sample_rows=[{"prompt": "x0\n", "completion": "y0"}])
        self.assertEqual(r2["state"], "HOLD")
        self.assertEqual(r2["fields"]["tokenizer"]["state"], "HOLD")
        self.assertIn("TOKENIZER_LOAD_FAILED", r2["fields"]["tokenizer"]["reasons"])

    def test_eos_missing_embedded_and_boundary_invalid(self):
        s_no_eos = self.root / "no_eos_student"
        write_student(s_no_eos, tokenizer=make_toy_tokenizer(eos_token=None))
        r_missing = self.preflight_model(s_no_eos, sample_rows=[{"prompt": "x0\n", "completion": "y0"}])
        self.assertEqual(r_missing["state"], "HOLD")
        self.assertEqual(r_missing["fields"]["tokenizer.eos"]["state"], "HOLD")
        self.assertIn("EOS_MISSING", r_missing["fields"]["tokenizer.eos"]["reasons"])
        self.assertTrue(r_missing["fields"]["tokenizer.eos"]["correction"])

        r_embed = self.preflight_model(self.student,
            sample_rows=[{"prompt": "x0 [EOS]\n", "completion": "y0"}])
        self.assertEqual(r_embed["state"], "HOLD")
        self.assertIn("EMBEDDED_EOS", r_embed["fields"]["tokenizer.eos"]["reasons"])

        # Deterministic tokenizer contract probe emitting eos_token_id inside the body token stream
        # (unit probe of label/EOS logic only; never a GPU or runnability validation).
        class _EosBoundaryTokenizer:
            eos_token = "<eos>"
            eos_token_id = 2
            pad_token_id = 1
            chat_template = None

            def __call__(self, text, add_special_tokens=False):
                ids = []
                for ch in text:
                    if ch.isspace():
                        continue
                    ids.append(3 if ch == "a" else 4 if ch == "b" else 2)
                return {"input_ids": ids}

        r_bound = self.preflight_model(self.student, tokenizer=_EosBoundaryTokenizer(),
            sample_rows=[{"prompt": "a\n", "completion": "bX"}])
        self.assertEqual(r_bound["state"], "HOLD")
        self.assertIn("EOS_BOUNDARY_INVALID", r_bound["fields"]["tokenizer.eos"]["reasons"])

    def test_label_masking_positive_prefix_merge_and_overlength(self):
        r_ok = self.preflight_model(self.student,
            sample_rows=[{"prompt": "x0\n", "completion": "y0"}, {"prompt": "y1\n", "completion": "x1"}])
        self.assertEqual(r_ok["state"], "PLANNABLE", r_ok["reasons"])
        lm = r_ok["fields"]["tokenizer.label_mask"]
        self.assertIs(lm["label_mask_valid"], True)
        self.assertEqual(lm["rows_checked"], 2)
        self.assertEqual(lm["rows_passed"], 2)
        self.assertEqual(lm["min_sequence_length"], 3)
        self.assertEqual(lm["supervised_tokens_total"], 4)
        assert_never_authorizes_run(self, r_ok)

        # Prompt "ab" merges with "c" into token "abc": prefix invariance must fail.
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast
        raw = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "ab": 3, "abc": 4}, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tok_merge = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]",
                                           pad_token="[PAD]", eos_token="[EOS]")
        r_merge = self.preflight_model(self.student, tokenizer=tok_merge, max_length=16,
                                       sample_rows=[{"prompt": "ab", "completion": "c"}])
        self.assertEqual(r_merge["state"], "HOLD")
        self.assertEqual(r_merge["fields"]["tokenizer.label_mask"]["state"], "HOLD")
        self.assertIn("PROMPT_TOKEN_PREFIX_MISMATCH", r_merge["fields"]["tokenizer.label_mask"]["reasons"])
        self.assertTrue(r_merge["fields"]["tokenizer.label_mask"]["row_errors"])

        # Overlength row rejected with explicit reason and correction, not silent truncation.
        r_long = self.preflight_model(self.student, max_length=8,
            sample_rows=[{"prompt": "x0 x1 x2 x3\n", "completion": "y0 y1 y2 y3 y4 y5"}])
        self.assertEqual(r_long["state"], "HOLD")
        self.assertIn("SEQUENCE_LENGTH_OR_COMPLETION_INVALID", r_long["fields"]["tokenizer.label_mask"]["reasons"])
        self.assertIs(r_long["fields"]["tokenizer.label_mask"]["label_mask_valid"], False)
        assert_never_authorizes_run(self, r_long)

        # Tokenizer with no pad_token still enforces -100 on simulated padded labels.
        tok_no_pad = make_toy_tokenizer(pad_token=None)
        self.assertIsNone(tok_no_pad.pad_token_id)
        r_nopad = self.preflight_model(self.student, tokenizer=tok_no_pad,
            sample_rows=[{"prompt": "x0\n", "completion": "y0"}])
        self.assertEqual(r_nopad["fields"]["tokenizer.label_mask"]["state"], "PASS")

    def test_chat_template_and_renderer_compatibility(self):
        # chat-template renderer with missing chat_template -> HOLD.
        r_missing = self.preflight_model(self.student, renderer="chat-template",
            sample_rows=[{"source": "x0", "target": "y0"}])
        self.assertEqual(r_missing["state"], "HOLD")
        self.assertEqual(r_missing["fields"]["tokenizer.chat_template"]["state"], "HOLD")
        self.assertIn("CHAT_TEMPLATE_MISSING", r_missing["fields"]["tokenizer.chat_template"]["reasons"])

        # Broken chat template Jinja -> render failure HOLD.
        s_broken = self.root / "broken_ct_student"
        write_student(s_broken, tokenizer=make_toy_tokenizer(chat_template="{{ 1 / 0 }}"))
        r_broken = self.preflight_model(s_broken, renderer="chat-template",
            sample_rows=[{"source": "x0", "target": "y0"}])
        self.assertEqual(r_broken["state"], "HOLD")
        self.assertIn("CHAT_TEMPLATE_RENDER_FAILED", r_broken["fields"]["tokenizer.chat_template"]["reasons"])
        self.assertIn("ZeroDivisionError", r_broken["fields"]["tokenizer.chat_template"]["chat_template_error"])

        # Working chat template with chat renderer -> PASS and used by renderer.
        ct = "{% for m in messages %}{{ m['content'] }}\n{% endfor %}"
        s_ok = self.root / "good_ct_student"
        write_student(s_ok, tokenizer=make_toy_tokenizer(chat_template=ct))
        r_chat = self.preflight_model(s_ok, renderer="chat-template",
            sample_rows=[{"source": "x0", "target": "y0"}])
        self.assertEqual(r_chat["fields"]["tokenizer.chat_template"]["state"], "PASS",
                         r_chat["fields"]["tokenizer.chat_template"])
        self.assertIs(r_chat["fields"]["tokenizer.chat_template"]["chat_template_used_by_renderer"], True)

        # Chat template present but plain renderer bypasses it (explicitly reported, not failed).
        r_plain = self.preflight_model(s_ok, renderer="plain-supervision-v1",
            sample_rows=[{"prompt": "x0\n", "completion": "y0"}])
        self.assertEqual(r_plain["fields"]["tokenizer.chat_template"]["state"], "PASS")
        self.assertIs(r_plain["fields"]["tokenizer.chat_template"]["chat_template_used_by_renderer"], False)
        self.assertIs(r_plain["fields"]["tokenizer.chat_template"]["chat_template_present"], True)


    def test_t05a_studio_call_shape_snapshot_and_resource_binding(self):
        from xmodel_ext.contracts.studio import resolve_template
        snap = resolve_template("teacher-assisted-lora", {"rank": 4, "max_steps": 4},
                                model_ref=str(self.student), data_refs=["fit-v1"]).snapshot
        r = self.svc.plan_preflight(project_id=self.pid, template_id="teacher-assisted-lora",
            version="1.1.0", overrides={"rank": 4, "max_steps": 4},
            model_ref=str(self.student), data_refs=["fit-v1"],
            expected_snapshot_digest=snap["snapshot_digest"], environment=ENV_V100)
        self.assertEqual(r["state"], "PLANNABLE", r["reasons"])
        self.assertEqual(r["scope"], "STUDIO_PLAN_PREFLIGHT")
        self.assertEqual(r["snapshot_digest"], snap["snapshot_digest"])
        self.assertEqual(r["template_id"], "teacher-assisted-lora")
        self.assertEqual(r["version"], "1.1.0")
        self.assertIs(r["runnable"], False)
        self.assertIs(r["verified_runnable"], False)
        self.assertIs(r["training_authorized"], False)
        self.assertEqual(r["field_errors"], [])
        for est_key in ("estimated_vram_bytes", "estimated_ram_bytes", "estimated_disk_bytes"):
            self.assertIn(est_key, r["resources"]["estimated"])
        for f in r["fields"].values():
            self.assertIn("suggestion", f)

        stale = self.svc.plan_preflight(project_id=self.pid, template_id="teacher-assisted-lora",
            version="1.1.0", overrides={"rank": 8, "max_steps": 4},
            model_ref=str(self.student), data_refs=["fit-v1"],
            expected_snapshot_digest=snap["snapshot_digest"], environment=ENV_V100)
        self.assertEqual(stale["state"], "HOLD")
        self.assertIn("EXPECTED_SNAPSHOT_DIGEST_MISMATCH", stale["reasons"])
        assert_never_authorizes_run(self, stale)

        wrong_ver = self.svc.plan_preflight(project_id=self.pid, template_id="teacher-assisted-lora",
            version="9.9.9", overrides={"rank": 4}, model_ref=str(self.student),
            environment=ENV_V100)
        self.assertEqual(wrong_ver["state"], "HOLD")
        self.assertTrue(any(e["field"] == "version" and e["code"] == "TEMPLATE_VERSION_MISMATCH"
                            for e in wrong_ver["field_errors"]))

        cross = self.svc.plan_preflight(project_id=self.pid, template_id="teacher-assisted-lora",
            overrides={"rank": 4}, model_ref={"model_id": "m", "project_id": "another-project"},
            environment=ENV_V100)
        self.assertEqual(cross["state"], "HOLD")
        self.assertIn("CROSS_PROJECT_PLAN", cross["reasons"])


if __name__ == "__main__":
    unittest.main()
