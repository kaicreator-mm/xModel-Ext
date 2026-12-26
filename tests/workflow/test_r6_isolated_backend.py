"""R6 06F SDK bindings, real-host CLI missing and native HF/Hy-MT non-interference tests.

All runs are offline CPU-only using local tiny model assets generated in temp dirs from
installed transformers configs/tokenizers (no network download, no holdout/Test files,
no paid API, no V100/GPU queue access). Native small-step training below intentionally
uses the EXISTING HF/TRL ``train_cpu`` route as an explicit control to prove (a) real
small-model engineering steps still run with seed=0 and (b) 06F changes do not regress
HF. They are NEVER presented as LLaMA-Factory or GPU/V100 training evidence.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.adapters.training import TrainingSpec, reload_cpu, train_cpu, trainable_layout_digest
from xmodel_ext.adapters.training.config import compile_effective_config
from xmodel_ext.contracts import MatchedBudgetPlan, canonical, digest
from xmodel_ext.data.inventory import DataView
from xmodel_ext.workflow import extension_sdk as sdk
from xmodel_ext.workflow.df13_arms import assess_target_layout, student_ref
from xmodel_ext.workflow.engine import default_cpu_engineering_handlers


def make_bpe_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    corpus = []
    for i in range(40):
        corpus.append(f"[zh-my] source-{i} phrase {i % 7}\n")
        corpus.append(f"[my-zh] target-{i} other {i % 5}\n")
        corpus.append(f"translation token {i} extra words {i % 3}")
    raw = Tokenizer(models.BPE(unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=512, special_tokens=["[UNK]", "<pad>", "<eos>"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]",
                                  pad_token="<pad>", eos_token="<eos>")
    tok.model_max_length = 256
    return tok


def write_local_tiny(root, family):
    from transformers import (HunYuanDenseV1Config, HunYuanDenseV1ForCausalLM,
                              Qwen3Config, Qwen3ForCausalLM)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tok = make_bpe_tokenizer()
    if family == "qwen3":
        cfg = Qwen3Config(vocab_size=tok.vocab_size + 8, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                          head_dim=8, max_position_embeddings=256, pad_token_id=1,
                          eos_token_id=tok.eos_token_id, use_cache=False, tie_word_embeddings=False)
        model = Qwen3ForCausalLM(cfg)
    elif family == "hunyuan_v1_dense":
        cfg = HunYuanDenseV1Config(vocab_size=tok.vocab_size + 8, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=8, max_position_embeddings=256, pad_token_id=1,
                                   bos_token_id=0, eos_token_id=tok.eos_token_id, tie_word_embeddings=False)
        model = HunYuanDenseV1ForCausalLM(cfg)
    else:
        raise ValueError(family)
    model.save_pretrained(root, safe_serialization=True)
    tok.save_pretrained(root)
    return root


def run_native_cpu_control(model_dir, *, max_steps, seed=0, rank=4, work_root):
    """Run existing native train_cpu + reload_cpu on local tiny CPU FP32 model."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = Path(model_dir)
    sref = student_ref(model_dir)
    ns = "engineering_fixture"
    common_h = "a" * 64
    rows = [
        dict(id="g0-zh", group="scenario-0", role="FIT", direction="zh-my",
             source="source 0", target="y0", origin="engineering_fixture"),
        dict(id="g1-zh", group="scenario-1", role="FIT", direction="zh-my",
             source="source 1", target="y1", origin="engineering_fixture"),
    ]
    a = DataView.create(ns, "FIT", "FIT_MATCHED_REFERENCE", common_h, rows)
    b = DataView.create(ns, "FIT", "FIT_MATCHED_TEACHER", common_h, [dict(r, target="y9") for r in rows])
    targets = ("q_proj", "v_proj")
    lcfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, bias="none",
                      target_modules=list(targets), task_type="CAUSAL_LM")
    m_layout = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32)
    layout_digest = trainable_layout_digest(get_peft_model(m_layout, lcfg))
    del m_layout

    controls = dict(seed=seed, rank=rank, learning_rate=1e-3, max_steps=max_steps,
                    trainable_parameters_digest=layout_digest, token_tolerance=0, update_tolerance=0)
    budget = MatchedBudgetPlan(
        ns, common_h, a.manifest.manifest_digest, b.manifest.manifest_digest,
        sref.content_digest, sref.tokenizer_digest, digest(controls))
    spec = TrainingSpec(sref, budget, a, "reference", canonical(controls).decode(), targets, 64)

    def fresh_base():
        m = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float32).to("cpu").eval()
        m.config.use_cache = False
        return m

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    out = Path(work_root)
    result = train_cpu(spec, fresh_base(), tok, out,
                       render_prompt=lambda r: "[" + r["direction"] + "] " + r["source"] + "\n")
    reload_receipt, reload_ev = reload_cpu(spec, fresh_base(), tok, result["export"], "source 2", result["artifact_digest"])
    return result, reload_ev


class IsolatedSDKAndNonInterferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def lf_eff(self):
        return compile_effective_config(
            {"rank": 4, "learning_rate": 1e-4, "max_steps": 2, "max_length": 64}, "cpu",
            backend="llama_factory", overrides={"seed": 0})

    def bindings(self, model_dir):
        return {
            "model_path": str(model_dir), "template": "qwen3", "lora_target": "q_proj,v_proj",
            "rows": [
                {"role": "FIT", "direction": "zh-my", "source": "source 0", "target": "y0"},
                {"role": "FIT", "direction": "my-zh", "source": "target 0", "target": "z0"},
            ],
        }

    def test_sdk_bindings_and_no_handler_or_hf_compiler_side_effects(self):
        # Public SDK exports and aliases resolve to one implementation.
        self.assertIs(sdk.compile_isolated_backend_plan, sdk.compile_isolated_plan)
        self.assertIs(sdk.compile_llama_factory_plan, sdk.compile_isolated_plan)
        self.assertIs(sdk.execute_isolated_backend_plan, sdk.execute_isolated_plan)
        self.assertIs(sdk.load_isolated_backend_receipt, sdk.load_isolated_receipt)
        self.assertTrue(callable(sdk.execute_isolated_backend))
        self.assertTrue(callable(sdk.preflight_isolated_backend))

        # 06A CPU engineering handler map has no training/06F handler auto-registered.
        handlers = default_cpu_engineering_handlers()
        self.assertEqual(set(handlers), {"engineering.pass", "engineering.merge", "engineering.cpu_scripted"})

        # 04B EffectiveConfig compiler and 04B consumption verifier untouched.
        eff = self.lf_eff()
        self.assertFalse(eff.runnable)
        self.assertFalse(eff.training_authorized)
        self.assertIn("LLAMA_FACTORY_ADAPTER_UNVERIFIED", eff.blockers)
        self.assertIn("LLAMA_FACTORY_ISOLATED_COMBINATION_DISABLED", eff.blockers)
        c04 = sdk.verify_backend_consumption(eff, native_config=eff.config, adapter_version="04b-check")
        self.assertTrue(c04.consumption_verified)
        self.assertFalse(c04.runnable)
        self.assertFalse(c04.training_authorized)

        # SDK wrapper preflight on Hy-MT returns BLOCKED and includes plan with matching digest.
        hy_dir = write_local_tiny(self.root / "hy", "hunyuan_v1_dense")
        pf = sdk.preflight_isolated_backend(
            eff, self.bindings(hy_dir), runtime={"python_executable": sys.executable, "version_pin": "0.9.3"},
            attempt_dir=self.root / "pf_att", timeout_seconds=20, probe_timeout_seconds=20)
        self.assertEqual(pf["decision"], "BLOCKED")
        self.assertEqual(pf["code"], "HYMT_COMBINATION_UNVERIFIED")
        self.assertEqual(pf["plan"]["plan_digest"], sdk.IsolatedCommandPlan.from_dict(pf["plan"]).plan_digest)
        self.assertFalse((self.root / "pf_att").exists())

    def test_real_host_missing_python_and_missing_cli_binary_mapping(self):
        eff = self.lf_eff()
        model_dir = write_local_tiny(self.root / "qwen", "qwen3")
        b = self.bindings(model_dir)

        # Missing python interpreter absolute path (real host, no fixture).
        rt_py = sdk.IsolatedRuntime(
            python_executable=str(self.root / "nonexistent" / "python.exe"), version_pin="0.9.3")
        rec = sdk.execute_isolated_backend(
            eff, b, runtime=rt_py, attempt_dir=self.root / "att_py_missing",
            allow_launch=True, timeout_seconds=20)
        self.assertEqual((rec.status, rec.code, rec.failure_category), ("BLOCKED", "CLI_MISSING", "CLI_MISSING"))
        self.assertFalse(rec.launched)
        self.assertIsNone(rec.exit_code)
        self.assertEqual(rec.evidence_class, "RUNTIME_ENVIRONMENT")
        self.assertEqual(rec.probe_runs, [])
        loaded = sdk.load_isolated_receipt(Path(rec.receipt_path))
        self.assertEqual(loaded.receipt_digest, rec.receipt_digest)

        # Missing llamafactory-cli executable absolute path.
        rt_cli = sdk.IsolatedRuntime(
            python_executable=sys.executable, version_pin="0.9.3",
            cli_executable=str(self.root / "llamafactory-cli.exe"))
        rec2 = sdk.execute_isolated_backend(
            eff, b, runtime=rt_cli, attempt_dir=self.root / "att_cli_missing",
            allow_launch=True, timeout_seconds=20)
        self.assertEqual((rec2.status, rec2.code, rec2.failure_category), ("BLOCKED", "CLI_MISSING", "CLI_MISSING"))
        self.assertFalse(rec2.launched)
        self.assertIsNone(rec2.exit_code)
        self.assertEqual(rec2.results["preflight_details"]["missing_component"], "cli_executable")

    def test_real_current_interpreter_llamafactory_module_missing_observation(self):
        """Real interpreter probe (module_paths=()) — no fixture modules injected."""
        eff = self.lf_eff()
        model_dir = write_local_tiny(self.root / "qwen", "qwen3")
        b = self.bindings(model_dir)
        rt = sdk.IsolatedRuntime(python_executable=sys.executable, version_pin="0.9.3")
        rec = sdk.execute_isolated_backend(
            eff, b, runtime=rt, attempt_dir=self.root / "att_real_interp",
            allow_launch=True, timeout_seconds=30, probe_timeout_seconds=20)
        if importlib.util.find_spec("llamafactory") is None:
            self.assertEqual(rec.status, "BLOCKED")
            self.assertEqual(rec.code, "CLI_MISSING")
            self.assertEqual(rec.failure_category, "CLI_MISSING")
            self.assertFalse(rec.launched)
            self.assertIsNone(rec.exit_code)
            self.assertEqual(rec.evidence_class, "RUNTIME_ENVIRONMENT")
            self.assertIsNone(rec.versions.get("llamafactory"))
            self.assertEqual(len(rec.probe_runs), 1)
            self.assertEqual(rec.probe_runs[0]["kind"], "runtime_probe")
            self.assertEqual(rec.probe_runs[0]["exit_code"], 0)
            self.assertEqual(rec.results["preflight_details"]["missing_component"], "llamafactory_module")
            loaded = sdk.load_isolated_receipt(Path(rec.receipt_path))
            self.assertEqual(loaded.status, "BLOCKED")
            self.assertEqual(loaded.code, "CLI_MISSING")
        else:
            # Validator machine with llamafactory installed: probe must truthfully report presence.
            self.assertIsNotNone(rec.versions.get("llamafactory"))

    def test_hf_native_qwen3_two_step_actual_small_model_control_unaffected(self):
        model_dir = write_local_tiny(self.root / "qwen", "qwen3")
        # Exercise a disabled LLaMA-Factory Hy-MT/unverified preflight before HF run in same process.
        hy_dir = write_local_tiny(self.root / "hy_for_gate", "hunyuan_v1_dense")
        blocked = sdk.preflight_isolated_backend(
            self.lf_eff(), self.bindings(hy_dir),
            runtime={"python_executable": sys.executable, "version_pin": "0.9.3"},
            attempt_dir=self.root / "lf_never_created", timeout_seconds=20, probe_timeout_seconds=20)
        self.assertEqual(blocked["decision"], "BLOCKED")
        self.assertEqual(blocked["code"], "HYMT_COMBINATION_UNVERIFIED")
        self.assertEqual(blocked["probe_runs"], [])

        hf_eff = compile_effective_config(
            {"rank": 4, "max_steps": 2, "learning_rate": 1e-3}, "cpu",
            backend="transformers_trl", overrides={"seed": 0})
        self.assertEqual(hf_eff.parameters["seed"], 0)
        self.assertEqual(hf_eff.parameters["max_steps"], 2)

        result, reload_ev = run_native_cpu_control(model_dir, max_steps=2, seed=0, rank=4, work_root=self.root / "hf_qwen_out")
        self.assertEqual(result["state"], "COMPLETE")
        self.assertEqual(result["step"], 2)
        self.assertEqual(result["updates"], [1, 2])
        self.assertGreater(result["actual_tokens"], 0)
        self.assertEqual(result["seed"] if "seed" in result else result["actual_controls"]["seed"], 0)
        self.assertTrue(Path(result["export"], "adapter_model.safetensors").is_file())
        self.assertTrue(reload_ev["finite"])

        # Disabled LF preflight never created attempt dir and HF artifacts are real.
        self.assertFalse((self.root / "lf_never_created").exists())
        self.assertEqual(len(result["checkpoint_digest"]), 64)

    def test_hy_mt_tiny_meta_layout_actual_cpu_step_and_separate_native_reference(self):
        hy_dir = write_local_tiny(self.root / "hy", "hunyuan_v1_dense")
        # Real HunYuanDenseV1 architecture meta-device LoRA layout check (existing repo helper).
        layout = assess_target_layout(str(hy_dir), rank=4, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        self.assertEqual(layout["model_type"], "hunyuan_v1_dense")
        self.assertEqual(layout["family"], "HUNYUAN_DENSE_V1")
        self.assertTrue(layout["supported"], layout["reasons"])
        self.assertEqual(layout["unmatched_targets"], [])
        self.assertGreater(layout["matched_module_count"], 0)

        # Separate native reference metadata (never executed by 06F).
        ref = sdk.hy_mt_native_reference()
        self.assertFalse(ref["executable_by_06f"])
        self.assertFalse(ref["automatic_fallback_target"])
        self.assertEqual(ref["profiles"]["1.8b"]["route"], "fp16-lora")
        self.assertEqual(ref["profiles"]["7b"]["load_quantization"], "nf4")
        self.assertEqual(ref["pr97_seed_minimum"], 1)
        self.assertEqual(ref["r6_06c_loop_seed_minimum"], 0)

        # Actual small-model engineering step on tiny HunYuan CPU via existing native train_cpu.
        result, reload_ev = run_native_cpu_control(hy_dir, max_steps=1, seed=0, rank=4, work_root=self.root / "hf_hy_out")
        self.assertEqual(result["state"], "COMPLETE")
        self.assertEqual(result["step"], 1)
        self.assertGreater(result["actual_tokens"], 0)
        self.assertTrue(reload_ev["finite"])

        # Hy-MT on LLaMA-Factory remains hard-disabled even with allow_launch=True; zero probes spawned.
        rec = sdk.execute_isolated_backend(
            self.lf_eff(), self.bindings(hy_dir),
            runtime={"python_executable": sys.executable, "version_pin": "0.9.3"},
            attempt_dir=self.root / "lf_hy_attempt", allow_launch=True, timeout_seconds=20)
        self.assertEqual((rec.status, rec.code, rec.failure_category), ("BLOCKED", "HYMT_COMBINATION_UNVERIFIED", "COMBINATION_DISABLED"))
        self.assertEqual(rec.support["support_family"], "hy_mt")
        self.assertFalse(rec.launched)
        self.assertEqual(rec.probe_runs, [])
        self.assertIsNone(rec.exit_code)


if __name__ == "__main__":
    unittest.main()
