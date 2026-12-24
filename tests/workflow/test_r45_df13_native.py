"""R4.5 T03B native bounded-update, receipt, recovery and target-layout tests (CPU).

Uses real tiny Qwen3 / HunYuanDenseV1 safetensors models, real BPE tokenizers, real
TRL SFTTrainer + PEFT LoRA optimizer steps on CPU FP32, real checkpoints and real
SQLite StateStore rows. CPU runs prove the native engine/receipt/recovery
contracts only; they are NEVER GPU/V100 evidence and mocks are not GPU evidence.
"""
from dataclasses import asdict
import hashlib
import io
import json
from contextlib import redirect_stdout
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch
from transformers import (AutoModelForCausalLM, HunYuanDenseV1Config,
                          HunYuanDenseV1ForCausalLM, PreTrainedTokenizerFast,
                          Qwen3Config, Qwen3ForCausalLM, TrainerCallback)

from xmodel_ext.contracts import (ModelRef, RunSpec, TrainingReceipt, canonical,
                                  digest, loads, record_identity)
from xmodel_ext.workflow import StateStore
from xmodel_ext.workflow import state as workflow_state
from xmodel_ext.workflow import df13_arms, df13_cuda
from xmodel_ext.workflow.df13_arms import build_plan, main as df13_main, render_prompt
from xmodel_ext.adapters.training import (_files, prompt_completion_ids,
                                          trainable_layout_digest, verify_checkpoint)
from xmodel_ext.adapters.training.native import (
    EXIT_CONTRACT, EXIT_INTERRUPTED, EXIT_NONFINITE, EXIT_OOM, EXIT_PARTIAL,
    EXIT_RELOAD_MISMATCH, NATIVE_FAILURE_FILENAME, NATIVE_TERMINAL_FILENAME,
    RECOVERY_POLICY, NativeAttemptError, assert_fresh_attempt_root,
    backend_descriptor, check_batch_label_mask, df13_resume_checkpoint_verifier,
    execute_native_attempt, fresh_attempt_request_key, inspect_df13_recovery,
    label_mask_regression, load_native_terminal_receipt,
    make_native_terminal_verifier, planned_accumulation_schedule,
    publish_native_terminal, record_native_worker_exit, verify_native_reload,
    write_exclusive_json,
)

NS = "engineering_fixture"
H = "a" * 64


def make_bpe_tokenizer(eos_token="<eos>"):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    corpus = []
    for i in range(40):
        corpus.append(f"[zh-my] source-{i} phrase {i % 7}\n")
        corpus.append(f"[my-zh] target-{i} other {i % 5}\n")
        corpus.append(f"translation token {i} extra words {i % 3}")
    raw = Tokenizer(models.BPE(unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=512, special_tokens=["[UNK]", "<pad>", eos_token]))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]",
                                  pad_token="<pad>", eos_token=eos_token)
    tok.model_max_length = 256
    return tok


def varied_arm_rows(groups=4):
    rows = []
    tails = ["y0", "y1 y2", "y3 y4 y5", "y6 y7"]
    for g in range(groups):
        rows.append(dict(id=f"g{g}-zh", group=f"scenario-{g}", role="FIT", origin="fixture",
                         direction="zh-my", source=f"source {g}", target=tails[g % 4]))
        rows.append(dict(id=f"g{g}-my", group=f"scenario-{g}", role="FIT", origin="fixture",
                         direction="my-zh", source=f"target {g}", target=tails[(g + 1) % 4]))
    return rows


def eval_rows(role):
    return [dict(id=f"{role.lower()}-{g}-zh", group=f"{role.lower()}-{g}", role=role,
                 origin="fixture", direction="zh-my", source=f"devsrc {g}", target="y0")
            for g in range(1)]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_pilot(root, fit=None):
    fit = fit or varied_arm_rows(4)
    dev, ret = eval_rows("DEV_SELECTION"), eval_rows("RETENTION")
    root.mkdir(parents=True, exist_ok=True)
    write_jsonl(root / "fit.candidate.jsonl", fit)
    write_jsonl(root / "dev_selection.candidate.jsonl", dev)
    write_jsonl(root / "retention.candidate.jsonl", ret)
    # Non-UTF8 sealed bytes prove the harness never decodes or reads the sealed file.
    (root / "independent_eval.candidate.jsonl").write_bytes(b"\xff\xfeSEALED-BINARY-MARKER\x00\n")
    (root / "manifest.json").write_text(json.dumps({"row_counts": {
        "FIT": len(fit), "DEV_SELECTION": len(dev), "RETENTION": len(ret),
        "INDEPENDENT_EVAL": 1}}), encoding="utf-8")
    return root


def write_student(root, *, family="qwen3", hunyuan_layers=None):
    root.mkdir(parents=True, exist_ok=True)
    tok = make_bpe_tokenizer()
    if family == "qwen3":
        cfg = Qwen3Config(vocab_size=tok.vocab_size + 8, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                          head_dim=8, max_position_embeddings=256, pad_token_id=1,
                          eos_token_id=tok.eos_token_id, use_cache=False,
                          tie_word_embeddings=False)
        model = Qwen3ForCausalLM(cfg)
    elif family == "hunyuan_v1_dense":
        cfg = HunYuanDenseV1Config(vocab_size=tok.vocab_size + 8, hidden_size=32,
                                   intermediate_size=64, num_hidden_layers=hunyuan_layers or 2,
                                   num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=8, max_position_embeddings=256, pad_token_id=1,
                                   bos_token_id=0, eos_token_id=tok.eos_token_id,
                                   tie_word_embeddings=False)
        model = HunYuanDenseV1ForCausalLM(cfg)
    else:
        raise ValueError(family)
    model.save_pretrained(root, safe_serialization=True)
    tok.save_pretrained(root)
    return root


def fresh_cpu_base(student_dir):
    model = AutoModelForCausalLM.from_pretrained(
        str(student_dir), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32).to("cpu").eval()
    model.config.use_cache = False
    return model


def build_df13(student_dir, pilot_dir, *, dtype="float16", max_steps=4, rank=4, max_length=64,
               row_budget=4, seed=11):
    return build_plan(str(student_dir), str(pilot_dir), project="df13", namespace_id=NS,
                      seed=seed, rank=rank, learning_rate=1e-3, max_steps=max_steps,
                      max_length=max_length, row_budget=row_budget, near_threshold=.85,
                      check_language=False, dtype=dtype)


class NativeTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cls_tmp = tempfile.TemporaryDirectory()
        cls._cls_root = Path(cls._cls_tmp.name)
        cls.qwen_dir = write_student(cls._cls_root / "qwen", family="qwen3")
        cls.hunyuan_dir = write_student(cls._cls_root / "hunyuan", family="hunyuan_v1_dense")
        cls.pilot_dir = make_pilot(cls._cls_root / "pilot")
        cls.tok = make_bpe_tokenizer()

    @classmethod
    def tearDownClass(cls):
        cls._cls_tmp.cleanup()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def make_spec(self, student_dir=None, *, max_steps=4, arm="reference", dtype="float16"):
        built = build_df13(student_dir or self.qwen_dir, self.pilot_dir, dtype=dtype,
                           max_steps=max_steps)
        return built["specs"][arm], built


class LabelMaskAndAccumulationTests(NativeTestBase):
    def test_fixed_sample_label_mask_regression_and_batch_guard(self):
        rows = varied_arm_rows(2)
        rep = label_mask_regression(self.tok, rows, max_length=64, render_prompt=render_prompt)
        self.assertTrue(rep["passed"])
        self.assertTrue(rep["prompt_positions_masked"])
        self.assertTrue(rep["padded_positions_masked"])
        for r, sup in zip(rows, rep["supervised_per_row"], strict=True):
            ids, labels = prompt_completion_ids(self.tok, render_prompt(r), r["target"], 64)
            self.assertEqual(sup, sum(1 for x in labels if x != -100))
            self.assertEqual(labels[-1], self.tok.eos_token_id)
            self.assertTrue(all(x == -100 for x in labels[:len(labels) - sup]))

        # Batch guard accepts exact labels + -100 padding and rejects prompt supervision.
        check_batch_label_mask(torch.tensor([ids]), torch.tensor([labels]),
                               [(ids, labels)])
        padded_labels = labels + [-100, -100]
        padded_ids = ids + [1, 1]
        check_batch_label_mask(torch.tensor([padded_ids]), torch.tensor([padded_labels]),
                               [(ids, labels)])
        bad = list(labels)
        bad[0] = ids[0]  # prompt token unmasked!
        with self.assertRaises(NativeAttemptError) as ctx:
            check_batch_label_mask(torch.tensor([ids]), torch.tensor([bad]), [(ids, labels)])
        self.assertEqual(ctx.exception.code, "LABEL_MASK_MISMATCH")
        shifted = [-100] + labels[:-1]
        with self.assertRaises(NativeAttemptError):
            check_batch_label_mask(torch.tensor([ids]), torch.tensor([shifted]), [(ids, labels)])

        # Negative fixed-sample cases: overlength, embedded EOS, prefix-merging tokenizer.
        with self.assertRaises(ValueError):
            label_mask_regression(self.tok, rows, max_length=8, render_prompt=render_prompt)
        bad_rows = [dict(rows[0], target="bad " + self.tok.eos_token + " tail")]
        with self.assertRaises(ValueError):
            label_mask_regression(self.tok, bad_rows, max_length=64, render_prompt=render_prompt)

        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        vocab = {"[UNK]": 0, "[EOS]": 2, "ab": 3, "abc": 4}
        rt = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        rt.pre_tokenizer = Whitespace()
        merge_tok = PreTrainedTokenizerFast(tokenizer_object=rt, unk_token="[UNK]", eos_token="[EOS]")
        with self.assertRaises(ValueError):
            label_mask_regression(merge_tok, [{"direction": "zh-my", "source": "ab", "target": "c"}],
                                  max_length=16, render_prompt=lambda r: r["source"])

    def test_planned_accumulation_schedule_matches_df13_when_accum_one(self):
        rows = varied_arm_rows(3)
        sched1 = planned_accumulation_schedule(
            rows, self.tok, max_length=64, max_steps=7, gradient_accumulation_steps=1,
            render_prompt=render_prompt)
        legacy_total, legacy_counts = df13_arms.planned_supervised_tokens(
            rows, self.tok, max_length=64, max_steps=7)
        self.assertEqual(sched1["total_supervised_tokens"], legacy_total)
        self.assertEqual(sched1["per_row_supervised_tokens"], legacy_counts)
        self.assertEqual(sched1["micro_batches"], 7)
        self.assertEqual(len(sched1["schedule_row_indices"]), 7)

    def test_gradient_accumulation_real_cpu_updates_tokens_and_sealed_untouched(self):
        spec, built = self.make_spec(max_steps=3)
        rows = spec.data.rows
        sched = planned_accumulation_schedule(
            rows, self.tok, max_length=spec.max_length, max_steps=3,
            gradient_accumulation_steps=2, render_prompt=render_prompt)
        attempt_root = self.root / "attempt-accum2"
        model = fresh_cpu_base(self.qwen_dir)

        real_open = open
        def guard_open(file, *a, **kw):
            if Path(file).name == df13_arms.SEALED_FILE:
                raise AssertionError("sealed INDEPENDENT_EVAL file was opened")
            return real_open(file, *a, **kw)

        with patch("builtins.open", side_effect=guard_open):
            out = execute_native_attempt(
                spec, model, self.tok, attempt_root, run_id="run-accum-1",
                plan_id=built["plan_id"], render_prompt=render_prompt, device="cpu",
                dtype="float32", gradient_accumulation_steps=2,
                student_dir=str(self.qwen_dir), base_loader=lambda: fresh_cpu_base(self.qwen_dir))
        self.assertEqual(out["exit_code"], 0, out.get("failure"))
        self.assertEqual(out["status"], "COMPLETE")
        term = out["native_terminal"]
        self.assertEqual(term["run_id"], "run-accum-1")
        self.assertEqual(term["plan_id"], built["plan_id"])
        self.assertEqual(term["exit_code"], 0)
        self.assertEqual(term["updates"], 3)
        self.assertEqual(term["update_steps"], [1, 2, 3])
        self.assertEqual(term["supervised_tokens"], sched["total_supervised_tokens"])
        self.assertEqual(term["tokens_per_update"], sched["per_update_supervised_tokens"])
        self.assertEqual(term["gradient_accumulation_steps"], 2)
        self.assertEqual(term["token_measure"], "SUPERVISED_NEXT_TOKEN_POSITIONS")
        self.assertEqual(term["model_digest"], spec.student.content_digest)
        self.assertEqual(term["data_digest"], spec.data.manifest.manifest_digest)
        self.assertTrue(term["backend_digest"])
        self.assertEqual(term["artifact_digest"], term["adapter_digest"])
        export = Path(term["export"])
        self.assertEqual(term["adapter_sha256"],
                         hashlib.sha256((export / "adapter_model.safetensors").read_bytes()).hexdigest())
        self.assertEqual(term["artifact_digest"], digest(_files(export)))
        self.assertTrue(term["finite_reload"])
        self.assertEqual(term["reload_status"], "FINITE_REPRODUCED")
        self.assertTrue(term["adapter_moved"])
        self.assertEqual(term["recovery_policy"], RECOVERY_POLICY)
        self.assertEqual(term["checkpoint_resume_supported"], False)
        # Per-direction sampling and unique-row accounting (no reference/source text).
        for d, info in term["data_summary"]["per_direction"].items():
            self.assertIn(d, ("zh-my", "my-zh"))
            self.assertIn("unique_rows", info)
            self.assertIn("micro_batches_presented", info)
            self.assertIn("actual_supervised_tokens", info)
        self.assertNotIn("source 0", canonical(term).decode())
        # CPU evidence is labelled CPU, never claimed as GPU/V100.
        self.assertEqual(term["backend"]["device_type"], "cpu")
        self.assertEqual(term["gpu_route"], "CPU")
        self.assertIs(term["training_authorized"], False)
        # Token tolerance and plan budget controls not weakened.
        self.assertEqual(term["token_tolerance"], spec.controls["token_tolerance"])
        self.assertEqual(spec.controls["update_tolerance"], 0)


class HunYuanAndLayoutTests(NativeTestBase):
    def test_hunyuan_dense_v1_target_layout_and_real_cpu_lora_reload(self):
        from xmodel_ext.models.inspector import inspect_lora_layout
        a = df13_arms.assess_target_layout(str(self.hunyuan_dir), rank=4)
        self.assertTrue(a["supported"], a["reasons"])
        self.assertEqual(a["state"], "SUPPORTED")
        self.assertEqual(a["model_type"], "hunyuan_v1_dense")
        self.assertEqual(a["family"], "HUNYUAN_DENSE_V1")
        self.assertIs(a["engine_change_required"], False)
        self.assertIn("q_proj", a["target_modules"])
        self.assertIn("q_proj", a["attention_targets"])
        self.assertEqual(a["unmatched_targets"], [])
        self.assertIs(a["gpu_allocated"], False)

        insp = inspect_lora_layout(str(self.hunyuan_dir), rank=4)
        self.assertTrue(insp["ok"], insp)
        self.assertEqual(insp["unmatched_targets"], [])

        built = build_df13(self.hunyuan_dir, self.pilot_dir, dtype="float32", max_steps=2)
        spec = built["specs"]["reference"]
        self.assertEqual(spec.route, "trl-peft-cuda-fp32-v1")
        # Explicit max_steps=2 with rank=4 layout is native meta layout, not fake digest.
        self.assertEqual(spec.controls["trainable_parameters_digest"],
                         trainable_layout_digest(fresh_cpu_base_peft(self.hunyuan_dir, spec)))
        attempt = self.root / "hy-attempt"
        out = execute_native_attempt(
            spec, fresh_cpu_base(self.hunyuan_dir), self.tok, attempt,
            run_id="hy-run-1", plan_id=built["plan_id"], render_prompt=render_prompt,
            device="cpu", dtype="float32", gradient_accumulation_steps=2,
            student_dir=str(self.hunyuan_dir),
            base_loader=lambda: fresh_cpu_base(self.hunyuan_dir))
        self.assertEqual(out["exit_code"], 0, out.get("failure"))
        self.assertEqual(out["native_terminal"]["updates"], 2)
        self.assertEqual(out["native_terminal"]["reload_status"], "FINITE_REPRODUCED")

    def test_hymt3_18b_meta_geometry_target_layout_supported(self):
        # Meta-device layout assessment of Hy-MT3-1.8B geometry (model_type hunyuan_v1_dense):
        # no weights allocated, no GPU touched, no network.
        cfg = {
            "architectures": ["HunYuanDenseV1ForCausalLM"],
            "model_type": "hunyuan_v1_dense",
            "hidden_size": 2048, "intermediate_size": 6144,
            "num_hidden_layers": 32, "num_attention_heads": 16, "num_key_value_heads": 4,
            "head_dim": 128, "vocab_size": 120818, "max_position_embeddings": 262144,
            "eos_token_id": 120020, "bos_token_id": 120000, "pad_token_id": 120002,
            "tie_word_embeddings": True, "use_qk_norm": True, "attention_bias": False,
            "mlp_bias": False, "torch_dtype": "bfloat16",
        }
        mdir = self.root / "hy18-meta"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        a = df13_arms.assess_target_layout(str(mdir), rank=16,
                                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        self.assertTrue(a["supported"], a["reasons"])
        self.assertEqual(a["attention_targets"], ["k_proj", "o_proj", "q_proj", "v_proj"])
        self.assertEqual(a["matched_module_count"], 128)  # 32 layers x 4 attention projections
        self.assertEqual(a["unmatched_targets"], [])
        self.assertIs(a["hy_mt3_1_8b_geometry_match"], True)
        # Layout assessment alone is not GPU validation.
        self.assertIs(a["gpu_allocated"], False)
        self.assertIs(a["training_authorized"], False)

    def test_unsupported_layouts_fail_precisely_and_qwen3_limited_alternative_preserved(self):
        q = df13_arms.assess_target_layout(str(self.qwen_dir), rank=4)
        self.assertTrue(q["supported"])
        self.assertEqual(q["family"], "QWEN3")
        self.assertEqual(q["support_role"], "LIMITED_ALTERNATIVE")

        cases = []
        # MoE HunYuan is not dense target layout.
        moe = self.root / "moe"; moe.mkdir()
        (moe / "config.json").write_text(json.dumps({
            "model_type": "hunyuan_v1_moe", "architectures": ["HunYuanMoEV1ForCausalLM"],
            "num_hidden_layers": 4, "hidden_size": 64, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16}), encoding="utf-8")
        cases.append((moe, "hunyuan_v1_moe"))

        other = self.root / "llama"; other.mkdir()
        (other / "config.json").write_text(json.dumps({
            "model_type": "llama", "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 2, "hidden_size": 32, "intermediate_size": 64,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "vocab_size": 64}), encoding="utf-8")
        cases.append((other, "UNSUPPORTED_MODEL_TYPE"))

        remote = self.root / "remote"; remote.mkdir()
        shutil.copytree(self.qwen_dir, remote, dirs_exist_ok=True)
        cfg = json.loads((remote / "config.json").read_text())
        cfg["auto_map"] = {"AutoModelForCausalLM": "custom_model.MyModel"}
        (remote / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        cases.append((remote, "REMOTE_CODE"))

        for d, needle in cases:
            with self.subTest(needle=needle):
                a = df13_arms.assess_target_layout(str(d), rank=4)
                self.assertFalse(a["supported"])
                self.assertEqual(a["state"], "HOLD")
                self.assertTrue(a["unsupported_reason"])
                self.assertIn(needle, a["unsupported_reason"] + " " + " ".join(a["reasons"]))
                # Unsupported reasons point to concrete supported alternatives.
                self.assertIn("hunyuan_v1_dense", a["correction"])
                self.assertIn("qwen3", a["correction"].lower())
                pf = df13_arms.native_preflight(str(d), str(self.pilot_dir), dtype="float16",
                                                rank=4, max_steps=4,
                                                environment={"cuda": {"capability": [7, 0],
                                                                      "name": "V100", "total_memory_bytes": 16*1024**3}})
                self.assertEqual(pf["state"], "HOLD")
                self.assertFalse(pf["preflight_passed"])
                self.assertTrue(pf["reasons"])
                self.assertIs(pf["gpu_allocated"], False)
                self.assertIs(pf["training_authorized"], False)
                self.assertIs(pf["runnable"], False)
                self.assertIs(pf["independent_eval_read"], False)

        # Zero-match target module suffix fails with precise unmatched module reason.
        z = df13_arms.assess_target_layout(str(self.qwen_dir), rank=4,
                                           target_modules=["query_key_value"])
        self.assertFalse(z["supported"])
        self.assertIn("query_key_value", z["unmatched_targets"])
        self.assertIn("q_proj", z["available_linear_suffixes"])
        self.assertTrue(any("ZERO_MATCH" in r or "query_key_value" in r for r in z["reasons"]))

        # Encoder-decoder is explicitly unsupported.
        enc = self.root / "enc"; enc.mkdir()
        cfg_enc = json.loads((self.qwen_dir / "config.json").read_text())
        cfg_enc["is_encoder_decoder"] = True
        (enc / "config.json").write_text(json.dumps(cfg_enc), encoding="utf-8")
        ae = df13_arms.assess_target_layout(str(enc), rank=4)
        self.assertFalse(ae["supported"])
        self.assertIn("ENCODER_DECODER", " ".join(ae["reasons"]))

    def test_native_preflight_cpu_and_snapshot_do_not_authorize_gpu_or_read_sealed(self):
        pf = df13_arms.native_preflight(
            str(self.qwen_dir), str(self.pilot_dir), dtype="float32", rank=4, max_steps=4,
            environment={"cuda": {"capability": [7, 0], "name": "Tesla V100S",
                                  "total_memory_bytes": 16 * 1024**3, "free_memory_bytes": 15 * 1024**3}})
        self.assertNotEqual(pf["state"], "HOLD", pf["reasons"])
        self.assertTrue(pf["target_layout"]["supported"])
        self.assertEqual(pf["recovery_policy"], "NEW_ATTEMPT_ONLY")
        self.assertIs(pf["checkpoint_resume_supported"], False)
        self.assertIs(pf["independent_eval_read"], False)
        self.assertIs(pf["gpu_allocated"], False)
        self.assertIs(pf["training_authorized"], False)
        self.assertIs(pf["runnable"], False)
        self.assertIn("M0", pf["models"])
        self.assertEqual(pf["models"]["M0"]["mode"], "GENERATION_ONLY")
        self.assertIn("M1", pf["models"])
        self.assertIn("M2", pf["models"])
        # FP16 instability on V100 is surfaced as advisory; FP32 route preserved.
        pf16 = df13_arms.native_preflight(
            str(self.qwen_dir), str(self.pilot_dir), dtype="float16", rank=4, max_steps=4,
            environment={"cuda": {"capability": [7, 0], "name": "Tesla V100S",
                                  "total_memory_bytes": 16 * 1024**3, "free_memory_bytes": 15 * 1024**3}})
        self.assertEqual(pf16["route"], "trl-peft-cuda-fp16-v1")
        self.assertIn("float32", pf16["v100_dtype_advisory"])
        pf32 = df13_arms.native_preflight(
            str(self.qwen_dir), str(self.pilot_dir), dtype="float32", rank=4, max_steps=4,
            environment={"cuda": {"capability": [7, 0], "name": "Tesla V100S",
                                  "total_memory_bytes": 16 * 1024**3, "free_memory_bytes": 15 * 1024**3}})
        self.assertEqual(pf32["route"], "trl-peft-cuda-fp32-v1")


def fresh_cpu_base_peft(student_dir, spec):
    from peft import LoraConfig, get_peft_model
    model = fresh_cpu_base(student_dir)
    return get_peft_model(model, LoraConfig(
        r=spec.controls["rank"], lora_alpha=2 * spec.controls["rank"], lora_dropout=0.0,
        bias="none", target_modules=list(spec.target_modules), task_type="CAUSAL_LM"))


class TerminalReceiptAndStateStoreTests(NativeTestBase):
    def run_small(self, *, root_name="attempt", run_id="rid-native-1", plan_id=None,
                  max_steps=3, accum=1, extra_callbacks=(), stop_at=None, base_loader=None):
        spec, built = self.make_spec(max_steps=max_steps)
        plan_id = plan_id or built["plan_id"]
        aroot = self.root / root_name
        out = execute_native_attempt(
            spec, fresh_cpu_base(self.qwen_dir), self.tok, aroot, run_id=run_id,
            plan_id=plan_id, render_prompt=render_prompt, device="cpu", dtype="float32",
            gradient_accumulation_steps=accum, student_dir=str(self.qwen_dir),
            base_loader=base_loader or (lambda: fresh_cpu_base(self.qwen_dir)),
            extra_callbacks=extra_callbacks, stop_at=stop_at)
        return out, spec, built, aroot

    def test_terminal_receipt_fields_atomic_exclusive_and_verifier(self):
        out, spec, built, aroot = self.run_small(run_id="rid-term-1", plan_id="9" * 64)
        term = out["native_terminal"]
        for key in ("run_id", "plan_id", "exit_code", "updates", "supervised_tokens",
                    "model_digest", "data_digest", "backend_digest", "adapter_digest",
                    "artifact_digest", "adapter_sha256", "reload_status", "finite_reload",
                    "status", "path", "sha256", "bytes"):
            self.assertIn(key, term)
        self.assertEqual(term["exit_code"], 0)
        self.assertEqual(term["status"], "COMPLETE")
        raw = (aroot / NATIVE_TERMINAL_FILENAME).read_bytes()
        self.assertEqual(len(raw), term["bytes"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), term["sha256"])
        body = loads(raw.decode("utf-8"))
        self.assertEqual(canonical(body) + b"\n", raw)
        self.assertEqual({k: term[k] for k in body}, body)
        self.assertEqual(load_native_terminal_receipt(aroot), term)

        # Exclusive: cannot overwrite an existing terminal receipt, bytes stay identical.
        with self.assertRaises(ValueError):
            publish_native_terminal(aroot, body)
        self.assertEqual((aroot / NATIVE_TERMINAL_FILENAME).read_bytes(), raw)
        with self.assertRaises(ValueError):
            write_exclusive_json(aroot / "native-terminal.json", body)

        expected = dict(expected_run_id="rid-term-1", expected_plan_id="9" * 64,
                        expected_model_digest=term["model_digest"],
                        expected_data_digest=term["data_digest"],
                        expected_backend_digest=term["backend_digest"],
                        expected_updates=3, expected_supervised_tokens=term["supervised_tokens"],
                        expected_artifact_digest=term["artifact_digest"])
        verify = make_native_terminal_verifier(aroot, **expected)
        self.assertIs(verify(term), True)

        bad_variants = []
        for k, v in (("updates", 4), ("step", 2), ("supervised_tokens", term["supervised_tokens"] - 1),
                     ("model_digest", H), ("data_digest", "b" * 64), ("backend_digest", "c" * 64),
                     ("adapter_digest", "d" * 64), ("artifact_digest", "e" * 64),
                     ("adapter_sha256", "5" * 64), ("finite_reload", False),
                     ("reload_status", "NOT_RUN"), ("status", "FAILED"), ("exit_code", 1),
                     ("run_id", "other-run"), ("plan_id", "0" * 64)):
            t = dict(term)
            t[k] = v
            bad_variants.append(t)
        t_extra = dict(term, unexpected_extra_field=True)
        bad_variants.append(t_extra)
        for i, t in enumerate(bad_variants):
            with self.subTest(variant=i):
                self.assertIs(verify(t), False)

        # Token tolerance default exact; explicit small tolerance only applies if caller passes it.
        t_off = dict(term, supervised_tokens=term["supervised_tokens"] + 1)
        # Note handle self-consistency vs disk bytes already rejects any mutated token count.
        self.assertIs(verify(t_off), False)

        # Concurrent exclusive publish: exactly one writer wins, file never partial.
        race_dir = self.root / "race"
        race_dir.mkdir()
        payload = dict(body)
        payload["run_id"] = "race"
        barrier = threading.Barrier(2)
        results = []
        def writer():
            barrier.wait(5)
            try:
                results.append(("ok", publish_native_terminal(race_dir, payload)))
            except Exception as exc:
                results.append(("err", type(exc).__name__))
        threads = [threading.Thread(target=writer) for _ in range(2)]
        for t in threads: t.start()
        for t in threads: t.join(10)
        self.assertEqual(sorted(r[0] for r in results), ["err", "ok"])

    def test_verifier_detects_disk_file_and_export_artifact_tampering(self):
        out, spec, built, aroot = self.run_small(root_name="orig")
        term = out["native_terminal"]
        verify = make_native_terminal_verifier(aroot)
        self.assertIs(verify(term), True)

        # Corrupt receipt bytes in a copy -> False.
        c1 = self.root / "corrupt1"
        shutil.copytree(aroot, c1)
        p1 = c1 / NATIVE_TERMINAL_FILENAME
        p1.write_bytes(p1.read_bytes()[:-8] + b"XXXXXXX\n")
        self.assertIs(make_native_terminal_verifier(c1)(term), False)

        # Re-serialize modified body into native-terminal.json with valid sha/bytes on handle,
        # but breaking model digest binding -> still False when model digest expected.
        c2 = self.root / "corrupt2"
        shutil.copytree(aroot, c2)
        body = loads((c2 / NATIVE_TERMINAL_FILENAME).read_bytes().decode())
        body["model_digest"] = H
        raw2 = canonical(body) + b"\n"
        (c2 / NATIVE_TERMINAL_FILENAME).write_bytes(raw2)
        forged = {**body, "path": NATIVE_TERMINAL_FILENAME, "bytes": len(raw2),
                  "sha256": hashlib.sha256(raw2).hexdigest()}
        self.assertIs(make_native_terminal_verifier(c2)(forged), False)
        self.assertIs(make_native_terminal_verifier(
            c2, expected_model_digest=term["model_digest"])(forged), False)

        # Mutate exported adapter weight byte -> on-disk artifact hash check fails.
        # Note export dir lives inside aroot/native/export; copytree mirrors relative layout.
        c3 = self.root / "corrupt3"
        shutil.copytree(aroot, c3)
        export_rel = Path(term["export"]).resolve().relative_to(aroot.resolve())
        ap = c3 / export_rel / "adapter_model.safetensors"
        b = bytearray(ap.read_bytes()); b[-1] ^= 0xFF; ap.write_bytes(bytes(b))
        self.assertIs(make_native_terminal_verifier(c3)(term), False)
        # Without verify_export (supervisor chooses file-only check) receipt hash still passes,
        # so default supervisor integration keeps verify_export=True.
        self.assertIs(make_native_terminal_verifier(c3, verify_export=False)(term), True)

    def test_verify_and_recovery_cli_entrypoints(self):
        out, _, built, aroot = self.run_small(root_name="cli-v", run_id="cli-run-1", max_steps=2)
        term = out["native_terminal"]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_ok = df13_main(["native-verify", "--attempt-root", str(aroot),
                               "--run-id", "cli-run-1", "--plan-id", term["plan_id"]])
            rc_bad = df13_main(["native-verify", "--attempt-root", str(aroot),
                                "--run-id", "wrong-run"])
            rc_rec = df13_main(["native-recovery", "--attempt-root", str(aroot),
                                "--plan-id", term["plan_id"]])
        self.assertEqual(rc_ok, 0)
        self.assertEqual(rc_bad, 1)
        self.assertEqual(rc_rec, 0)
        lines = [json.loads(l) for l in buf.getvalue().splitlines() if l.startswith("{")]
        self.assertEqual(lines[0]["valid"], True)
        self.assertEqual(lines[1]["valid"], False)
        self.assertEqual(lines[2]["state"], "COMPLETE")
        self.assertEqual(lines[2]["action"], "NONE_ALREADY_COMPLETE")

        # Missing/nonexistent attempt root via CLI recovery never reports COMPLETE.
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc_new = df13_main(["native-recovery", "--attempt-root", str(self.root / "does-not-exist")])
        self.assertEqual(rc_new, 0)
        self.assertEqual(json.loads(buf2.getvalue().strip())["state"], "NOT_STARTED")

    def test_state_store_record_worker_exit_completes_only_verified_terminal(self):
        s = StateStore(self.root / "state.db")
        proj = s.create_project("r45-t03b", "translation")
        rs = RunSpec.create(proj["id"], NS, H, {"student": H}, {"train": "t03b-native"},
                            {"max_steps": 3})
        s.save_plan(rs, executable=True)

        # Happy path: worker exit 0 + native terminal receipt on disk verified -> COMPLETE.
        r1 = s.start(rs.identity, "req-good")
        rid, g = r1["id"], s.claim(r1["id"], "w1", ttl=60)
        out, spec, _, aroot = self.run_small(root_name="a1", run_id=rid, plan_id=rs.identity)
        row = record_native_worker_exit(s, rid, "w1", g, 0, root=aroot, expected_plan_id=rs.identity)
        self.assertEqual(row["state"], "COMPLETE", row["detail"])
        self.assertIsNone(row["owner"])
        self.assertIsNone(row["expires"])
        self.assertFalse(s.busy())
        self.assertEqual(StateStore(self.root / "state.db").run(rid)["state"], "COMPLETE")

        # exit 0 with MISSING native terminal receipt -> INTERRUPTED.
        r2 = s.start(rs.identity, "req-missing")
        g2 = s.claim(r2["id"], "w2", ttl=60)
        empty_root = self.root / "empty-attempt"
        empty_root.mkdir()
        row2 = record_native_worker_exit(s, r2["id"], "w2", g2, 0, root=empty_root,
                                         expected_plan_id=rs.identity)
        self.assertEqual(row2["state"], "INTERRUPTED")

        # exit 0 with partial/failed receipt (status PAUSED/FAILED or nonzero internal exit) -> INTERRUPTED.
        for name, stop_at, code in (("partial", 1, 0), ("partial-nonzero", 1, EXIT_PARTIAL)):
            r = s.start(rs.identity, "req-" + name)
            g = s.claim(r["id"], "w", ttl=60)
            o, _, _, ar = self.run_small(root_name=name, run_id=r["id"], plan_id=rs.identity,
                                         max_steps=3, stop_at=stop_at)
            self.assertEqual(o["native_terminal"]["status"], "PAUSED")
            self.assertNotEqual(o["native_terminal"]["exit_code"], 0)
            rowx = record_native_worker_exit(s, r["id"], "w", g, code, root=ar,
                                             expected_plan_id=rs.identity)
            self.assertEqual(rowx["state"], "INTERRUPTED")

        # Wrong plan_id in receipt or expected_plan_id mismatch -> INTERRUPTED.
        r3 = s.start(rs.identity, "req-drift")
        g3 = s.claim(r3["id"], "w3", ttl=60)
        o3, _, _, ar3 = self.run_small(root_name="drift", run_id=r3["id"],
                                       plan_id="e" * 64, max_steps=3)
        row3 = record_native_worker_exit(s, r3["id"], "w3", g3, 0, root=ar3,
                                         expected_plan_id=rs.identity)
        self.assertEqual(row3["state"], "INTERRUPTED")

        # Tampered adapter file on disk makes server verify_artifact fail -> INTERRUPTED.
        r4 = s.start(rs.identity, "req-artifact-tamper")
        g4 = s.claim(r4["id"], "w4", ttl=60)
        o4, _, _, ar4 = self.run_small(root_name="tamper", run_id=r4["id"], plan_id=rs.identity)
        ap4 = Path(o4["native_terminal"]["export"]) / "adapter_model.safetensors"
        ap4.write_bytes(ap4.read_bytes() + b"corrupt")
        row4 = record_native_worker_exit(s, r4["id"], "w4", g4, 0, root=ar4,
                                         expected_plan_id=rs.identity)
        self.assertEqual(row4["state"], "INTERRUPTED")


class FailureStopTests(NativeTestBase):
    def _run_with_hook(self, callback, *, root_name="fail", max_steps=3, plan_id="6" * 64):
        spec, built = self.make_spec(max_steps=max_steps)
        aroot = self.root / root_name
        out = execute_native_attempt(
            spec, fresh_cpu_base(self.qwen_dir), self.tok, aroot,
            run_id="fail-" + root_name, plan_id=plan_id, render_prompt=render_prompt,
            device="cpu", dtype="float32", student_dir=str(self.qwen_dir),
            base_loader=lambda: fresh_cpu_base(self.qwen_dir), extra_callbacks=[callback])
        return out, spec, aroot

    def test_nonfinite_parameter_and_metric_stop_with_retained_receipts(self):
        class NanWeight(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                for p in kw["model"].parameters():
                    if p.requires_grad:
                        with torch.no_grad():
                            p.view(-1)[0] = float("nan")
                        break
                return control

        out, spec, aroot = self._run_with_hook(NanWeight(), root_name="nan-weight")
        self.assertNotEqual(out["exit_code"], 0)
        self.assertEqual(out["exit_code"], EXIT_NONFINITE)
        term = out["native_terminal"]
        self.assertEqual(term["status"], "FAILED")
        self.assertEqual(term["exit_code"], EXIT_NONFINITE)
        self.assertEqual(term["failure"]["category"], "NONFINITE")
        self.assertFalse(term["finite_reload"])
        self.assertNotEqual(term["reload_status"], "FINITE_REPRODUCED")
        self.assertTrue(term["failure"]["negative_result_retained"])
        self.assertTrue((aroot / NATIVE_FAILURE_FILENAME).is_file())
        self.assertFalse((aroot / "native" / "export").exists())

        class InfMetric(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kw):
                if logs is not None and state.global_step >= 1:
                    logs["grad_norm"] = float("inf")

        out2, _, aroot2 = self._run_with_hook(InfMetric(), root_name="inf-metric")
        self.assertEqual(out2["exit_code"], EXIT_NONFINITE)
        self.assertEqual(out2["native_terminal"]["failure"]["category"], "NONFINITE")
        nf_files = list((aroot2 / "native").rglob("nonfinite-metrics.json"))
        self.assertTrue(nf_files, "nonfinite metrics artifact must be retained")

    def test_oom_stop_exit_code_and_partial_progress_receipt(self):
        class OomAtTwo(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                if state.global_step == 2:
                    raise RuntimeError("CUDA out of memory. Tried to allocate 128.00 MiB")
                return control

        out, spec, aroot = self._run_with_hook(OomAtTwo(), root_name="oom")
        self.assertEqual(out["exit_code"], EXIT_OOM)
        term = out["native_terminal"]
        self.assertEqual(term["status"], "FAILED")
        self.assertEqual(term["exit_code"], EXIT_OOM)
        self.assertEqual(term["failure"]["category"], "OOM")
        self.assertIn("OOM", term["failure"]["code"])
        # Actual completed updates/tokens before the failed third step are reported truthfully:
        # OOM raised at step 2 after 2 optimizer updates completed.
        self.assertEqual(term["updates"], 2)
        sched = planned_accumulation_schedule(
            spec.data.rows, self.tok, max_length=spec.max_length, max_steps=2,
            gradient_accumulation_steps=1, render_prompt=render_prompt)
        self.assertEqual(term["supervised_tokens"], sched["total_supervised_tokens"])
        self.assertIsNone(term["adapter_digest"])
        self.assertTrue((aroot / NATIVE_FAILURE_FILENAME).is_file())

        # torch.cuda.OutOfMemoryError class also classified OOM without CUDA device.
        try:
            oom_cls = torch.cuda.OutOfMemoryError
        except AttributeError:
            oom_cls = None
        if oom_cls is not None:
            class OomCls(TrainerCallback):
                def on_step_end(self, args, state, control, **kw):
                    raise oom_cls("CUDA out of memory")
            out2, _, _ = self._run_with_hook(OomCls(), root_name="oom-cls")
            self.assertEqual(out2["exit_code"], EXIT_OOM)
            self.assertEqual(out2["native_terminal"]["failure"]["category"], "OOM")

    def test_keyboard_interrupt_writes_interrupted_receipt_and_never_completes(self):
        class InterruptAtTwo(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                if state.global_step == 2:
                    raise KeyboardInterrupt()
                return control

        out, spec, aroot = self._run_with_hook(InterruptAtTwo(), root_name="kbd-int")
        self.assertEqual(out["exit_code"], EXIT_INTERRUPTED)
        self.assertEqual(out["status"], "INTERRUPTED")
        term = out["native_terminal"]
        self.assertEqual(term["status"], "INTERRUPTED")
        self.assertEqual(term["exit_code"], EXIT_INTERRUPTED)
        self.assertEqual(term["updates"], 2)
        self.assertGreater(term["supervised_tokens"], 0)
        self.assertFalse(term["finite_reload"])
        self.assertEqual(term["recovery_policy"], RECOVERY_POLICY)

        rec = inspect_df13_recovery(aroot)
        self.assertEqual(rec["action"], "NEW_ATTEMPT_ONLY")
        self.assertFalse(rec["resumable"])
        self.assertNotEqual(rec["state"], "COMPLETE")

        s = StateStore(self.root / "int.db")
        proj = s.create_project("p", "translation")
        rs = RunSpec.create(proj["id"], NS, H, {"student": H}, {"a": "b"}, {"max_steps": 3})
        s.save_plan(rs, executable=True)
        r = s.start(rs.identity, "int-key")
        g = s.claim(r["id"], "w", ttl=60)
        # Even a buggy supervisor passing exit 0 with an INTERRUPTED receipt cannot complete.
        row = record_native_worker_exit(s, r["id"], "w", g, 0, root=aroot,
                                        expected_plan_id=rs.identity)
        self.assertEqual(row["state"], "INTERRUPTED")

    def test_verify_native_reload_artifact_nonfinite_and_logit_mismatch(self):
        from peft import PeftModel
        spec, _ = self.make_spec(max_steps=2)
        out = execute_native_attempt(
            spec, fresh_cpu_base(self.qwen_dir), self.tok, self.root / "good-reload-src",
            run_id="r", plan_id="1" * 64, render_prompt=render_prompt, device="cpu",
            dtype="float32", student_dir=str(self.qwen_dir),
            base_loader=lambda: fresh_cpu_base(self.qwen_dir))
        self.assertEqual(out["exit_code"], 0)
        term = out["native_terminal"]
        export = term["export"]
        prompt = render_prompt(spec.data.rows[0])
        ref_base = fresh_cpu_base(self.qwen_dir)
        attached = PeftModel.from_pretrained(ref_base, export, is_trainable=False).eval()
        probe_in = self.tok(prompt, return_tensors="pt", add_special_tokens=False)
        with torch.inference_mode():
            ref_logits = attached(**probe_in).logits.float().cpu()
        del attached, ref_base

        # Correct fresh base reproduces logits.
        rec, ev = verify_native_reload(
            spec, fresh_cpu_base(self.qwen_dir), self.tok, export,
            term["artifact_digest"], prompt, reference_logits=ref_logits, tolerance=1e-4,
            device="cpu")
        self.assertTrue(ev["finite"])
        self.assertTrue(ev["reproduced"])
        self.assertEqual(rec.artifact_digest, term["artifact_digest"])

        # Wrong expected artifact digest.
        with self.assertRaises(NativeAttemptError) as ctx:
            verify_native_reload(spec, fresh_cpu_base(self.qwen_dir), self.tok, export,
                                 "0" * 64, prompt, reference_logits=ref_logits, device="cpu")
        self.assertEqual(ctx.exception.code, "RELOAD_ARTIFACT_MISMATCH")

        # Wrong base weights -> logits diverge -> RELOAD_MISMATCH.
        bad_base = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=self.tok.vocab_size + 8, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            max_position_embeddings=256, pad_token_id=1, eos_token_id=self.tok.eos_token_id,
            use_cache=False, tie_word_embeddings=False)).to(torch.float32).eval()
        with self.assertRaises(NativeAttemptError) as ctx:
            verify_native_reload(spec, bad_base, self.tok, export,
                                 term["artifact_digest"], prompt, reference_logits=ref_logits,
                                 tolerance=1e-4, device="cpu")
        self.assertEqual(ctx.exception.category, "RELOAD_MISMATCH")
        self.assertIn(ctx.exception.code, ("RELOAD_LOGIT_MISMATCH", "RELOAD_ARTIFACT_MISMATCH"))

        # Nonfinite reload logits on fresh base (output head row -> NaN logits).
        nf_base = fresh_cpu_base(self.qwen_dir)
        with torch.no_grad():
            nf_base.get_output_embeddings().weight.view(-1)[0] = float("nan")
        with self.assertRaises(NativeAttemptError) as ctx:
            verify_native_reload(spec, nf_base, self.tok, export,
                                 term["artifact_digest"], prompt, reference_logits=ref_logits,
                                 device="cpu")
        self.assertEqual(ctx.exception.code, "RELOAD_NONFINITE")

    def test_reload_mismatch_end_to_end_stops_attempt_and_state_store(self):
        # Fresh base loader returns a DIFFERENT seed model -> real reload diverges from trained model.
        def wrong_base():
            cfg = Qwen3Config(vocab_size=self.tok.vocab_size + 8, hidden_size=32, intermediate_size=64,
                              num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                              head_dim=8, max_position_embeddings=256, pad_token_id=1,
                              eos_token_id=self.tok.eos_token_id, use_cache=False,
                              tie_word_embeddings=False)
            torch.manual_seed(999)
            m = Qwen3ForCausalLM(cfg).to(torch.float32).eval()
            m.config.use_cache = False
            return m

        spec2, _ = self.make_spec(max_steps=3)
        out2 = execute_native_attempt(
            spec2, fresh_cpu_base(self.qwen_dir), self.tok, self.root / "reload-mm2",
            run_id="reload-mm", plan_id="2" * 64, render_prompt=render_prompt, device="cpu",
            dtype="float32", student_dir=str(self.qwen_dir), base_loader=wrong_base)
        self.assertEqual(out2["exit_code"], EXIT_RELOAD_MISMATCH, out2.get("failure"))
        term = out2["native_terminal"]
        self.assertEqual(term["status"], "FAILED")
        self.assertEqual(term["failure"]["category"], "RELOAD_MISMATCH")
        self.assertTrue(term["failure"]["partial_artifacts"] is not None)
        self.assertEqual(term["failure"]["stage"], "reload")
        self.assertEqual(term["updates"], 3)
        self.assertFalse(term["finite_reload"])

        # Integration with real StateStore: failure never becomes COMPLETE even if exit 0 passed.
        s = StateStore(self.root / "fail.db")
        proj = s.create_project("p", "translation")
        rs = RunSpec.create(proj["id"], NS, H, {"student": H}, {"a": "b"}, {"max_steps": 3})
        s.save_plan(rs, executable=True)
        r = s.start(rs.identity, "req-fail")
        rid = r["id"]
        # Fresh attempt bound to rs.identity with wrong base loader -> FAILED receipt.
        out3 = execute_native_attempt(
            spec2, fresh_cpu_base(self.qwen_dir), self.tok, self.root / "reload-mm3",
            run_id=rid, plan_id=rs.identity, render_prompt=render_prompt, device="cpu",
            dtype="float32", student_dir=str(self.qwen_dir), base_loader=wrong_base)
        g = s.claim(rid, "w", ttl=60)
        row = record_native_worker_exit(s, rid, "w", g, out3["exit_code"],
                                        root=self.root / "reload-mm3", expected_plan_id=rs.identity)
        self.assertEqual(row["state"], "INTERRUPTED")


class CheckpointAndRecoveryTests(NativeTestBase):
    def test_checkpoint_evidence_seven_positions_and_strict_load(self):
        spec, built = self.make_spec(max_steps=3)
        accum = 2
        aroot = self.root / "ckpt-attempt"
        out = execute_native_attempt(
            spec, fresh_cpu_base(self.qwen_dir), self.tok, aroot, run_id="ckpt-run",
            plan_id=built["plan_id"], render_prompt=render_prompt, device="cpu", dtype="float32",
            gradient_accumulation_steps=accum, student_dir=str(self.qwen_dir),
            base_loader=lambda: fresh_cpu_base(self.qwen_dir))
        self.assertEqual(out["exit_code"], 0, out.get("failure"))
        term = out["native_terminal"]
        cev = term["checkpoint_evidence"]
        self.assertTrue(cev["manifest_digest"])
        ck_dir = Path(cev["directory"])
        manifest = workflow_state.load_checkpoint(ck_dir, expected_plan_id=term["plan_id"])
        self.assertEqual(manifest["step"], 3)
        self.assertEqual(manifest["supervised_tokens"], term["supervised_tokens"])
        comps = manifest["components"]
        for key in workflow_state.CHECKPOINT_COMPONENTS:
            self.assertIn(key, comps)
            self.assertTrue(isinstance(comps[key], dict) and comps[key])

        self.assertEqual(comps["model"]["base_digest"], spec.student.content_digest)
        native_adapter_rel = "native/adapter_model.safetensors"
        self.assertEqual(comps["model"]["adapter_sha256"], manifest["files"][native_adapter_rel])
        self.assertEqual(comps["data"]["manifest_digest"], spec.data.manifest.manifest_digest)
        self.assertEqual(comps["backend"]["backend_digest"], term["backend_digest"])
        self.assertEqual(comps["optimizer"]["provided_by_native_trainer"], True)
        self.assertEqual(comps["optimizer"]["step"], 3)
        self.assertEqual(comps["scheduler"]["provided_by_native_trainer"], True)
        self.assertEqual(comps["scheduler"]["last_epoch"], 3)
        self.assertEqual(comps["rng"]["provided_by_native_trainer"], True)
        self.assertIn("cpu", comps["rng"]["streams"])
        self.assertEqual(comps["sampler"]["consumed_samples"], 3 * accum)
        self.assertEqual(comps["sampler"]["cursor"], (3 * accum) % len(spec.data.rows))
        self.assertEqual(comps["sampler"]["dataset_rows"], len(spec.data.rows))

        # Payload file hashes in manifest match actual native optimizer/adapter payloads.
        for rel, sha in manifest["files"].items():
            self.assertEqual(hashlib.sha256((ck_dir / rel).read_bytes()).hexdigest(), sha)
        # Tampering a checkpoint payload fails load_checkpoint closed.
        victim = next(ck_dir / r for r in manifest["files"] if r.endswith("optimizer.pt"))
        victim.write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            workflow_state.load_checkpoint(ck_dir, expected_plan_id=term["plan_id"])

    def test_zero_start_resume_refused_and_recovery_new_attempt_only(self):
        # Real native checkpoints on disk from a PAUSED stop_at=1 of max_steps=3 run.
        spec, built = self.make_spec(max_steps=3)
        partial_root = self.root / "paused-attempt"
        p_out = execute_native_attempt(
            spec, fresh_cpu_base(self.qwen_dir), self.tok, partial_root, run_id="p1",
            plan_id=built["plan_id"], render_prompt=render_prompt, device="cpu", dtype="float32",
            student_dir=str(self.qwen_dir), base_loader=lambda: fresh_cpu_base(self.qwen_dir),
            stop_at=1)
        self.assertNotEqual(p_out["exit_code"], 0)
        self.assertEqual(p_out["native_terminal"]["status"], "PAUSED")
        self.assertTrue((partial_root / "native" / "checkpoint-1").is_dir())

        # Passing a resume checkpoint to bounded native runner is refused explicitly.
        with self.assertRaises(ValueError):
            from xmodel_ext.adapters.training.native import run_bounded_native
            run_bounded_native(spec, fresh_cpu_base(self.qwen_dir), self.tok,
                               self.root / "never-created", render_prompt=render_prompt,
                               device="cpu", resume_from_checkpoint=str(partial_root / "native" / "checkpoint-1"))
        self.assertFalse((self.root / "never-created").exists())

        rec = inspect_df13_recovery(partial_root, expected_plan_id=built["plan_id"])
        self.assertNotEqual(rec["state"], "COMPLETE")
        self.assertFalse(rec["completed_verified"])
        self.assertFalse(rec["resumable"])
        self.assertEqual(rec["recovery_policy"], RECOVERY_POLICY)
        self.assertTrue(rec["requires_fresh_attempt_root"])
        self.assertEqual(rec["action"], "NEW_ATTEMPT_ONLY")

        # Completed attempt reports COMPLETE verified, never re-run; tampered completion falls back to NEW_ATTEMPT_ONLY.
        spec_c, built_c = self.make_spec(max_steps=2)
        good_root = self.root / "good-attempt"
        execute_native_attempt(
            spec_c, fresh_cpu_base(self.qwen_dir), self.tok, good_root, run_id="g1",
            plan_id=built_c["plan_id"], render_prompt=render_prompt, device="cpu", dtype="float32",
            student_dir=str(self.qwen_dir), base_loader=lambda: fresh_cpu_base(self.qwen_dir))
        rgood = inspect_df13_recovery(good_root, expected_plan_id=built_c["plan_id"])
        self.assertEqual(rgood["state"], "COMPLETE")
        self.assertTrue(rgood["completed_verified"])
        self.assertFalse(rgood["resumable"])
        with self.assertRaises(ValueError):
            assert_fresh_attempt_root(good_root)
        fresh = assert_fresh_attempt_root(self.root / "brand-new-attempt")
        self.assertFalse(fresh.exists())

        bad_copy = self.root / "tampered-complete"
        shutil.copytree(good_root, bad_copy)
        (bad_copy / NATIVE_TERMINAL_FILENAME).write_bytes(b'{"status":"COMPLETE"}')
        rbad = inspect_df13_recovery(bad_copy, expected_plan_id=built_c["plan_id"])
        self.assertFalse(rbad["completed_verified"])
        self.assertNotEqual(rbad["state"], "COMPLETE")
        self.assertEqual(rbad["action"], "NEW_ATTEMPT_ONLY")

        # Real StateStore: INTERRUPTED run refuses resume, fresh request key + fresh attempt root completes once.
        s = StateStore(self.root / "recovery.db")
        proj = s.create_project("rec", "translation")
        rs = RunSpec.create(proj["id"], NS, H, {"student": H}, {"a": "b"}, {"max_steps": 3})
        s.save_plan(rs, executable=True)
        row = s.start(rs.identity, "attempt-1-key")
        rid1 = row["id"]
        g1 = s.claim(rid1, "w1", ttl=60)
        ar1 = self.root / "runs" / rid1 / "attempt-1"
        o1 = execute_native_attempt(
            spec, fresh_cpu_base(self.qwen_dir), self.tok, ar1, run_id=rid1,
            plan_id=rs.identity, render_prompt=render_prompt, device="cpu", dtype="float32",
            student_dir=str(self.qwen_dir), base_loader=lambda: fresh_cpu_base(self.qwen_dir),
            stop_at=1)
        record_native_worker_exit(s, rid1, "w1", g1, o1["exit_code"], root=ar1,
                                  expected_plan_id=rs.identity)
        self.assertEqual(s.run(rid1)["state"], "INTERRUPTED")
        calls = []
        with self.assertRaises(ValueError):
            s.resume(rid1, verify_checkpoint=df13_resume_checkpoint_verifier(calls),
                     expected_plan_id=rs.identity)
        self.assertEqual(s.run(rid1)["state"], "INTERRUPTED")

        key2 = fresh_attempt_request_key("attempt", 2)
        self.assertLessEqual(len(key2), 128)
        row2 = s.start(rs.identity, key2)
        rid2 = row2["id"]
        self.assertNotEqual(rid2, rid1)
        g2 = s.claim(rid2, "w2", ttl=60)
        ar2 = self.root / "runs" / rid2 / "attempt-1"
        self.assertFalse(ar2.exists())
        o2 = execute_native_attempt(
            spec, fresh_cpu_base(self.qwen_dir), self.tok, ar2, run_id=rid2,
            plan_id=rs.identity, render_prompt=render_prompt, device="cpu", dtype="float32",
            student_dir=str(self.qwen_dir), base_loader=lambda: fresh_cpu_base(self.qwen_dir))
        record_native_worker_exit(s, rid2, "w2", g2, o2["exit_code"], root=ar2,
                                  expected_plan_id=rs.identity)
        self.assertEqual(s.run(rid2)["state"], "COMPLETE")
        self.assertEqual(s.run(rid1)["state"], "INTERRUPTED")
        self.assertEqual(o1["native_terminal"]["status"], "PAUSED")


class EnvironmentSnapshotCrosscheckTests(NativeTestBase):
    V100_SNAP = {"name": "Tesla V100S-PCIE-16GB", "capability": [7, 0],
                 "total_memory_bytes": 16 * 1024**3, "free_memory_bytes": 15 * 1024**3,
                 "device_count": 1, "torch_version": "2.10.0", "cuda_version": "12.6"}

    def test_unparseable_required_version_reason_and_fail_closed(self):
        m = df13_cuda.native_dependency_matrix({"trl": "not-a-version"})
        entry = m["packages"]["trl"]
        self.assertEqual(entry["state"], "HOLD")
        self.assertIs(entry["ok"], False)
        self.assertIs(entry["version_ok"], None)
        self.assertIn("NATIVE_DEPENDENCY_VERSION_UNPARSEABLE", entry["reasons"])
        self.assertIn("trl", m["version_unparseable"])
        self.assertNotIn("trl", m["version_mismatches"])  # not mislabelled as TOO_OLD
        self.assertIs(m["all_required_ok"], False)
        # Service preflight also fails closed on unparseable required version.
        from xmodel_ext.workflow.service import evaluate_plan_preflight
        r = evaluate_plan_preflight({"parameters": {"rank": 4, "max_steps": 4}},
                                    model_path=str(self.qwen_dir), dtype="float32",
                                    environment={"cuda": self.V100_SNAP,
                                                 "packages": {"trl": "not-a-version"}})
        self.assertEqual(r["state"], "HOLD")
        self.assertIs(r["training_authorized"], False)
        self.assertIs(r["runnable"], False)

    def test_snapshot_crosscheck_and_run_confirmation_never_relies_on_snapshot(self):
        pkgs = {"torch": "0.0.0-fake", "trl": "not-a-version"}
        env_block, measured = df13_cuda.observe_preflight_environment(
            environment={"cuda": self.V100_SNAP, "packages": pkgs})
        self.assertEqual(env_block["source"], "CALLER_SUPPLIED_SNAPSHOT")
        self.assertIs(env_block["gpu_live_observed"], False)
        cross = env_block["live_crosscheck"]
        self.assertIn("torch", cross["package_mismatches"])
        self.assertIn("trl", cross["package_mismatches"])
        self.assertIs(env_block["run_confirmation_allowed"], False)
        self.assertIn("CALLER_SUPPLIED_SNAPSHOT_NOT_CONFIRMATION_AUTHORITY", env_block["confirmation_blockers"])
        self.assertIn("PACKAGE_VERSION_SNAPSHOT_MISMATCH", env_block["confirmation_blockers"])
        self.assertIs(env_block["training_authorized"], False)

        # Even an exact copy of live package versions inside a device snapshot stays non-confirming.
        import importlib.metadata as md
        good_pkgs = {p: md.version(p) for p in ("torch", "transformers", "trl", "peft",
                                                "accelerate", "datasets", "tokenizers", "safetensors")}
        env2, _ = df13_cuda.observe_preflight_environment(
            environment={"cuda": self.V100_SNAP, "packages": good_pkgs})
        self.assertEqual(env2["live_crosscheck"]["package_mismatches"], [])
        self.assertEqual(env2["source"], "CALLER_SUPPLIED_SNAPSHOT")
        self.assertIs(env2["run_confirmation_allowed"], False)
        self.assertTrue(any("SNAPSHOT" in b for b in env2["confirmation_blockers"]))

    def test_require_live_gpu_admission_rejects_snapshots_without_touching_gpu(self):
        snap_env = {"source": "CALLER_SUPPLIED_SNAPSHOT", "gpu_live_observed": False,
                    "run_confirmation_allowed": False, "live_crosscheck": {"package_mismatches": []},
                    "confirmation_blockers": ["CALLER_SUPPLIED_SNAPSHOT_NOT_CONFIRMATION_AUTHORITY"]}
        with patch.object(df13_cuda, "observe_preflight_environment", return_value=(snap_env, {})), \
             patch.object(df13_cuda, "peek_cuda", side_effect=AssertionError("GPU peeked on snapshot")) as pk:
            with self.assertRaises(ValueError):
                df13_cuda.require_live_gpu_admission("float32")
            self.assertEqual(pk.call_count, 0)

        # Live observation without a real GPU also refuses before cuda_preflight peek.
        no_gpu_env = {"source": "LIVE_OBSERVED", "gpu_live_observed": False,
                      "run_confirmation_allowed": False, "live_crosscheck": {"package_mismatches": []},
                      "confirmation_blockers": ["LIVE_GPU_NOT_OBSERVED"]}
        with patch.object(df13_cuda, "observe_preflight_environment", return_value=(no_gpu_env, {})), \
             patch.object(df13_cuda, "peek_cuda", side_effect=AssertionError("GPU peeked")):
            with self.assertRaises(ValueError):
                df13_cuda.require_live_gpu_admission("float32")

        # Simulated live admission object shape (unit test of gate wiring only, NOT GPU evidence).
        live_env = {"source": "LIVE_OBSERVED", "gpu_live_observed": True, "run_confirmation_allowed": True,
                    "live_crosscheck": {"package_mismatches": []}, "confirmation_blockers": []}
        with patch.object(df13_cuda, "observe_preflight_environment", return_value=(live_env, {})), \
             patch.object(df13_cuda, "peek_cuda", return_value=dict(self.V100_SNAP)):
            adm = df13_cuda.require_live_gpu_admission("float32")
            self.assertEqual(adm["source"], "LIVE_OBSERVED")
            self.assertIs(adm["training_authorized"], False)
            self.assertIs(adm["requires_explicit_approval"], True)

        # execute_native_bounded on CUDA never trusts a caller-supplied admission and
        # refuses implicit runs without approve_gpu before loading any CUDA model.
        built = build_df13(self.qwen_dir, self.pilot_dir, dtype="float32", max_steps=2)
        with patch.object(df13_cuda, "load_base_cuda",
                          side_effect=AssertionError("CUDA model loaded without approval")) as lb:
            with self.assertRaises(ValueError):
                df13_arms.execute_native_bounded(
                    built, "reference", run_id="no-approve", root=self.root / "never-gpu",
                    device="cuda", approve_gpu=False)
            self.assertEqual(lb.call_count, 0)
        self.assertFalse((self.root / "never-gpu").exists())
        # train_cuda_bounded validates route/dtype agreement before touching model or GPU.
        with self.assertRaises(ValueError):
            df13_cuda.train_cuda_bounded(built["specs"]["reference"], None, self.tok,
                                         self.root / "never-cuda-b", student_dir=str(self.qwen_dir),
                                         run_id="x", plan_id="9" * 64, dtype="float16")
        self.assertFalse((self.root / "never-cuda-b").exists())

    def test_nvidia_smi_peek_avoids_caller_cuda_context(self):
        with patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "device_count", return_value=1), \
             patch.object(torch.cuda, "get_device_properties",
                          side_effect=AssertionError("must not create a caller CUDA context")), \
             patch.object(df13_cuda.subprocess, "check_output",
                          return_value="0, GPU-UUID, Tesla V100, 7.0, 16384, 16000\n") as probe, \
             patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-UUID"}):
            got = df13_cuda.peek_cuda()
        self.assertEqual(got["name"], "Tesla V100")
        self.assertEqual(got["capability"], [7, 0])
        self.assertEqual(got["total_memory_bytes"], 16 * 1024**3)
        self.assertEqual(got["free_memory_bytes"], 16000 * 1024**2)
        self.assertEqual(got["device_count"], 1)
        self.assertIn("compute_cap", probe.call_args.args[0][1])

    def test_gpu_slot_only_allows_current_worker_and_rejects_parent_or_external(self):
        from xmodel_ext.contracts.legacy import ContractError
        from xmodel_ext.workflow import gpu_slot
        with patch("xmodel_ext.workflow.df13_cuda.peek_cuda", return_value=dict(self.V100_SNAP)), \
             patch.object(gpu_slot, "pressure"), patch("filelock.FileLock"):
            with patch.object(gpu_slot.subprocess, "check_output", return_value=f"{os.getpid()}\n"):
                with gpu_slot.slot(0) as gpu:
                    self.assertEqual(gpu["capability"], [7, 0])
            for occupied in (os.getppid(), 999999):
                with patch.object(gpu_slot.subprocess, "check_output", return_value=f"{occupied}\n"):
                    with self.assertRaises(ContractError):
                        with gpu_slot.slot(0):
                            pass


class CliDryRunAndWorkerTests(NativeTestBase):
    def common_args(self, student, pilot, out, extra=()):
        return ["--student", str(student), "--pilot", str(pilot), "--out", str(out),
                "--project", "df13", "--max-steps", "3", "--row-budget", "4",
                "--max-length", "64", "--rank", "4", "--no-language-check", *extra]

    def test_cli_native_preflight_and_dry_run_and_gpu_refusal(self):
        with patch("xmodel_ext.workflow.df13_cuda.train_cuda",
                   side_effect=AssertionError("GPU train_cuda called")), \
             patch("xmodel_ext.workflow.df13_cuda.train_cuda_bounded",
                   side_effect=AssertionError("GPU train_cuda_bounded called")):
            pre_out = self.root / "np"
            rc = df13_main(["native-preflight", *self.common_args(self.qwen_dir, self.pilot_dir, pre_out),
                            "--device", "cpu"])
            self.assertEqual(rc, 0)
            doc = json.loads((pre_out / "native_preflight.json").read_text())
            self.assertEqual(doc["state"], "CPU_CONTRACT_VALID")
            self.assertIs(doc["gpu_allocated"], False)
            self.assertIs(doc["independent_eval_read"], False)

            # Unsupported model layout fails CLI preflight with precise reason and exit 2.
            bad_dir = self.root / "bad-student"
            write_student(bad_dir, family="qwen3")
            cfg = json.loads((bad_dir / "config.json").read_text())
            cfg["model_type"] = "hunyuan_v1_moe"
            (bad_dir / "config.json").write_text(json.dumps(cfg))
            bad_out = self.root / "np-bad"
            rc_bad = df13_main(["native-preflight", *self.common_args(bad_dir, self.pilot_dir, bad_out)])
            self.assertNotEqual(rc_bad, 0)
            doc_bad = json.loads((bad_out / "native_preflight.json").read_text())
            self.assertEqual(doc_bad["state"], "HOLD")
            self.assertTrue(doc_bad["target_layout"]["unsupported_reason"])
            self.assertTrue(doc_bad["reasons"])

            # Dry-run does not train or allocate GPU.
            dry_out = self.root / "nd"
            rc_dry = df13_main(["native-run", *self.common_args(self.hunyuan_dir, self.pilot_dir, dry_out),
                                "--device", "cuda", "--dry-run", "--gradient-accumulation-steps", "2"])
            self.assertEqual(rc_dry, 0)
            dry = json.loads((dry_out / "native_dry_run.json").read_text())
            self.assertEqual(dry["state"], "DRY_RUN_NO_GPU")
            self.assertIs(dry["gpu_allocated"], False)
            self.assertEqual(dry["recovery_policy"], "NEW_ATTEMPT_ONLY")
            self.assertTrue(dry["label_mask_regression"]["passed"])
            self.assertEqual(dry["planned_accumulation"]["gradient_accumulation_steps"], 2)
            self.assertFalse((dry_out / "native").exists())

            # Implicit GPU without --approve-gpu refuses before creating output dir.
            refuse_out = self.root / "nref"
            with self.assertRaises(SystemExit):
                df13_main(["native-run", *self.common_args(self.qwen_dir, self.pilot_dir, refuse_out),
                           "--device", "cuda"])
            self.assertFalse(refuse_out.exists())

    def test_real_subprocess_native_worker_exit_completes_state_store(self):
        s = StateStore(self.root / "sub.db")
        proj = s.create_project("sub", "translation")
        rs = RunSpec.create(proj["id"], NS, H, {"student": H}, {"a": "b"}, {"max_steps": 2})
        s.save_plan(rs, executable=True)
        row = s.start(rs.identity, "sub-req-1")
        rid = row["id"]
        g = s.claim(rid, "supervised-worker-owner", ttl=120)
        attempt_root = self.root / "sub-attempt"
        src_dir = str(Path(df13_arms.__file__).resolve().parents[2])
        cmd = [sys.executable, "-I", "-B", "-c",
               "import sys; sys.path.insert(0, " + repr(src_dir) + "); "
               "from xmodel_ext.workflow.df13_arms import main; "
               "raise SystemExit(main(sys.argv[1:]))",
               "native-run", *self.common_args(self.qwen_dir, self.pilot_dir, attempt_root),
               "--max-steps", "2", "--dtype", "float32", "--device", "cpu",
               "--run-id", rid, "--plan-id", rs.identity]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr[-2000:] + proc.stdout[-2000:])
        exited = record_native_worker_exit(s, rid, "supervised-worker-owner", g, proc.returncode,
                                           root=attempt_root, expected_plan_id=rs.identity)
        self.assertEqual(exited["state"], "COMPLETE")
        self.assertEqual(s.run(rid)["state"], "COMPLETE")


if __name__ == "__main__":
    unittest.main()
