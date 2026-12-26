"""R6 06C Native HF LoRA/QLoRA + J warm-start / exact-resume CPU and offline tests.

Uses real tiny Llama safetensors weights, real fast BPE tokenizers with a live chat
template, real PEFT LoRA modules and real AdamW optimizer steps on CPU FP32.
Every CPU run is labelled ``CPU_FIXTURE`` and never claims FP16/NF4/V100 evidence.
Only external device admission / nvidia-smi outputs are simulated where a GPU is
unrelated to the mathematical boundary under test; weights, gradients, masks,
optimizer/scheduler/RNG/cursor states and snapshots are real.
"""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from xmodel_ext.adapters.training import native_hf as nh
from xmodel_ext.contracts import canonical, digest, loads
from xmodel_ext.contracts.studio import StartRef, compile_effective_config

PID = "proj-06c-test"
CHAT_TEMPLATE = (
    "{% for m in messages %}{{ '[S]' + m.role + ':' + m.content }}"
    "{% if m.role == 'assistant' %}{{ eos_token }}{{ '<POST_EOS_END>' }}{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}{{ '[S]assistant:' }}{% endif %}"
)


def _make_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    corpus = []
    for i in range(120):
        corpus.append(f"source phrase number {i} extra word {i % 7} zh token\n")
        corpus.append(f"target phrase translation {i} other word {i % 5} my token\n")
    raw = Tokenizer(models.BPE(unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=350, special_tokens=["<unk>", "<pad>", "<eos>", "<POST_EOS_END>"]))
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="<unk>", pad_token="<pad>",
        eos_token="<eos>", bos_token="<unk>")
    tok.chat_template = CHAT_TEMPLATE
    tok.model_max_length = 512
    return tok


def _write_tiny_base(root, tok, *, seed=123, layers=1):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cfg = LlamaConfig(
        vocab_size=tok.vocab_size + 16, hidden_size=24, intermediate_size=48,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512, pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id, tie_word_embeddings=False)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg)
    model.save_pretrained(str(root), safe_serialization=True)
    tok.save_pretrained(str(root))
    return root


def _fit_rows(n=8):
    rows = []
    for j in range(n):
        rows.append(dict(
            id=f"z{j}", role="FIT", direction="zh-my", group=f"fam-{j % 3}", origin="fixture",
            source=f"中文源句 {j} 额外词 {j % 3}", target=f"译文甲 {j} alpha beta"))
        rows.append(dict(
            id=f"m{j}", role="FIT", direction="my-zh", group=f"fam-{j % 3}", origin="fixture",
            source=f"myanmar source sentence {j} gamma delta", target=f"中文目标句 {j} 一 二"))
    return rows


def _compile_eff(*, max_steps=6, rank=8, alpha=16, targets="all", seed=0, lr=1e-3,
                 accum=4, warmup=1, end_lr=1e-4, weights=None, clip=1.0, profile="1.8b",
                 extra=None):
    rec = {
        "profile": profile, "rank": rank, "alpha": alpha, "targets": targets,
        "max_steps": max_steps, "learning_rate": lr, "gradient_accumulation_steps": accum,
        "max_length": 256, "seed": seed, "max_grad_norm": clip, "warmup_steps": warmup,
    }
    if profile == "7b":
        rec["load_quantization"] = "nf4"
    if end_lr is not None:
        rec["end_lr"] = end_lr
    if weights is not None:
        rec["loss_weights"] = weights
    if extra:
        rec.update(extra)
    return compile_effective_config(rec, "V100", backend="hymt_hf", project_id=PID)


def _load_safetensors_map(adapter_dir):
    from safetensors.torch import load_file
    return load_file(str(Path(adapter_dir) / "adapter_model.safetensors"), device="cpu")


class NativeHFOfflineGateTests(unittest.TestCase):
    def test_import_does_not_load_torch_or_cuda(self):
        code = (
            "import sys;"
            "sys.path.insert(0, r'" + str(Path(__file__).resolve().parents[3] / "src") + "');"
            "import xmodel_ext.adapters.training.native_hf;"
            "import xmodel_ext.workflow.hymt;"
            "import xmodel_ext.workflow.df13_cuda;"
            "assert 'torch' not in sys.modules, 'torch imported at module import';"
            "assert 'transformers' not in sys.modules, 'transformers imported at module import';"
            "print('CLEAN_IMPORT_OK')"
        )
        proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                              timeout=60, shell=False)
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
        self.assertIn("CLEAN_IMPORT_OK", proc.stdout)

    def test_sentence_loss_sentence_normalization_and_eos_mask(self):
        import torch
        # Two sentences: row0 has 1 supervised token, row1 has 3 supervised tokens.
        torch.manual_seed(7)
        logits = torch.randn(2, 6, 11, dtype=torch.float32)
        labels = torch.tensor([
            [-100, -100, 5, -100, -100, -100],
            [-100, -100, 4, 6, 8, -100],
        ])
        got = nh.sentence_loss(logits, labels)
        lsm = torch.log_softmax(logits[:, :-1, :], dim=-1)
        ce0 = -lsm[0, 1, labels[0, 2]]  # label index 2 predicted by logit position 1
        ce1 = torch.stack([-lsm[1, j - 1, labels[1, j]] for j in (2, 3, 4)]).mean()
        expected = (ce0 + ce1) / 2.0
        self.assertAlmostEqual(float(got.item()), float(expected.item()), places=5)
        # Changing logits at masked positions (k=0 -> labels[1]=-100, k=2,3,4 -> labels[3..5]=-100) never changes loss.
        logits2 = logits.clone()
        logits2[0, [0, 2, 3, 4], :] = 999.0
        self.assertTrue(torch.equal(got, nh.sentence_loss(logits2, labels)))

    def test_warmup_cosine_schedule_exact_values_and_r402_parity(self):
        # R41: peak 1e-5, warmup 40, end 1e-6, cosine over 800 steps.
        lrs = [nh.lr_at(i, 800, 40, 1e-5, 1e-6, "cosine") for i in range(800)]
        self.assertAlmostEqual(lrs[0], 1e-5 / 40.0, places=12)
        self.assertAlmostEqual(lrs[39], 1e-5, places=12)
        self.assertAlmostEqual(lrs[40], 1e-5, places=12)
        self.assertAlmostEqual(lrs[-1], 1e-6, places=12)
        self.assertTrue(all(lrs[i] >= lrs[i + 1] - 1e-18 for i in range(39, 799)))
        # R40.2 rate(step, steps, 0.05, peak) parity: warm=round(steps*0.05), end=0.1*peak.
        for idx in (0, 119, 120, 240, 3199):
            s = idx
            steps, warm, peak = 3200, 160, 5e-5
            r40 = (peak * (s + 1) / warm if s < warm else
                   peak * (0.1 + 0.9 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm - 1))) / 2))
            self.assertAlmostEqual(nh.lr_at(s, steps, warm, peak, 5e-6, "cosine"), r40, places=15)

    def test_peek_cuda_uses_nvidia_smi_without_caller_cuda_context(self):
        import torch
        from xmodel_ext.workflow import df13_cuda
        fake_csv = "0, GPU-aaa, Tesla V100, 7.0, 16384, 16000\n1, GPU-bbb, Tesla V100, 7.0, 16384, 15900\n"
        fake_proc = SimpleNamespace(stdout=fake_csv, returncode=0)
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=1), \
                patch.object(torch.cuda, "get_device_properties",
                             side_effect=AssertionError("CUDA context property query forbidden")), \
                patch.object(torch.cuda, "mem_get_info",
                             side_effect=AssertionError("CUDA context mem_get_info forbidden")), \
                patch("subprocess.run", return_value=fake_proc), \
                patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
            info = df13_cuda.peek_cuda()
        self.assertEqual(info["uuid"], "GPU-bbb")
        self.assertEqual(info["name"], "Tesla V100")
        self.assertEqual(info["device_count"], 1)
        self.assertEqual(info["capability"], [7, 0])
        self.assertEqual(info["free_memory_bytes"], 15900 * 1024 ** 2)

    def test_native_hf_gpu_admission_queue_idle_memory_and_nf4_gates(self):
        from xmodel_ext.workflow import df13_cuda
        live = {
            "source": "LIVE_OBSERVED", "run_confirmation_allowed": True,
            "cuda_preflight": {"device": {"capability": [7, 0], "free_memory_bytes": 15 * 1024 ** 3,
                                          "uuid": "GPU-x"}},
        }
        adm = df13_cuda.native_hf_gpu_admission(
            "float16", minimum_free_bytes=8 * 1024 ** 3,
            queue_idle_probe=lambda: {"idle": True, "source": "read-only-queue-status"},
            live_admission_fn=lambda dtype: dict(live))
        self.assertFalse(adm["training_authorized"])
        self.assertTrue(adm["queue_observation_read_only"])
        self.assertTrue(adm["queue_idle"]["idle"])

        with self.assertRaisesRegex(ValueError, "GPU_QUEUE_NOT_IDLE"):
            df13_cuda.native_hf_gpu_admission(
                "float16", minimum_free_bytes=8 * 1024 ** 3,
                queue_idle_probe=lambda: {"idle": False},
                live_admission_fn=lambda dtype: dict(live))
        with self.assertRaisesRegex(ValueError, "GPU_BUSY"):
            df13_cuda.native_hf_gpu_admission(
                "float16", minimum_free_bytes=16 * 1024 ** 3,
                live_admission_fn=lambda dtype: dict(live))
        with self.assertRaisesRegex(ValueError, "LIVE_OBSERVED"):
            df13_cuda.native_hf_gpu_admission(
                "float16",
                live_admission_fn=lambda dtype: {"source": "CALLER_SUPPLIED_SNAPSHOT",
                                                 "run_confirmation_allowed": False})
        with patch("importlib.util.find_spec", return_value=None):
            with self.assertRaisesRegex(ValueError, "BITSANDBYTES_NOT_INSTALLED"):
                df13_cuda.native_hf_gpu_admission(
                    "float16", nf4=True, live_admission_fn=lambda dtype: dict(live))

    def test_cuda_training_refuses_without_approval_service_or_admission_before_gpu(self):
        eff = _compile_eff(max_steps=2)
        rows = _fit_rows(4)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out1 = tmp / "never-1"
            loader_spy = unittest.mock.Mock(side_effect=AssertionError("model must not load"))
            with self.assertRaisesRegex(ValueError, "EXPLICIT_GPU_APPROVAL_REQUIRED"):
                nh.train_native_hf(eff, None, model_dir=str(tmp), fit_rows=rows,
                                   output_dir=str(out1), approve_gpu=False, base_loader=loader_spy)
            self.assertFalse(out1.exists())
            self.assertEqual(loader_spy.call_count, 0)

            out2 = tmp / "never-2"
            with self.assertRaisesRegex(ValueError, "SERVICE_REQUIRED"):
                nh.train_native_hf(eff, None, model_dir=str(tmp), fit_rows=rows,
                                   output_dir=str(out2), approve_gpu=True)
            self.assertFalse(out2.exists())

            # With a minimal approved service, raw fit_rows still refuse on CUDA before admission.
            from xmodel_ext.workflow import ApplicationService
            svc = ApplicationService(tmp / "ws", approved_roots=[tmp])
            mdir = tmp / "m"
            mdir.mkdir()
            (mdir / "config.json").write_text("{}", encoding="utf-8")
            out3 = tmp / "never-3"
            with self.assertRaisesRegex(ValueError, "FIT_ROWS_REQUIRE_ADMISSION"):
                nh.train_native_hf(eff, None, model_dir=str(mdir), fit_rows=rows,
                                   output_dir=str(out3), approve_gpu=True, service=svc)
            self.assertFalse(out3.exists())
            svc.close()

    def test_nf4_cpu_loader_refused_and_profile_size_window_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok = _make_tokenizer()
            mdir = _write_tiny_base(Path(tmp) / "m", tok)
            with self.assertRaisesRegex(ValueError, "NF4 requires CUDA"):
                nh.load_native_hf_base(str(mdir), dtype="float16", load_quantization="nf4", device="cpu")
            with self.assertRaisesRegex(ValueError, "wrong model size for profile"):
                nh.load_native_hf_base(str(mdir), dtype="float16", load_quantization="none",
                                       device="cpu", profile="1.8b", check_profile_size=True)


class NativeHFEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        hf_logging.disable_progress_bar()
        cls._cls_tmp = tempfile.TemporaryDirectory(prefix="nh-cls-")
        cls.root_cls = Path(cls._cls_tmp.name)
        cls.tok = _make_tokenizer()
        cls.base_a = _write_tiny_base(cls.root_cls / "base_a", cls.tok, seed=123)
        cls.base_b = _write_tiny_base(cls.root_cls / "base_b", cls.tok, seed=999)
        cls.fit = _fit_rows(8)
        # Shared read-only J adapter trained 4 steps from base_a (J global_step = 4).
        eff_j = _compile_eff(max_steps=4, lr=2e-3, warmup=1)
        cls.j_out = cls.root_cls / "j_run"
        cls.j_receipt, cls.j_adapter = nh.train_native_hf(
            eff_j, None, model_dir=str(cls.base_a), fit_rows=cls.fit,
            output_dir=str(cls.j_out), allow_cpu_fixture=True)
        cls.j_digest_before = cls.j_adapter.artifact_digest

    @classmethod
    def tearDownClass(cls):
        cls._cls_tmp.cleanup()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="nh-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _warm_sr(self, **overrides):
        kw = dict(project_id=PID, label="J", step=self.j_receipt.global_step,
                  content_digest=self.j_receipt.artifact_digest,
                  base_digest=self.j_receipt.base_digest,
                  tokenizer_digest=self.j_receipt.tokenizer_digest,
                  adapter=nh.ADAPTER_MODE_WARM, kind="checkpoint")
        kw.update(overrides)
        return StartRef(**kw)

    def test_seven_projections_all_trainable_and_fp32_adapter_tensors(self):
        import torch
        eff = _compile_eff(max_steps=3, lr=2e-3)
        r, a = nh.train_native_hf(
            eff, None, model_dir=str(self.base_a), fit_rows=self.fit,
            output_dir=str(self.root / "out"), allow_cpu_fixture=True)
        self.assertEqual(a.projections, nh.SEVEN_PROJECTIONS)
        self.assertEqual(sorted(a.target_modules), sorted(nh.SEVEN_PROJECTIONS))
        tensors = _load_safetensors_map(a.path)
        self.assertEqual(len(tensors), 14)  # 1 layer x 7 projections x (lora_A + lora_B)
        self.assertTrue(all(t.dtype == torch.float32 for t in tensors.values()))
        for suffix in nh.SEVEN_PROJECTIONS:
            b_tensors = [v for k, v in tensors.items() if f".{suffix}.lora_B." in k]
            self.assertTrue(b_tensors, suffix)
            self.assertTrue(any(int(v.count_nonzero().item()) > 0 for v in b_tensors),
                            f"{suffix} lora_B did not update")
        self.assertTrue(a.verify())
        self.assertIsNone(r.peak_allocated_bytes)
        self.assertEqual(r.evidence_scope, "CPU_FIXTURE")
        self.assertEqual(r.precision_evidence, "CPU_FP32_ONLY_NOT_FP16_OR_NF4")
        self.assertEqual(r.seed, 0)
        self.assertFalse(r.training_authorized)
        self.assertFalse(r.runnable)
        self.assertTrue(r.base_unchanged)
        self.assertEqual(r.consumption["unconsumed_due_to_fixture_precision_override"], ["dtype"])
        self.assertTrue(r.consumption["verified_parameters"]["learning_rate"] == eff.parameters["learning_rate"])
        nt = nh.load_and_verify_native_hf_terminal(self.root / "out", require_complete=True)
        self.assertEqual(nt["receipt_digest"], r.digest)
        # Tuple unpacking contract.
        self.assertIsInstance(a, nh.Adapter)

    def test_attention_vs_all_targets_and_exact_supervised_token_accounting(self):
        eff = _compile_eff(max_steps=2, accum=4, targets="attention")
        sampler = nh.DirectionalSampler(self.fit, seed=0, per_direction_per_step=2,
                                        dataset_digest=digest(self.fit))
        from xmodel_ext.workflow.hymt import encode
        encoded = [encode(self.tok, r, 256, True) for r in self.fit]
        sup_per_row = [sum(1 for x in labels[1:] if x != -100) for _, labels in encoded]
        expected_tokens = 0
        for _step in range(2):
            b = sampler.next_batch()
            expected_tokens += sum(sup_per_row[i] for i in b)
        # Build labels: every supervised position is target token including final EOS, excluding post-EOS token.
        for ids, labels in encoded:
            self.assertEqual(ids[-1], self.tok.eos_token_id)
            self.assertEqual(labels[-1], self.tok.eos_token_id)
            self.assertEqual(labels.count(self.tok.eos_token_id), 1)
            self.assertNotIn(self.tok.get_vocab()["<POST_EOS_END>"], ids)

        r, a = nh.train_native_hf(
            eff, None, model_dir=str(self.base_a), fit_rows=self.fit,
            output_dir=str(self.root / "attn"), allow_cpu_fixture=True)
        self.assertEqual(len(r.projections), 4)
        self.assertNotIn("gate_proj", r.projections)
        self.assertEqual(r.actual_tokens, expected_tokens)
        self.assertEqual(r.sampler["draws_this_segment"], 2 * 2 * 2)  # 2 steps * 4 draws/step

    def test_direction_weights_and_sentence_loss_in_loop_match_manual_formula(self):
        import torch
        params_raw = dict(
            profile="1.8b", rank=4, alpha=8, learning_rate=1e-3, max_steps=1,
            gradient_accumulation_steps=4, max_length=256, seed=3, targets="all",
            target_modules=None, dtype="float16", load_quantization="none",
            loss_weights={"zh-my": 0.75, "my-zh": 0.25}, micro_batch_size=1)
        p = nh.normalize_legacy_params(params_raw, "1.8b")
        encoded = [nh.encode_translation(self.tok, r, 256, True) for r in self.fit]

        def build_model():
            torch.manual_seed(11)
            base = nh.load_native_hf_base(str(self.base_a), dtype="float32",
                                          load_quantization="none", device="cpu",
                                          check_profile_size=False)
            from peft import LoraConfig, get_peft_model
            lcfg = LoraConfig(task_type="CAUSAL_LM", r=p["rank"], lora_alpha=p["alpha"],
                              lora_dropout=0.0, target_modules=list(p["target_modules"]), bias="none")
            return get_peft_model(base, lcfg)

        def run_one(weights):
            p_run = dict(p, loss_weights=weights)
            m = build_model()
            m.train()
            opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad],
                                    lr=1e-4, weight_decay=0.0, foreach=False)
            sch = nh.make_lr_scheduler(opt, p_run, 1)
            sampler = nh.DirectionalSampler(self.fit, seed=3, per_direction_per_step=2)
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            out = nh.run_native_hf_steps(
                m, opt, sch, scaler, sampler, p_run, encoded, self.fit, start_step=0, target_step=1,
                device_type="cpu", dtype_actual="float32")
            return m, out

        m75, out75 = run_one({"zh-my": 0.75, "my-zh": 0.25})
        m25, out25 = run_one({"zh-my": 0.25, "my-zh": 0.75})
        # Run manual weighted loss on exact sampler batches of identical model init:
        manual = {}
        for label, wmap in (("a", {"zh-my": 0.75, "my-zh": 0.25}), ("b", {"zh-my": 0.25, "my-zh": 0.75})):
            torch.manual_seed(11)
            base = nh.load_native_hf_base(str(self.base_a), dtype="float32",
                                          load_quantization="none", device="cpu",
                                          check_profile_size=False)
            from peft import LoraConfig, get_peft_model
            lcfg = LoraConfig(task_type="CAUSAL_LM", r=p["rank"], lora_alpha=p["alpha"],
                              lora_dropout=0.0, target_modules=list(p["target_modules"]), bias="none")
            m = get_peft_model(base, lcfg)
            m.train()
            sampler = nh.DirectionalSampler(self.fit, seed=3, per_direction_per_step=2)
            batch = sampler.next_batch()
            loss_val = 0.0
            for d in nh.DIRECTION_ORDER:
                group = [i for i in batch if self.fit[i]["direction"] == d]
                for i in group:  # micro_batch_size=1 -> parts are singletons of group
                    ids, labs = encoded[i]
                    ti = torch.tensor([ids], dtype=torch.long)
                    tl = torch.tensor([labs], dtype=torch.long)
                    logits = m(input_ids=ti, attention_mask=torch.ones_like(ti), use_cache=False).logits
                    loss_val += float(nh.sentence_loss(logits, tl).item()) * (wmap[d] * 1.0 / len(group))
            manual[label] = loss_val
        self.assertAlmostEqual(out75["loss_history"][0]["loss"], manual["a"], places=5)
        self.assertAlmostEqual(out25["loss_history"][0]["loss"], manual["b"], places=5)
        self.assertGreater(abs(out75["loss_history"][0]["loss"] - out25["loss_history"][0]["loss"]), 1e-4)
        from peft import get_peft_model_state_dict
        sd75 = get_peft_model_state_dict(m75)
        sd25 = get_peft_model_state_dict(m25)
        self.assertTrue(any(not torch.equal(sd75[k], sd25[k]) for k in sd75))

    def test_eos_early_eos_wrong_suffix_and_overlength_rejected_pre_start(self):
        eff = _compile_eff(max_steps=2)
        from xmodel_ext.workflow.hymt import encode
        row = dict(self.fit[0])
        ids, labels = encode(self.tok, row, 256, True)
        self.assertEqual(ids[-1], self.tok.eos_token_id)
        self.assertEqual(len(ids), len(labels))

        # Early EOS inside target text token sequence: craft tokenizer/row with embedded EOS token id.
        eos_str = self.tok.eos_token
        bad_row = dict(row, target=f"{row['target'][:2]}{eos_str}{row['target'][2:]}")
        out = self.root / "early-eos"
        with self.assertRaisesRegex(ValueError, "early EOS|empty target|suffix"):
            nh.train_native_hf(eff, None, model_dir=str(self.base_a),
                               fit_rows=[bad_row] + self.fit[1:], output_dir=str(out),
                               allow_cpu_fixture=True)
        self.assertFalse(out.exists())

        # Sequence too long limit via max_length explicit small.
        eff_short = compile_effective_config(
            {"profile": "1.8b", "rank": 8, "max_steps": 2, "max_length": 32}, "V100",
            backend="hymt_hf", project_id=PID)
        out2 = self.root / "too-long"
        with self.assertRaises(ValueError):
            nh.train_native_hf(eff_short, None, model_dir=str(self.base_a), fit_rows=self.fit,
                               output_dir=str(out2), allow_cpu_fixture=True)
        self.assertFalse(out2.exists())

    def test_warm_start_resets_optimizer_cursor_and_preserves_j_source(self):
        eff = _compile_eff(max_steps=4, lr=1e-3)
        sr = self._warm_sr()
        r, a = nh.train_native_hf(
            eff, sr, model_dir=str(self.base_a), adapter_dir=self.j_adapter.path,
            fit_rows=self.fit, output_dir=str(self.root / "warm"), allow_cpu_fixture=True)
        self.assertTrue(r.optimizer_reset)
        self.assertEqual(r.restored_components, ["model"])
        self.assertEqual(r.start_mode, "warm_start")
        self.assertEqual(r.parent_step, self.j_receipt.global_step)
        self.assertEqual(r.global_step, self.j_receipt.global_step + 4)
        self.assertEqual(r.completed_step, 4)
        self.assertEqual(r.start_ref_digest, sr.digest)
        self.assertEqual(r.sampler["samples_consumed"], 4 * eff.parameters["gradient_accumulation_steps"])
        self.assertEqual(r.sampler["draws_per_direction"], {"zh-my": 4 * (eff.parameters["gradient_accumulation_steps"] // 2), "my-zh": 4 * (eff.parameters["gradient_accumulation_steps"] // 2)})
        self.assertEqual(r.zero_update["scope"], "warm_start_pre_update_matches_J")
        self.assertTrue(r.zero_update["equivalent"])
        self.assertEqual(r.zero_update["max_abs_weight_diff_to_start"], 0.0)
        # J source untouched.
        self.assertEqual(digest(nh._files(Path(self.j_adapter.path))), self.j_digest_before)
        # Two identical warm starts from J give byte-identical adapter exports.
        r2, a2 = nh.train_native_hf(
            eff, sr, model_dir=str(self.base_a), adapter_dir=self.j_adapter.path,
            fit_rows=self.fit, output_dir=str(self.root / "warm2"), allow_cpu_fixture=True)
        self.assertEqual(a.artifact_digest, a2.artifact_digest)

    def test_zero_update_run_equivalent_to_j_with_zero_tokens(self):
        import torch
        eff = _compile_eff(max_steps=4, lr=2e-3)
        sr = self._warm_sr()
        r, a = nh.train_native_hf(
            eff, sr, model_dir=str(self.base_a), adapter_dir=self.j_adapter.path,
            fit_rows=self.fit, output_dir=str(self.root / "zero"), allow_cpu_fixture=True,
            zero_update=True)
        self.assertEqual(r.actual_updates, 0)
        self.assertEqual(r.actual_tokens, 0)
        self.assertEqual(r.cumulative_supervised_tokens, 0)
        self.assertEqual(r.canonical_training_receipt().actual_updates, 0)
        self.assertEqual(r.canonical_training_receipt().actual_tokens, 0)
        self.assertTrue(r.zero_update["equivalent"])
        self.assertEqual(r.zero_update["post_reload_max_abs_logit_diff_vs_pre_update"], 0.0)
        jt = _load_safetensors_map(self.j_adapter.path)
        at = _load_safetensors_map(a.path)
        self.assertEqual(set(jt), set(at))
        self.assertTrue(all(torch.equal(jt[k], at[k]) for k in jt))

    def test_exact_resume_with_dropout_preserves_all_state_and_matches_continuous(self):
        import torch
        from peft import get_peft_model_state_dict  # noqa: F401
        # Nonzero LoRA dropout exercises global torch RNG restore, weight_decay exercises moments.
        eff = _compile_eff(max_steps=6, lr=2e-3, warmup=2, end_lr=1e-4, accum=8,
                           extra={"dropout": 0.1, "weight_decay": 0.05, "micro_batch_size": 2})
        sr = self._warm_sr()
        cont_out = self.root / "cont"
        rc, ac = nh.train_native_hf(
            eff, sr, model_dir=str(self.base_a), adapter_dir=self.j_adapter.path,
            fit_rows=self.fit, output_dir=str(cont_out), allow_cpu_fixture=True,
            snapshot_steps=(2, 3))

        seg1_out = self.root / "seg1"
        seg1 = nh.execute_native_hf_attempt(
            eff, sr, model_dir=str(self.base_a), adapter_dir=self.j_adapter.path,
            fit_rows=self.fit, output_dir=str(seg1_out), allow_cpu_fixture=True,
            stop_after_steps=3, snapshot_steps=(2, 3))
        self.assertEqual(seg1["status"], "PAUSED")
        self.assertEqual(seg1["exit_code"], 10)
        seg1_snapshot_before = digest(nh._files(seg1_out))
        ck_dir = seg1["checkpoint"]["directory"]
        self.assertEqual(seg1["checkpoint"]["local_step"], 3)

        # Resume WITHOUT start_ref (restored from verified snapshot lineage) into a new attempt dir.
        rr, ar = nh.train_native_hf(
            eff, None, model_dir=str(self.base_a), fit_rows=self.fit,
            output_dir=str(self.root / "seg2"), allow_cpu_fixture=True, resume_from=ck_dir)
        self.assertFalse(rr.optimizer_reset)
        self.assertEqual(rr.initial_step, 3)
        self.assertEqual(rr.completed_step, 6)
        self.assertEqual(rr.actual_updates, 3)
        self.assertEqual(rr.global_step, rc.global_step)
        self.assertEqual(set(rr.restored_components),
                         {"model", "optimizer", "scheduler", "scaler", "rng", "sampler",
                          "step", "supervised_tokens"})
        self.assertEqual(rr.sampler["cursor"], rc.sampler["cursor"])
        self.assertEqual(rr.cumulative_supervised_tokens, rc.cumulative_supervised_tokens)
        self.assertEqual(rr.sampler["draws_this_segment"], 3 * eff.parameters["gradient_accumulation_steps"])
        self.assertEqual(ar.artifact_digest, ac.artifact_digest,
                         "continuous vs interrupted+resumed adapter digests must be identical")
        # Segment tokens add up exactly to continuous tokens.
        seg1_tokens = seg1["progress"]["segment_tokens"]
        self.assertEqual(seg1_tokens + rr.actual_tokens, rc.actual_tokens)
        # Previous attempt directory never modified by resume (L2: retry adds attempt, never overwrites).
        self.assertEqual(digest(nh._files(seg1_out)), seg1_snapshot_before)
        # Committed checkpoint is verified by workflow.state.load_checkpoint.
        from xmodel_ext.workflow.state import load_checkpoint
        m = load_checkpoint(ck_dir, expected_plan_id=eff.identity)
        self.assertEqual(m["step"], 3)

    def test_snapshot_corruption_byte_manifest_extra_missing_and_resigned_semantic(self):
        eff = _compile_eff(max_steps=5, lr=1e-3)
        seg = nh.execute_native_hf_attempt(
            eff, None, model_dir=str(self.base_a), fit_rows=self.fit,
            output_dir=str(self.root / "src"), allow_cpu_fixture=True, stop_after_steps=2)
        ck_src = Path(seg["checkpoint"]["directory"])

        def make_variant(name):
            dst = self.root / name
            shutil.copytree(ck_src, dst)
            return dst

        # 1. Byte flip in optimizer.pt.
        v1 = make_variant("bad-opt")
        raw = bytearray((v1 / "optimizer.pt").read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        (v1 / "optimizer.pt").write_bytes(bytes(raw))
        # 2. Extra file in checkpoint.
        v2 = make_variant("bad-extra")
        (v2 / "rogue.txt").write_text("rogue", encoding="utf-8")
        # 3. Missing adapter weights file.
        v3 = make_variant("bad-missing")
        (v3 / "adapter" / "adapter_model.safetensors").unlink()
        # 4. Tampered run-state byte (non-canonical).
        v4 = make_variant("bad-json")
        (v4 / "run-state.json").write_bytes(b'{"local_step": 2, "local_step": 9}\n')
        # 5. Semantically corrupted state with RE-SIGNED manifest hashes:
        #    change run-state local_step without matching loss_history/manifest step.
        v5 = make_variant("bad-resigned-step")
        rs = loads((v5 / "run-state.json").read_text(encoding="utf-8"))
        rs["local_step"] = 99
        new_rs = canonical(rs) + b"\n"
        (v5 / "run-state.json").write_bytes(new_rs)
        man = loads((v5 / "manifest.json").read_text(encoding="utf-8"))
        man["files"]["run-state.json"] = __import__("hashlib").sha256(new_rs).hexdigest()
        (v5 / "manifest.json").write_bytes(canonical(man) + b"\n")
        # 6. Non-finite optimizer tensor with RE-SIGNED manifest hashes.
        v6 = make_variant("bad-resigned-nan")
        import torch
        opt = torch.load(v6 / "optimizer.pt", map_location="cpu", weights_only=True)
        some_param = next(iter(opt["state"].keys()))
        opt["state"][some_param]["exp_avg"].view(-1)[0] = float("nan")
        import io
        buf = io.BytesIO()
        torch.save(opt, buf)
        raw_opt = buf.getvalue()
        (v6 / "optimizer.pt").write_bytes(raw_opt)
        man6 = loads((v6 / "manifest.json").read_text(encoding="utf-8"))
        man6["files"]["optimizer.pt"] = __import__("hashlib").sha256(raw_opt).hexdigest()
        (v6 / "manifest.json").write_bytes(canonical(man6) + b"\n")

        for label, bad in (("byte", v1), ("extra", v2), ("missing", v3), ("json", v4),
                           ("resigned_step", v5), ("resigned_nan", v6)):
            out = self.root / f"resume-{label}"
            with self.subTest(kind=label), self.assertRaises(ValueError):
                nh.train_native_hf(eff, None, model_dir=str(self.base_a), fit_rows=self.fit,
                                   output_dir=str(out), allow_cpu_fixture=True, resume_from=str(bad))
            self.assertFalse(out.exists(), f"{label}: corrupt snapshot must refuse before creating output")

        # Wrong EffectiveConfig on resume (plan/config drift) refused pre-start.
        eff_other = _compile_eff(max_steps=5, lr=2e-3)
        out_drift = self.root / "resume-drift"
        with self.assertRaises(ValueError):
            nh.train_native_hf(eff_other, None, model_dir=str(self.base_a), fit_rows=self.fit,
                               output_dir=str(out_drift), allow_cpu_fixture=True, resume_from=str(ck_src))
        self.assertFalse(out_drift.exists())

    def test_wrong_base_cross_project_and_start_ref_pin_mismatches_refuse_before_gpu(self):
        eff = _compile_eff(max_steps=2, lr=1e-3)
        # A. J adapter trained on base_a attached to base_b (wrong base).
        out_a = self.root / "wrong-base-out"
        with self.assertRaisesRegex(ValueError, "BASE_MODEL_MISMATCH|WRONG_BASE"):
            nh.train_native_hf(eff, self._warm_sr(), model_dir=str(self.base_b),
                               adapter_dir=self.j_adapter.path, fit_rows=self.fit,
                               output_dir=str(out_a), allow_cpu_fixture=True)
        self.assertFalse(out_a.exists())

        # B. StartRef.base_digest pin mismatch.
        out_b = self.root / "wrong-base-pin"
        with self.assertRaisesRegex(ValueError, "WRONG_BASE|base_digest"):
            nh.train_native_hf(eff, self._warm_sr(base_digest="b" * 64),
                               model_dir=str(self.base_a), adapter_dir=self.j_adapter.path,
                               fit_rows=self.fit, output_dir=str(out_b), allow_cpu_fixture=True)
        self.assertFalse(out_b.exists())

        # C. StartRef.content_digest pin mismatch.
        out_c = self.root / "wrong-content"
        with self.assertRaises(ValueError):
            nh.train_native_hf(eff, self._warm_sr(content_digest="c" * 64),
                               model_dir=str(self.base_a), adapter_dir=self.j_adapter.path,
                               fit_rows=self.fit, output_dir=str(out_c), allow_cpu_fixture=True)
        self.assertFalse(out_c.exists())

        # D. StartRef.step mismatch vs verified global_step.
        with self.assertRaisesRegex(ValueError, "WRONG_START_J|step"):
            nh.train_native_hf(eff, self._warm_sr(step=self.j_receipt.global_step + 7),
                               model_dir=str(self.base_a), adapter_dir=self.j_adapter.path,
                               fit_rows=self.fit, output_dir=str(self.root / "wrong-step"),
                               allow_cpu_fixture=True)

        # E. Cross-project StartRef refused.
        with self.assertRaisesRegex(ValueError, "project|CROSS_PROJECT"):
            nh.train_native_hf(eff, self._warm_sr(project_id="other-project"),
                               model_dir=str(self.base_a), adapter_dir=self.j_adapter.path,
                               fit_rows=self.fit, output_dir=str(self.root / "cross-proj"),
                               allow_cpu_fixture=True)

        # F. Pinned model_ref without authoritative resolver evidence fails closed.
        mr = {"project_id": PID, "kind": "model", "id": "m-j", "revision": 1, "digest": "d" * 64}
        with self.assertRaisesRegex(ValueError, "MODEL_REF|model_ref"):
            nh.train_native_hf(eff, self._warm_sr(model_ref=mr),
                               model_dir=str(self.base_a), adapter_dir=self.j_adapter.path,
                               fit_rows=self.fit, output_dir=str(self.root / "unverified-ref"),
                               allow_cpu_fixture=True)
        self.assertFalse((self.root / "unverified-ref").exists())

        # G. Non-FIT row (e.g. DEV_SELECTION or holdout role) refused before training.
        bad_fit = [dict(r) for r in self.fit]
        bad_fit[0]["role"] = "DEV_SELECTION"
        with self.assertRaisesRegex(ValueError, "FIT|role"):
            nh.train_native_hf(eff, None, model_dir=str(self.base_a), fit_rows=bad_fit,
                               output_dir=str(self.root / "dev-role"), allow_cpu_fixture=True)
        self.assertFalse((self.root / "dev-role").exists())

        # H. Adapter tamper on J source refused pre-start.
        j_copy = self.root / "j-copy"
        shutil.copytree(self.j_adapter.path, j_copy)
        with (j_copy / "adapter_model.safetensors").open("ab") as f:
            f.write(b"corrupt-extra-bytes")
        with self.assertRaises(ValueError):
            nh.train_native_hf(eff, None, model_dir=str(self.base_a), adapter_dir=str(j_copy),
                               fit_rows=self.fit, output_dir=str(self.root / "tampered-j"),
                               allow_cpu_fixture=True)
        self.assertFalse((self.root / "tampered-j").exists())

    def test_nonfinite_gradient_and_loss_rejected_with_evidence_retained(self):
        import torch
        eff = _compile_eff(max_steps=4, lr=1e-3)

        holder = {}

        def base_loader_capture():
            m = nh.load_native_hf_base(str(self.base_a), dtype="float32", load_quantization="none",
                                       device="cpu", check_profile_size=False)
            holder["base"] = m
            return m

        def inject_nan(event, info):
            if event == "before_grad_check" and info["next_step"] == 2:
                found = [p for n, p in holder["base"].named_parameters()
                         if "lora_" in n and p.grad is not None]
                self.assertTrue(found)
                found[0].grad.view(-1)[0] = float("nan")

        out = self.root / "nan-grad"
        res = nh.execute_native_hf_attempt(
            eff, None, model_dir=str(self.base_a), fit_rows=self.fit, output_dir=str(out),
            allow_cpu_fixture=True, base_loader=base_loader_capture,
            fault_hook=inject_nan, snapshot_steps=(1,))
        self.assertEqual(res["exit_code"], 4)
        self.assertEqual(res["status"], "FAILED")
        self.assertEqual(res["failure"]["category"], "NONFINITE")
        self.assertEqual(res["failure"]["code"], "NONFINITE_GRADIENT")
        self.assertFalse((out / "adapter").exists())
        self.assertFalse((out / "train-receipt.json").exists())
        # Non-finite evidence is strict JSON (string NaN, not invalid JSON constant).
        nf_raw = (out / "nonfinite-state.json").read_bytes()
        nf_obj = loads(nf_raw.decode("utf-8"))
        self.assertIsNone(nf_obj["gradient_norm"])
        self.assertTrue(nf_obj["negative_result_retained"])
        nt = nh.load_and_verify_native_hf_terminal(out, require_complete=False)
        self.assertEqual(nt["exit_code"], 4)
        self.assertGreater(nt["wall_seconds"], 0.0)
        self.assertEqual(nt["failure"]["wall_seconds"], nt["wall_seconds"])
        self.assertEqual(len(nt["checkpoints"]), 1)
        self.assertEqual(nt["checkpoints"][0]["local_step"], 1)
        self.assertFalse(nt["resume_blocked"])
        # Pre-failure step-1 checkpoint retained and still loadable for recovery.
        from xmodel_ext.workflow.state import load_checkpoint
        load_checkpoint(out / "checkpoints" / "step-1", expected_plan_id=eff.identity)

        # Non-finite LOSS injection via sentence_loss wrapper.
        out_loss = self.root / "nan-loss"
        orig_sl = nh.sentence_loss
        with patch.object(nh, "sentence_loss", side_effect=lambda l, y: orig_sl(l, y) * float("nan")):
            with self.assertRaises(nh.NativeHFRunRejected) as ctx:
                nh.train_native_hf(eff, None, model_dir=str(self.base_a), fit_rows=self.fit,
                                   output_dir=str(out_loss), allow_cpu_fixture=True)
        self.assertEqual(ctx.exception.code, "NONFINITE_LOSS")
        self.assertEqual(ctx.exception.exit_code, 4)
        nh.load_and_verify_native_hf_terminal(out_loss, require_complete=False)

    def test_legacy_fit_adapter_real_save_reload_digest_and_verify_no_mock(self):
        """P1 regression: legacy #97 fit_adapter really saves adapter_model.safetensors,
        digest(_files(out)) matches, reloads on a fresh base, and passes h.verify without mocks."""
        import torch
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file
        from xmodel_ext.workflow import hymt as h

        folder = self.root / "legacy-ledger"
        out = folder / "adapter"
        base_cpu = nh.load_native_hf_base(
            str(self.base_a), dtype="float32", load_quantization="none",
            device="cpu", check_profile_size=False)
        plan = {
            "profile": "1.8b", "plan_id": digest({"legacy-fit-real": True, "seed": 7}),
            "parameters": {
                "rank": 4, "alpha": 8, "targets": "all", "lr": 2e-3, "steps": 2,
                "accumulation": 4, "seed": 7, "max_length": 256,
            },
        }
        encoded = [h.encode(self.tok, r, 256, True) for r in self.fit]
        progress_events = []

        # Real training loop + real optimizer updates + real save_pretrained (no mocks).
        train = h.fit_adapter(
            base_cpu, plan, self.fit, encoded, out,
            lambda state, **kw: progress_events.append((state, dict(kw))))

        self.assertTrue(out.is_dir())
        self.assertTrue((out / "adapter_model.safetensors").is_file())
        self.assertTrue((out / "adapter_config.json").is_file())
        self.assertEqual(digest(nh._files(out)), train["adapter_digest"])
        self.assertEqual(train["steps"], 2)
        self.assertGreater(train["supervised_tokens"], 0)
        self.assertEqual(len(train["target_modules"]), 7)
        self.assertEqual([kw["step"] for st, kw in progress_events if st == "TRAIN"], [1, 2])
        self.assertEqual(progress_events[-1][1]["supervised_tokens"], train["supervised_tokens"])
        self.assertEqual(sum(train["draws_per_direction"].values()), train["cursor"])

        # Real reload on a FRESH base instance and tensor equality with saved safetensors.
        fresh_base = nh.load_native_hf_base(
            str(self.base_a), dtype="float32", load_quantization="none",
            device="cpu", check_profile_size=False)
        reloaded = PeftModel.from_pretrained(fresh_base, str(out), is_trainable=False,
                                             local_files_only=True).eval()
        reloaded.config.use_cache = False
        saved_tensors = load_file(str(out / "adapter_model.safetensors"), device="cpu")
        loaded_sd = get_peft_model_state_dict(reloaded)
        self.assertEqual(set(saved_tensors), set(loaded_sd))
        self.assertTrue(all(torch.equal(saved_tensors[k], loaded_sd[k].detach().cpu())
                            for k in saved_tensors))
        self.assertTrue(all(t.dtype == torch.float32 for t in saved_tensors.values()))
        prompt_ids = h.encode(self.tok, self.fit[0], 256, False)
        with torch.inference_mode():
            out_logits = reloaded(input_ids=torch.tensor([prompt_ids], dtype=torch.long)).logits
        self.assertTrue(torch.isfinite(out_logits).all().item())

        # Real legacy #97 ledger + status + verify(folder, plan) path on the real saved adapter.
        metrics = {role: {d: {"n": 1, "corpus": 40.0, "sentence": 41.0, "empty": 0, "truncated": 0}
                          for d in sorted(h.DIRECTIONS)}
                   for role in h.ROLES[1:]}
        result = dict(plan_id=plan["plan_id"], training=train,
                      **h.compare(metrics, metrics))
        h.write(folder / "plan.json", plan)
        h.write(folder / "training.json", train)
        h.write(folder / "M0.json", metrics)
        h.write(folder / "ledger.json", result)
        h.write(folder / "status.json",
                dict(state="COMPLETE", plan_id=plan["plan_id"], result=result))
        self.assertEqual(h.verify(folder, plan)["state"], "COMPLETE")
        # Digest changed after real byte tamper -> legacy verify rejects.
        with (out / "adapter_model.safetensors").open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaises(ValueError):
            h.verify(folder, plan)

    def test_commit_window_failure_fail_closed_and_failure_terminal_metadata(self):
        """P2-2/P2-3: failures after scaler.step must not write inconsistent checkpoints;
        failure terminal records real wall_seconds and real checkpoints list."""
        import torch

        # Case A: OOM inside the update window AFTER optimizer weights advanced.
        eff = _compile_eff(max_steps=4, lr=2e-3, warmup=1)

        def oom_in_window(event, info):
            if event == "after_scaler_step" and info["next_step"] == 2:
                raise torch.cuda.OutOfMemoryError("OOM inside commit window after scaler.step")

        out = self.root / "commit-oom"
        res = nh.execute_native_hf_attempt(
            eff, None, model_dir=str(self.base_a), fit_rows=self.fit, output_dir=str(out),
            allow_cpu_fixture=True, fault_hook=oom_in_window, snapshot_steps=(1,))
        self.assertEqual(res["status"], "FAILED")
        self.assertEqual(res["exit_code"], 5)
        self.assertEqual(res["failure"]["code"], "CUDA_OOM")
        self.assertTrue(res["failure"]["resume_blocked"])
        self.assertFalse(res["failure"]["checkpoint_consistent"])
        self.assertIsNone(res["failure"]["partial_checkpoint"])
        self.assertIsNone(res["partial_checkpoint"])
        self.assertIn("UPDATE_WINDOW", res["failure"]["checkpoint_block_reason"])
        # No emergency checkpoint written for the inconsistent step.
        ck_root = out / "checkpoints"
        if ck_root.exists():
            self.assertFalse([p for p in ck_root.iterdir() if "oom" in p.name.lower()])
        self.assertFalse((out / "adapter").exists())
        self.assertFalse((out / "train-receipt.json").exists())

        nt = nh.load_and_verify_native_hf_terminal(out, require_complete=False)
        self.assertTrue(nt["resume_blocked"])
        self.assertFalse(nt["checkpoint_consistent"])
        self.assertFalse(nt.get("checkpoint", {}).get("directory") if isinstance(nt.get("checkpoint"), dict) else True)
        self.assertIsNone(nt["last_checkpoint"])
        # Periodic step-1 checkpoint was genuinely published and IS listed in checkpoints_list.
        self.assertEqual(len(nt["checkpoints"]), 1)
        self.assertEqual(nt["checkpoints"][0]["local_step"], 1)
        self.assertEqual(nt["failure"]["checkpoints_published"], 1)
        self.assertGreater(nt["wall_seconds"], 0.0)
        self.assertEqual(nt["failure"]["wall_seconds"], nt["wall_seconds"])

        # Case B: generic RuntimeError inside commit window is also fail-closed (not only OOM).
        def err_in_window(event, info):
            if event == "after_scaler_step" and info["next_step"] == 2:
                raise RuntimeError("injected scheduler-window failure")

        out_b = self.root / "commit-err"
        res_b = nh.execute_native_hf_attempt(
            eff, None, model_dir=str(self.base_a), fit_rows=self.fit, output_dir=str(out_b),
            allow_cpu_fixture=True, fault_hook=err_in_window, snapshot_steps=(1,))
        self.assertEqual(res_b["status"], "FAILED")
        self.assertTrue(res_b["failure"]["resume_blocked"])
        self.assertIsNone(res_b["partial_checkpoint"])
        nt_b = nh.load_and_verify_native_hf_terminal(out_b, require_complete=False)
        self.assertTrue(nt_b["resume_blocked"])
        self.assertGreater(nt_b["wall_seconds"], 0.0)
        self.assertEqual(len(nt_b["checkpoints"]), 1)

    def test_oom_preserves_partial_and_loadable_checkpoint_that_resumes(self):
        import torch
        eff = _compile_eff(max_steps=5, lr=2e-3, warmup=1, accum=4)

        def oom_at_step3(event, info):
            if event == "before_microbatches" and info["next_step"] == 3:
                raise torch.cuda.OutOfMemoryError("simulated CUDA OOM in unit test (CPU fixture)")

        out = self.root / "oom-run"
        res = nh.execute_native_hf_attempt(
            eff, None, model_dir=str(self.base_a), fit_rows=self.fit, output_dir=str(out),
            allow_cpu_fixture=True, fault_hook=oom_at_step3, snapshot_steps=(1,))
        self.assertEqual(res["exit_code"], 5)
        self.assertEqual(res["status"], "FAILED")
        self.assertEqual(res["failure"]["category"], "OOM")
        self.assertTrue(res["failure"]["oom_retained"])
        self.assertTrue(res["failure"]["partial_state_preserved"])
        self.assertGreater(res["failure"]["partial_artifacts"]["file_count"], 0)
        self.assertFalse((out / "adapter").exists())
        nt = nh.load_and_verify_native_hf_terminal(out, require_complete=False)
        self.assertEqual(nt["failure"]["code"], "CUDA_OOM")
        self.assertFalse(nt["resume_blocked"])
        self.assertTrue(nt["checkpoint_consistent"])
        self.assertGreater(nt["wall_seconds"], 0.0)
        self.assertEqual(nt["failure"]["wall_seconds"], nt["wall_seconds"])

        partial_ck = res["partial_checkpoint"]
        self.assertIsNotNone(partial_ck)
        self.assertTrue(any(c.get("directory") == partial_ck["directory"] for c in nt["checkpoints"]))
        # Last completed step before step-3 OOM is step 2; preserved checkpoint must be step 2.
        self.assertEqual(partial_ck["local_step"], 2)
        loaded = nh.load_training_checkpoint(
            partial_ck["directory"], eff_digest=eff.identity,
            base_digest=_load_ck_base(partial_ck["directory"]),
            tokenizer_digest=None, data_digest=None)
        self.assertEqual(loaded["local_step"], 2)

        # Resume from OOM-preserved checkpoint into a fresh attempt dir -> matches continuous run.
        cont_r, cont_a = nh.train_native_hf(
            eff, None, model_dir=str(self.base_a), fit_rows=self.fit,
            output_dir=str(self.root / "cont-for-oom"), allow_cpu_fixture=True, snapshot_steps=(1,))
        res_r, res_a = nh.train_native_hf(
            eff, None, model_dir=str(self.base_a), fit_rows=self.fit,
            output_dir=str(self.root / "resume-from-oom"), allow_cpu_fixture=True,
            resume_from=partial_ck["directory"])
        self.assertEqual(res_a.artifact_digest, cont_a.artifact_digest)
        self.assertEqual(res_r.cumulative_supervised_tokens, cont_r.cumulative_supervised_tokens)

        # train_native_hf raises NativeHFRunRejected with OOM metadata and .checkpoint.
        with self.assertRaises(nh.NativeHFRunRejected) as ctx:
            nh.train_native_hf(
                eff, None, model_dir=str(self.base_a), fit_rows=self.fit,
                output_dir=str(self.root / "oom-raise"), allow_cpu_fixture=True,
                fault_hook=oom_at_step3)
        self.assertEqual(ctx.exception.code, "CUDA_OOM")
        self.assertEqual(ctx.exception.category, "OOM")
        self.assertEqual(ctx.exception.exit_code, 5)
        self.assertIsNotNone(ctx.exception.checkpoint)

    def test_adapter_and_terminal_tamper_detected_and_7b_profile_offline_fixture(self):
        eff7 = _compile_eff(max_steps=2, profile="7b")
        self.assertEqual(eff7.parameters["load_quantization"], "nf4")
        self.assertEqual(eff7.route, "nf4-double-fp16-qlora")
        r, a = nh.train_native_hf(
            eff7, None, model_dir=str(self.base_a), fit_rows=self.fit,
            output_dir=str(self.root / "7b-fixture"), allow_cpu_fixture=True)
        self.assertEqual(r.planned_dtype, "float16")
        self.assertEqual(r.dtype, "float32")
        self.assertEqual(sorted(r.consumption["unconsumed_due_to_fixture_precision_override"]),
                         ["dtype", "load_quantization"])
        a.verify()
        nh.load_and_verify_native_hf_terminal(self.root / "7b-fixture", require_complete=True)

        # Copy adapter and corrupt -> Adapter.verify(path=copy) rejects and original terminal still passes.
        acopy = self.root / "a-copy"
        shutil.copytree(a.path, acopy)
        with (acopy / "adapter_config.json").open("ab") as f:
            f.write(b" ")
        with self.assertRaises(ValueError):
            a.verify(path=acopy)

        # Tamper attempt adapter file -> server terminal verifier rejects on adapter hash.
        attempt_copy = self.root / "attempt-copy"
        shutil.copytree(self.root / "7b-fixture", attempt_copy)
        with (attempt_copy / "adapter" / "adapter_model.safetensors").open("ab") as f:
            f.write(b"x")
        with self.assertRaises(ValueError):
            nh.load_and_verify_native_hf_terminal(attempt_copy, require_complete=True)
        self.assertFalse(nh.make_native_hf_terminal_verifier(attempt_copy)(None))

    def test_sampler_prefix_cap_and_cursor_serialization(self):
        rows = _fit_rows(6)
        s_small = nh.DirectionalSampler(rows, seed=0, per_direction_per_step=2)
        s_big = nh.DirectionalSampler(rows, seed=0, per_direction_per_step=2)
        small_draws = []
        big_draws = []
        for _ in range(3):
            b = s_small.next_batch()
            small_draws.append([i for i in b if rows[i]["direction"] == "zh-my"])
            bb = s_big.next_batch()
            big_draws.append([i for i in bb if rows[i]["direction"] == "zh-my"])
        # Prefix property across same-direction draws (small arm 3 steps vs big stream first 3).
        self.assertEqual(small_draws, big_draws)

        # Different step totals do not affect stream prefix: simulate more draws on big sampler and compare flat zh-my list.
        flat_small = [i for b in small_draws for i in b]
        s_big2 = nh.DirectionalSampler(rows, seed=0, per_direction_per_step=2)
        flat_big = []
        for _ in range(10):
            bb = s_big2.next_batch()
            flat_big.extend(i for i in bb if rows[i]["direction"] == "zh-my")
        self.assertEqual(flat_small, flat_big[:len(flat_small)])

        # Mid-stream state roundtrip: next batches identical after restore.
        s_orig = nh.DirectionalSampler(rows, seed=7, per_direction_per_step=2)
        for _ in range(2):
            s_orig.next_batch()
        st_json = canonical(s_orig.state_dict())
        s_rest = nh.DirectionalSampler(rows, seed=7, per_direction_per_step=2)
        s_rest.load_state_dict(loads(st_json.decode("utf-8")))
        self.assertEqual(s_orig.next_batch(), s_rest.next_batch())
        self.assertEqual(s_orig.cursor, s_rest.cursor)

        # Corrupted cursor/row_draws consistency rejected.
        bad_st = s_rest.state_dict()
        bad_st["cursor"]["zh-my"] += 5
        with self.assertRaises(nh.SnapshotCorruptionError):
            s_rest.load_state_dict(bad_st)

        # Repeat cap 2 per row: pool size 2 per direction -> at most 2 batches of 2 per dir.
        tiny = [r for r in rows if r["id"] in ("z0", "z1", "m0", "m1")]
        cap_s = nh.DirectionalSampler(tiny, seed=0, per_direction_per_step=2, max_repeats_per_row=2)
        cap_s.next_batch()
        cap_s.next_batch()
        with self.assertRaisesRegex(ValueError, "SAMPLING_REPEAT_CAP_EXHAUSTED"):
            cap_s.next_batch()
        self.assertLessEqual(cap_s.summary()["max_row_draws"], 2)

    def test_dag_handler_attempt_dirs_and_worker_subprocess_cpu_fixture(self):
        from xmodel_ext.workflow import hymt as h
        eff = _compile_eff(max_steps=2, lr=1e-3)
        run_dir = self.root / "dag-run"
        run_dir.mkdir()
        bindings = {
            "effective_config": eff.to_dict(), "model_dir": str(self.base_a),
            "fit_rows": self.fit, "allow_cpu_fixture": True,
        }
        handler = h.make_dag_handler(bindings)
        ctx1 = SimpleNamespace(run_id="r1", task_id="train", attempt=1, inputs={}, parameters={},
                               run_dir=str(run_dir), check=lambda: None)
        out1 = handler(ctx1)
        self.assertEqual(out1["status"], "COMPLETE")
        self.assertEqual(out1["schema"], h.HANDLER_OUTPUT_SCHEMA)
        canonical(out1)
        # Same attempt again -> refuses to overwrite fresh attempt output (never idempotently overwrites).
        with self.assertRaises(ValueError):
            handler(ctx1)
        # New attempt number (as 06A retry allocates) succeeds in independent directory.
        ctx2 = SimpleNamespace(run_id="r1", task_id="train", attempt=2, inputs={}, parameters={},
                               run_dir=str(run_dir), check=lambda: None)
        out2 = handler(ctx2)
        self.assertEqual(out2["artifact_digest"], out1["artifact_digest"])
        self.assertNotEqual(out1["adapter"]["path"], out2["adapter"]["path"])

        # Full subprocess worker path via CLI python -m xmodel_ext.workflow.hymt --job ...
        job_out = self.root / "worker-attempt"
        job = {
            "effective_config": eff.to_dict(), "start_ref": None,
            "model_dir": str(self.base_a), "fit_rows": self.fit,
            "output_dir": str(job_out), "allow_cpu_fixture": True, "approve_gpu": False,
            "snapshot_steps": [1],
        }
        launched = h.launch_native_hf_worker(
            job, state_root=self.root / "worker-state", approved_roots=[self.root],
            work_dir=self.root / "worker-job", timeout=120)
        self.assertTrue(launched["ok"], f"{launched['status']} see {launched.get('log_path')}")
        self.assertEqual(launched["status"], "COMPLETE")
        self.assertEqual(launched["adapter"]["artifact_digest"],
                         _digest_of_adapter(launched["adapter"]["path"]))
        nt = nh.load_and_verify_native_hf_terminal(job_out, require_complete=True)
        self.assertEqual(nt["receipt_digest"], launched["receipt"]["digest"])


def _load_ck_base(ck_dir):
    import json
    rs = json.loads((Path(ck_dir) / "run-state.json").read_text(encoding="utf-8"))
    return rs["base_digest"]


def _digest_of_adapter(path):
    from xmodel_ext.adapters.training import _files
    return digest(_files(Path(path)))


if __name__ == "__main__":
    unittest.main()
