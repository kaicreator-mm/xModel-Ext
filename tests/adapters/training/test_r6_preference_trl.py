"""R6 06D TRL preference adapter tests on real tiny Llama + BPE + PEFT on CPU.

Offline CPU only: no GPU, no downloads, no paid API, no holdout/Test, no 06C edits.
Proves real CPO/SFT/SimPO/DPO small steps, masks, loss direction, matched sample
order/budget, anti-padding, start-weight and reference-policy pins, reload and 06C
Adapter interop, SimPO/DPO separate statuses and sequence KD projection.
"""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from xmodel_ext.adapters.training import native_hf as nh
from xmodel_ext.contracts import canonical, digest, loads
from xmodel_ext.contracts.studio import StartRef, compile_effective_config
from xmodel_ext.data.processing.preference import (
    PreferenceView,
    PreferenceContractError,
    BlindReviewPolicy,
    mine_fit_errors,
    project_sequence_kd,
)
from xmodel_ext.adapters.training.preference_trl import (
    PreferenceD2Report,
    PreferenceTrainError,
    PreferenceTrainReceipt,
    PreferenceTrainSpec,
    analyze_loss_direction,
    compile_preference_spec,
    preference_method_statuses,
    run_d2_comparison,
    train_preference,
    train_sequence_kd_projection,
)

PID = "proj-06d-trl"
CHAT_TEMPLATE = (
    "{% for m in messages %}{{ '[S]' + m.role + ':' + m.content }}"
    "{% if m.role == 'assistant' %}{{ eos_token }}{{ '<POST_EOS_END>' }}{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}{{ '[S]assistant:' }}{% endif %}"
)
LOCAL_TMP_ROOT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")


def _tmpdir(prefix):
    parent = str(LOCAL_TMP_ROOT) if LOCAL_TMP_ROOT.is_dir() else None
    return tempfile.TemporaryDirectory(prefix=prefix, dir=parent)


def _make_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    corpus = []
    for i in range(140):
        corpus.append(f"中文源句 {i} 参考译文 alpha beta gamma delta\n")
        corpus.append(f"学生错误译文 {i} wrong epsilon omega myanmar က\n")
        corpus.append(f"source phrase {i} target phrase translation\n")
    raw = Tokenizer(models.BPE(unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=420, special_tokens=["<unk>", "<pad>", "<eos>", "<POST_EOS_END>"]))
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    tok.chat_template = CHAT_TEMPLATE
    tok.model_max_length = 512
    return tok


def _write_tiny_base(root, tok, *, seed=123):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    root = Path(root)
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()
    root.mkdir(parents=True, exist_ok=True)
    cfg = LlamaConfig(
        vocab_size=tok.vocab_size + 16, hidden_size=24, intermediate_size=48,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512, pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id, tie_word_embeddings=False)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg)
    model.save_pretrained(str(root), safe_serialization=True)
    tok.save_pretrained(str(root))
    return root


def _fit_rows(n_per_dir=8):
    rows = []
    for d, tag in (("zh-my", "z"), ("my-zh", "m")):
        for i in range(n_per_dir):
            rows.append({
                "id": f"d1-{tag}-{i}", "group": f"d1-fam-{tag}-{i}", "role": "FIT",
                "origin": "fixture", "direction": d,
                "source": f"{'中文' if d == 'zh-my' else '缅甸'}源句 {i} 编号 {i + 20}",
                "target": f"参考译文 {d} {i} alpha beta {i + 20}",
            })
    return rows


def _mine_view(rows=None, *, target=8, seed=0):
    rows = rows if rows is not None else _fit_rows(10)
    refs = {r["source"]: r["target"] for r in rows}
    smap = {r["id"]: f"学生错误译文 {r['direction']} {r['id'][-2:]} wrong {int(r['id'].split('-')[-1]) + 500}"
            for r in rows}

    def reviewer(packet):
        ref = refs[packet["source"]]
        v = "A_BETTER" if packet["option_a"] == ref else "B_BETTER"
        return {"packet_digest": packet["packet_digest"], "verdict": v, "reviewer_id": "blind-fixture-r"}

    res = mine_fit_errors(
        project_id=PID, fit_rows=rows, allow_cpu_fixture=True,
        student_candidates=[{"id": k, "text": v, "status": "COMPLETE"} for k, v in smap.items()],
        student_model_digest=digest("frozen-student-base-a"), reviewer=reviewer,
        policy=BlindReviewPolicy(seed=seed, use_chrf_prefilter=False),
        target_pairs_per_direction=target, max_fit_per_direction=1000,
    )
    if res.status != "READY":
        raise AssertionError(f"fixture mining failed: {res.shortfall_by_direction} {res.excluded_by_reason}")
    return res.view


def _spec_kwargs(**over):
    kw = dict(rank=4, lora_alpha=8, target_modules="all", max_length=256, seed=0,
              learning_rate=1e-3, warmup_steps=0, max_steps=2, effective_batch_size=4)
    kw.update(over)
    return kw


class PreferenceSpecAndStatusTests(unittest.TestCase):
    def test_spec_guards_and_unconsumed_params_rejected(self):
        cpo = compile_preference_spec("cpo", _spec_kwargs())
        self.assertEqual(cpo.seed, 0)
        self.assertEqual(cpo.method, "cpo")
        self.assertEqual(cpo.loss_type, "sigmoid")
        with self.assertRaises(PreferenceTrainError):
            PreferenceTrainSpec(method="chosen_only_sft", beta=0.1, **_spec_kwargs())
        with self.assertRaises(PreferenceTrainError):
            PreferenceTrainSpec(method="cpo", simpo_gamma=0.5, **_spec_kwargs())
        with self.assertRaises(PreferenceTrainError):
            PreferenceTrainSpec(method="simpo", cpo_alpha=1.0, **_spec_kwargs())
        with self.assertRaises(PreferenceTrainError):
            PreferenceTrainSpec(method="dpo", label_smoothing=0.1, **_spec_kwargs())
        with self.assertRaises(PreferenceTrainError) as ctx_ls:
            PreferenceTrainSpec(method="cpo", label_smoothing=0.1, **_spec_kwargs())
        self.assertEqual(ctx_ls.exception.code, "UNSUPPORTED_LOSS_VARIANT")
        with self.assertRaises(PreferenceTrainError) as ctx:
            compile_preference_spec("cpo", {**_spec_kwargs(), "unknown_knob": 1})
        self.assertIn(ctx.exception.code, ("UNKNOWN_PARAMETER", "UNCONSUMED_PARAMETER"))
        # Unknown method refused.
        with self.assertRaises(PreferenceTrainError):
            compile_preference_spec("orpo", {})
        # Effective batch must be exact product, never silently rounded.
        with self.assertRaises(PreferenceTrainError):
            PreferenceTrainSpec(method="cpo", **_spec_kwargs(effective_batch_size=5, per_device_train_batch_size=2))
        # warmup must be < max_steps; seed=0 retained.
        with self.assertRaises(PreferenceTrainError):
            PreferenceTrainSpec(method="cpo", **_spec_kwargs(warmup_steps=4, max_steps=4))

    def test_r6_d2_ceiling_holds_for_direct_pair_compiler_callers(self):
        # Independent review P3: run_d2_comparison compiles its pair directly, so
        # the engineering ceiling must be enforced inside the pair compiler and
        # not only in compile_d2_specs.
        from xmodel_ext.adapters.training.preference_trl import _compile_d2_pair_specs
        for over in ({"max_steps": 65}, {"max_steps": 64, "effective_batch_size": 9}):
            with self.subTest(over=over):
                with self.assertRaises(PreferenceTrainError) as ctx:
                    _compile_d2_pair_specs(_spec_kwargs(**over))
                self.assertEqual(ctx.exception.code, "LONG_TRAINING_BUDGET_REFUSED")
        sft_spec, cpo_spec = _compile_d2_pair_specs(_spec_kwargs(max_steps=64, effective_batch_size=8))
        self.assertEqual((sft_spec.max_steps, cpo_spec.max_steps), (64, 64))

    def test_r41_preference_steps_alias_is_exact_and_conflict_rejected(self):
        spec = compile_preference_spec("cpo", _spec_kwargs(preference_steps=64, max_steps=64))
        self.assertEqual(spec.max_steps, 64)
        with self.assertRaises(PreferenceTrainError) as ctx:
            compile_preference_spec("cpo", _spec_kwargs(preference_steps=64, max_steps=32))
        self.assertEqual(ctx.exception.code, "AMBIGUOUS_PARAMETER")

    def test_r41_defaults_and_method_statuses_separate(self):
        sft = PreferenceTrainSpec(method="chosen_only_sft")
        cpo = PreferenceTrainSpec(method="cpo")
        self.assertEqual((sft.max_steps, sft.effective_batch_size), (64, 8))
        self.assertEqual((cpo.max_steps, cpo.effective_batch_size, cpo.warmup_steps), (64, 8, 4))
        self.assertAlmostEqual(cpo.learning_rate, 5e-6)
        statuses = preference_method_statuses()
        m = statuses["methods"]
        self.assertEqual(set(m), {"chosen_only_sft", "cpo", "simpo", "dpo"})
        for name in ("simpo", "dpo"):
            self.assertTrue(m[name]["listed_separately"])
            self.assertFalse(m[name]["in_primary_d2_pair"])
        self.assertFalse(m["cpo"]["top_level_trl_export"])
        self.assertEqual(m["cpo"]["implementation"], "trl.experimental.cpo.CPOTrainer")
        for name in m:
            self.assertEqual(m[name]["gpu_status"], "NOT_RUN")
            self.assertFalse(m[name]["training_authorized"])


class PreferenceTrlCpuEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        cls._tmp_cls = _tmpdir("06d-trl-cls-")
        cls.root_cls = Path(cls._tmp_cls.name)
        cls.tok = _make_tokenizer()
        cls.base_a = _write_tiny_base(cls.root_cls / "base_a", cls.tok, seed=123)
        cls.base_b = _write_tiny_base(cls.root_cls / "base_b", cls.tok, seed=999)
        # Real 06C J adapter trained on base_a (2 steps), frozen source never modified.
        fit_j = [
            dict(id=f"z{j}", role="FIT", direction="zh-my", group=f"jg-{j % 3}", origin="fixture",
                 source=f"中文源句 {j} 额外词", target=f"参考译文甲 {j} alpha")
            for j in range(6)
        ] + [
            dict(id=f"m{j}", role="FIT", direction="my-zh", group=f"jg-{j % 3}", origin="fixture",
                 source=f"myanmar source {j} delta", target=f"参考中文 {j} beta")
            for j in range(6)
        ]
        rec_j = {"profile": "1.8b", "rank": 4, "alpha": 8, "targets": "all", "max_steps": 2,
                 "learning_rate": 2e-3, "gradient_accumulation_steps": 2, "max_length": 256,
                 "seed": 0, "max_grad_norm": 1.0, "warmup_steps": 0}
        eff_j = compile_effective_config(rec_j, "V100", backend="hymt_hf", project_id=PID)
        cls.j_receipt, cls.j_adapter = nh.train_native_hf(
            eff_j, None, model_dir=str(cls.base_a), fit_rows=fit_j,
            output_dir=str(cls.root_cls / "j_adapter_run"), allow_cpu_fixture=True)
        cls.j_start_ref = StartRef(
            project_id=PID, label="J", step=cls.j_receipt.global_step,
            content_digest=cls.j_adapter.artifact_digest, base_digest=cls.j_receipt.base_digest,
            tokenizer_digest=cls.j_receipt.tokenizer_digest,
            adapter=nh.ADAPTER_MODE_WARM, kind="checkpoint")

    @classmethod
    def tearDownClass(cls):
        cls._tmp_cls.cleanup()

    def setUp(self):
        self._tmp = _tmpdir("06d-trl-t-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _train_kwargs(self, **over):
        kw = dict(model_dir=str(self.base_a), tokenizer=self.tok, allow_cpu_fixture=True)
        kw.update(over)
        return kw

    def test_lora_dropout_truthful_module_consumption(self):
        # SFT consumes non-zero lora_dropout on real nn.Dropout modules (readback verified).
        view = _mine_view(_fit_rows(6), target=4)
        sft_spec = compile_preference_spec("chosen_only_sft", _spec_kwargs(
            max_steps=1, effective_batch_size=2, per_device_train_batch_size=1,
            lora_dropout=0.1, warmup_steps=0))
        sft_res = train_preference(
            view, sft_spec, output_dir=str(self.root / "sft_dropout_01"),
            **self._train_kwargs())
        rec = sft_res.receipt
        self.assertEqual(rec.lora_dropout, 0.1)
        self.assertEqual(rec.consumption["native_config"]["lora_dropout_modules"], [0.1])
        self.assertTrue(rec.consumption["consumption_verified"])

        # CPO pins disable_dropout=True: TRL zeroes modules at init -> lora_dropout>0 refused pre-load.
        with self.assertRaises(PreferenceTrainError) as cm:
            compile_preference_spec("cpo", _spec_kwargs(lora_dropout=0.1))
        self.assertEqual(cm.exception.code, "UNCONSUMED_PARAMETER")

    def test_j_warm_start_pins_and_06c_verification(self):
        view = _mine_view(_fit_rows(6), target=4)
        # Bind view to J adapter start weights via a J-bound view: rebuild mining bound to start_adapter.
        rows = _fit_rows(6)
        refs = {r["source"]: r["target"] for r in rows}

        def rev(packet):
            ref = refs[packet["source"]]
            return {"packet_digest": packet["packet_digest"],
                    "verdict": "A_BETTER" if packet["option_a"] == ref else "B_BETTER", "reviewer_id": "r"}

        mined = mine_fit_errors(
            project_id=PID, fit_rows=rows, allow_cpu_fixture=True,
            student_candidates=[{"id": r["id"], "text": f"错误输出 {r['id']} wrong text", "status": "COMPLETE"} for r in rows],
            student_model_digest=self.j_adapter.artifact_digest,
            start_adapter=self.j_adapter, start_ref=self.j_start_ref,
            reviewer=rev, policy=BlindReviewPolicy(seed=0, use_chrf_prefilter=False),
            target_pairs_per_direction=4, max_fit_per_direction=20,
        )
        self.assertEqual(mined.status, "READY")
        jview = mined.view
        self.assertEqual(jview.start_mode, "adapter_warm_start")
        self.assertEqual(jview.start_weights_digest, self.j_adapter.artifact_digest)
        self.assertEqual(jview.start_ref_digest, self.j_start_ref.digest)

        spec = PreferenceTrainSpec(method="cpo", **_spec_kwargs(max_steps=2, effective_batch_size=4))
        res = train_preference(
            jview, spec, output_dir=str(self.root / "cpo_warm"), start_adapter=self.j_adapter,
            start_ref=self.j_start_ref, **self._train_kwargs())
        self.assertEqual(res.receipt.state, "COMPLETE")
        self.assertEqual(res.receipt.start_mode, "warm_start")
        self.assertEqual(res.receipt.start_weights_digest, self.j_adapter.artifact_digest)
        self.assertTrue(res.receipt.optimizer_reset)
        self.assertTrue(res.receipt.pre_update_adapter_matches_start)
        self.assertTrue(res.adapter.verify())

        # Mismatched start weights vs view pin refused before creating output dir.
        out_bad = self.root / "should_not_exist"
        with self.assertRaises(PreferenceTrainError) as ctx:
            train_preference(jview, spec, output_dir=str(out_bad), start_adapter=None,
                             **self._train_kwargs())
        self.assertIn(ctx.exception.code, ("START_WEIGHTS_MISMATCH", "START_MODE_MISMATCH"))
        self.assertFalse(out_bad.exists())

        # Wrong base model (base_b) with J adapter refused pre-start by 06C base pins.
        with self.assertRaises((PreferenceTrainError, ValueError)):
            train_preference(
                jview, spec, output_dir=str(self.root / "wrong_base_out"), start_adapter=self.j_adapter,
                start_ref=self.j_start_ref, **self._train_kwargs(model_dir=str(self.base_b)))

    def test_loss_direction_autograd_and_manual_cpo_formula(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from trl.experimental.cpo import CPOConfig, CPOTrainer
        from datasets import Dataset

        view = _mine_view(_fit_rows(6), target=4)
        spec = PreferenceTrainSpec(method="cpo", **_spec_kwargs(max_steps=2, effective_batch_size=4, beta=0.3, cpo_alpha=0.8))

        torch.manual_seed(11)
        base = nh.load_native_hf_base(str(self.base_a), dtype="float32", load_quantization="none",
                                      device="cpu", check_profile_size=False)
        peft = get_peft_model(base, LoraConfig(
            r=spec.rank, lora_alpha=spec.lora_alpha, lora_dropout=0.0,
            target_modules=list(spec.target_modules), task_type="CAUSAL_LM"))
        peft.config.use_cache = False

        rows = [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"], "pair_id": r["pair_id"]}
                for r in view.ordered_rows()[:4]]
        ccfg = CPOConfig(
            output_dir=str(self.root / "manual_probe_cfg"), max_steps=1, per_device_train_batch_size=4,
            use_cpu=True, bf16=False, fp16=False, tf32=False, max_length=spec.max_length, beta=spec.beta,
            cpo_alpha=spec.cpo_alpha, loss_type="sigmoid", label_smoothing=0.0, remove_unused_columns=False,
            gradient_checkpointing=False, save_strategy="no", report_to=[], disable_tqdm=True)
        trainer = CPOTrainer(model=peft, args=ccfg, train_dataset=Dataset.from_list(rows), processing_class=self.tok)
        batch = trainer.data_collator([trainer.train_dataset[i] for i in range(4)])

        # Manual CPO loss formula from raw model logits vs native CPOTrainer.compute_loss.
        manual = _manual_cpo_loss(peft, batch, spec.beta, spec.cpo_alpha)
        native = trainer.compute_loss(peft, dict(batch))
        self.assertAlmostEqual(float(manual), float(native), delta=1e-5)

        # Gradient direction w.r.t. logp_chosen / logp_rejected via autograd on actual model graph.
        ld = analyze_loss_direction(peft, batch, spec)
        self.assertTrue(ld["autograd_direction_verified"])
        self.assertTrue(ld["direction_ok"])
        self.assertTrue(all(g < 0 for g in ld["dloss_d_logp_chosen"]))
        self.assertTrue(all(g > 0 for g in ld["dloss_d_logp_rejected"]))
        self.assertLess(ld["swap_identity_max_abs_err"], 1e-5)
        self.assertEqual(ld["reference_policy"], "NONE_REFERENCE_FREE")

        # Pure SimPO manual formula matches and has zero NLL weight.
        sspec = PreferenceTrainSpec(method="simpo", **_spec_kwargs(beta=2.0, simpo_gamma=0.5))
        sld = analyze_loss_direction(peft, batch, sspec)
        self.assertTrue(sld["direction_ok"])
        self.assertTrue(all(g < 0 for g in sld["dloss_d_logp_chosen"]))
        self.assertTrue(all(g > 0 for g in sld["dloss_d_logp_rejected"]))
        self.assertAlmostEqual(sld["cpo_alpha"], 0.0)

    def test_masks_and_silent_truncation_and_eos_guards(self):
        view = _mine_view(_fit_rows(6), target=4)
        tok = self.tok
        # Craft a pair where chosen fits max_length but rejected would be truncated and lose EOS.
        raw_rows = [dict(r) for r in view.rows]
        raw_rows[0]["rejected"] = raw_rows[0]["rejected"] + " extra" * 60
        r0 = raw_rows[0]
        n_total_c = len(tok(r0["prompt"] + r0["chosen"] + tok.eos_token, add_special_tokens=False)["input_ids"])
        n_total_r = len(tok(r0["prompt"] + r0["rejected"] + tok.eos_token, add_special_tokens=False)["input_ids"])
        self.assertLess(n_total_c, 256)
        self.assertGreater(n_total_r, 256)
        raw_rows[0]["rejected"] = raw_rows[0]["rejected"] + " extra" * 60
        v_long = PreferenceView.create(
            project_id=view.project_id, namespace=view.namespace, rows=raw_rows, sample_order=view.sample_order,
            fit_source_digest=view.fit_source_digest, fit_admission_digest=view.fit_admission_digest,
            admission_mode=view.admission_mode, verified_admission=view.verified_admission,
            student_model_digest=view.student_model_digest, generation_digest=view.generation_digest,
            review_policy_digest=view.review_policy_digest, review_bundle_digest=view.review_bundle_digest,
            target_pairs_per_direction=view.target_pairs_per_direction, max_fit_per_direction=view.max_fit_per_direction,
        )
        out = self.root / "no_trunc_out"
        with self.assertRaises(PreferenceTrainError) as ctx:
            train_preference(v_long, PreferenceTrainSpec(method="cpo", **_spec_kwargs(max_length=256)),
                             output_dir=str(out), **self._train_kwargs())
        self.assertIn(ctx.exception.code, ("SEQUENCE_EXCEEDS_MAX_LENGTH", "NO_SILENT_TRUNCATION"))
        self.assertFalse(out.exists())

        # Embedded EOS inside completion refused.
        emb_rows = [dict(r) for r in view.rows]
        emb_rows[0]["rejected"] = emb_rows[0]["rejected"] + self.tok.eos_token
        v_emb = PreferenceView.create(
            project_id=view.project_id, namespace=view.namespace, rows=emb_rows, sample_order=view.sample_order,
            fit_source_digest=view.fit_source_digest, fit_admission_digest=view.fit_admission_digest,
            admission_mode=view.admission_mode, verified_admission=view.verified_admission,
            student_model_digest=view.student_model_digest, generation_digest=view.generation_digest,
            review_policy_digest=view.review_policy_digest, review_bundle_digest=view.review_bundle_digest,
        )
        with self.assertRaises(PreferenceTrainError) as ctx2:
            train_preference(v_emb, PreferenceTrainSpec(method="cpo", **_spec_kwargs()),
                             output_dir=str(self.root / "eos_out"), **self._train_kwargs())
        self.assertEqual(ctx2.exception.code, "EMBEDDED_EOS")

        # Valid short run verifies all masks on dataset and collated batches.
        sres = train_preference(view, PreferenceTrainSpec(method="chosen_only_sft", **_spec_kwargs(max_steps=1)),
                                output_dir=str(self.root / "mask_sft"), **self._train_kwargs())
        mv = sres.receipt.mask_verification
        self.assertTrue(mv["all_prompts_masked"] and mv["all_eos_supervised"] and mv["no_truncation"])
        self.assertEqual(mv["checked_rows"], len(view.rows))
        self.assertGreater(mv["batches_checked"], 0)

    def test_budget_no_padding_and_repeat_accounting(self):
        view = _mine_view(_fit_rows(4), target=4)  # 8 pairs total
        spec_big = PreferenceTrainSpec(method="cpo", **_spec_kwargs(max_steps=4, effective_batch_size=8))
        out = self.root / "budget_blocked"
        with self.assertRaises(PreferenceTrainError) as ctx:
            train_preference(view, spec_big, output_dir=str(out), **self._train_kwargs())
        self.assertEqual(ctx.exception.code, "INSUFFICIENT_PAIRS_NO_PADDING")
        self.assertFalse(out.exists())

        # Per-step effective batch larger than unique pairs refused even if repeats allowed.
        spec_step = PreferenceTrainSpec(method="cpo", allow_sample_repeat=True,
                                        **_spec_kwargs(max_steps=2, effective_batch_size=16))
        with self.assertRaises(PreferenceTrainError) as ctx2:
            train_preference(view, spec_step, output_dir=str(self.root / "b2"), **self._train_kwargs())
        self.assertEqual(ctx2.exception.code, "INSUFFICIENT_PAIRS_NO_PADDING")

        # allow_sample_repeat=True explicitly: order still deterministic and repeats honestly reported.
        spec_rep = PreferenceTrainSpec(method="cpo", allow_sample_repeat=True,
                                       **_spec_kwargs(max_steps=3, effective_batch_size=4))
        rep = train_preference(view, spec_rep, output_dir=str(self.root / "rep_ok"), **self._train_kwargs())
        self.assertEqual(rep.receipt.unique_pairs_drawn, 8)
        self.assertEqual(rep.receipt.repeated_draws, 4)
        self.assertFalse(rep.receipt.zero_sample_repeat)
        self.assertEqual(rep.receipt.consumed_pair_ids,
                         tuple(list(view.sample_order) + list(view.sample_order[:4])))

    def test_d2_matched_chosen_sft_vs_cpo_order_budget_reload_and_interop(self):
        view = _mine_view(_fit_rows(8), target=8)  # 16 pairs
        params = _spec_kwargs(max_steps=4, effective_batch_size=4, learning_rate=1e-3, warmup_steps=0)
        report = run_d2_comparison(
            view, output_root=str(self.root / "d2_run"), params=params, **self._train_kwargs())
        self.assertIsInstance(report, PreferenceD2Report)
        d = report.to_dict()
        self.assertEqual(set(d["arms"]), {"chosen_only_sft", "cpo"})
        self.assertNotIn("simpo", d["arms"])
        self.assertNotIn("dpo", d["arms"])
        self.assertEqual(set(d["separate_method_status"]), {"simpo", "dpo"})
        for m in ("simpo", "dpo"):
            self.assertFalse(d["separate_method_status"][m]["in_primary_d2_pair"])
            self.assertEqual(d["separate_method_status"][m]["run_status"], "NOT_RUN")
            self.assertEqual(d["separate_method_status"][m]["gpu_status"], "NOT_RUN")
        self.assertFalse(d["separate_method_status"]["simpo"]["r41_trigger_met"])
        self.assertTrue(d["separate_method_status"]["simpo"]["r41_trigger_condition"])

        mc = d["matched_controls"]
        self.assertTrue(mc["same_sample_order"])
        self.assertTrue(mc["consumed_pair_ids_equal"])
        self.assertTrue(mc["chosen_supervised_token_ids_equal"])
        self.assertTrue(mc["zero_sample_repeat"])
        self.assertTrue(mc["same_start_weights"])
        self.assertEqual(mc["effective_batch_size"], 4)
        self.assertEqual(mc["max_steps"], 4)

        sft_r = PreferenceTrainReceipt.from_dict(d["arms"]["chosen_only_sft"]["receipt"])
        cpo_r = PreferenceTrainReceipt.from_dict(d["arms"]["cpo"]["receipt"])
        expected_order = list(view.sample_order[:16])
        self.assertEqual(sft_r.consumed_pair_ids, tuple(expected_order))
        self.assertEqual(cpo_r.consumed_pair_ids, tuple(expected_order))
        self.assertEqual(sft_r.chosen_tokens, cpo_r.chosen_tokens)
        self.assertEqual(sft_r.actual_tokens, cpo_r.actual_tokens)
        self.assertEqual(sft_r.chosen_token_ids_digest, cpo_r.chosen_token_ids_digest)
        self.assertTrue(sft_r.base_unchanged and cpo_r.base_unchanged)
        self.assertTrue(sft_r.adapter_moved and cpo_r.adapter_moved)
        self.assertTrue(sft_r.reload["reproduced"] and cpo_r.reload["reproduced"])
        self.assertTrue(sft_r.consumption["consumption_verified"] and cpo_r.consumption["consumption_verified"])
        # Empirical direction on fixed probe: SFT chosen NLL drops; CPO preferred margin rises.
        self.assertLess(sft_r.loss_direction["chosen_nll_delta"], 0.0)
        self.assertGreater(cpo_r.loss_direction["score_margin_delta"], 0.0)

        # Report refuses to auto-declare quality winner or adoption from training losses.
        self.assertEqual(d["adoption"], "NOT_DETERMINED")
        self.assertIsNone(d["winner_model"])
        self.assertEqual(d["quality_conclusion"], "NOT_EVALUATED_REQUIRES_E1_DEV")
        self.assertFalse(d["holdout_read"])
        self.assertFalse(d["training_authorized"])

        # 06C Adapter object round-trip and 06C train_native_hf warm-start from our CPO adapter!
        cpo_adapter_path = d["arms"]["cpo"]["adapter"]["path"]
        self.assertEqual(digest(nh._files(cpo_adapter_path)), d["arms"]["cpo"]["adapter"]["artifact_digest"])
        nh.inspect_start_adapter(cpo_adapter_path)
        eff_next = compile_effective_config(
            {"profile": "1.8b", "rank": 4, "alpha": 8, "targets": "all", "max_steps": 1,
             "learning_rate": 2e-3, "gradient_accumulation_steps": 2, "max_length": 256,
             "seed": 0, "max_grad_norm": 1.0, "warmup_steps": 0},
            "V100", backend="hymt_hf", project_id=PID)
        fit_sft = [{"id": f"s{i}", "role": "FIT", "direction": ("zh-my" if i % 2 == 0 else "my-zh"),
                    "group": f"sg{i}", "origin": "fixture", "source": f"src {i}", "target": f"tgt {i}"}
                   for i in range(4)]
        sr_after = StartRef(
            project_id=PID, label="D2CPO", step=cpo_r.global_step,
            content_digest=d["arms"]["cpo"]["adapter"]["artifact_digest"],
            base_digest=cpo_r.base_digest, tokenizer_digest=cpo_r.tokenizer_digest,
            adapter=nh.ADAPTER_MODE_WARM, kind="checkpoint")
        r_next, a_next = nh.train_native_hf(
            eff_next, sr_after, model_dir=str(self.base_a), adapter_dir=cpo_adapter_path,
            fit_rows=fit_sft, output_dir=str(self.root / "sft_after_cpo"), allow_cpu_fixture=True)
        self.assertEqual(r_next.actual_updates, 1)
        self.assertTrue(a_next.verify())

    def test_simpo_dpo_real_cpu_routes_and_separate_statuses(self):
        view = _mine_view(_fit_rows(6), target=4)
        simpo_spec = PreferenceTrainSpec(method="simpo", **_spec_kwargs(beta=2.0, simpo_gamma=0.5, max_steps=2))
        sr = train_preference(view, simpo_spec, output_dir=str(self.root / "simpo_only"), **self._train_kwargs())
        self.assertEqual(sr.receipt.method, "simpo")
        self.assertEqual(sr.receipt.cpo_alpha, 0.0)
        self.assertTrue(sr.receipt.average_log_prob)
        self.assertEqual(sr.receipt.reference_policy, "NONE_REFERENCE_FREE")
        self.assertTrue(sr.receipt.loss_direction["direction_ok"])
        self.assertTrue(sr.adapter.verify())

        dpo_spec = PreferenceTrainSpec(method="dpo", **_spec_kwargs(beta=0.1, max_steps=2))
        dr = train_preference(view, dpo_spec, output_dir=str(self.root / "dpo_only"), **self._train_kwargs())
        self.assertEqual(dr.receipt.method, "dpo")
        self.assertTrue(dr.receipt.reference_policy_frozen)
        self.assertTrue(dr.receipt.reload["reproduced"])
        self.assertTrue(dr.receipt.loss_direction["direction_ok"])
        # Fresh LoRA B=0 with base reference starts at log(2) DPO loss.
        self.assertAlmostEqual(dr.receipt.loss_direction["pre_probe"]["preference_loss"], math.log(2), delta=1e-4)
        self.assertTrue(dr.adapter.verify())

        # Warm-start DPO without explicit plain reference model refused (never wrong ref policy).
        rows = _fit_rows(6)
        refs = {r["source"]: r["target"] for r in rows}
        mined = mine_fit_errors(
            project_id=PID, fit_rows=rows, allow_cpu_fixture=True,
            student_candidates=[{"id": r["id"], "text": "bad " + r["id"], "status": "COMPLETE"} for r in rows],
            student_model_digest=self.j_adapter.artifact_digest, start_adapter=self.j_adapter,
            reviewer=lambda p: {"packet_digest": p["packet_digest"],
                                "verdict": "A_BETTER" if p["option_a"] == refs[p["source"]] else "B_BETTER",
                                "reviewer_id": "r"},
            target_pairs_per_direction=4, policy=BlindReviewPolicy(use_chrf_prefilter=False))
        with self.assertRaises(PreferenceTrainError) as ctx:
            train_preference(mined.view, dpo_spec, output_dir=str(self.root / "dpo_warm_refused"),
                             start_adapter=self.j_adapter, **self._train_kwargs())
        self.assertEqual(ctx.exception.code, "DPO_REFERENCE_POLICY_REQUIRED")

        # Opt-in probes listed separately, never mixed into primary D2 arms; trigger flag still honest.
        rep = run_d2_comparison(
            view, output_root=str(self.root / "d2_with_separate"), params=_spec_kwargs(max_steps=2, effective_batch_size=4),
            run_simpo=True, run_dpo=True, **self._train_kwargs())
        d = rep.to_dict()
        self.assertEqual(set(d["arms"]), {"chosen_only_sft", "cpo"})
        self.assertEqual(d["separate_method_status"]["simpo"]["run_status"], "CPU_FIXTURE_VERIFIED")
        self.assertEqual(d["separate_method_status"]["dpo"]["run_status"], "CPU_FIXTURE_VERIFIED")
        self.assertFalse(d["separate_method_status"]["simpo"]["r41_trigger_met"])
        self.assertEqual(d["separate_method_status"]["simpo"]["gpu_status"], "NOT_RUN")
        self.assertIsNotNone(d["separate_method_status"]["dpo"]["probe_receipt_digest"])

    def test_sequence_kd_projection_training_matches_chosen_sft_masks_and_losses(self):
        view = _mine_view(_fit_rows(6), target=4)
        proj = project_sequence_kd(view)
        spec = PreferenceTrainSpec(method="chosen_only_sft", **_spec_kwargs(
            max_steps=2, effective_batch_size=4, per_device_train_batch_size=2, gradient_accumulation_steps=2))
        a = train_preference(view, spec, output_dir=str(self.root / "chosen_sft_a"), **self._train_kwargs())
        b = train_sequence_kd_projection(proj, spec, output_dir=str(self.root / "seqkd_b"), **self._train_kwargs())
        self.assertEqual(a.receipt.consumed_pair_ids, b.receipt.consumed_pair_ids)
        self.assertEqual(a.receipt.supervised_token_ids_digest, b.receipt.supervised_token_ids_digest)
        self.assertEqual(a.receipt.chosen_token_ids_digest, b.receipt.chosen_token_ids_digest)
        self.assertEqual(a.receipt.chosen_tokens, b.receipt.chosen_tokens)
        self.assertEqual(a.receipt.actual_tokens, b.receipt.actual_tokens)
        for la, lb in zip(a.receipt.loss_history, b.receipt.loss_history):
            self.assertAlmostEqual(la, lb, delta=1e-5)
        self.assertEqual(b.receipt.sequence_kd_projection_digest, proj.digest)
        # config_digest is hex64 (never int 0 under seed=0) and independent of output_dir path.
        for r in (a.receipt, b.receipt):
            cd = r.consumption["config_digest"]
            self.assertIsInstance(cd, str)
            self.assertEqual(len(cd), 64)
        self.assertEqual(a.receipt.consumption["config_digest"], b.receipt.consumption["config_digest"])

    def test_nonfinite_weights_existing_output_and_cuda_refusal(self):
        view = _mine_view(_fit_rows(6), target=4)
        spec = PreferenceTrainSpec(method="cpo", **_spec_kwargs(max_steps=1))
        # Existing output dir refused before training.
        existing = self.root / "already"
        existing.mkdir()
        with self.assertRaises(PreferenceTrainError):
            train_preference(view, spec, output_dir=str(existing), **self._train_kwargs())

        # NaN base model weights refused pre-start.
        base_nan = nh.load_native_hf_base(str(self.base_a), dtype="float32", load_quantization="none",
                                          device="cpu", check_profile_size=False)
        next(base_nan.parameters()).data.view(-1)[0] = float("nan")
        out_nan = self.root / "nan_out"
        with self.assertRaises((PreferenceTrainError, ValueError)):
            train_preference(view, spec, base_model=base_nan, tokenizer=self.tok,
                             output_dir=str(out_nan), allow_cpu_fixture=True)
        self.assertFalse(out_nan.exists())

        # CUDA spec refused explicitly (never silently run or claim GPU evidence).
        with self.assertRaises(PreferenceTrainError):
            PreferenceTrainSpec(method="cpo", device="cuda", **_spec_kwargs())
        # approve_gpu=True on CPU-only route refused pre-start (never silently accepted).
        out_gpu_flag = self.root / "gpu_flag_out"
        with self.assertRaises(PreferenceTrainError) as ctx_ga:
            train_preference(view, spec, output_dir=str(out_gpu_flag), approve_gpu=True, **self._train_kwargs())
        self.assertEqual(ctx_ga.exception.code, "GPU_APPROVAL_ON_CPU_ROUTE_REFUSED")
        self.assertFalse(out_gpu_flag.exists())


def _make_tokenizer_alt():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    corpus = [f"完全不同的 词表 {i} token 另一个 {i % 3}\n" for i in range(50)]
    raw = Tokenizer(models.BPE(unk_token="<unk2>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=150, special_tokens=["<unk2>", "<pad2>", "<eos2>"]))
    return PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk2>", pad_token="<pad2>", eos_token="<eos2>")


class FrozenStudentAndChatTemplateTests(unittest.TestCase):
    def test_in_memory_frozen_student_greedy_generation_and_06c_prompt_parity(self):
        with _tmpdir("06d-stu-") as tmp:
            root = Path(tmp)
            tok = _make_tokenizer()
            base_dir = _write_tiny_base(root / "base", tok, seed=42)
            model = nh.load_native_hf_base(str(base_dir), dtype="float32", load_quantization="none",
                                           device="cpu", check_profile_size=False)
            fit = _fit_rows(6)
            refs = {r["source"]: r["target"] for r in fit}

            def reviewer_ok(packet):
                ref = refs[packet["source"]]
                v = "A_BETTER" if packet["option_a"] == ref else "B_BETTER"
                return {"packet_digest": packet["packet_digest"], "verdict": v, "reviewer_id": "blind"}

            res = mine_fit_errors(
                project_id=PID, fit_rows=fit, allow_cpu_fixture=True, student_model=model, tokenizer=tok,
                student_model_digest=None, reviewer=reviewer_ok,
                policy=BlindReviewPolicy(seed=1, use_chrf_prefilter=False),
                target_pairs_per_direction=2, max_fit_per_direction=12,
                generation_controls={"do_sample": False, "max_new_tokens": 8},
            )
            self.assertTrue(res.provenance["weights_verified_during_mining"])
            self.assertFalse(res.provenance["student_training_flag_after_generation"])
            self.assertFalse(model.training)
            if res.status == "READY":
                by_src = {r["source"]: r for r in fit}
                for pr in res.view.rows:
                    er = by_src[pr["source"]]
                    enc_ids = nh.encode_translation(tok, er, 512, False)
                    self.assertEqual(tok(pr["prompt"], add_special_tokens=False)["input_ids"], list(enc_ids))

            def mutating_gen(items):
                import torch
                with torch.no_grad():
                    next(model.parameters()).add_(0.01)
                return [{"id": it["id"], "text": "x", "status": "COMPLETE"} for it in items]

            with self.assertRaises(PreferenceContractError) as ctx:
                mine_fit_errors(
                    project_id=PID, fit_rows=fit, allow_cpu_fixture=True, student_model=model, tokenizer=tok,
                    student_generator=mutating_gen, reviewer=reviewer_ok,
                    target_pairs_per_direction=1, max_fit_per_direction=12,
                )
            self.assertEqual(ctx.exception.code, "STUDENT_WEIGHTS_CHANGED")

    def test_chat_template_prompt_view_runs_cpo_with_masks_and_cross_tokenizer_projection(self):
        with _tmpdir("06d-chat-") as tmp:
            root = Path(tmp)
            tok = _make_tokenizer()
            base_dir = _write_tiny_base(root / "base", tok, seed=55)
            fit = _fit_rows(6)
            refs = {r["source"]: r["target"] for r in fit}
            mined = mine_fit_errors(
                project_id=PID, fit_rows=fit, allow_cpu_fixture=True,
                student_candidates=[{"id": r["id"], "text": f"错误句 {r['id']} wrong", "status": "COMPLETE"} for r in fit],
                student_model_digest=digest("s"), tokenizer=tok,
                reviewer=lambda p: {"packet_digest": p["packet_digest"],
                                    "verdict": "A_BETTER" if p["option_a"] == refs[p["source"]] else "B_BETTER",
                                    "reviewer_id": "r"},
                policy=BlindReviewPolicy(use_chrf_prefilter=False), target_pairs_per_direction=4,
            )
            self.assertEqual(mined.status, "READY")
            v = mined.view
            by_src = {r["source"]: r for r in fit}
            for pr in v.rows:
                enc_ids = nh.encode_translation(tok, by_src[pr["source"]], 512, False)
                self.assertEqual(tok(pr["prompt"], add_special_tokens=False)["input_ids"], list(enc_ids))

            spec = PreferenceTrainSpec(method="cpo", **_spec_kwargs(max_steps=2, effective_batch_size=4))
            r = train_preference(v, spec, output_dir=str(root / "chat_cpo"), model_dir=str(base_dir),
                                 tokenizer=tok, allow_cpu_fixture=True)
            self.assertTrue(r.receipt.mask_verification["all_prompts_masked"])
            self.assertTrue(r.receipt.reload["reproduced"])

            tok2 = _make_tokenizer_alt()
            proj = project_sequence_kd(v)
            for ex in proj.training_examples():
                pi = tok2(ex["prompt"], add_special_tokens=False)["input_ids"]
                full = tok2(ex["prompt"] + ex["completion"] + tok2.eos_token, add_special_tokens=False)["input_ids"]
                self.assertEqual(full[:len(pi)], pi)
                self.assertEqual(full[-1], tok2.eos_token_id)
                self.assertGreater(len(full) - len(pi), 1)


    def test_bfloat16_state_digest_device_inputs_and_generate_error_wrap(self):
        import torch
        from unittest.mock import patch
        from xmodel_ext.data.processing.preference import _model_state_digest

        with _tmpdir("06d-bf16-") as tmp:
            root = Path(tmp)
            tok = _make_tokenizer()
            base_dir = _write_tiny_base(root / "base", tok, seed=77)
            model = nh.load_native_hf_base(str(base_dir), dtype="float32", load_quantization="none",
                                           device="cpu", check_profile_size=False)
            # Add bfloat16 buffer + non-contiguous bfloat16 tensor state: .numpy() would TypeError on bf16.
            model.register_buffer("bf_buf", torch.tensor([1.5, -2.25, 3.75, -0.5], dtype=torch.bfloat16))
            d0 = _model_state_digest(model)
            self.assertEqual(len(d0), 64)

            # Non-contiguous slice digest also works on bfloat16.
            big = torch.zeros((4, 4), dtype=torch.bfloat16)
            big[:, 1::2] = 1.25
            cls = type("DummyMod", (), {})
            dm = cls()
            dm.state_dict = lambda: {"noncontig": big[:, 1::2], "scalar_bf16": torch.tensor(1.25, dtype=torch.bfloat16)}
            dd = _model_state_digest(dm)
            self.assertEqual(len(dd), 64)

            fit = _fit_rows(4)
            refs = {r["source"]: r["target"] for r in fit}
            reviewer = lambda p: {"packet_digest": p["packet_digest"],
                                  "verdict": "A_BETTER" if p["option_a"] == refs[p["source"]] else "B_BETTER",
                                  "reviewer_id": "r"}

            # Spy on generate to confirm input_ids & attention_mask are on model device and attention_mask passed.
            real_generate = model.generate
            calls = []

            def spy_generate(*args, **kwargs):
                mdev = next(model.parameters()).device
                self.assertEqual(kwargs["input_ids"].device, mdev)
                self.assertIn("attention_mask", kwargs)
                self.assertEqual(kwargs["attention_mask"].device, mdev)
                calls.append(True)
                return real_generate(*args, **kwargs)

            with patch.object(model, "generate", side_effect=spy_generate):
                res = mine_fit_errors(
                    project_id=PID, fit_rows=fit, allow_cpu_fixture=True, student_model=model, tokenizer=tok,
                    student_model_digest=None, reviewer=reviewer,
                    policy=BlindReviewPolicy(seed=2, use_chrf_prefilter=False),
                    target_pairs_per_direction=1, max_fit_per_direction=8,
                    generation_controls={"do_sample": False, "max_new_tokens": 4},
                )
            self.assertEqual(len(calls), sum(res.fit_drawn_by_direction.values()))
            self.assertTrue(res.provenance["candidate_weights_verified"])
            self.assertTrue(res.provenance["model_weights_unchanged_verified"])
            self.assertEqual(res.provenance["student_candidate_source"], "INTERNAL_MODEL_GREEDY_GENERATE")

            # bfloat16 buffer value change changes state digest and restore returns to exact original digest.
            with torch.no_grad():
                orig = model.bf_buf.clone()
                model.bf_buf[0] = torch.tensor(9.25, dtype=torch.bfloat16)
                d_changed = _model_state_digest(model)
                self.assertNotEqual(d_changed, d0)
                model.bf_buf.copy_(orig)
            self.assertEqual(_model_state_digest(model), d0)

            # Model.generate device/type RuntimeError wrapped in contract error code STUDENT_GENERATION_FAILED.
            with patch.object(model, "generate", side_effect=RuntimeError("simulated device mismatch")):
                with self.assertRaises(PreferenceContractError) as ctx_gen:
                    mine_fit_errors(
                        project_id=PID, fit_rows=fit, allow_cpu_fixture=True, student_model=model, tokenizer=tok,
                        student_model_digest=None, reviewer=reviewer,
                        target_pairs_per_direction=1, max_fit_per_direction=8,
                    )
            self.assertEqual(ctx_gen.exception.code, "STUDENT_GENERATION_FAILED")


class R41DefaultBudgetTinyTest(unittest.TestCase):
    def test_r41_default_64_steps_eff_batch_8_512_pairs_zero_repeat(self):
        """Exact R41 D2 budget (512 pairs = 256/direction, eff batch 8, 64 steps) on tiny CPU Llama."""
        with _tmpdir("06d-r41-64x8-") as tmp:
            root = Path(tmp)
            tok = _make_tokenizer()
            base_dir = _write_tiny_base(root / "base", tok, seed=321)
            view = _mine_view(_fit_rows(256), target=256)
            self.assertEqual(len(view.rows), 512)
            report = run_d2_comparison(
                view, output_root=str(root / "d2"),
                params=dict(rank=4, lora_alpha=8, target_modules="all", max_length=256, seed=0),
                model_dir=str(base_dir), tokenizer=tok, allow_cpu_fixture=True)
            d = report.to_dict()
            sft = PreferenceTrainReceipt.from_dict(d["arms"]["chosen_only_sft"]["receipt"])
            cpo = PreferenceTrainReceipt.from_dict(d["arms"]["cpo"]["receipt"])
            self.assertEqual(sft.actual_updates, 64)
            self.assertEqual(cpo.actual_updates, 64)
            self.assertEqual(sft.effective_batch_size, 8)
            self.assertEqual(len(sft.consumed_pair_ids), 512)
            self.assertEqual(sft.consumed_pair_ids, tuple(view.sample_order))
            self.assertEqual(sft.consumed_pair_ids, cpo.consumed_pair_ids)
            self.assertEqual(sft.unique_pairs_drawn, 512)
            self.assertEqual(sft.repeated_draws, 0)
            self.assertTrue(d["matched_controls"]["zero_sample_repeat"])
            self.assertEqual(sft.chosen_tokens, cpo.chosen_tokens)
            self.assertTrue(sft.reload["reproduced"] and cpo.reload["reproduced"])


def _manual_cpo_loss(model, batch, beta, cpo_alpha):
    import torch
    from torch.nn import functional as F

    def logps(x, att, lab):
        lg = model(input_ids=x, attention_mask=att, use_cache=False).logits.float()
        sl = lg[:, :-1, :]
        slb = lab[:, 1:]
        m = slb.ne(-100)
        lp = F.log_softmax(sl, dim=-1).gather(-1, slb.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return (lp * m).sum(-1), -((lp * m).sum() / m.sum())

    lc_s, _ = logps(batch["chosen_input_ids"], batch.get("chosen_attention_mask"), batch["chosen_labels"])
    lr_s, _ = logps(batch["rejected_input_ids"], batch.get("rejected_attention_mask"), batch["rejected_labels"])
    _, nll_c = logps(batch["chosen_input_ids"], batch.get("chosen_attention_mask"), batch["chosen_labels"])
    losses = -F.logsigmoid(beta * (lc_s - lr_s))
    return losses.mean() + cpo_alpha * nll_c


if __name__ == "__main__":
    unittest.main()
