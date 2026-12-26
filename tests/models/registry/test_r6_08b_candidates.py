"""R6 08B candidate registration, merge, FP16/Q8/Q4 derivation, reload and lifecycle tests.

Real tiny Qwen3 CPU models + real PEFT LoRA weights (2 CPU AdamW updates on local
engineering prompts). No GPU, no network downloads, no holdout data.
"""
import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

import torch

from xmodel_ext.adapters.training import _files
from xmodel_ext.contracts import canonical, digest, loads
from xmodel_ext.models.lineage import build_model_detail
from xmodel_ext.models.registry import ModelImportRegistry, ModelRevision
from xmodel_ext.models.registry.candidates import (
    CANDIDATE_LINEAGE_SCHEMA,
    CandidateConflictError,
    CandidateModelService,
    CandidateParentError,
    CandidateTransformError,
    MergeEquivalenceError,
    QuantizationDegradationError,
    create_candidate_router,
)


def _ref(rev):
    return {"project_id": rev["project_id"], "kind": "model", "id": rev["id"],
            "revision": rev["revision"], "digest": rev["digest"]}


def _make_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    raw = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "hello": 3, "world": 4}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")


def _make_tiny_qwen3(seed, out_dir):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg = Qwen3Config(
            vocab_size=5, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=32,
            pad_token_id=1, eos_token_id=2, use_cache=False, tie_word_embeddings=True,
        )
        model = Qwen3ForCausalLM(cfg).cpu().eval()
    model.config._name_or_path = str(out_dir.resolve())
    tok = _make_tokenizer()
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    return out_dir, tok


def _train_tiny_lora(base_dir, adapter_dir):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base_dir = str(Path(base_dir).resolve())
    model = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False, dtype=torch.float32).cpu()
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
    lcfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
                      bias="none", task_type="CAUSAL_LM")
    pm = get_peft_model(model, lcfg)
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=0.05)
    inputs = tok("hello world", return_tensors="pt", add_special_tokens=False)
    for _ in range(2):
        opt.zero_grad()
        out = pm(**inputs, labels=inputs["input_ids"])
        out.loss.backward()
        opt.step()
    pm.eval()
    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    pm.save_pretrained(adapter_dir, safe_serialization=True)
    tok.save_pretrained(adapter_dir)
    return adapter_dir


def _rewrite_adapter_base(adapter_src, adapter_dst, declared_base):
    dst = Path(adapter_dst)
    shutil.copytree(adapter_src, dst)
    cfg_path = dst / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = declared_base
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return dst


class Candidate08BTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls._src_tmp = tempfile.TemporaryDirectory()
        src = Path(cls._src_tmp.name)
        cls.src_root = src
        cls.base_a_dir, cls.tok = _make_tiny_qwen3(42, src / "base-a")
        cls.adapter_a_dir = _train_tiny_lora(cls.base_a_dir, src / "adapter-a")

    @classmethod
    def tearDownClass(cls):
        cls._src_tmp.cleanup()
        torch.set_num_threads(cls._prev_threads)

    def setUp(self):
        torch.set_num_threads(1)
        self.pid = "proj-08b"
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        self.registry = ModelImportRegistry(self.work / "model-import", approved_roots=[self.work, self.src_root])
        pv = self.registry.preview(source=str(self.base_a_dir), project_id=self.pid,
                                   artifact_kind="BASE_WEIGHTS", license="apache-2.0")
        self.base_rev = self.registry.commit(pv, project_id=self.pid, model_id="base-qwen3-a",
                                             id="baseQwen3A", request_key="imp-base-a")
        self.service = CandidateModelService(self.registry, self.work / "derived")

    def tearDown(self):
        self.tmp.cleanup()

    def candidate(self, name="cand-main", adapter_dir=None, parent=None, **extra):
        base = {"project_id": self.pid, "name": name,
                "adapter_path": str(adapter_dir or self.adapter_a_dir),
                "parent_ref": _ref(parent or self.base_rev)}
        base.update(extra)
        return base

    def model_count(self, pid=None):
        with self.registry._connect() as db:
            return db.execute("SELECT COUNT(*) FROM model_revisions WHERE project_id=?",
                              (pid or self.pid,)).fetchone()[0]

    def test_01_register_adapter_and_parent_chain(self):
        before_count = self.model_count()
        res = self.service.execute(self.candidate(), {"kind": "REGISTER_ADAPTER"}, request_key="reg-adp-1")
        self.assertIsInstance(res.revision, ModelRevision)
        self.assertIsInstance(res.lineage, dict)
        rev, lin = res
        self.assertIs(rev, res.revision)
        self.assertIs(lin, res.lineage)
        self.assertEqual(rev["artifact_kind"], "ADAPTER")
        self.assertEqual(rev["parent_ref"]["id"], self.base_rev["id"])
        self.assertEqual(res.receipt["model_revisions_published"], 1)
        self.assertTrue(res.receipt["base_unchanged"])
        self.assertFalse(res.receipt["base_replaced"])
        self.assertEqual(self.model_count(), before_count + 1)
        self.assertEqual(lin["schema"], CANDIDATE_LINEAGE_SCHEMA)
        self.assertEqual(lin["base_state"], "RESOLVED")
        self.assertEqual(lin["base_ref"]["id"], self.base_rev["id"])
        self.assertTrue(lin["complete"])
        self.assertEqual(lin["cycles"], [])
        body = {k: v for k, v in lin.items() if k != "lineage_digest"}
        self.assertEqual(digest(body), lin["lineage_digest"])
        # Parent chain in 08B lineage walks adapter -> base.
        self.assertEqual(len(lin["chain"]), 2)
        self.assertEqual(lin["chain"][1]["id"], self.base_rev["id"])
        self.assertTrue(self.registry.verify_model(self.pid, rev["id"], revision=rev["revision"])["ok"])
        # Existing registry-only 02B detail resolves parent without custom args.
        d_std = build_model_detail(_ref(rev), registry=self.registry)
        self.assertEqual(d_std["lineage"]["base_state"], "RESOLVED")
        self.assertEqual(d_std["lineage"]["base_ref"]["id"], self.base_rev["id"])

    def test_02_missing_parent_fails_closed_and_never_falls_back(self):
        # Explicit nonexistent parent_ref while base A IS present in project.
        missing_ref = {"project_id": self.pid, "kind": "model", "id": "noSuchBaseModel", "revision": 1}
        c1 = self.candidate(name="cand-missing-1", parent_ref=missing_ref)
        count_before = self.model_count()
        base_files_before = _files(self.base_a_dir)
        with self.assertRaises(CandidateParentError) as ctx:
            self.service.execute(c1, {"kind": "MERGE"}, request_key="miss-1")
        exc = ctx.exception
        self.assertIn(exc.code, ("PARENT_NOT_FOUND", "PARENT_REVISION_MISMATCH", "MISSING_PARENT"))
        self.assertIsNotNone(exc.receipt)
        self.assertEqual(exc.receipt["status"], "FAILED")
        self.assertTrue(exc.receipt["base_unchanged"])
        self.assertEqual(exc.receipt["model_revisions_published"], 0)
        self.assertEqual(self.model_count(), count_before)
        self.assertEqual(_files(self.base_a_dir), base_files_before)

        # Unresolvable declared base and no explicit parent_ref: must NOT pick base A.
        adp_orphan = _rewrite_adapter_base(self.adapter_a_dir, self.work / "adp-orphan",
                                           str(self.work / "nonexistent-base-dir"))
        c2 = {"project_id": self.pid, "name": "cand-missing-2", "adapter_path": str(adp_orphan)}
        with self.assertRaises(CandidateParentError):
            self.service.execute(c2, {"kind": "MERGE"}, request_key="miss-2")
        self.assertEqual(self.model_count(), count_before)
        self.assertEqual(_files(self.base_a_dir), base_files_before)
        runs = self.service.list_transform_runs(self.pid)
        failed = [r for r in runs if r["status"] == "FAILED"]
        self.assertGreaterEqual(len(failed), 2)
        self.assertTrue(all(r["receipt"]["base_unchanged"] for r in failed))

    def test_03_wrong_base_and_cross_project_and_revision_digest_pin_rejected(self):
        # Adapter config declares a different local path than parent base A.
        adp_wrong = _rewrite_adapter_base(self.adapter_a_dir, self.work / "adp-wrong-decl",
                                          str(self.work / "some-other-base-model"))
        with self.assertRaises(CandidateParentError) as ctx:
            self.service.execute(self.candidate(name="cand-wrong-1", adapter_dir=adp_wrong),
                                 {"kind": "REGISTER_ADAPTER"})
        self.assertEqual(ctx.exception.code, "DECLARED_BASE_MISMATCH")

        # Cross-project parent ref.
        cross_ref = {**_ref(self.base_rev), "project_id": "other-project"}
        with self.assertRaises(CandidateParentError) as ctx2:
            self.service.execute(self.candidate(name="cand-wrong-2", parent_ref=cross_ref),
                                 {"kind": "REGISTER_ADAPTER"})
        self.assertEqual(ctx2.exception.code, "CROSS_PROJECT_PARENT")

        # Digest mismatch pinned on parent ref.
        bad_dig = {**_ref(self.base_rev), "digest": "0" * 64}
        with self.assertRaises(CandidateParentError) as ctx3:
            self.service.execute(self.candidate(name="cand-wrong-3", parent_ref=bad_dig),
                                 {"kind": "REGISTER_ADAPTER"})
        self.assertEqual(ctx3.exception.code, "PARENT_DIGEST_MISMATCH")

    def test_04_merge_inequivalence_preserves_base_and_publishes_nothing(self):
        base_files_before = _files(self.base_a_dir)
        adp_files_before = _files(self.adapter_a_dir)
        count_before = self.model_count()
        t = {"kind": "MERGE", "merge_scale_multiplier": 2.0}
        with self.assertRaises(MergeEquivalenceError) as ctx:
            self.service.execute(self.candidate(name="cand-bad-merge"), t, request_key="bad-merge-1")
        exc = ctx.exception
        self.assertEqual(exc.code, "MERGE_NOT_EQUIVALENT")
        rec = exc.receipt
        self.assertEqual(rec["status"], "FAILED")
        self.assertEqual(rec["failed_stage"], "MERGE")
        self.assertTrue(rec["details"]["metrics"]["mean_abs_error"] > rec["thresholds"]["merge"]["mean_abs_error"])
        self.assertTrue(rec["base_unchanged"])
        self.assertEqual(rec["model_revisions_published"], 0)
        self.assertEqual(self.model_count(), count_before)
        self.assertEqual(_files(self.base_a_dir), base_files_before)
        self.assertEqual(_files(self.adapter_a_dir), adp_files_before)
        # Same request_key replay of failed run surfaces stored failure, no side effects.
        with self.assertRaises(MergeEquivalenceError) as ctx_replay:
            self.service.execute(self.candidate(name="cand-bad-merge"), t, request_key="bad-merge-1")
        self.assertTrue(ctx_replay.exception.replayed)
        self.assertEqual(digest({k: v for k, v in ctx_replay.exception.receipt.items() if k != "receipt_digest"}),
                         ctx_replay.exception.receipt["receipt_digest"])
        self.assertEqual(self.model_count(), count_before)

    def test_05_quantization_degradation_gate_atomic_rollback(self):
        count_before = self.model_count()
        base_files_before = _files(self.base_a_dir)
        # Q4 real mean_abs_error > 0; predeclared zero tolerance must reject.
        t = {"kind": "MERGE", "precisions": ["FP16", "Q4"],
             "thresholds": {"Q4": {"mean_abs_error": 0.0}}}
        with self.assertRaises(QuantizationDegradationError) as ctx:
            self.service.execute(self.candidate(name="cand-q4-deg"), t, request_key="q4-deg-1")
        rec = ctx.exception.receipt
        self.assertEqual(ctx.exception.code, "QUANTIZATION_DEGRADATION")
        self.assertEqual(rec["failed_stage"], "Q4")
        self.assertGreater(rec["details"]["metrics"]["mean_abs_error"], 0.0)
        self.assertIn("mean_abs_error", rec["details"]["violations"])
        self.assertEqual(rec["model_revisions_published"], 0)
        self.assertTrue(rec["base_unchanged"])
        # Atomic batch: not even FP16 or Adapter rows were committed.
        self.assertEqual(self.model_count(), count_before)
        self.assertEqual(_files(self.base_a_dir), base_files_before)

    def test_06_duplicate_name_request_key_conflict_and_idempotent_replay(self):
        t = {"kind": "MERGE", "precisions": ["FP16"]}
        r1 = self.service.execute(self.candidate(name="cand-dup-name"), t, request_key="rk-dup-1")
        count_after_first = self.model_count()
        # Idempotent replay: same request_key + identical candidate+transform returns stored result.
        r1_replay = self.service.execute(self.candidate(name="cand-dup-name"), t, request_key="rk-dup-1")
        self.assertTrue(r1_replay.replayed)
        self.assertEqual(r1_replay.revision.digest, r1.revision.digest)
        self.assertEqual(self.model_count(), count_after_first)

        # Same model_id/name for a different candidate entity must be rejected (no shadowing).
        with self.assertRaises(CandidateConflictError) as c_dup:
            self.service.execute(self.candidate(name="cand-dup-name", entity_id="DifferentEntityId9"),
                                 {"kind": "MERGE", "precisions": ["Q8"]}, request_key="rk-dup-2")
        self.assertEqual(c_dup.exception.code, "DUPLICATE_MODEL_NAME")
        # Different explicit entity_id with same name also rejected on simple registration.
        with self.assertRaises(CandidateConflictError) as c_dup2:
            self.service.execute(self.candidate(name="cand-dup-name", entity_id="DifferentEntityId10"),
                                 {"kind": "REGISTER_ADAPTER"}, request_key="rk-dup-3")
        self.assertEqual(c_dup2.exception.code, "DUPLICATE_MODEL_NAME")

        # Name colliding with base model name is also rejected.
        with self.assertRaises(CandidateConflictError) as c_base_name:
            self.service.execute(self.candidate(name="base-qwen3-a"), {"kind": "REGISTER_ADAPTER"})
        self.assertEqual(c_base_name.exception.code, "DUPLICATE_MODEL_NAME")

        # Same request_key with different transform payload rejected.
        with self.assertRaises(CandidateConflictError) as c_rk:
            self.service.execute(self.candidate(name="cand-dup-name"),
                                 {"kind": "REGISTER_ADAPTER"}, request_key="rk-dup-1")
        self.assertEqual(c_rk.exception.code, "REQUEST_KEY_CONFLICT")

    def test_07_holdout_and_forbidden_authority_claims_rejected(self):
        with self.assertRaises(CandidateTransformError) as h:
            self.service.execute(
                self.candidate(name="cand-holdout"),
                {"kind": "MERGE", "eval_prompts": [{"prompt": "hello", "role": "HOLDOUT"}]})
        self.assertEqual(h.exception.code, "EVAL_PROMPT_ROLE_FORBIDDEN")

        with self.assertRaises(CandidateTransformError) as f1:
            self.service.execute({**self.candidate(name="cand-claim"), "mobile_usable": True}, {"kind": "MERGE"})
        self.assertEqual(f1.exception.code, "FORBIDDEN_CLAIM_FIELD")

        with self.assertRaises(CandidateTransformError) as f2:
            self.service.execute(self.candidate(name="cand-claim2"), {"kind": "MERGE", "quality_qualified": True})
        self.assertEqual(f2.exception.code, "FORBIDDEN_CLAIM_FIELD")

        with self.assertRaises(CandidateTransformError) as f3:
            self.service.execute(self.candidate(name="cand-claim3"), {"kind": "MERGE", "auto_adopt": True})
        self.assertEqual(f3.exception.code, "FORBIDDEN_CLAIM_FIELD")

    def test_08_full_merge_fp16_q8_q4_real_cpu_reload_and_lineage(self):
        res = self.service.execute(
            self.candidate(name="cand-full"),
            {"kind": "MERGE", "eval_prompts": ["hello world", "hello world hello"]},
            request_key="full-merge-1")
        self.assertFalse(res.replayed)
        by_precision = {r["precision"]: r for r in res.revisions}
        self.assertEqual(set(by_precision), {"ADAPTER", "FP16", "Q8", "Q4"})
        self.assertEqual(by_precision["FP16"]["artifact_kind"], "MERGED")
        self.assertEqual(by_precision["Q8"]["artifact_kind"], "QUANTIZED")
        self.assertEqual(by_precision["Q4"]["artifact_kind"], "QUANTIZED")
        self.assertEqual(res.revision.digest, by_precision["FP16"].digest)
        self.assertEqual(res.lineage["base_ref"]["id"], self.base_rev["id"])
        self.assertEqual(len(res.lineage["chain"]), 3)  # FP16 -> adapter -> base

        st = res.receipt["stages"]
        self.assertTrue(st["MERGE"]["equivalent"])
        self.assertLess(st["MERGE"]["max_abs_error"], 1e-4)
        # FP16 stored as real F16 safetensors and reloads deterministically.
        self.assertEqual(st["FP16"]["dtypes"], ["F16"])
        self.assertEqual(st["FP16"]["reload_max_abs_error"], 0.0)
        self.assertGreater(st["FP16"]["mean_abs_error"], 0.0)
        # Q8 native quantized Linear execution.
        self.assertEqual(st["Q8"]["quantized_modules"], 14)
        self.assertGreater(st["Q8"]["int8_payload_bytes"], 0)
        self.assertEqual(st["Q8"]["reload_max_abs_error"], 0.0)
        self.assertLess(st["Q8"]["mean_abs_error"], 0.05)
        self.assertEqual(st["Q8"]["artifact_digest"], by_precision["Q8"].get("artifact_digest"))
        # Q4 real GGUF Q4_0 packed blocks.
        self.assertEqual(st["Q4"]["q4_tensor_count"], 14)
        self.assertEqual(st["Q4"]["q4_block_size"], 32)
        self.assertEqual(st["Q4"]["q4_block_bytes"], 18)
        self.assertAlmostEqual(st["Q4"]["q4_effective_bits_per_weight"], 4.5, places=4)
        self.assertTrue(st["Q4"]["packed_bytes_verified"])
        self.assertLess(st["Q4"]["file_bytes"], st["FP16"]["file_bytes"])
        self.assertFalse(st["Q4"]["native_q4_kernel_executed"])
        self.assertFalse(st["Q4"]["inference_runtime_qualified"])
        self.assertEqual(st["Q4"]["llama_cpp_runtime"], "NOT_RUN")

        b = res.receipt["boundaries"]
        for flag in ("gpu_used", "holdout_used", "quality_qualified", "selected_model_qualified",
                     "mobile_device_tested", "mobile_usable", "v100_tested", "native_q4_kernel_executed"):
            self.assertFalse(b[flag], flag)
        self.assertEqual(b["llama_cpp_runtime"], "NOT_RUN")

        # Standard 02B detail from registry alone (as service.model_revision calls it):
        for p, expected_bits, expected_cat in (("FP16", None, "MERGED"), ("Q8", 8, "QUANTIZED"), ("Q4", 4, "QUANTIZED")):
            r = by_precision[p]
            self.assertTrue(self.registry.verify_model(self.pid, r["id"], revision=r["revision"])["ok"])
            d_std = build_model_detail(_ref(r), registry=self.registry, verify_bytes=True)
            self.assertEqual(d_std["card"]["artifact_kind"], expected_cat)
            self.assertEqual(d_std["card"]["quantization"]["bits"], expected_bits)
            self.assertEqual(d_std["lineage"]["base_state"], "RESOLVED")
            self.assertEqual(d_std["lineage"]["base_ref"]["id"], self.base_rev["id"])
            self.assertEqual(d_std["lineage"]["rejected_edges"], [])
            self.assertEqual(d_std["lineage"]["cycles"], [])
            self.assertEqual(d_std["card"]["verification"]["state"], "BYTES_VERIFIED")
        q8_std = build_model_detail(_ref(by_precision["Q8"]), registry=self.registry)
        self.assertEqual(q8_std["card"]["quantization"]["quant_method"], "dynamic_int8_ptq")
        q4_std = build_model_detail(_ref(by_precision["Q4"]), registry=self.registry)
        self.assertEqual(q4_std["card"]["quantization"]["quant_method"], "gguf_q4_0")

        # Our full detail populates producing transform, evaluation, links without fake trial/adopt/export.
        d = self.service.detail(self.pid, by_precision["Q4"]["id"], revision=by_precision["Q4"]["revision"])
        self.assertEqual(d["model_detail"]["training"]["producing"][0]["transform"], "GGUF_Q4_0")
        self.assertEqual(d["model_detail"]["evaluation"]["quality_qualified"], False)
        self.assertEqual(d["model_detail"]["trial"]["state"], "NO_VERIFIED_RECEIPT")
        self.assertEqual(d["exports"], [])
        self.assertEqual(d["adoption"]["adopted_ref"], None)
        self.assertFalse(d["mobile_usable"])
        self.assertFalse(d["quality_qualified"])

    def test_09_trial_adopt_export_are_separated_and_persisted(self):
        res = self.service.execute(self.candidate(name="cand-life"), {"kind": "MERGE"}, request_key="life-merge")
        by_p = {r["precision"]: r for r in res.revisions}
        fp16, q8, q4 = by_p["FP16"], by_p["Q8"], by_p["Q4"]

        # 1. Trial (in-process and new-process) verifies reload without adopting or exporting.
        t_in = self.service.trial(self.pid, fp16["id"], revision=fp16["revision"],
                                  expected_digest=fp16.digest, prompt="hello world", mode="in_process")
        self.assertEqual(t_in["mode"], "in_process")
        self.assertFalse(t_in["process_isolated"])
        self.assertTrue(t_in["receipt"]["finite"])
        self.assertEqual(t_in["receipt"]["scope"], "ARTIFACT_NATIVE_RELOAD")
        self.assertLessEqual(t_in["receipt"]["reload_max_abs_error"], 1e-5)
        self.assertFalse(t_in["adoption_changed"])

        t_np = self.service.trial(self.pid, q4["id"], revision=q4["revision"],
                                  expected_digest=q4.digest, prompt="hello world", mode="new_process")
        self.assertTrue(t_np["process_isolated"])
        self.assertNotEqual(t_np["child_pid"], t_np["server_pid"])
        self.assertEqual(t_np["exit_code"], 0)
        self.assertTrue(t_np["receipt"]["finite"])
        self.assertLessEqual(t_np["receipt"]["reload_max_abs_error"], 1e-5)

        d_after_trial = self.service.detail(self.pid, fp16["id"], revision=fp16["revision"])
        self.assertEqual(d_after_trial["model_detail"]["trial"]["state"], "VERIFIED_RECEIPT")
        self.assertEqual(len(d_after_trial["model_detail"]["trial"]["rejected_receipts"]), 0)
        self.assertIsNone(d_after_trial["adoption"]["adopted_ref"])
        self.assertEqual(d_after_trial["exports"], [])

        # Wrong expected digest refused.
        with self.assertRaises(CandidateTransformError):
            self.service.trial(self.pid, fp16["id"], revision=fp16["revision"],
                               expected_digest="1" * 64, prompt="hello world")

        # 2. Manual adoption requires explicit confirmed=True + exact digest + CAS seq.
        with self.assertRaises(CandidateTransformError) as nc:
            self.service.adopt(self.pid, fp16["id"], revision=fp16["revision"],
                               expected_digest=fp16.digest, slot="deploy-a", confirmed=False)
        self.assertEqual(nc.exception.code, "CONFIRMATION_REQUIRED")
        self.assertIsNone(self.service.adoption_state(self.pid, "deploy-a")["adopted_ref"])

        a1 = self.service.adopt(self.pid, fp16["id"], revision=fp16["revision"],
                                expected_digest=fp16.digest, slot="deploy-a", confirmed=True,
                                expected_adoption_seq=0, decision="ADOPT", note="manual pick")
        self.assertEqual(a1["decision"], "ADOPT")
        self.assertTrue(a1["confirmed_by_user"])
        self.assertEqual(a1["adoption_seq"], 1)
        self.assertFalse(a1["export_created"])
        self.assertFalse(a1["mobile_usable"])

        st_a = self.service.adoption_state(self.pid, "deploy-a")
        self.assertEqual(st_a["adopted_ref"]["digest"], fp16.digest)
        self.assertEqual(st_a["adoption_seq"], 1)
        self.assertEqual(len(st_a["history"]), 1)

        # Adopting Q8 changes adoption only, not export list and not FP16 export state.
        a2 = self.service.adopt(self.pid, q8["id"], revision=q8["revision"],
                                expected_digest=q8.digest, slot="deploy-a", confirmed=True,
                                expected_adoption_seq=1, decision="ADOPT")
        self.assertEqual(a2["adoption_seq"], 2)
        self.assertEqual(self.service.adoption_state(self.pid, "deploy-a")["adopted_ref"]["digest"], q8.digest)
        self.assertEqual(self.service.adoption_state(self.pid, "deploy-a")["history"][0]["ref"]["digest"], fp16.digest)

        # Stale expected_adoption_seq rejected by CAS.
        with self.assertRaises(CandidateConflictError) as cas_err:
            self.service.adopt(self.pid, fp16["id"], revision=fp16["revision"],
                               expected_digest=fp16.digest, slot="deploy-a", confirmed=True,
                               expected_adoption_seq=1, decision="ADOPT")
        self.assertEqual(cas_err.exception.code, "ADOPTION_CONFLICT")

        # 3. Export produces immutable verified artifact bytes without changing adoption.
        ex = self.service.export_candidate(self.pid, q8["id"], revision=q8["revision"],
                                           expected_digest=q8.digest, confirmed=True)
        self.assertTrue(ex["export_verified"])
        self.assertEqual(ex["artifact_status"], "VERIFIED")
        self.assertTrue(ex["download_href"].startswith("/api/"))
        self.assertEqual(_files(ex["export_path"]), _files(q8["path"]))
        ex_again = self.service.export_candidate(self.pid, q8["id"], revision=q8["revision"],
                                                 expected_digest=q8.digest, confirmed=True)
        self.assertTrue(ex_again["replayed"])
        self.assertEqual(ex_again["export_id"], ex["export_id"])

        # Unconfirmed export rejected.
        with self.assertRaises(CandidateTransformError):
            self.service.export_candidate(self.pid, q4["id"], revision=q4["revision"],
                                          expected_digest=q4.digest, confirmed=False)

        d_q8 = self.service.detail(self.pid, q8["id"], revision=q8["revision"])
        self.assertEqual(d_q8["model_detail"]["export"]["state"], "AVAILABLE")
        self.assertEqual(len(d_q8["exports"]), 1)
        self.assertEqual(d_q8["exports"][0]["export_id"], ex["export_id"])
        # Adoption unchanged by export.
        self.assertEqual(self.service.adoption_state(self.pid, "deploy-a")["adopted_ref"]["digest"], q8.digest)
        self.assertEqual(len(self.service.adoption_state(self.pid, "deploy-a")["history"]), 2)
        # Base untouched and not replaced.
        self.assertTrue(self.registry.verify_model(self.pid, self.base_rev["id"], revision=self.base_rev["revision"])["ok"])

    def test_10_side_tables_immutable_and_cycle_guard(self):
        res = self.service.execute(self.candidate(name="cand-immut"), {"kind": "REGISTER_ADAPTER"})
        with self.assertRaises(sqlite3.DatabaseError):
            with self.registry._connect() as db:
                db.execute("UPDATE candidate_revision_meta SET record_json='{}'")
        with self.assertRaises(sqlite3.DatabaseError):
            with self.registry._connect() as db:
                db.execute("DELETE FROM candidate_revision_meta")
        # Cross-project lookup of derived revision must not leak.
        with self.assertRaises(CandidateTransformError):
            self.service.detail("other-project", res.revision["id"])
        # Pure cycle guard on parent loader.
        with self.assertRaises(CandidateTransformError) as cyc:
            self.service.trace_chain("cyclic-a", lambda node: {"cyclic-a": "cyclic-b", "cyclic-b": "cyclic-a"}[node])
        self.assertEqual(cyc.exception.code, "LINEAGE_CYCLE")


    def test_11_standalone_quantize_from_registered_fp16(self):
        mres = self.service.execute(self.candidate(name="cand-src-fp16"),
                                    {"kind": "MERGE", "precisions": ["FP16"]}, request_key="src-fp16-1")
        fp16 = next(r for r in mres.revisions if r.get("precision") == "FP16")
        qres = self.service.execute(
            {"project_id": self.pid, "name": "cand-standalone-q8", "source_ref": _ref(fp16)},
            {"kind": "QUANTIZE", "precision": "Q8"}, request_key="q-standalone-1")
        self.assertEqual(qres.revision["artifact_kind"], "QUANTIZED")
        self.assertEqual(qres.revision["precision"], "Q8")
        self.assertEqual(qres.revision["parent_ref"]["id"], fp16["id"])
        self.assertEqual(qres.receipt["stages"]["Q8"]["reference"], "SOURCE_MODEL_FP32_LOGITS")
        self.assertEqual(qres.lineage["base_ref"]["id"], self.base_rev["id"])
        self.assertTrue(qres.lineage["complete"])


class CandidateRouterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.pid = "router-p1"
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        base_dir, _ = _make_tiny_qwen3(42, self.work / "base")
        adp_dir = _train_tiny_lora(base_dir, self.work / "adp")
        self.base_dir, self.adp_dir = base_dir, adp_dir
        registry = ModelImportRegistry(self.work / "mi", approved_roots=[self.work])
        pv = registry.preview(source=str(base_dir), project_id=self.pid, artifact_kind="BASE_WEIGHTS", license="apache-2.0")
        self.base_rev = registry.commit(pv, project_id=self.pid, model_id="r-base", id="rBase")
        self.service = CandidateModelService(registry, self.work / "derived")

        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app = FastAPI()
        app.include_router(create_candidate_router(self.service, authorize_project=lambda p: p in {self.pid}))
        self.client = TestClient(app)

    def tearDown(self):
        self.tmp.cleanup()

    def test_router_transform_lifecycle_and_controlled_download(self):
        from fastapi.testclient import TestClient
        from fastapi import FastAPI

        base = f"/api/v1/projects/{self.pid}/candidate-models"
        # Unknown project rejected by authorize_project hook (400 or 404, never returns other project data).
        r_other = self.client.get("/api/v1/projects/foreign-project/candidate-models")
        self.assertIn(r_other.status_code, (400, 403, 404))

        # Failed merge via HTTP returns structured detail and records failure run.
        r_fail = self.client.post(base + "/transform", json={
            "candidate": {"project_id": self.pid, "name": "http-bad-merge", "adapter_path": str(self.adp_dir), "parent_ref": _ref(self.base_rev)},
            "transform": {"kind": "MERGE", "merge_scale_multiplier": 3.0},
            "request_key": "http-bad-1",
        })
        self.assertEqual(r_fail.status_code, 400, r_fail.text)
        detail = r_fail.json()["detail"]
        self.assertEqual(detail["code"], "MERGE_NOT_EQUIVALENT")
        self.assertTrue(detail["receipt"]["base_unchanged"])

        # Positive merge FP16+Q4 via HTTP.
        r_ok = self.client.post(base + "/transform", json={
            "candidate": {"project_id": self.pid, "name": "http-good", "adapter_path": str(self.adp_dir), "parent_ref": _ref(self.base_rev)},
            "transform": {"kind": "MERGE", "precisions": ["FP16", "Q4"]},
            "request_key": "http-ok-1",
        })
        self.assertEqual(r_ok.status_code, 200, r_ok.text)
        body = r_ok.json()
        rev = body["revision"]
        self.assertIn("lineage", body)
        mid = rev["id"]

        # Overview lists derived revisions and recent runs including FAILED one.
        ov = self.client.get(base).json()
        self.assertGreaterEqual(len(ov["items"]), 2)
        self.assertTrue(any(r["status"] == "FAILED" for r in ov["recent_runs"]))

        # Detail fetch.
        rd = self.client.get(f"{base}/{mid}", params={"revision": rev["revision"], "digest": rev["digest"]})
        self.assertEqual(rd.status_code, 200, rd.text)
        self.assertEqual(rd.json()["ref"]["digest"], rev["digest"])

        # Trial, adopt, export via HTTP.
        rt = self.client.post(f"{base}/{mid}/trial", json={
            "revision": rev["revision"], "expected_digest": rev["digest"], "prompt": "hello world", "mode": "in_process"})
        self.assertEqual(rt.status_code, 200, rt.text)
        self.assertEqual(rt.json()["receipt"]["scope"], "ARTIFACT_NATIVE_RELOAD")

        ra = self.client.post(f"{base}/{mid}/adopt", json={
            "revision": rev["revision"], "expected_digest": rev["digest"], "slot": "http-slot",
            "decision": "ADOPT", "confirmed": True, "expected_adoption_seq": 0})
        self.assertEqual(ra.status_code, 200, ra.text)

        rexp = self.client.post(f"{base}/{mid}/export", json={
            "revision": rev["revision"], "expected_digest": rev["digest"], "confirmed": True})
        self.assertEqual(rexp.status_code, 200, rexp.text)
        exp = rexp.json()
        self.assertTrue(exp["download_href"])

        # Controlled download serves exact verified bytes and refuses non-manifest names.
        href = f"{base}/exports/{exp['export_id']}/files/config.json"
        r_dl = self.client.get(href)
        self.assertEqual(r_dl.status_code, 200, r_dl.text)
        expected_bytes = (Path(exp["export_path"]) / "config.json").read_bytes()
        self.assertEqual(r_dl.content, expected_bytes)
        r_bad = self.client.get(f"{base}/exports/{exp['export_id']}/files/not-in-manifest.txt")
        self.assertIn(r_bad.status_code, (400, 404))


if __name__ == "__main__":
    unittest.main()
