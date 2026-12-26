"""R6 08B selection.py candidate transform entry tests (CPU, no GPU/holdout)."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from xmodel_ext.models.registry import ModelImportRegistry, ModelRevision
from xmodel_ext.models.registry.candidates import (
    CANDIDATE_LINEAGE_SCHEMA,
    CandidateConflictError,
    CandidateTransformError,
)
from xmodel_ext.workflow.selection import get_candidate_service, run_candidate_transform


def _ref(rev):
    return {"project_id": rev["project_id"], "kind": "model", "id": rev["id"],
            "revision": rev["revision"], "digest": rev["digest"]}


def _make_tiny_qwen3(seed, out_dir):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "hello": 3, "world": 4}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg = Qwen3Config(vocab_size=5, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=32,
                          pad_token_id=1, eos_token_id=2, use_cache=False, tie_word_embeddings=True)
        model = Qwen3ForCausalLM(cfg).cpu().eval()
    model.config._name_or_path = str(out_dir.resolve())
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
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        pm = get_peft_model(model, lcfg)
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=0.05)
    inputs = tok("hello world", return_tensors="pt", add_special_tokens=False)
    for _ in range(2):
        opt.zero_grad()
        pm(input_ids=inputs["input_ids"], labels=inputs["input_ids"]).loss.backward()
        opt.step()
    pm.eval()
    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    pm.save_pretrained(adapter_dir, safe_serialization=True)
    tok.save_pretrained(adapter_dir)
    return adapter_dir


class Selection08BTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.src_root = Path(cls._tmp.name)
        cls.base_dir, _ = _make_tiny_qwen3(42, cls.src_root / "base")
        cls.adp_dir = _train_tiny_lora(cls.base_dir, cls.src_root / "adp")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
        torch.set_num_threads(cls._prev_threads)

    def setUp(self):
        torch.set_num_threads(1)
        self.pid = "sel-08b"
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        self.registry = ModelImportRegistry(self.work / "mi", approved_roots=[self.work, self.src_root])
        pv = self.registry.preview(source=str(self.base_dir), project_id=self.pid,
                                   artifact_kind="BASE_WEIGHTS", license="apache-2.0")
        self.base_rev = self.registry.commit(pv, project_id=self.pid, model_id="sel-base", id="selBase")

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_candidate_transform_returns_model_revision_and_lineage(self):
        cand = {"project_id": self.pid, "name": "sel-cand-1", "adapter_path": str(self.adp_dir),
                "parent_ref": _ref(self.base_rev)}
        with self.assertRaises(CandidateTransformError) as no_auth:
            run_candidate_transform(cand, {"kind": "REGISTER_ADAPTER"}, registry=self.registry, output_root=self.work / "out")
        self.assertEqual(no_auth.exception.code, "PROJECT_AUTHORIZER_REQUIRED")

        res = run_candidate_transform(cand, {"kind": "MERGE", "precisions": ["FP16", "Q8", "Q4"]},
                                      registry=self.registry, output_root=self.work / "out",
                                      request_key="sel-rk-1", authorize_project=lambda p: p == self.pid)
        rev, lin = res
        self.assertIsInstance(rev, ModelRevision)
        self.assertIsInstance(lin, dict)
        self.assertEqual(lin["schema"], CANDIDATE_LINEAGE_SCHEMA)
        self.assertEqual(lin["root_ref"]["digest"], rev.digest)
        self.assertEqual(lin["base_ref"]["id"], self.base_rev["id"])
        self.assertTrue(lin["complete"])
        self.assertTrue(res.receipt["base_unchanged"])
        self.assertFalse(res.receipt["base_replaced"])
        self.assertFalse(res.receipt["mobile_usable"])
        self.assertEqual({r["precision"] for r in res.revisions}, {"ADAPTER", "FP16", "Q8", "Q4"})

        # Same name with a distinct explicit entity id is rejected as duplicate name via wrapper too.
        with self.assertRaises(CandidateConflictError) as ctx:
            run_candidate_transform({**cand, "entity_id": "SelOtherEntity1"},
                                    {"kind": "REGISTER_ADAPTER"},
                                    registry=self.registry, output_root=self.work / "out",
                                    authorize_project=lambda p: p == self.pid)
        # REGISTER_ADAPTER names model_id directly from candidate.name -> collides with existing FP16 name? FP16 name is sel-cand-1,
        # adapter in MERGE was named sel-cand-1-adapter, so REGISTER_ADAPTER with name sel-cand-1 collides with FP16 primary name!
        self.assertEqual(ctx.exception.code, "DUPLICATE_MODEL_NAME")

    def test_get_candidate_service_lifecycle_separation_and_authorize(self):
        calls = []

        def auth(p):
            calls.append(p)
            return p == self.pid

        svc = get_candidate_service(self.registry, self.work / "out2", authorize_project=auth)
        with self.assertRaises(CandidateTransformError):
            svc.execute({"project_id": "foreign", "name": "x", "adapter_path": str(self.adp_dir)},
                        {"kind": "REGISTER_ADAPTER"})
        res = svc.execute({"project_id": self.pid, "name": "sel-life", "adapter_path": str(self.adp_dir),
                           "parent_ref": _ref(self.base_rev)}, {"kind": "REGISTER_ADAPTER"})
        rev = res.revision
        t = svc.trial(self.pid, rev["id"], revision=rev["revision"], expected_digest=rev.digest, prompt="hello")
        self.assertTrue(t["receipt"]["finite"])
        self.assertIsNone(svc.adoption_state(self.pid)["adopted_ref"])
        with self.assertRaises(CandidateTransformError):
            svc.adopt(self.pid, rev["id"], revision=rev["revision"], expected_digest=rev.digest, confirmed=False)
        self.assertIsNone(svc.adoption_state(self.pid)["adopted_ref"])
        self.assertIn(self.pid, calls)


if __name__ == "__main__":
    unittest.main()
