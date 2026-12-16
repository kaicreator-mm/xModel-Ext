import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from xmodel_ext.adapters.training.full_sft import (
    FullSFTSpec, full_sft_preflight, supervision_from_registry, train_full_cpu, reload_full_cpu)
from xmodel_ext.contracts import ModelRef
from xmodel_ext.data.registry import DatasetRegistry


class FullSFTTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.registry = DatasetRegistry(self.root / "registry.sqlite", self.root / "assets")
        self.student = ModelRef("tiny", "a"*64, "b"*64, "student")

    def register(self, schema):
        common = dict(id="r1", group="g1", role="FIT", origin="synthetic_fixture")
        if schema == "translation":
            rows = [dict(common, direction="zh-my", source="hello", target="world")]
        else:
            rows = [dict(common, instruction="hello", input="", output="world")]
        record = self.registry.register("fixture", rows, name=schema, schema=schema,
                                        source={"kind": "LOCAL_FILE", "fixture": True})
        return record, supervision_from_registry(self.registry, "fixture", record["version_id"])

    def test_actual_registry_views_and_identity(self):
        rec, translation = self.register("translation")
        self.assertEqual(translation.pairs(), [{"prompt": "[zh-my] hello\n", "completion": "world"}])
        _, instruction = self.register("instruction")
        self.assertEqual(instruction.pairs(), [{"prompt": "hello\n", "completion": "world"}])
        self.assertNotEqual(translation.identity, instruction.identity)
        with self.assertRaises(ValueError):
            replace(translation, export_sha256="c"*64)
        with self.assertRaises(KeyError):
            supervision_from_registry(self.registry, "another_project", rec["version_id"])
        Path(rec["candidate_path"]).write_text("changed")
        with self.assertRaises(ValueError):
            supervision_from_registry(self.registry, "fixture", rec["version_id"])

    def test_native_full_train_checkpoint_export_reload(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        torch.set_num_threads(1)
        torch.manual_seed(42)
        _, data = self.register("instruction")
        tok = Tokenizer(WordLevel({"[UNK]":0, "[PAD]":1, "[EOS]":2, "hello":3, "world":4},
                                   unk_token="[UNK]"))
        tok.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                      eos_token="[EOS]")
        model = GPT2LMHeadModel(GPT2Config(vocab_size=5, n_positions=32, n_embd=16, n_layer=1,
                    n_head=2, bos_token_id=2, eos_token_id=2, pad_token_id=1,
                    tie_word_embeddings=False)).cpu()
        spec = FullSFTSpec(self.student, data, max_steps=2, max_length=32)
        self.assertEqual(full_sft_preflight(spec, model, available_bytes=1)["state"], "HOLD")
        self.assertEqual(full_sft_preflight(spec, model, available_bytes=None)["state"], "HOLD")
        p = next(model.parameters())
        p.requires_grad_(False)
        self.assertEqual(full_sft_preflight(spec, model, available_bytes=2**30)["state"], "HOLD")
        p.requires_grad_(True)
        out = self.root / "run"
        r = train_full_cpu(spec, model, tok, out, available_bytes=2**30)
        self.assertEqual(r["actual_steps"], 2)
        self.assertGreater(r["trainable_parameters"], 0)
        self.assertNotEqual(r["before_parameters"], r["after_parameters"])
        self.assertTrue((Path(r["checkpoint"]) / "optimizer.pt").is_file())
        self.assertFalse(r["resume_supported"])
        self.assertFalse(r["selected_model_qualified"])
        self.assertEqual(r["dataset_version"], data.version_id)
        report = reload_full_cpu(r["export"], r["artifact_digest"], "hello")
        self.assertTrue(report["finite"])
        self.assertEqual(report["logits_shape"], [1, 1, 5])
        with self.assertRaises(ValueError):
            reload_full_cpu(r["export"], "c"*64, "hello")
        with self.assertRaises(ValueError):
            train_full_cpu(spec, model, tok, out, available_bytes=2**30)


if __name__ == "__main__":
    unittest.main()
