"""Actual native, saved local Transformers teacher/student fixture."""
import shutil
import tempfile
import unittest
from pathlib import Path

from xmodel_ext.adapters.teacher_probe import probe_sealed_fit_teacher
from xmodel_ext.data.inventory import DataView, fit_prompts
from xmodel_ext.models.selection.local_runtime import preflight


class SealedTeacherProbeTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.teacher = Path(self.tmp.name) / "teacher"
        self.student = Path(self.tmp.name) / "student"
        raw = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "hello": 3, "world": 4},
                                  unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]",
                                      pad_token="[PAD]", eos_token="[EOS]")
        model = GPT2LMHeadModel(GPT2Config(vocab_size=5, n_positions=32, n_embd=16,
                               n_layer=1, n_head=2, bos_token_id=2, eos_token_id=2,
                               pad_token_id=1, tie_word_embeddings=False)).cpu()
        model.save_pretrained(self.teacher, safe_serialization=True)
        tok.save_pretrained(self.teacher)
        shutil.copytree(self.teacher, self.student)
        self.fit = DataView.create("engineering_fixture", "FIT", "FIT_SOURCE_MANIFEST", "a"*64,
                 [{"id": "r1", "group": "g1", "role": "FIT", "direction": "zh-my",
                   "source": "hello world", "target": "synthetic target"}])
        self.prompts = fit_prompts(self.fit)

    def run_probe(self, **overrides):
        kwargs = {"teacher_registry_digest": preflight(self.teacher, "teacher")["registry_digest"],
                  "student_registry_digest": preflight(self.student, "student")["registry_digest"],
                  "prompts": self.prompts, "expected_prompt_digest": self.prompts.manifest.manifest_digest,
                  "row_id": "r1"}
        kwargs.update(overrides)
        return probe_sealed_fit_teacher(self.teacher, self.student, **kwargs)

    def test_native_sealed_alignment(self):
        r = self.run_probe()
        self.assertEqual(r["state"], "ALIGNED_FORWARD_OBSERVED", r)
        self.assertEqual(r["teacher_witness"]["logits_shape"], [1, 2, 5])
        self.assertEqual(r["teacher_witness"]["hidden_shape"], [1, 2, 16])
        self.assertTrue(r["token_kd_candidate"])
        self.assertEqual(r["fit_source_manifest_digest"], self.fit.manifest.manifest_digest)
        self.assertFalse(r["fit_admission"])
        self.assertFalse(r["runnable"])
        self.assertNotIn("hello world", str(r))
        self.assertNotIn("synthetic target", str(r))

    def test_same_vocab_changed_tokenizer(self):
        from tokenizers import Tokenizer
        raw = Tokenizer.from_file(str(self.student / "tokenizer.json"))
        from tokenizers.models import WordLevel
        raw.model = WordLevel({"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "hello": 4, "world": 3},
                              unk_token="[UNK]")
        raw.save(str(self.student / "tokenizer.json"))
        r = self.run_probe()
        self.assertEqual(r["state"], "TOKENIZER_IDENTITY_MISMATCH")
        self.assertFalse(r["token_kd_candidate"])
        self.assertIsNone(r["student_route_digest"])

    def test_fit_manifest_and_role_rejected(self):
        with self.assertRaises(ValueError):
            self.run_probe(expected_prompt_digest="b"*64)
        with self.assertRaises(ValueError):
            self.run_probe(prompts=self.fit, expected_prompt_digest=self.fit.manifest.manifest_digest)
        with self.assertRaises(ValueError):
            self.run_probe(row_id="missing")
        with self.assertRaises(ValueError):
            self.run_probe(teacher_registry_digest="b"*64)


if __name__ == "__main__":
    unittest.main()
