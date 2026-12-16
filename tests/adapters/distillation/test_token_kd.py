import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from xmodel_ext.adapters.distillation.token_kd import (
    TokenKDSpec, masked_kd_loss, hosted_kd_preflight, token_kd_preflight, train_token_kd_cpu)
from xmodel_ext.contracts import ModelRef
from xmodel_ext.data.inventory import DataView


class TokenKDTests(unittest.TestCase):
    def test_loss_mask_temperature_and_gradients(self):
        torch.manual_seed(1)
        student = torch.randn(1, 5, 7, requires_grad=True)
        teacher = torch.randn(1, 5, 7, requires_grad=True)
        labels = torch.tensor([[-100, -100, 3, 2, -100]])
        loss, info = masked_kd_loss(student, teacher, labels, temperature=2., kd_weight=.7)
        self.assertEqual(info["supervised_tokens"], 2)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(student.grad[:, [0,3,4]].abs().sum().item(), 0)
        self.assertGreater(student.grad[:, [1,2]].abs().sum().item(), 0)
        same, _ = masked_kd_loss(student.detach(), student.detach(), labels, temperature=2., kd_weight=1.)
        self.assertAlmostEqual(same.item(), 0, places=5)
        hard, _ = masked_kd_loss(student.detach(), teacher, labels, temperature=2., kd_weight=0.)
        expected = torch.nn.functional.cross_entropy(student.detach()[0,1:3], torch.tensor([3,2]))
        self.assertAlmostEqual(hard.item(), expected.item(), places=6)
        with self.assertRaises(ValueError):
            masked_kd_loss(student, teacher, torch.full_like(labels,-100), temperature=2., kd_weight=.5)
        with self.assertRaises(ValueError):
            masked_kd_loss(student, teacher[:,:,:6], labels, temperature=2., kd_weight=.5)
        with self.assertRaises(ValueError):
            masked_kd_loss(student, teacher*float("nan"), labels, temperature=2., kd_weight=.5)

    def test_native_fixed_sequence_training_and_reload(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, AutoModelForCausalLM
        torch.set_num_threads(1)
        raw = Tokenizer(WordLevel({"[UNK]":0, "[PAD]":1, "[EOS]":2, "hello":3, "world":4},
                                   unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
        def model(seed, vocab=5):
            torch.manual_seed(seed)
            return GPT2LMHeadModel(GPT2Config(vocab_size=vocab, n_positions=32, n_embd=16, n_layer=1,
                   n_head=2, bos_token_id=2, eos_token_id=2, pad_token_id=1, tie_word_embeddings=False)).cpu()
        fit = DataView.create("engineering_fixture", "FIT", "FIT_SOURCE_MANIFEST", "a"*64,
             [dict(id="1",group="g",role="FIT",direction="zh-my",source="hello",target="world")])
        spec = TokenKDSpec(ModelRef("t","b"*64,"a"*64,"teacher"),
                           ModelRef("s","c"*64,"a"*64,"student"), fit, max_length=32)
        t, s = model(1), model(2)
        self.assertEqual(hosted_kd_preflight()["state"], "HOLD")
        self.assertEqual(token_kd_preflight(spec,t,s,available_bytes=1)["state"], "HOLD")
        self.assertEqual(token_kd_preflight(spec,t,t,available_bytes=2**30)["state"], "HOLD")
        self.assertEqual(token_kd_preflight(spec,t,model(2,6),available_bytes=2**30)["state"], "HOLD")
        with self.assertRaises(ValueError):
            replace(spec,student=ModelRef("s","c"*64,"d"*64,"student"))
        with tempfile.TemporaryDirectory() as d:
            r = train_token_kd_cpu(spec,t,s,tok,tok,Path(d)/"kd",available_bytes=2**30)
            self.assertEqual(r["actual_steps"],2)
            self.assertTrue(r["teacher_unchanged"])
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in t.parameters()))
            self.assertNotEqual(r["student_before"],r["student_after"])
            self.assertTrue(all(x["tokens"]==2 and x["scaled_kl"]>=-1e-6 for x in r["losses"]))
            self.assertFalse(r["selected_model_qualified"])
            reloaded = AutoModelForCausalLM.from_pretrained(r["export"],local_files_only=True,
                        trust_remote_code=False,use_safetensors=True).eval()
            with torch.inference_mode():
                self.assertTrue(torch.isfinite(reloaded(**tok("hello",return_tensors="pt")).logits).all())
            from xmodel_ext.adapters.training import _files
            from xmodel_ext.contracts import digest
            self.assertEqual(digest(_files(r["export"])),r["artifact_digest"])


if __name__ == "__main__":
    unittest.main()
