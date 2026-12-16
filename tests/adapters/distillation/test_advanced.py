import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from xmodel_ext.adapters.distillation.advanced import extension_catalog, train_gkd_cpu
from xmodel_ext.adapters.distillation.token_kd import TokenKDSpec
from xmodel_ext.contracts import ModelRef
from xmodel_ext.data.inventory import DataView


class AdvancedKDTests(unittest.TestCase):
    def test_extension_contract(self):
        c = extension_catalog()
        self.assertEqual({x["method"]["method_id"] for x in c["methods"]},
                         {"gkd", "feature_kd", "progressive_kd", "multi_teacher_kd", "self_kd"})
        self.assertEqual(c["execution_contract"], "RecipeDefinition")
        self.assertTrue(all(not x["runnable"] for x in c["methods"]))
        self.assertEqual(sum(x["implementation"]=="NATIVE_PROBE" for x in c["methods"]), 1)

    def test_native_on_policy(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, AutoModelForCausalLM
        torch.set_num_threads(1)
        raw = Tokenizer(WordLevel({"[UNK]":0,"[PAD]":1,"[EOS]":2,"hello":3,"world":4},unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
        def model(seed):
            torch.manual_seed(seed)
            return GPT2LMHeadModel(GPT2Config(vocab_size=5,n_positions=32,n_embd=16,n_layer=1,n_head=2,
                 bos_token_id=2,eos_token_id=2,pad_token_id=1,tie_word_embeddings=False)).cpu()
        teacher, student = model(1), model(2)
        data = DataView.create("engineering_fixture","FIT","FIT_SOURCE_MANIFEST","a"*64,
                 [dict(id="1",group="g",role="FIT",direction="zh-my",source="hello",target="NOT_CONSUMED")])
        spec = TokenKDSpec(ModelRef("t","b"*64,"a"*64,"teacher"),ModelRef("s","c"*64,"a"*64,"student"),
                           data,kd_weight=1.0,max_steps=2,max_length=32)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"gkd"
            with self.assertRaises(ValueError):
                train_gkd_cpu(replace(spec,kd_weight=.5),teacher,student,tok,tok,out,available_bytes=2**30)
            r = train_gkd_cpu(spec,teacher,student,tok,tok,out,available_bytes=2**30)
            self.assertEqual(r["actual_steps"],2)
            self.assertTrue(r["teacher_unchanged"])
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
            self.assertNotEqual(r["student_before"],r["student_after"])
            m = AutoModelForCausalLM.from_pretrained(r["export"],local_files_only=True,
                        trust_remote_code=False,use_safetensors=True).eval()
            with torch.inference_mode():
                self.assertTrue(torch.isfinite(m(**tok("hello",return_tensors="pt")).logits).all())


if __name__ == "__main__":
    unittest.main()
