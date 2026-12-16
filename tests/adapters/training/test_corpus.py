import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from xmodel_ext.adapters.training.corpus import CorpusSpec, encode_corpus, train_corpus_cpu
from xmodel_ext.contracts import ModelRef
from xmodel_ext.data.inventory import DataView

H="a"*64
def view(role,name,rows):
    return DataView.create("engineering_fixture",role,name,H,rows)
def data():
    fit=view("FIT","FIT_CORPUS_TEXT",[dict(id="f1",group="f1",role="FIT",text="hello world"),
                                      dict(id="f2",group="f2",role="FIT",text="world hello")])
    dev=view("DEV_SELECTION","DEV_CORPUS_TEXT",[dict(id="d1",group="d1",role="DEV_SELECTION",text="hello hello")])
    ret=view("RETENTION","RETENTION_CORPUS_TEXT",[dict(id="r1",group="r1",role="RETENTION",text="world world")])
    return fit,dev,ret

class CorpusTests(unittest.TestCase):
    def test_role_and_leakage(self):
        f,d,r=data()
        s=CorpusSpec(ModelRef("tiny",H,H,"student"),f,d,r,"dapt")
        with self.assertRaises(ValueError):
            replace(s,dev=view("DEV_SELECTION","DEV_CORPUS_TEXT",[dict(id="d",group="f1",role="DEV_SELECTION",text="new")]))
        with self.assertRaises(ValueError):
            replace(s,dev=view("DEV_SELECTION","DEV_CORPUS_TEXT",[dict(id="d",group="d",role="DEV_SELECTION",text=" HELLO  WORLD ")]))
        with self.assertRaises(ValueError):
            replace(s,fit=view("FIT","FIT_CORPUS_TEXT",[dict(id="x",group="x",role="FIT",text="hello",target="reference")]))
        with self.assertRaises(ValueError):
            replace(s,fit=d)
        self.assertNotEqual(s.identity,replace(s,method="tapt").identity)

    def test_native_dapt_tapt(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast,AutoModelForCausalLM
        torch.set_num_threads(1)
        raw=Tokenizer(WordLevel({"[UNK]":0,"[PAD]":1,"[EOS]":2,"hello":3,"world":4},unk_token="[UNK]"))
        raw.pre_tokenizer=Whitespace()
        tok=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
        f,d,r=data()
        blocks,summary=encode_corpus(f,tok,role="FIT",block_size=8,packing=True)
        self.assertEqual(blocks[0]["labels"],[-100,4,2,-100,3,2])
        self.assertEqual(summary["supervised_tokens"],4)
        self.assertEqual(summary["blocks"],1)
        self.assertEqual(encode_corpus(f,tok,role="FIT",block_size=8,packing=False)[1]["blocks"],2)
        s=CorpusSpec(ModelRef("tiny",H,H,"student"),f,d,r,"dapt",block_size=8)
        with tempfile.TemporaryDirectory() as tmp:
            for method,packing in (("dapt",True),("tapt",False)):
                torch.manual_seed(42)
                model=GPT2LMHeadModel(GPT2Config(vocab_size=5,n_positions=32,n_embd=16,n_layer=1,n_head=2,
                     bos_token_id=2,eos_token_id=2,pad_token_id=1,tie_word_embeddings=False)).cpu()
                spec=replace(s,method=method,packing=packing)
                out=Path(tmp)/method
                with self.assertRaises(ValueError):
                    train_corpus_cpu(spec,model,tok,out,available_bytes=1)
                result=train_corpus_cpu(spec,model,tok,out,available_bytes=2**30)
                self.assertEqual(result["actual_steps"],2)
                self.assertEqual(result["actual_supervised_tokens"],8 if packing else 4)
                self.assertEqual(result["after_evaluation"]["domain"]["tokens"],2)
                self.assertEqual(result["after_evaluation"]["retention"]["tokens"],2)
                self.assertNotEqual(result["before_parameters"],result["after_parameters"])
                self.assertFalse(result["selected_model_qualified"])
                m=AutoModelForCausalLM.from_pretrained(result["export"],local_files_only=True,
                     trust_remote_code=False,use_safetensors=True).eval()
                with torch.inference_mode():
                    self.assertTrue(torch.isfinite(m(**tok("hello",return_tensors="pt")).logits).all())
                print("CORPUS_RESULT",method,result["actual_supervised_tokens"],
                      result["before_evaluation"],result["after_evaluation"])

if __name__=="__main__":
    unittest.main()
