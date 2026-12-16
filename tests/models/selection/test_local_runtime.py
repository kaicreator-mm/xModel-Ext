import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from xmodel_ext.models.selection.local_runtime import preflight,seal_local,verify_seal,smoke_local

def tiny_metadata(root):
    import numpy as np
    from safetensors.numpy import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    (root/"config.json").write_text(json.dumps({"model_type":"gpt2","architectures":["GPT2LMHeadModel"]}))
    t=Tokenizer(WordLevel({"[UNK]":0,"hello":1,"world":2},unk_token="[UNK]"));t.pre_tokenizer=Whitespace()
    t.save(str(root/"tokenizer.json"))
    save_file({"w":np.ones((3,4),dtype=np.float32)},str(root/"model.safetensors"))

class LocalRuntimeMetadataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);tiny_metadata(self.root)
    def test_metadata_resource_hold_no_load(self):
        p=preflight(self.root,"teacher",available_bytes=2**30)
        self.assertEqual(p["state"],"READY_FOR_EXPLICIT_NATIVE_PROBE",p)
        self.assertEqual(p["native_load"],"NOT_RUN")
        self.assertFalse(p["runnable"])
        self.assertEqual(preflight(self.root,"teacher",available_bytes=1)["state"],"HOLD")
        self.assertEqual(preflight(self.root,"teacher",available_bytes=2**30,excluded_ids=[self.root.name])["state"],"HOLD")
    def test_exact_seal_and_drift(self):
        p=preflight(self.root,"student",available_bytes=2**30)
        with patch("xmodel_ext.models.selection.local_runtime.available_cpu_bytes",return_value=2**30):
            seal=seal_local(self.root,"student",expected_registry_digest=p["registry_digest"])
        self.assertEqual(verify_seal(self.root,seal).role,"student")
        from xmodel_ext.contracts import digest
        forged={**seal,"model":{**seal["model"],"content_digest":"a"*64}}
        forged["seal_digest"]=digest({k:v for k,v in forged.items() if k!="seal_digest"})
        with self.assertRaises(ValueError):verify_seal(self.root,forged)
        with (self.root/"model.safetensors").open("ab") as f:f.write(b"x")
        with self.assertRaises(ValueError):verify_seal(self.root,seal)
    def test_reject_custom_code_and_symlink(self):
        f=self.root/"config.json";config=json.loads(f.read_text());config["auto_map"]={"AutoModel":"custom.Model"};f.write_text(json.dumps(config))
        with self.assertRaises(ValueError):preflight(self.root,"teacher",available_bytes=2**30)
        config.pop("auto_map");f.write_text(json.dumps(config))
        (self.root/"link.json").symlink_to(f)
        with self.assertRaises(ValueError):preflight(self.root,"teacher",available_bytes=2**30)

class NativeLocalRuntimeTests(unittest.TestCase):
    def test_actual_saved_local_model_load_and_generation(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            raw=Tokenizer(WordLevel({"[UNK]":0,"[PAD]":1,"[EOS]":2,"hello":3,"world":4},unk_token="[UNK]"))
            raw.pre_tokenizer=Whitespace()
            tok=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
            model=GPT2LMHeadModel(GPT2Config(vocab_size=5,n_positions=32,n_embd=16,n_layer=1,n_head=2,
                       bos_token_id=2,eos_token_id=2,pad_token_id=1,tie_word_embeddings=False)).cpu()
            with torch.no_grad():
                for p in model.parameters():p.zero_()
                model.transformer.ln_f.weight.fill_(1)
                for i in range(5):model.transformer.wte.weight[i,i]=1
                model.lm_head.weight[4,3]=5;model.lm_head.weight[2,4]=5
            model.save_pretrained(root,safe_serialization=True);tok.save_pretrained(root)
            del model,tok
            p=preflight(root,"teacher")
            self.assertEqual(p["state"],"READY_FOR_EXPLICIT_NATIVE_PROBE",p)
            r=smoke_local(root,"teacher","hello",expected_registry_digest=p["registry_digest"],max_new_tokens=4)
            self.assertEqual(r["result"]["status"],"COMPLETE",r)
            self.assertEqual(r["result"]["text"],"world")
            self.assertFalse(r["training_authorized"])
            self.assertIsNone(r["domain_quality"])
