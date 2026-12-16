import tempfile,unittest
from pathlib import Path
from xmodel_ext.adapters.pruning.physical import prune_dense_depth,prune_moe_experts,export_pruned_cpu
from xmodel_ext.adapters.quantization.ptq import export_int8_cpu,reload_int8_cpu
from xmodel_ext.adapters.training import _files

def fixture(moe=False,tied=True):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import Qwen3Config,Qwen3ForCausalLM,Qwen3MoeConfig,Qwen3MoeForCausalLM,PreTrainedTokenizerFast
    torch.set_num_threads(1);torch.manual_seed(42)
    raw=Tokenizer(WordLevel({"[UNK]":0,"[PAD]":1,"[EOS]":2,"hello":3,"world":4},unk_token="[UNK]"))
    raw.pre_tokenizer=Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
    args=dict(vocab_size=5,hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=16,max_position_embeddings=32,pad_token_id=1,eos_token_id=2,use_cache=False,tie_word_embeddings=tied)
    m=Qwen3MoeForCausalLM(Qwen3MoeConfig(**args,num_experts=4,num_experts_per_tok=2,moe_intermediate_size=32)) if moe else Qwen3ForCausalLM(Qwen3Config(**args))
    return m.cpu().eval(),tok

class PhysicalTests(unittest.TestCase):
    def test_dense(self):
        import torch
        m,t=fixture()
        with self.assertRaises(ValueError):prune_dense_depth(m,(0,1))
        n,r=prune_dense_depth(m,(1,))
        self.assertEqual(n.config.num_hidden_layers,1)
        self.assertTrue(torch.equal(n.model.layers[0].self_attn.q_proj.weight,m.model.layers[1].self_attn.q_proj.weight))
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/"base";m.save_pretrained(base,safe_serialization=True);t.save_pretrained(base)
            a=export_pruned_cpu(n,t,Path(d)/"pruned","hello world",r)
            self.assertTrue(a["finite_reload"])
            self.assertLess(a["file_bytes"],sum(x["bytes"] for x in _files(base)))
            print("DENSE",a,"base_bytes",sum(x["bytes"] for x in _files(base)))
    def test_moe(self):
        import torch
        m,t=fixture(moe=True,tied=False)
        with self.assertRaises(ValueError):prune_moe_experts(m,(1,))
        n,r=prune_moe_experts(m,(1,3))
        self.assertEqual(n.config.num_experts,2)
        self.assertEqual(n.config.num_experts_per_tok,2)
        for a,b in zip(n.model.layers,m.model.layers):
            self.assertTrue(torch.equal(a.mlp.experts.gate_up_proj,b.mlp.experts.gate_up_proj[[1,3]]))
            self.assertTrue(torch.equal(a.mlp.gate.weight,b.mlp.gate.weight[[1,3]]))
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/"base";m.save_pretrained(base,safe_serialization=True);t.save_pretrained(base)
            a=export_pruned_cpu(n,t,Path(d)/"pruned","hello world",r)
            self.assertTrue(a["finite_reload"])
            self.assertLess(a["file_bytes"],sum(x["bytes"] for x in _files(base)))
            print("MOE",a,"base_bytes",sum(x["bytes"] for x in _files(base)))
    def test_quantized_model(self):
        import torch
        m,t=fixture()
        inputs=t("hello world",return_tensors="pt")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m.save_pretrained(root/"base",safe_serialization=True);t.save_pretrained(root/"base")
            a=export_int8_cpu(m,t,root/"int8")
            q,qt=reload_int8_cpu(root/"int8",a["artifact_digest"])
            with torch.inference_mode():
                x=m(**inputs).logits;y=q(**qt("hello world",return_tensors="pt")).logits
            self.assertEqual(x.shape,y.shape)
            self.assertTrue(torch.isfinite(y).all())
            self.assertLess(a["file_bytes"],sum(x["bytes"] for x in _files(root/"base")))
            self.assertEqual(sum(isinstance(k,torch.ao.nn.quantized.dynamic.Linear) for k in q.modules()),a["quantized_modules"])
            self.assertTrue(torch.equal(q.get_input_embeddings().weight,q.get_output_embeddings().weight))
            with self.assertRaises(ValueError):reload_int8_cpu(root/"int8","b"*64)
            print("PTQ",a,"base_bytes",sum(x["bytes"] for x in _files(root/"base")),"logits_mae",float((x-y).abs().mean()))
