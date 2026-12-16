import tempfile,unittest
from pathlib import Path
from xmodel_ext.contracts import ModelRef
from xmodel_ext.data.inventory import DataView
from xmodel_ext.data.registry import DatasetRegistry
from xmodel_ext.adapters.training.full_sft import FullSFTSpec,supervision_from_registry
from xmodel_ext.adapters.training.efficient import EfficientSFTSpec,reload_lora_cpu
from xmodel_ext.adapters.training.advanced import extension_catalog,validate_advanced_rows,train_dora_cpu
from xmodel_ext.adapters.pruning.importance import analyze_importance
from xmodel_ext.adapters.quantization.backends import backend_matrix,probe_cpu_int8,probe_gguf

def fixture(moe=False,tied=False):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import Qwen3Config,Qwen3ForCausalLM,Qwen3MoeConfig,Qwen3MoeForCausalLM,PreTrainedTokenizerFast
    torch.set_num_threads(1);torch.manual_seed(42)
    raw=Tokenizer(WordLevel({"[UNK]":0,"[PAD]":1,"[EOS]":2,"hello":3,"world":4},unk_token="[UNK]"))
    raw.pre_tokenizer=Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
    args=dict(vocab_size=5,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=32,pad_token_id=1,eos_token_id=2,use_cache=False,tie_word_embeddings=tied)
    m=Qwen3MoeForCausalLM(Qwen3MoeConfig(**args,num_experts=4,num_experts_per_tok=2,moe_intermediate_size=16)) if moe else Qwen3ForCausalLM(Qwen3Config(**args))
    return m.cpu(),tok

class BatchTests(unittest.TestCase):
    def test_advanced_dora(self):
        self.assertEqual(len(extension_catalog()),7)
        pairs=[dict(id="1",group="g",role="FIT",prompt="x",chosen="a",rejected="b")]
        self.assertFalse(validate_advanced_rows("FIT_PREFERENCE_PAIRS",pairs)["training_authorized"])
        with self.assertRaises(ValueError):validate_advanced_rows("FIT_REWARD_TASKS_AND_VERIFIER",pairs)
        with self.assertRaises(ValueError):validate_advanced_rows("FIT_PREFERENCE_PAIRS",[dict(pairs[0],role="RETENTION")])
        m,t=fixture()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);reg=DatasetRegistry(p/"db.sqlite",p/"assets")
            rec=reg.register("fixture",[dict(id="1",group="g",role="FIT",origin="fixture",instruction="hello",input="",output="world")],name="fixture",schema="instruction",source={"kind":"LOCAL_FILE"})
            spec=EfficientSFTSpec(FullSFTSpec(ModelRef("tiny","a"*64,"b"*64,"student"),
                supervision_from_registry(reg,"fixture",rec["version_id"]),max_steps=2,max_length=32),
                "lora_sft",("model.layers.0.self_attn.q_proj",),4)
            r=train_dora_cpu(spec,m,t,p/"dora",available_bytes=2**30)
            self.assertEqual(r["actual_steps"],2);self.assertTrue(r["frozen_unchanged"])
            self.assertGreater(r["trainable_parameters"],256)
            self.assertTrue(reload_lora_cpu(fixture()[0],t,r["export"],r["artifact_digest"],"hello")["finite"])
            print("DORA",r["trainable_parameters"],r["total_parameters"],r["training_loss"])
    def test_importance_dense_moe(self):
        fit=DataView.create("engineering_fixture","FIT","FIT_SOURCE_MANIFEST","a"*64,
            [dict(id="1",group="g",role="FIT",direction="zh-my",source="hello world",target="NOT_CONSUMED")])
        for moe in (False,True):
            m,t=fixture(moe,tied=not moe)
            r=analyze_importance(m,t,fit)
            self.assertEqual(r["calibration_tokens"],2)
            self.assertEqual(r["constraints"]["query_heads_per_kv"],2)
            self.assertEqual(r["constraints"]["tied_embeddings"],not moe)
            self.assertTrue(r["linear"]);self.assertFalse(r["runnable"])
            self.assertEqual(len(r["expert_candidates"]),4 if moe else 0)
            if moe:self.assertEqual(sum(x["route_count"] for x in r["expert_candidates"]),4)
            print("IMPORTANCE",r["architecture"],len(r["linear"]),r["constraints"],r["expert_candidates"])
    def test_quantization_backends(self):
        matrix=backend_matrix(compute_capability=(7,0))
        self.assertFalse(matrix["runnable"])
        r=probe_cpu_int8();self.assertEqual(r["weight_dtype"],"torch.qint8")
        self.assertEqual(r["packed_weight_payload_bytes"]*4,r["float_weight_bytes"])
        with tempfile.TemporaryDirectory() as d:
            g=probe_gguf(Path(d)/"fixture.gguf")
            self.assertEqual({x["type"] for x in g["tensors"]},{"Q8_0","Q4_0"})
            self.assertFalse(g["inference_runtime_qualified"])
            print("QUANT",r,g)
