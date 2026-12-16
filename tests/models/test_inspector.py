import unittest, json, struct
from pathlib import Path
from tempfile import TemporaryDirectory
from xmodel_ext.models.inspector import inspect_structure

def write_tensor(path,tensors):
    h={};offset=0
    for name,shape in tensors:
        from math import prod
        size=prod(shape)*2
        h[name]={"dtype":"F16","shape":shape,"data_offsets":[offset,offset+size]};offset+=size
    raw=json.dumps(h).encode()
    path.write_bytes(struct.pack("<Q",len(raw))+raw+b"\0"*offset)

class InspectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def test_dense_distribution(self):
        (self.root/"config.json").write_text(json.dumps(dict(model_type="llama",architectures=["LlamaForCausalLM"],num_hidden_layers=2,hidden_size=4,num_attention_heads=2)))
        write_tensor(self.root/"model.safetensors",[("model.embed_tokens.weight",[8,4]),("model.layers.0.self_attn.q_proj.weight",[4,4]),("model.layers.1.mlp.up_proj.weight",[8,4]),("lm_head.weight",[8,4])])
        r=inspect_structure(self.root,available_bytes=128)
        self.assertEqual(r["state"],"COMPLETE_METADATA")
        self.assertEqual(r["stored_elements"],112)
        self.assertEqual(r["tensor_payload_bytes"],224)
        self.assertIsNone(r["unique_parameters"])
        self.assertEqual(r["structure"]["layers"],2)
        self.assertEqual(r["lora_target_candidates"],["q_proj","up_proj"])
        self.assertEqual(sum(x["stored_elements"] for x in r["distribution"]),112)
        self.assertIn("FP16_WEIGHT_ESTIMATE_EXCEEDS_BUDGET",r["methods"][0]["reasons"])
        self.assertFalse(r["runnable"])
    def test_moe(self):
        (self.root/"config.json").write_text(json.dumps(dict(model_type="mixtral",architectures=["MixtralForCausalLM"],num_local_experts=2,num_experts_per_tok=1)))
        write_tensor(self.root/"model.safetensors",[("model.layers.0.block_sparse_moe.experts.0.w1.weight",[4,4]),("model.layers.0.block_sparse_moe.experts.1.w1.weight",[4,4])])
        r=inspect_structure(self.root)
        self.assertEqual(r["structure"]["family"],"MOE")
        self.assertEqual(r["structure"]["observed_expert_indices"],[0,1])
        self.assertEqual(r["distribution"][0]["module"],"experts")
        self.assertIn("expert",r["prune_candidates"])
        self.assertIsNone(r["active_parameters"])
    def test_gguf_missing_config(self):
        (self.root/"model.gguf").write_bytes(struct.pack("<4sIQQ",b"GGUF",3,4,0))
        r=inspect_structure(self.root)
        self.assertEqual(r["state"],"PARTIAL_METADATA")
        self.assertIsNone(r["stored_elements"])
        self.assertEqual(r["estimated_weight_bytes"],{})
        self.assertIn("CONFIG_MISSING",r["issues"])
    def test_truncated_payload(self):
        write_tensor(self.root/"model.safetensors",[("x.weight",[4,4])])
        p=self.root/"model.safetensors";p.write_bytes(p.read_bytes()[:-1])
        r=inspect_structure(self.root)
        self.assertEqual(r["state"],"PARTIAL_METADATA")
        self.assertIsNone(r["stored_elements"])
        self.assertTrue(any("TENSOR_METADATA_INVALID" in x for x in r["issues"]))
if __name__=="__main__":unittest.main()
