import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from xmodel_ext.adapters.training.efficient import (
    EfficientSFTSpec, train_efficient_cpu, prepare_efficient_model, reload_lora_cpu, qlora_preflight)
from xmodel_ext.adapters.training.full_sft import FullSFTSpec, supervision_from_registry, reload_full_cpu
from xmodel_ext.contracts import ModelRef
from xmodel_ext.data.registry import DatasetRegistry


class EfficientTests(unittest.TestCase):
    def test_native_lora_and_selective(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import Qwen3Config, Qwen3ForCausalLM, PreTrainedTokenizerFast
        torch.set_num_threads(1)
        raw = Tokenizer(WordLevel({"[UNK]":0,"[PAD]":1,"[EOS]":2,"hello":3,"world":4},unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
        def base():
            torch.manual_seed(42)
            return Qwen3ForCausalLM(Qwen3Config(vocab_size=5,hidden_size=32,intermediate_size=64,
                num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
                max_position_embeddings=128,pad_token_id=1,eos_token_id=2,use_cache=False,
                tie_word_embeddings=False)).cpu()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            reg=DatasetRegistry(root/"db.sqlite",root/"assets")
            rec=reg.register("fixture",[dict(id="1",group="g",role="FIT",origin="fixture",
              instruction="hello",input="",output="world")],name="fixture",schema="instruction",
              source={"kind":"LOCAL_FILE"})
            spec=FullSFTSpec(ModelRef("tiny","a"*64,"b"*64,"student"),
                             supervision_from_registry(reg,"fixture",rec["version_id"]),max_steps=2,max_length=32)
            lora=EfficientSFTSpec(spec,"lora_sft",("model.layers.0.self_attn.q_proj",),4)
            with self.assertRaises(ValueError):
                prepare_efficient_model(replace(lora,targets=("q_proj",)),base())
            with self.assertRaises(ValueError):
                train_efficient_cpu(lora,base(),tok,root/"blocked",available_bytes=1)
            r=train_efficient_cpu(lora,base(),tok,root/"lora",available_bytes=2**30)
            self.assertEqual(r["actual_steps"],2)
            self.assertEqual(r["trainable_parameters"],256)
            self.assertEqual(r["artifact_kind"],"PEFT_ADAPTER")
            self.assertTrue(r["frozen_unchanged"])
            self.assertTrue(reload_lora_cpu(base(),tok,r["export"],r["artifact_digest"],"hello")["finite"])
            print("LORA_COUNTS",r["trainable_parameters"],r["total_parameters"],r["trainable_fraction"])
            select=EfficientSFTSpec(spec,"selective_training",("model.layers.0.self_attn.q_proj.weight",))
            a=train_efficient_cpu(select,base(),tok,root/"select",available_bytes=2**30)
            self.assertEqual(a["actual_steps"],2)
            self.assertEqual(a["trainable_parameters"],1024)
            self.assertEqual(a["artifact_kind"],"MODEL")
            self.assertTrue(a["frozen_unchanged"])
            self.assertTrue(reload_full_cpu(a["export"],a["artifact_digest"],"hello")["finite"])
            print("SELECTIVE_COUNTS",a["trainable_parameters"],a["total_parameters"],a["trainable_fraction"])
            with self.assertRaises(ValueError):
                prepare_efficient_model(replace(select,targets=("missing.weight",)),base())

    def test_qlora_not_false_ready(self):
        r=qlora_preflight(compute_capability=(7,0),available_vram_bytes=16*1024**3)
        self.assertEqual(r["state"],"HOLD")
        self.assertFalse(r["native_verified"])
        self.assertIn("NATIVE_4BIT_KERNEL_AND_BACKWARD_UNVERIFIED",r["reasons"])
        self.assertIn("GPU_CAPABILITY_UNKNOWN",qlora_preflight()["reasons"])


if __name__ == "__main__":
    unittest.main()
