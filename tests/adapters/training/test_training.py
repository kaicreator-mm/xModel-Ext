import tempfile, unittest
from pathlib import Path
from dataclasses import replace
from xmodel_ext.contracts import ModelRef,MatchedBudgetPlan,digest,canonical
from xmodel_ext.data.inventory import DataView
from xmodel_ext.adapters.training import TrainingSpec,prompt_completion_ids,seal_checkpoint,verify_checkpoint

H="a"*64
def make_spec(layout=H):
    r=[dict(id="1",group="g",role="FIT",direction="zh-my",source="hello",target=" world",origin="synthetic_fixture")]
    a=DataView.create("engineering_fixture","FIT","FIT_MATCHED_REFERENCE",H,r)
    b=DataView.create("engineering_fixture","FIT","FIT_MATCHED_TEACHER",H,[dict(r[0],target=" teacher",origin="selected_teacher")])
    controls=dict(seed=42,rank=4,learning_rate=.0001,max_steps=4,trainable_parameters_digest=layout,token_tolerance=0,update_tolerance=0)
    budget=MatchedBudgetPlan("engineering_fixture",H,a.manifest.manifest_digest,b.manifest.manifest_digest,H,H,digest(controls))
    return TrainingSpec(ModelRef("tiny",H,H,"student"),budget,a,"reference",canonical(controls).decode(),("q_proj","v_proj"),32)

class ToyTokenizer:
    eos_token="[EOS]"
    eos_token_id=9
    def __call__(self,text,**kw):
        return {"input_ids":[{"hello":1,"world":2,"[EOS]":9}[x] for x in text.replace("[EOS]"," [EOS]").split()]}

class TrainingContractTests(unittest.TestCase):
    def test_spec_exact_arm_and_controls(self):
        s=make_spec()
        self.assertEqual(s.controls["max_steps"],4)
        self.assertEqual(s.identity,make_spec().identity)
        with self.assertRaises(ValueError):replace(s,arm="teacher")
        with self.assertRaises(ValueError):replace(s,controls_json=canonical(dict(s.controls,seed=1)).decode())
    def test_loss_boundary(self):
        t=ToyTokenizer()
        self.assertEqual(prompt_completion_ids(t,"hello"," world",32),([1,2,9],[-100,2,9]))
        with self.assertRaises(ValueError):prompt_completion_ids(t,"hello"," world",2)
        with self.assertRaises(ValueError):prompt_completion_ids(t,"hello"," world [EOS]",32)
    def test_checkpoint_identity_and_tamper(self):
        s=make_spec()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/"trainer_state.json").write_text('{"global_step":2}')
            for n in ("adapter_config.json","adapter_model.safetensors","optimizer.pt","scheduler.pt"):
                (p/n).write_bytes(b"fixture")
            seal_checkpoint(p,s,2,20)
            self.assertEqual(verify_checkpoint(p,s,2)["tokens"],20)
            with self.assertRaises(ValueError):verify_checkpoint(p,replace(s,max_length=64),2)
            (p/"optimizer.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):verify_checkpoint(p,s,2)
    def test_incomplete_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"trainer_state.json").write_text('{"global_step":2}')
            with self.assertRaises(ValueError):seal_checkpoint(p,make_spec(),2,20)

class NativeTrainingTests(unittest.TestCase):
    def test_native_cpu_train_resume_reload(self):
        import torch
        from peft import LoraConfig,get_peft_model
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast,Qwen3Config,Qwen3ForCausalLM
        from xmodel_ext.adapters.training import trainable_layout_digest,train_cpu,reload_cpu
        torch.set_num_threads(1)
        def base():
            torch.manual_seed(42)
            return Qwen3ForCausalLM(Qwen3Config(vocab_size=6,hidden_size=32,intermediate_size=64,
                num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
                max_position_embeddings=128,pad_token_id=1,eos_token_id=2,use_cache=False)).cpu()
        t=Tokenizer(WordLevel({"[UNK]":0,"[PAD]":1,"[EOS]":2,"hello":3,"world":4,"teacher":5},unk_token="[UNK]"))
        t.pre_tokenizer=Whitespace()
        tok=PreTrainedTokenizerFast(tokenizer_object=t,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
        probe=get_peft_model(base(),LoraConfig(r=4,lora_alpha=8,lora_dropout=0,bias="none",
                     target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
        spec=make_spec(trainable_layout_digest(probe))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"train"
            a=train_cpu(spec,base(),tok,path,render_prompt=lambda r:r["source"],stop_at=2)
            self.assertEqual(a["state"],"PAUSED")
            b=train_cpu(spec,base(),tok,path,render_prompt=lambda r:r["source"],resume_step=2)
            self.assertEqual(b["state"],"COMPLETE")
            self.assertEqual(b["updates"],[3,4])
            self.assertEqual(a["frozen_digest"],b["frozen_digest"])
            self.assertGreater(b["actual_tokens"],a["actual_tokens"])
            self.assertEqual(b["training_receipt"].actual_updates,4)
            receipt,report=reload_cpu(spec,base(),tok,b["export"],"hello",b["artifact_digest"])
            self.assertTrue(report["finite"])
            self.assertEqual(receipt.artifact_digest,b["artifact_digest"])
