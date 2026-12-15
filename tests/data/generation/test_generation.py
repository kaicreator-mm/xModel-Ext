import unittest
from dataclasses import replace
from xmodel_ext.contracts import ModelRef, SelectionReceipt, TeacherQualificationReceipt, digest,record_identity
from xmodel_ext.data.inventory import DataView,fit_prompts
from xmodel_ext.data.generation import GenerationRequest,GenerationCache,teacher_responses,TransformersAdapter

H="a"*64
T="b"*64
S="c"*64

class GenerationContractTests(unittest.TestCase):
    def setUp(self):
        self.teacher=ModelRef("teacher",T,H,"teacher")
        self.selection=SelectionReceipt("engineering_fixture",T,S,H,digest({"teacher":H,"student":S}),H)
        self.qualification=TeacherQualificationReceipt(self.selection,H,True)
        rows=[dict(id="1",group="g",role="FIT",direction="zh-my",source="你好",target="REFERENCE",origin="fixture"),
              dict(id="2",group="h",role="FIT",direction="my-zh",source="မင်္ဂလာပါ",target="REF2",origin="fixture")]
        self.fit=DataView.create("engineering_fixture","FIT","FIT_SOURCE_MANIFEST",H,rows)
        self.prompts=fit_prompts(self.fit)
    def generate(self,fn,**kw):
        args=dict(teacher_route_digest=H,student_route_digest=S,infer=fn,render_prompt=lambda row:row["source"],max_new_tokens=4)
        args.update(kw)
        return teacher_responses(self.prompts,self.teacher,self.qualification,self.selection,**args)
    def test_complete_and_truncated_denominator(self):
        seen=[]
        def infer(req):
            seen.append(req.prompt)
            return dict(id=req.row_id,status="COMPLETE" if req.row_id=="1" else "LENGTH",text="output")
        receipt,rows=self.generate(infer)
        self.assertEqual(seen,["你好","မင်္ဂလာပါ"])
        self.assertEqual([x["status"] for x in rows],["COMPLETE","FAILED"])
        self.assertEqual(rows[1]["finish_reason"],"LENGTH")
        self.assertEqual(receipt.artifact_digest,digest(rows))
        self.assertEqual(receipt.qualification_digest,record_identity(self.qualification))
    def test_selection_mismatch(self):
        with self.assertRaisesRegex(ValueError,"selected route"):
            self.generate(lambda req:None,teacher_route_digest=T)
        self.qualification=replace(self.qualification,qualified=False)
        with self.assertRaises(ValueError): self.generate(lambda req:None)
    def test_cache_exact_input_and_no_failure_reuse(self):
        cache=GenerationCache();seen=[]
        def infer(req):
            seen.append(req.identity)
            return dict(id=req.row_id,status="COMPLETE",text="output")
        r=GenerationRequest(self.teacher,H,"1","hello",4)
        cache.run(r,infer);cache.run(r,infer)
        cache.run(replace(r,max_new_tokens=8),infer)
        self.assertEqual(len(seen),2)
        failures=[]
        def fail(req):
            failures.append(req.identity)
            return dict(id=req.row_id,status="FAILED",text="")
        req=replace(r,prompt="other")
        cache.run(req,fail);cache.run(req,fail)
        self.assertEqual(len(failures),2)
    def test_wrong_role_view(self):
        self.prompts=self.fit
        with self.assertRaises(ValueError): self.generate(lambda req:None)

class NativeTransformersTests(unittest.TestCase):
    def test_real_tiny_cpu_generation_no_download(self):
        # Deliberately not skipped; execute this separate class only where the
        # native stack exists. No pre-trained checkpoint or network needed.
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
        torch.manual_seed(0);torch.set_num_threads(1)
        t=Tokenizer(WordLevel({"[UNK]":0,"[PAD]":1,"[EOS]":2,"hello":3,"world":4},unk_token="[UNK]"))
        t.pre_tokenizer=Whitespace()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=t,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
        model=GPT2LMHeadModel(GPT2Config(vocab_size=5,n_positions=32,n_embd=16,n_layer=1,n_head=2,
                         bos_token_id=2,eos_token_id=2,pad_token_id=1)).cpu()
        ref=ModelRef("random-fixture",H,H,"teacher")
        a=TransformersAdapter(model,tokenizer,ref,H)
        result=a.generate(GenerationRequest(ref,H,"1","hello world",3))
        self.assertIn(result["status"],{"COMPLETE","LENGTH"})
        self.assertGreater(result["generated_tokens"],0)
        self.assertLessEqual(result["generated_tokens"],3)
        self.assertEqual(result["id"],"1")
        with self.assertRaises(ValueError): a.generate(GenerationRequest(ref,T,"1","hello",3))
