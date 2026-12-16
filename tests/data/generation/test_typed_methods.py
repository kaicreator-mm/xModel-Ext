import tempfile,unittest
from pathlib import Path
from dataclasses import replace
from xmodel_ext.contracts import canonical,loads
from xmodel_ext.data.processing import import_rows,write_parquet,read_parquet
from xmodel_ext.data.generation.typed_methods import compile_plan,execute_plan,catalog
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter,VERSION
from xmodel_ext.teacher import TeacherSpec
from xmodel_ext.teacher.batch import TeacherBatchExecutor,BatchLimits

H="a"*64
NS="engineering_fixture"
def seed(kind,**fields):
    return import_rows("p",NS,kind,"FIT",H,[dict(id="s",group="g",role="FIT",origin="fixture",**fields)])
def spec(p):
    return TeacherSpec(p.identity,p.route_digest,VERSION,("structured_generation","text_generation"))
def provider(outputs):
    seen=[]
    def send(key,body,timeout):
        seen.append(body)
        raw=outputs[min(len(seen)-1,len(outputs)-1)]
        content=raw if isinstance(raw,str) else canonical(raw).decode()
        return {"model":body["model"],"id":"fixture-"+str(len(seen)),"system_fingerprint":"fixture",
            "choices":[{"message":{"role":"assistant","content":content},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}
    return DeepSeekAdapter(api_key="fixture-not-real",allow_remote=True,send=send,timeout=1),seen

class TypedMethodTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.e=TeacherBatchExecutor(self.root/"state.sqlite")
    def plan(self,p,method,kind,**kwargs):
        return compile_plan("p",NS,spec(p),method=method,kind=kind,brief="synthetic translation or instruction fixture",**kwargs)
    def run_plan(self,plan,p,key="run",**kwargs):
        return execute_plan(plan,self.e,key,BatchLimits(rows=8,requests=8,attempts=8,input_tokens=2048,
                             output_tokens=512,total_reserved_tokens=20000,wall_seconds=60,call_seconds=2),
                            provider_for=lambda r:p,authorize=kwargs.pop("authorize",lambda plan,r:True),
                            token_bound=lambda r:2048,**kwargs)
    def test_native_unseeded_and_replay(self):
        p,calls=provider([{"instruction":"Count 1+1","input":"","output":"2"},
                          {"instruction":"Count 2+2","input":"","output":"4"}])
        plan=self.plan(p,"self_instruct","instruction",count=2)
        a,receipt=self.run_plan(plan,p)
        self.assertEqual(receipt["complete"],2);self.assertEqual(len(a.native()),2)
        self.assertTrue(all(r["origin"].startswith("teacher:") for r in a.rows))
        self.assertEqual(a.source_digest,plan.identity)
        self.assertFalse(receipt["training_authorized"])
        b,replay=self.run_plan(plan,p)
        self.assertEqual(a.identity,b.identity);self.assertEqual(receipt,replay)
        self.assertEqual(len(calls),2)
        out=self.root/"candidate.parquet";m=write_parquet(a,out)
        self.assertEqual(list(read_parquet(a,out,m)),a.rows)
        denied,r=self.run_plan(plan,p,authorize=lambda plan,r:False)
        self.assertIsNone(denied);self.assertEqual(r["complete"],0);self.assertEqual(len(calls),2)
    def test_seeded_generation_methods_and_ancestry(self):
        parent=seed("instruction",instruction="Count 1+1",input="",output="private-label-fixture")
        for method in ("seed_expand","evol_instruct","paraphrase"):
            p,calls=provider([{"instruction":"Count 3+3","input":"","output":"6"}])
            with self.assertRaises(ValueError):self.plan(p,method,"instruction",parent=parent,seed_ids=["s"])
            plan=self.plan(p,method,"instruction",parent=parent,seed_ids=["s"],include_seed_labels=True)
            a,r=self.run_plan(plan,p,key=method)
            self.assertEqual(r["complete"],1)
            self.assertEqual(a.parent_ids,(parent.identity,))
            self.assertTrue(set(parent.rows[0]["ancestor_families"])<=set(a.rows[0]["ancestor_families"]))
            self.assertIn("private-label-fixture",calls[0]["messages"][0]["content"])
    def test_distillation_prompt_only_and_back_translation(self):
        parent=seed("translation",direction="zh-my",source="你好",target="held-seed-label")
        p,calls=provider([{"target":"မင်္ဂလာပါ"}])
        plan=self.plan(p,"response_distillation","translation",direction="zh-my",parent=parent,seed_ids=["s"])
        a,r=self.run_plan(plan,p,"distill")
        self.assertEqual(a.rows[0]["source"],"你好");self.assertEqual(a.rows[0]["direction"],"zh-my")
        self.assertNotIn("held-seed-label",calls[0]["messages"][0]["content"])
        with self.assertRaises(ValueError):self.plan(p,"response_distillation","translation",direction="my-zh",parent=parent,seed_ids=["s"])
        for direction,text,source in (("zh-my","မင်္ဂလာပါ","你好"),("my-zh","你好","မင်္ဂလာပါ")):
            corpus=seed("corpus",text=text)
            p,calls=provider([{"source":source}])
            plan=self.plan(p,"back_translation","translation",direction=direction,parent=corpus,seed_ids=["s"])
            a,r=self.run_plan(plan,p,"bt-"+direction)
            self.assertEqual((a.rows[0]["source"],a.rows[0]["target"],a.rows[0]["direction"]),(source,text,direction))
            self.assertEqual(a.parent_ids,(corpus.identity,))
    def test_hard_preference_reward_candidates(self):
        cases=[("hard_cases","translation",{"source":"不可以","target":"မရပါ"},"zh-my"),
               ("preference","preference",{"prompt":"Choose","chosen":"good","rejected":"bad"},None),
               ("reward_task","reward",{"prompt":"1+1","expected":"2","verifier":"exact"},None)]
        for method,kind,out,direction in cases:
            p,_=provider([out]);plan=self.plan(p,method,kind,direction=direction)
            a,r=self.run_plan(plan,p,key=method)
            self.assertEqual(a.kind,kind);self.assertEqual(r["complete"],1)
        self.assertEqual(len(catalog()),9)
    def test_invalid_output_denominator_and_plan_drift(self):
        cases=[("self_instruct","instruction",["not JSON",{"instruction":"valid","input":"","output":"yes"}],2),
               ("preference","preference",[{"prompt":"q","chosen":"same","rejected":"same"}],1),
               ("reward_task","reward",[{"prompt":"q","expected":"a","verifier":"python"}],1),
               ("self_instruct","response",[{"prompt":"q","response":"a","extra":"x"}],1)]
        for i,(method,kind,outputs,count) in enumerate(cases):
            p,calls=provider(outputs);plan=self.plan(p,method,kind,count=count)
            a,r=self.run_plan(plan,p,key="bad"+str(i))
            self.assertEqual(r["planned"],count)
            self.assertEqual(r["complete"],1 if i==0 else 0)
            self.assertEqual(r["outcomes"][0]["state"],"FAILED")
            if i: self.assertIsNone(a)
            with self.assertRaises(ValueError):self.run_plan(replace(plan,method="hard_cases"),p,key="drift")
            self.assertEqual(len(calls),count)
    def test_source_role_and_request_bounds(self):
        p,calls=provider([{"target":"x"}])
        held=import_rows("p",NS,"translation","RETENTION",H,[dict(id="s",group="g",role="RETENTION",origin="fixture",direction="zh-my",source="q",target="a")])
        with self.assertRaises(ValueError):self.plan(p,"response_distillation","translation",direction="zh-my",parent=held,seed_ids=["s"])
        with self.assertRaises(ValueError):self.plan(p,"self_instruct","translation",direction="en-fr")
        with self.assertRaises(ValueError):self.plan(p,"hard_cases","instruction",count=81)
        self.assertEqual(calls,[])

    def test_uncertain_batch_preserves_full_denominator(self):
        calls=[]
        def lost(*args):
            calls.append(1)
            raise TimeoutError()
        p=DeepSeekAdapter(api_key="fixture-not-real",allow_remote=True,send=lost,timeout=1)
        plan=self.plan(p,"hard_cases","instruction",count=2)
        a,r=self.run_plan(plan,p,"uncertain")
        self.assertIsNone(a)
        self.assertEqual([x["state"] for x in r["outcomes"]],["UNKNOWN","NOT_RUN"])
        a,r=self.run_plan(plan,p,"uncertain")
        self.assertEqual(len(calls),1)
        self.assertEqual(r["planned"],2)
        self.assertGreater(r["totals"]["unknown_reserved"],0)

    def test_native_local_teacher_does_not_fake_structured_output(self):
        from xmodel_ext.contracts import ModelRef
        from xmodel_ext.data.generation import TransformersAdapter
        from test_physical_ptq import fixture
        m,t=fixture()
        p=TransformersAdapter(m,t,ModelRef("tiny-local",H,H,"teacher"),"b"*64)
        teacher=TeacherSpec(p.identity,p.route_digest,"fixture-local",("structured_generation","text_generation"))
        plan=compile_plan("p",NS,teacher,method="self_instruct",kind="instruction",
                          brief="synthetic fixture",max_new_tokens=4)
        a,r=self.run_plan(plan,p,"local")
        self.assertIsNone(a)
        self.assertEqual(r["planned"],1)
        self.assertEqual(r["complete"],0)
        self.assertIn(r["outcomes"][0]["state"],{"LENGTH","FAILED","UNKNOWN"})
        self.assertEqual(len(r["attempts"]),1)
