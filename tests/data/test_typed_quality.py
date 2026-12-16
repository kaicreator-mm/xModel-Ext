import tempfile,unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from xmodel_ext.contracts import canonical,digest
from xmodel_ext.data.processing import import_rows
from xmodel_ext.data.typed_quality import screen,compile_quality,execute_quality
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter,VERSION
from xmodel_ext.teacher import TeacherSpec
from xmodel_ext.teacher.batch import TeacherBatchExecutor,BatchLimits
H="a"*64
NS="engineering_fixture"
def make(kind,rows,role="FIT"):
    return import_rows("p",NS,kind,role,H,[dict(id=str(i),group="g"+str(i),role=role,origin="fixture",**r) for i,r in enumerate(rows)])
def tr(source,target):
    return dict(direction="zh-my",source=source,target=target)
def provider(outputs):
    seen=[]
    def send(key,body,timeout):
        seen.append(body)
        raw=outputs[min(len(seen)-1,len(outputs)-1)]
        if isinstance(raw,Exception):raise raw
        content=raw if isinstance(raw,str) else canonical(raw).decode()
        return {"model":body["model"],"id":"fixture-"+str(len(seen)),"system_fingerprint":"fixture",
            "choices":[{"message":{"role":"assistant","content":content},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}
    return DeepSeekAdapter(api_key="fixture-not-real",allow_remote=True,send=send,timeout=1),seen
def teacher(p):
    return TeacherSpec(p.identity,p.route_digest,VERSION,("structured_generation","text_generation"))

class TypedQualityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.executor=TeacherBatchExecutor(Path(self.tmp.name)/"state.sqlite")
    def plan(self,a,p,task,ids=("0",),**kwargs):
        return compile_quality(a,teacher(p),task=task,row_ids=ids,include_labels=True,**kwargs)
    def execute(self,plan,p,key="run",authorize=lambda plan,r:True):
        return execute_quality(plan,self.executor,key,
            BatchLimits(rows=8,requests=8,attempts=8,input_tokens=2048,output_tokens=512,
                        total_reserved_tokens=22000,wall_seconds=60,call_seconds=2),
            provider_for=lambda r:p,authorize=authorize,token_bound=lambda r:2048)
    def test_exact_conflict_noise_and_immutable_native_subset(self):
        a=make("translation",[tr(" 医院 ","ဆေးရုံ"),tr("医院","ဆေးရုံ"),tr("车站","ဘူတာ"),tr("车站","ဆိပ်ကမ်း"),tr("控制\x01","က"),tr("aaaaaaaaaaaa","က")])
        before=a.identity
        subset,r=screen(a)
        self.assertEqual((r["accepted"],r["review"],r["rejected"]),(1,3,2))
        self.assertEqual(r["reason_counts"]["CONFLICTING_SUPERVISION"],2)
        self.assertEqual(r["reason_counts"]["EXACT_DUPLICATE"],1)
        self.assertEqual(r["reason_counts"]["CONTROL_CHARACTERS"],1)
        self.assertEqual(subset.rows[0]["source"]," 医院 ")
        self.assertEqual(subset.rows[0],a.rows[0])
        self.assertEqual(subset.parent_ids,(a.identity,))
        self.assertEqual(len(r["decisions"]),6)
        self.assertEqual(a.identity,before)
        self.assertFalse(r["training_authorized"])
        self.assertEqual(screen(a)[1],r)
    def test_near_review_and_bounded_scan(self):
        a=make("translation",[tr("请在医院窗口登记后领取预约号码并等待叫号","ဆေးရုံ"),tr("请在医院窗口登记后领取预约号码并等待叫号。","ဆေးခန်း"),tr("是","ဟုတ်"),tr("否","မဟုတ်")])
        s,r=screen(a)
        self.assertEqual(r["reason_counts"]["NEAR_INPUT_MATCH"],2)
        self.assertEqual((r["accepted"],r["review"],r["rejected"]),(2,2,0))
        with patch("xmodel_ext.data.quality.MAX_INDEX_TERMS",1):
            _,r=screen(a)
        self.assertTrue(r["near_scan_truncated"])
        self.assertEqual(r["near_comparisons"],0)
    def test_schema_families(self):
        cases={"instruction":{"instruction":"Question","input":"","output":"Answer"},
               "response":{"prompt":"Question","response":"Answer"},
               "corpus":{"text":"Content"},
               "calibration":{"source":"Prompt"},
               "preference":{"prompt":"Question","chosen":"Good","rejected":"Bad"},
               "reward":{"prompt":"1+1","expected":"2","verifier":"exact"}}
        for kind,row in cases.items():
            a=make(kind,[row,row])
            s,r=screen(a)
            self.assertEqual((r["accepted"],r["rejected"]),(1,1),kind)
            self.assertEqual(len(s.native()),1)
        held=make("evaluation",[{"prompt":"q","reference":"a"}],role="DEV_SELECTION")
        with self.assertRaises(ValueError):screen(held)
    def test_teacher_judgement_and_unknown(self):
        a=make("translation",[tr("你好","မင်္ဂလာပါ"),tr("谢谢","ကျေးဇူးတင်ပါတယ်")])
        p,calls=provider([{"verdict":"REJECT","score":.1,"confidence":.9,"reason":"mismatch"},
                          {"verdict":"UNKNOWN","score":None,"confidence":.2,"reason":"uncertain"}])
        plan=self.plan(a,p,"judge",("0","1"))
        s,r=self.execute(plan,p)
        self.assertIsNone(s);self.assertEqual(r["complete"],2)
        self.assertEqual([x["assessment"]["verdict"] for x in r["outcomes"]],["REJECT","UNKNOWN"])
        self.assertEqual(r["evidence_scope"],"TEACHER_CANDIDATE_ONLY")
        self.assertFalse(r["independent_reference"]);self.assertFalse(r["training_authorized"])
        self.assertEqual(self.execute(plan,p)[1],r)
        self.assertEqual(len(calls),2)
        _,revoked=self.execute(plan,p,authorize=lambda plan,r:False)
        self.assertEqual(revoked["complete"],0)
    def test_annotation_and_immutable_repair(self):
        a=make("translation",[tr("不能去","မှားနေသည်")])
        p,_=provider([{"label":"negation","confidence":.9,"reason":"negative polarity"}])
        s,r=self.execute(self.plan(a,p,"annotate"),p,"annotation")
        self.assertIsNone(s);self.assertEqual(r["outcomes"][0]["assessment"]["label"],"negation")
        self.assertEqual(r["outcomes"][0]["row_digest"],digest(a.rows[0]))
        p,calls=provider([{"replacement":"မသွားနိုင်ပါ","confidence":.85,"reason":"preserve negation"}])
        plan=self.plan(a,p,"repair")
        repaired,r=self.execute(plan,p,"repair")
        self.assertEqual(repaired.rows[0]["source"],a.rows[0]["source"])
        self.assertEqual(repaired.rows[0]["direction"],a.rows[0]["direction"])
        self.assertNotEqual(repaired.rows[0]["id"],a.rows[0]["id"])
        self.assertEqual(repaired.rows[0]["target"],"မသွားနိုင်ပါ")
        self.assertEqual(a.rows[0]["target"],"မှားနေသည်")
        self.assertEqual(repaired.parent_ids,(a.identity,))
        self.assertTrue(set(a.rows[0]["ancestor_families"])<=set(repaired.rows[0]["ancestor_families"]))
        self.assertEqual(self.execute(plan,p,"repair")[0].identity,repaired.identity)
        self.assertEqual(len(calls),1)
    def test_malformed_and_noop_never_promote(self):
        a=make("response",[{"prompt":"q","response":"a"},{"prompt":"q2","response":"a2"}])
        p,_=provider([{"verdict":"PASS","score":2,"confidence":1,"reason":"bad score"},"not JSON"])
        s,r=self.execute(self.plan(a,p,"judge",("0","1")),p,"bad")
        self.assertIsNone(s);self.assertEqual(r["planned"],2);self.assertEqual(r["complete"],0)
        self.assertEqual([x["state"] for x in r["outcomes"]],["FAILED","FAILED"])
        p,_=provider([{"replacement":"a","confidence":1,"reason":"no change"}])
        s,r=self.execute(self.plan(a,p,"repair"),p,"noop")
        self.assertIsNone(s);self.assertEqual(r["complete"],1)
        p,_=provider([{"replacement":"new","confidence":.8,"reason":"fix","prompt":"changed"}])
        s,r=self.execute(self.plan(a,p,"repair"),p,"badrepair")
        self.assertIsNone(s);self.assertEqual(r["complete"],0)
    def test_heldout_denial_and_uncertain_denominator(self):
        p,calls=provider([TimeoutError()])
        a=make("response",[{"prompt":"q","response":"a"},{"prompt":"q2","response":"a2"}])
        held=make("response",[{"prompt":"held","response":"a"}],role="RETENTION")
        with self.assertRaises(ValueError):self.plan(held,p,"judge")
        with self.assertRaises(ValueError):compile_quality(a,teacher(p),task="judge",row_ids=["0"])
        plan=self.plan(a,p,"judge",("0","1"))
        with self.assertRaises(ValueError):self.execute(replace(plan,rubric="changed"),p)
        self.assertEqual(calls,[])
        s,r=self.execute(plan,p)
        self.assertIsNone(s);self.assertEqual([x["state"] for x in r["outcomes"]],["UNKNOWN","NOT_RUN"])
        self.execute(plan,p);self.assertEqual(len(calls),1)
