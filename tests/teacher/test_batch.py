import json,os,sqlite3,subprocess,sys,tempfile,unittest
from dataclasses import replace
from pathlib import Path
from contextlib import closing
from filelock import Timeout
from xmodel_ext.teacher.batch import TeacherBatchExecutor,BatchLimits
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter,VERSION
from test_teacher_sdk import request,reply
H="a"*64
def make_provider(send=reply,timeout=1):
    return DeepSeekAdapter(api_key="fixture-not-real",allow_remote=True,send=send,timeout=timeout)
def requests(p):
    a=request(p,VERSION)
    return [a,replace(a,generation=replace(a.generation,row_id="r2",prompt="other"))]
def limits(**kw):
    return replace(BatchLimits(rows=2,requests=2,attempts=4,attempts_per_request=2,input_tokens=20,
                               output_tokens=4,total_reserved_tokens=80,call_seconds=2,wall_seconds=60),**kw)
def run(e,p,rs=None,lim=None,authorize=lambda r:True,**kw):
    return e.run("p","run",requests(p) if rs is None else rs,limits() if lim is None else lim,
                 provider_for=lambda r:p,authorize=authorize,token_bound=lambda r:10,
                 validator_for=lambda r:str,**kw)
def child(db,marker,mode):
    calls=0
    def auth(r):
        nonlocal calls
        calls+=1
        if mode=="before" and calls==2:os._exit(17)
        return True
    def send(*args):
        with open(marker,"a") as f:
            f.write("accepted\n");f.flush();os.fsync(f.fileno())
        os._exit(18)
    run(TeacherBatchExecutor(db),make_provider(send),authorize=auth)
class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.db=Path(self.tmp.name)/"state.sqlite"
    def test_completed_cache_recheck_and_exact_run(self):
        calls=[]
        def send(*args):calls.append(1);return reply(*args)
        p=make_provider(send);rs=requests(p)
        a=run(TeacherBatchExecutor(self.db),p,rs)
        self.assertEqual([x["state"] for x in a["items"]],["COMPLETE","COMPLETE"])
        self.assertEqual(a["totals"],{"attempts":2,"reserved":28,"observed":6,"unknown_reserved":0})
        b=run(TeacherBatchExecutor(self.db),p,rs)
        self.assertTrue(all(x["cache_hit"] for x in b["items"]));self.assertEqual(len(calls),2)
        c=run(TeacherBatchExecutor(self.db),p,rs,authorize=lambda r:False)
        self.assertTrue(all(x["state"]=="BLOCKED_CURRENT_ELIGIBILITY" for x in c["items"]))
        self.assertTrue(all("result" not in x for x in c["items"]))
        with self.assertRaises(ValueError):run(TeacherBatchExecutor(self.db),p,rs,limits(total_reserved_tokens=100))
        with self.assertRaises(ValueError):run(TeacherBatchExecutor(self.db),p,[rs[0]])
        with self.assertRaises(ValueError):run(TeacherBatchExecutor(self.db),p,rs,retry_ids=(rs[0].identity,))
    def test_ambiguous_then_explicit_retry(self):
        def lost(*args):raise TimeoutError()
        p=make_provider(lost);rs=requests(p)
        a=run(TeacherBatchExecutor(self.db),p,rs)
        self.assertEqual(a["attempts"][0]["state"],"UNKNOWN")
        self.assertEqual(a["totals"]["unknown_reserved"],14)
        good=make_provider()
        b=run(TeacherBatchExecutor(self.db),good,rs)
        self.assertEqual(b["totals"]["attempts"],1)
        c=run(TeacherBatchExecutor(self.db),good,rs,retry_ids=(rs[0].identity,))
        self.assertEqual([x["state"] for x in c["attempts"]],["UNKNOWN","COMPLETE","COMPLETE"])
        self.assertEqual(c["totals"]["unknown_reserved"],14)
        self.assertEqual(c["totals"]["reserved"],42)
    def test_crash_recovery_actual_process(self):
        for mode,exitcode,state in (("before",17,"NOT_SENT"),("after",18,"UNKNOWN")):
            with self.subTest(mode=mode):
                db=Path(self.tmp.name)/(mode+".sqlite");mark=Path(self.tmp.name)/(mode+".txt")
                proc=subprocess.run([sys.executable,__file__,"child",str(db),str(mark),mode])
                self.assertEqual(proc.returncode,exitcode)
                p=make_provider();rs=requests(p)
                a=run(TeacherBatchExecutor(db),p,rs)
                self.assertEqual(a["attempts"][0]["state"],state)
                self.assertEqual(a["totals"]["attempts"],1)
                self.assertEqual(mark.exists(),mode=="after")
                if mark.exists():self.assertEqual(mark.read_text(),"accepted\n")
                b=run(TeacherBatchExecutor(db),p,rs,retry_ids=(rs[0].identity,))
                self.assertEqual([x["state"] for x in b["attempts"]],[state,"COMPLETE","COMPLETE"])
                self.assertEqual(b["totals"]["attempts"],3)
    def test_limits_and_overrun(self):
        p=make_provider();rs=requests(p);e=TeacherBatchExecutor(self.db)
        with self.assertRaises(ValueError):run(e,p,rs,limits(rows=1))
        with self.assertRaises(ValueError):run(e,p,rs,limits(requests=1))
        with self.assertRaises(ValueError):run(e,p,rs,limits(input_bytes=1))
        with self.assertRaises(ValueError):run(e,p,rs,limits(output_tokens=3))
        with self.assertRaises(ValueError):limits(concurrency=2)
        with self.assertRaises(ValueError):run(e,make_provider(timeout=3),rs)
        # Previous timeout check opens immutable run: same manifest only.
        a=run(e,p,rs)
        self.assertEqual(a["totals"]["attempts"],2)
        db=Path(self.tmp.name)/"budget.sqlite"
        a=run(TeacherBatchExecutor(db),p,rs,limits(total_reserved_tokens=14))
        self.assertEqual(a["stopped"],"WORKLOAD_LIMIT");self.assertEqual(a["totals"]["attempts"],1)
        db=Path(self.tmp.name)/"attempt.sqlite"
        a=run(TeacherBatchExecutor(db),p,rs,limits(attempts=1))
        self.assertEqual(a["stopped"],"WORKLOAD_LIMIT");self.assertEqual(a["totals"]["attempts"],1)
        def overspend(*args):
            x=reply(*args);x["usage"]={"prompt_tokens":11,"completion_tokens":1,"total_tokens":12};return x
        db=Path(self.tmp.name)/"over.sqlite";a=run(TeacherBatchExecutor(db),make_provider(overspend))
        self.assertEqual(a["stopped"],"USAGE_OVERRUN");self.assertEqual(a["attempts"][0]["state"],"FAILED")
        self.assertEqual(a["attempts"][0]["observed"],12)
        self.assertIsNotNone(a["attempts"][0]["result_digest"])
    def test_deadline_and_exclusive_owner(self):
        p=make_provider();rs=requests(p);e=TeacherBatchExecutor(self.db)
        other=TeacherBatchExecutor(self.db)
        with e.lock:
            with self.assertRaises(Timeout):run(other,p,rs)
        a=run(e,p,rs,limits(total_reserved_tokens=14))
        self.assertEqual(a["totals"]["attempts"],1)
        # Use a separate run and persisted expired deadline to test resume.
        db=Path(self.tmp.name)/"deadline.sqlite";e=TeacherBatchExecutor(db)
        a=run(e,p,rs,authorize=lambda r:False)
        with closing(sqlite3.connect(db)) as c:
            c.execute("UPDATE teacher_runs SET deadline=0");c.commit()
        a=run(e,p,rs);self.assertEqual(a["stopped"],"DEADLINE");self.assertEqual(a["totals"]["attempts"],0)
    def test_shared_state_and_native_local(self):
        from xmodel_ext.workflow.state import StateStore
        from xmodel_ext.contracts import ModelRef
        from xmodel_ext.data.generation import TransformersAdapter
        from test_physical_ptq import fixture
        store=StateStore(self.db);project=store.create_project("Fixture","translation")["id"]
        model,tokenizer=fixture()
        p=TransformersAdapter(model,tokenizer,ModelRef("tiny-local",H,H,"teacher"),"b"*64)
        req=request(p,"local-transformers-v1",project=project)
        e=TeacherBatchExecutor(store.path)
        a=e.run(project,"native",[req],limits(),provider_for=lambda r:p,
                authorize=lambda r:store.project(r.project)["id"]==project,
                token_bound=lambda r:10,validator_for=lambda r:str)
        self.assertEqual(a["totals"]["attempts"],1)
        self.assertIn(a["attempts"][0]["state"],{"COMPLETE","LENGTH","FAILED","UNKNOWN"})
        self.assertIsNotNone(a["attempts"][0]["result_digest"])
        self.assertEqual(store.project(project)["name"],"Fixture")
        self.assertEqual(len(store.projects()),1)

    def test_explicit_retry_and_eligibility_change(self):
        p=make_provider();rs=requests(p);e=TeacherBatchExecutor(self.db)
        with self.assertRaises(ValueError):run(e,p,rs,retry_ids=(rs[1].identity,))
        calls=[]
        def auth(r):
            calls.append(r.identity)
            return len(calls)!=2
        a=run(e,p,rs,authorize=auth)
        self.assertEqual(a["attempts"][0]["state"],"NOT_SENT")
        self.assertEqual(a["totals"]["observed"],0)
        self.assertEqual(a["totals"]["unknown_reserved"],0)
        def lost(*args):raise TimeoutError()
        b=run(e,make_provider(lost),rs,retry_ids=(rs[0].identity,))
        self.assertEqual(b["attempts"][-1]["state"],"UNKNOWN")
        c=run(e,p,rs,retry_ids=(rs[0].identity,))
        self.assertEqual(c["stopped"],"WORKLOAD_LIMIT")
        self.assertEqual(c["totals"]["attempts"],2)

    def test_invalid_hosted_response_is_ambiguous(self):
        calls=[]
        def malformed(*args):
            calls.append(1)
            return {"unexpected":"unverifiable response"}
        p=make_provider(malformed);rs=requests(p);e=TeacherBatchExecutor(self.db)
        a=run(e,p,rs)
        self.assertEqual([x["state"] for x in a["attempts"]],["UNKNOWN"])
        self.assertEqual(a["totals"]["unknown_reserved"],14)
        b=run(e,p,rs)
        self.assertEqual(len(calls),1)
        self.assertEqual(b["totals"]["attempts"],1)

    def test_cache_tamper(self):
        p=make_provider();e=TeacherBatchExecutor(self.db);run(e,p)
        with closing(sqlite3.connect(self.db)) as c:
            c.execute("UPDATE teacher_attempts SET result_digest=?",(H,));c.commit()
        with self.assertRaises(ValueError):run(e,p)
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="child":child(*sys.argv[2:])
    else:unittest.main()
