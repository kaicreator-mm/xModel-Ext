"""Service contracts and actual native selection, separate from browser qualification."""
import tempfile,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow import ApplicationService
from xmodel_ext.contracts import digest

H="a"*64
T="b"*64
S="c"*64

class SelectionStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"state";self.svc=ApplicationService(self.root)
        self.c=TestClient(create_app(self.svc),base_url="http://127.0.0.1")
        self.p=self.svc.create_project("fixture","engineering")["id"]
        self.other=self.svc.create_project("other","engineering")["id"]
        self.report={"namespace":"engineering_fixture","state":"PAIR_CONFIRMATION_REQUIRED",
            "pairs":[{"teacher":T,"student":S,"state":"CANDIDATE","selection":{
             "namespace":"engineering_fixture","teacher_digest":T,"student_digest":S,
             "protocol_digest":H,"route_digest":H,"dev_manifest_digest":H}}]}
        self.report["assessment_digest"]=digest(self.report)
        self.svc.store.save_selection_assessment(self.p,self.report)
        self.body={"assessment_digest":self.report["assessment_digest"],"teacher_id":T,"student_id":S,"approved":True}
    def confirm(self,p=None,**kw):
        return self.c.post(f"/api/v1/projects/{p or self.p}/selection/confirm",json={**self.body,**kw})
    def test_explicit_persistent_project_bound_selection(self):
        self.assertEqual(self.confirm(approved=False).status_code,400)
        self.assertEqual(self.confirm(p=self.other).status_code,404)
        self.assertEqual(self.confirm(teacher_id=H).status_code,400)
        r=self.confirm();self.assertEqual(r.status_code,200,r.text)
        value=r.json();self.assertFalse(value["application_runnable"])
        self.assertEqual(self.confirm().json(),value)
        reopened=ApplicationService(self.root)
        self.assertEqual(reopened.store.confirmed_selection(self.p,value["selection_id"]).teacher_digest,T)
        with self.assertRaises(KeyError):reopened.store.confirmed_selection(self.other,value["selection_id"])
    def test_tampered_assessment_rejected(self):
        with self.svc.store._tx() as db:
            db.execute("UPDATE selection_assessments SET report_json=? WHERE project_id=?",("{}",self.p))
        # Direct storage reads must not return an eligible choice from a damaged record.
        with self.assertRaises((KeyError,ValueError)):
            self.svc.store.selection_assessment(self.p,self.report["assessment_digest"])

class NativeSelectionTests(unittest.TestCase):
    def test_actual_native_selection_and_selected_recipe(self):
        import torch
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            svc=ApplicationService(Path(d)/"state")
            c=TestClient(create_app(svc),base_url="http://127.0.0.1")
            p=svc.create_project("native","fixture")["id"]
            path=f"/api/v1/projects/{p}"
            response=c.post(path+"/selection/evaluate",json={"max_new_tokens":4})
            self.assertEqual(response.status_code,200,response.text)
            a=response.json()
            self.assertEqual(a["state"],"PAIR_CONFIRMATION_REQUIRED",a)
            self.assertEqual(len(a["evidence"]),2)
            pair=next(x for x in a["pairs"] if x["state"]=="CANDIDATE")
            body={"assessment_digest":a["assessment_digest"],"teacher_id":pair["teacher"],"student_id":pair["student"]}
            self.assertEqual(c.post(path+"/selection/confirm",json=body).status_code,400)
            confirmed=c.post(path+"/selection/confirm",json={**body,"approved":True})
            self.assertEqual(confirmed.status_code,200,confirmed.text)
            sid=confirmed.json()["selection_id"]
            binding={"selection_id":sid,"overrides":{"rank":2,"max_steps":4,"max_new_tokens":4}}
            plan=c.post(path+"/engineering-fixture/plan",json=binding)
            self.assertEqual(plan.status_code,200,plan.text)
            self.assertEqual(plan.json()["selection_id"],sid)
            changed=c.post(path+"/engineering-fixture/plan",json={**binding,"overrides":{"max_new_tokens":3}})
            self.assertEqual(changed.status_code,400,changed.text)
            result=c.post(path+"/engineering-fixture",json={**binding,"expected_plan_id":plan.json()["plan_id"],"request_key":"selection-native"})
            self.assertEqual(result.status_code,200,result.text)
            run=result.json()
            self.assertEqual(run["state"],"COMPLETE",run)
            self.assertEqual(len(run["stages"]),11)
            self.assertTrue(c.get(f"/api/v1/runs/{run['id']}/stages/compare").json()["result"]["receipt"]["comparable"])
            self.assertFalse(svc.store.busy())
