import tempfile,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow import ApplicationService

class NativeWorkflowTests(unittest.TestCase):
    def test_actual_full_engineering_recipe(self):
        import torch
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            svc=ApplicationService(Path(d)/"state")
            client=TestClient(create_app(svc),base_url="http://127.0.0.1")
            p=client.post("/api/v1/projects",json={"name":"engineering","domain":"synthetic token mapping"}).json()
            path=f"/api/v1/projects/{p['id']}/engineering-fixture"
            plan=client.post(path+"/plan",json={})
            self.assertEqual(plan.status_code,200,plan.text)
            request={"request_key":"native-e2e","expected_plan_id":plan.json()["plan_id"]}
            response=client.post(path,json=request)
            self.assertEqual(response.status_code,200,response.text)
            run=response.json()
            self.assertEqual(run["state"],"COMPLETE",run)
            self.assertEqual(len(run["stages"]),11)
            self.assertEqual(client.post(path,json=request).json()["id"],run["id"])
            self.assertEqual(client.get(f"/api/v1/runs/{run['id']}").json()["state"],"COMPLETE")
            self.assertFalse(svc.store.busy())
            from xmodel_ext.contracts import loads
            reports={s["stage_id"]:client.get(f"/api/v1/runs/{run['id']}/stages/{s['stage_id']}").json()["result"] for s in run["stages"]}
            self.assertTrue(reports["compare"]["receipt"]["comparable"])
            self.assertTrue(reports["export"]["report"]["finite"])
            for arm in ("reference_sft","teacher_sft"):
                self.assertEqual(reports[arm]["phase1"]["updates"],[1,2])
                self.assertEqual(reports[arm]["phase2"]["updates"],[3,4])
                self.assertEqual(reports[arm]["phase2"]["training_receipt"]["actual_updates"],4)

    def test_actual_second_recipe_composition(self):
        import torch
        from xmodel_ext.contracts import teacher_assisted_lora,loads,canonical
        torch.set_num_threads(1)
        raw=loads(teacher_assisted_lora().canonical_json)
        raw["recipe_id"]="fixture-baseline"
        raw["revision"]="1.2.0"
        raw["stages"]=[dict(raw["stages"][0],id="single_score")]
        raw["inputs"]={k:v for k,v in raw["inputs"].items() if k in {"student","dev","evaluation_protocol"}}
        raw["parameters"]={"max_new_tokens":{"type":"integer","default":3}}
        text=canonical(raw).decode()
        with tempfile.TemporaryDirectory() as d:
            svc=ApplicationService(Path(d)/"state")
            c=TestClient(create_app(svc),base_url="http://127.0.0.1")
            p=c.post("/api/v1/projects",json={"name":"second","domain":"fixture"}).json()
            path=f"/api/v1/projects/{p['id']}/engineering-fixture"
            plan=c.post(path+"/plan",json={"raw":text})
            self.assertEqual(plan.status_code,200,plan.text)
            run=c.post(path,json={"raw":text,"request_key":"second","expected_plan_id":plan.json()["plan_id"]}).json()
            self.assertEqual(run["state"],"COMPLETE",run)
            self.assertEqual([s["stage_id"] for s in run["stages"]],["single_score"])
