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
            response=client.post(path,json={"request_key":"native-e2e"})
            self.assertEqual(response.status_code,200,response.text)
            run=response.json()
            self.assertEqual(run["state"],"COMPLETE",run)
            self.assertEqual(len(run["stages"]),11)
            self.assertEqual(client.post(path,json={"request_key":"native-e2e"}).json()["id"],run["id"])
            self.assertEqual(client.get(f"/api/v1/runs/{run['id']}").json()["state"],"COMPLETE")
            self.assertFalse(svc.store.busy())
            from xmodel_ext.contracts import loads
            reports={s["stage_id"]:loads((svc.root/"runs"/run["id"]/s["receipt"]["path"]).read_text()) for s in run["stages"]}
            self.assertTrue(reports["compare"]["receipt"]["comparable"])
            self.assertTrue(reports["export"]["report"]["finite"])
            for arm in ("reference_sft","teacher_sft"):
                self.assertEqual(reports[arm]["phase1"]["updates"],[1,2])
                self.assertEqual(reports[arm]["phase2"]["updates"],[3,4])
                self.assertEqual(reports[arm]["phase2"]["training_receipt"]["actual_updates"],4)
