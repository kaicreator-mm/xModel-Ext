import json,tempfile,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from xmodel_ext.workflow import ApplicationService
from xmodel_ext.api import create_app

class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.assets=self.root/"assets";self.assets.mkdir()
        self.service=ApplicationService(self.root/"state",approved_roots=[self.assets])
        self.client=TestClient(create_app(self.service),base_url="http://127.0.0.1")
    def project(self):
        r=self.client.post("/api/v1/projects",json={"name":"test","domain":"translation"})
        self.assertEqual(r.status_code,201);return r.json()["id"]
    def test_workspace_persistence_and_actual_recipe(self):
        self.assertEqual(self.client.get("/api/v1/workspace").json()["projects"],[])
        p=self.project()
        reopened=ApplicationService(self.root/"state",approved_roots=[self.assets])
        self.assertEqual(reopened.workspace()["projects"][0]["id"],p)
        r=self.client.get("/api/v1/recipes/default").json()
        self.assertEqual(len(r["order"]),11);self.assertFalse(r["runnable"])
        q=self.client.post("/api/v1/recipes/validate",json={"revision":"1.2.0","overrides":{"rank":4}})
        self.assertEqual(q.status_code,200);self.assertNotEqual(q.json()["identity"],r["identity"])
    def test_actual_native_data_preview_and_model_scan(self):
        p=self.project();f=self.assets/"data.jsonl"
        f.write_text(json.dumps(dict(id="1",group="g",role="FIT",direction="zh-my",source="甲",target="က",origin="synthetic_fixture"))+"\n")
        r=self.client.post(f"/api/v1/projects/{p}/data/preview",json={"path":str(f)})
        self.assertEqual(r.status_code,200);self.assertEqual(r.json()["preview"]["total"],1)
        self.assertEqual(r.json()["data_admission"],"UNKNOWN")
        r=self.client.post(f"/api/v1/projects/{p}/models/scan",json={"path":str(self.assets)})
        self.assertEqual(r.status_code,200);self.assertEqual(r.json()["records"],[])
    def test_host_origin_path_and_unknown_project(self):
        p=self.project()
        self.assertEqual(self.client.get("/api/v1/workspace",headers={"host":"evil.invalid"}).status_code,403)
        self.assertEqual(self.client.post("/api/v1/projects",json={"name":"x","domain":"x"},headers={"origin":"http://evil.invalid"}).status_code,403)
        self.assertEqual(self.client.post("/api/v1/projects",data={"name":"x","domain":"x"}).status_code,415)
        self.assertEqual(self.client.post(f"/api/v1/projects/{p}/models/scan",json={"path":str(self.root)}).status_code,400)
        self.assertEqual(self.client.post("/api/v1/projects/unknown/models/scan",json={"path":str(self.assets)}).status_code,404)
