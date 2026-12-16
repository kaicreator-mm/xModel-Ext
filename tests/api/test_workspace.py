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

    def test_local_cpu_preflight_actual_metadata(self):
        from unittest.mock import patch
        import numpy as np
        from safetensors.numpy import save_file
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        p=self.project();root=self.assets/"local";root.mkdir()
        (root/"config.json").write_text(json.dumps({"model_type":"gpt2","architectures":["GPT2LMHeadModel"]}))
        Tokenizer(WordLevel({"[UNK]":0,"hello":1},unk_token="[UNK]")).save(str(root/"tokenizer.json"))
        save_file({"w":np.ones((2,4),dtype=np.float32)},str(root/"model.safetensors"))
        url=f"/api/v1/projects/{p}/models/preflight"
        with patch("xmodel_ext.models.selection.local_runtime.available_cpu_bytes",return_value=2**30):
            r=self.client.post(url,json={"path":str(root),"role":"student"})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["state"],"READY_FOR_EXPLICIT_NATIVE_PROBE")
        self.assertFalse(r.json()["runnable"])
        self.assertEqual(r.json()["native_load"],"NOT_RUN")
        self.assertEqual(self.client.post(url,json={"path":str(self.root),"role":"student"}).status_code,400)
        self.assertEqual(self.client.post(url,json={"path":str(root),"role":"student","available_bytes":2**40}).status_code,422)

    def test_fit_search_api(self):
        p=self.project();f=self.assets/"fit.jsonl"
        row=dict(id="1",group="g",role="FIT",direction="zh-my",source="医院",target="ဆေးရုံ",origin="synthetic_fixture")
        f.write_text(json.dumps(row)+"\n",encoding="utf-8")
        url=f"/api/v1/projects/{p}/data/search"
        body=dict(path=str(f),query="医院",direction="zh-my")
        r=self.client.post(url,json=body)
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["results"][0]["id"],"1")
        self.assertFalse(r.json()["training_authorized"])
        row["role"]="RETENTION";f.write_text(json.dumps(row)+"\n")
        self.assertEqual(self.client.post(url,json=body).status_code,400)
        self.assertEqual(self.client.post(url,json={**body,"path":str(self.root)}).status_code,400)
