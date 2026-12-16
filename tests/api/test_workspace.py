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

    def test_dataset_builder_no_model_runtime(self):
        from unittest.mock import patch
        from xmodel_ext.data.generation.deepseek import DeepSeekAdapter
        p=self.project();calls=[]
        def send(key,body,timeout):
            calls.append(body)
            return {"id":"test-response","model":"deepseek-flash","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":json.dumps([{"source":"医院","target":"ဆေးရုံ"}])}}]}
        teacher=DeepSeekAdapter(api_key="controlled-only",allow_remote=True,send=send)
        base=f"/api/v1/projects/{p}/dataset-builder"
        payload=dict(domain="travel",brief="synthetic translation",schema_type="translation",direction="zh-my",count=1,batch_size=1,max_tokens=512)
        with patch("xmodel_ext.data.generation.builder.configured_teacher",return_value=(teacher,True)):
            plan=self.client.post(base+"/plan",json=payload)
            self.assertEqual(plan.status_code,200,plan.text)
            pid=plan.json()["plan_id"];self.assertEqual(calls,[])
            self.assertEqual(self.client.post(base+"/"+pid+"/advance",json={"index":0,"approved":False}).status_code,400)
            result=self.client.post(base+"/"+pid+"/advance",json={"index":0,"approved":True})
            self.assertEqual(result.status_code,200,result.text)
            self.assertEqual(result.json()["accepted"],1)
            self.assertEqual(self.client.get(base+"/"+pid).json()["accepted"],1)
            self.assertEqual(self.client.get(base+"/"+pid+"/export").json()["rows"],1)
            self.client.post(base+"/"+pid+"/advance",json={"index":0,"approved":True})
            self.assertEqual(len(calls),1)

    def test_quality_actual_http_and_save(self):
        p=self.project();f=self.assets/"quality.jsonl"
        rows=[dict(id=str(i),group=str(i),role="FIT",origin="fixture",direction="zh-my",source="医院",target="ဆေးရုံ") for i in range(2)]
        f.write_text("".join(json.dumps(r)+"\n" for r in rows))
        base=f"/api/v1/projects/{p}/data/"
        body=dict(path=str(f),schema_type="translation")
        r=self.client.post(base+"quality",json=body)
        self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()["accepted"],1)
        report=r.json()["report_id"]
        s=self.client.post(base+"quality-save",json={**body,"expected_report":report})
        self.assertEqual(s.status_code,200,s.text);self.assertEqual(s.json()["state"],"CANDIDATE_SAVED")
        path=s.json()["candidate_path"]
        self.assertEqual(self.client.post(base+"quality",json={"path":path,"schema_type":"translation"}).json()["accepted"],1)
        rows[1]["target"]="ဆေးခန်း";f.write_text("".join(json.dumps(r)+"\n" for r in rows))
        self.assertEqual(self.client.post(base+"quality-save",json={**body,"expected_report":report}).status_code,400)
        self.assertEqual(self.client.post(base+"quality",json=body).json()["review"],2)
        repair={**body,"repairs":[{"row":0,"changes":{"target":"ဆေးခန်း"}}]}
        self.assertEqual(self.client.post(base+"quality",json=repair).status_code,400)
        self.assertEqual(self.client.post(base+"quality",json={**repair,"expected_source":r.json()["source_sha256"]}).status_code,400)
        current=self.client.post(base+"quality",json=body).json()
        repaired=self.client.post(base+"quality",json={**repair,"expected_source":current["source_sha256"]})
        self.assertEqual(repaired.status_code,200,repaired.text)
        self.assertEqual(repaired.json()["accepted"],1)

    def test_iteration_actual_http(self):
        from unittest.mock import patch
        from xmodel_ext.data.generation.deepseek import DeepSeekAdapter
        p=self.project();calls=[]
        def send(key,body,timeout):
            calls.append(body)
            return {"id":"fixture","model":"deepseek-flash","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":json.dumps([{"source":"医院","target":"ဆေးရုံ"}])}}]}
        a=DeepSeekAdapter(api_key="controlled",allow_remote=True,send=send)
        base=f"/api/v1/projects/{p}/dataset-builder"
        payload=dict(domain="travel",brief="synthetic",schema_type="translation",recipe_ref="sft",strata=[dict(id="core",description="common",direction="zh-my",target_groups=1)],budget=1,batch_size=1,max_tokens=512)
        with patch("xmodel_ext.data.generation.builder.configured_teacher",return_value=(a,True)):
            r=self.client.post(base+"/demand",json=payload);self.assertEqual(r.status_code,200,r.text)
            path=base+"/"+r.json()["plan_id"]
            self.assertEqual(self.client.post(path+"/feedback",json={}).status_code,400)
            self.assertEqual(self.client.post(path+"/advance",json={"index":0,"approved":True}).status_code,200)
            review=self.client.post(path+"/feedback",json={})
            self.assertEqual(review.status_code,200,review.text);self.assertEqual(review.json()["state"],"TARGET_MET")
            result=self.client.post(path+"/refill",json={"expected_feedback":review.json()["feedback_id"]})
            self.assertEqual(result.status_code,200,result.text);self.assertEqual(result.json()["effective_rows"],1)
            recovered=self.client.post(path+"/feedback",json={})
            self.assertEqual(recovered.status_code,200,recovered.text)
            self.assertEqual(recovered.json(),result.json())
            self.assertEqual(len(calls),1)

    def test_dataset_registry_actual_http(self):
        p=self.project();f=self.assets/"registry.jsonl"
        row=dict(id="1",group="g",role="FIT",origin="fixture",direction="zh-my",source="医院",target="ဆေးရုံ")
        f.write_text(json.dumps(row)+"\n")
        base=f"/api/v1/projects/{p}/datasets"
        r=self.client.post(base+"/register",json={"name":"travel","schema_type":"translation","path":str(f)})
        self.assertEqual(r.status_code,200,r.text);v=r.json()["version_id"]
        self.assertEqual(len(self.client.get(base).json()["versions"]),1)
        self.assertEqual(self.client.get(base+"/"+v).json()["preview"],[row])
        c=self.client.get(base+"/"+v+"/export?view=calibration")
        self.assertEqual(c.status_code,200,c.text);self.assertNotIn("target",json.loads(c.json()["jsonl"]))
        self.assertFalse(c.json()["training_authorized"])
        row2={**row,"id":"2","group":"g2","source":"车站","target":"ဘူတာ"}
        f.write_text(json.dumps(row2)+"\n")
        w=self.client.post(base+"/register",json={"name":"travel","schema_type":"translation","path":str(f),"parents":[v]})
        self.assertEqual(w.status_code,200,w.text);wid=w.json()["version_id"]
        delta=self.client.post(base+"/diff",json={"left":v,"right":wid});self.assertEqual(delta.json()["counts"],{"added":1,"removed":1,"changed":0,"unchanged":0})
        merged=self.client.post(base+"/merge",json={"left":v,"right":wid});self.assertEqual(merged.status_code,200,merged.text)
        self.assertEqual(merged.json()["summary"]["rows"],2)
        self.assertEqual(merged.json()["parents"],[v,wid])
        row["role"]="RETENTION";f.write_text(json.dumps(row)+"\n")
        self.assertEqual(self.client.post(base+"/register",json={"name":"travel","schema_type":"translation","path":str(f)}).status_code,400)

    def test_method_pool_actual_http(self):
        p=self.project()
        base=f"/api/v1/projects/{p}/studio"
        catalog=self.client.get(base+"/methods")
        self.assertEqual(catalog.status_code,200,catalog.text)
        self.assertEqual(len(catalog.json()["methods"]),46)
        self.assertFalse(catalog.json()["runnable"])
        body=dict(method_id="logits_kd",teacher="deepseek-flash",teacher_outputs=["logits"],architecture="dense",data_purposes=["supervision"],device="v100")
        r=self.client.post(base+"/method-preflight",json=body)
        self.assertEqual(r.status_code,200,r.text)
        self.assertIn("HOSTED_ROUTE_DOES_NOT_EXPOSE_REQUIRED_OUTPUT",r.json()["reasons"])
        self.assertFalse(r.json()["runnable"])
        body.update(teacher="local",parameters={"temperature":2.0})
        r=self.client.post(base+"/method-preflight",json=body)
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["state"],"CANDIDATE_METADATA_ONLY")
        self.assertFalse(r.json()["training_authorized"])
        body["parameters"]={"temperature":0}
        self.assertEqual(self.client.post(base+"/method-preflight",json=body).status_code,400)
