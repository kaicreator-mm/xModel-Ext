import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.contracts import canonical
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter

class DatasetFactoryAPI(unittest.TestCase):
    def test_native_http_candidate_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            svc=ApplicationService(root/"state",approved_roots=[root])
            client=TestClient(create_app(svc,allowed_hosts=("testserver",)))
            project=svc.create_project("fixture","translation")["id"]
            other=svc.create_project("other","translation")["id"]
            prefix=f"/api/v1/projects/{project}/dataset-factory"
            path=root/"input.jsonl"
            rows=[dict(id="a",group="a",role="FIT",origin="fixture",direction="zh-my",source="医院",target="original"),
                  dict(id="b",group="b",role="FIT",origin="fixture",direction="zh-my",source="车站",target="original")]
            path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
            body={"path":str(path),"name":"seed","kind":"translation",
                  "expected_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
            self.assertEqual(len(client.get(prefix+"/methods").json()["methods"]),9)
            self.assertEqual(client.post(prefix+"/import",json={**body,"expected_sha256":"a"*64}).status_code,400)
            res=client.post(prefix+"/import",json=body)
            self.assertEqual(res.status_code,200,res.text)
            vid=res.json()["version_id"]
            self.assertEqual(len(client.get(prefix+"/assets").json()),1)
            self.assertNotIn("target",client.get(prefix+"/assets/"+vid+"/export").json()["rows"][0])
            calls=[]
            def send(key,body,timeout):
                calls.append(body)
                return {"model":body["model"],"id":"fixture-"+str(len(calls)),"system_fingerprint":"fixture",
                        "choices":[{"message":{"role":"assistant","content":canonical({"target":"ဆေးရုံ"}).decode()},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}
            provider=DeepSeekAdapter(api_key="fixture-not-real",allow_remote=True,send=send,timeout=1)
            settings={"method":"response_distillation","kind":"translation","brief":"fixture",
                      "direction":"zh-my","count":2,"seed_ids":["a","b"],"row_budget":1,
                      "check_language":False,"limits":{"rows":2,"requests":2,"attempts":2,"input_tokens":2048,
                      "output_tokens":512,"total_reserved_tokens":6000,"wall_seconds":60,"call_seconds":2}}
            payload={"source_version":vid,"settings":settings}
            with patch("xmodel_ext.data.generation.builder.configured_teacher",return_value=(provider,True)):
                bad={**payload,"settings":{**settings,"weights":{"my-zh":1}}}
                self.assertEqual(client.post(prefix+"/plan",json=bad).status_code,400)
                bad={**payload,"settings":{**settings,"limits":{**settings["limits"],"total_reserved_tokens":1}}}
                self.assertEqual(client.post(prefix+"/plan",json=bad).status_code,400)
                preview=client.post(prefix+"/plan",json=payload)
                self.assertEqual(preview.status_code,200,preview.text)
                run={**payload,"request_key":"api-fixture","expected_plan_id":preview.json()["plan_id"],"approved":False}
                self.assertEqual(client.post(prefix+"/run",json=run).status_code,400)
                self.assertEqual(client.post(prefix+"/run",json={**run,"approved":True,"expected_plan_id":"a"*64}).status_code,400)
                self.assertEqual(calls,[])
                res=client.post(prefix+"/run",json={**run,"approved":True})
                self.assertEqual(res.status_code,200,res.text)
                out=res.json()
                self.assertEqual(out["run"]["state"],"COMPLETE")
                rid=out["run"]["id"]
                self.assertEqual(len(calls),2)
                self.assertFalse(out["training_authorized"])
                self.assertEqual(client.get(prefix+"/runs/"+rid).json()["state"],"COMPLETE")
                stage=client.get(prefix+"/runs/"+rid+"/stages/compose")
                self.assertEqual(stage.status_code,200,stage.text)
                self.assertFalse(stage.json()["training_authorized"])
                self.assertEqual(client.get(f"/api/v1/projects/{other}/dataset-factory/runs/{rid}").status_code,404)
                self.assertEqual(len(client.get(prefix+"/experience").json()),1)
                self.assertEqual(client.post(prefix+"/run",json={**run,"approved":True}).json()["candidate"],out["candidate"])
                self.assertEqual(len(calls),2)
                self.assertEqual(client.get(prefix+"/methods",headers={"origin":"https://example.invalid"}).status_code,403)
            # No live request or credential read from real environment.
