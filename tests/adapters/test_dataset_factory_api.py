import hashlib,json,tempfile,time,unittest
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
            calls=[];invalid={"value":False};cancel={"value":False}
            def send(key,body,timeout):
                calls.append(body)
                if cancel["value"]:
                    with svc.store._db() as db:
                        rid=db.execute("SELECT id FROM runs WHERE request_key='api-background-cancel'").fetchone()[0]
                    svc.store.request_cancel(rid);cancel["value"]=False
                content="not json" if invalid["value"] else canonical({"target":"ဆေးရုံ"}).decode()
                return {"model":body["model"],"id":"fixture-"+str(len(calls)),"system_fingerprint":"fixture",
                        "choices":[{"message":{"role":"assistant","content":content},"finish_reason":"stop"}],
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
                status=client.get(prefix+"/runs/"+rid).json()
                self.assertEqual(status["state"],"COMPLETE")
                self.assertEqual(status["progress"],{"completed":4,"total":4,"next":None})
                self.assertEqual(len(status["operations"]),4)
                self.assertIsNotNone(status["matched_control"])
                self.assertFalse(status["retry_available"])
                stage=client.get(prefix+"/runs/"+rid+"/stages/compose")
                self.assertEqual(stage.status_code,200,stage.text)
                self.assertFalse(stage.json()["training_authorized"])
                self.assertEqual(client.get(f"/api/v1/projects/{other}/dataset-factory/runs/{rid}").status_code,404)
                self.assertEqual(len(client.get(prefix+"/experience").json()),1)
                self.assertEqual(client.post(prefix+"/run",json={**run,"approved":True}).json()["candidate"],out["candidate"])
                self.assertEqual(client.post(prefix+"/run",json={**run,"approved":True,"retry":True}).status_code,400)
                self.assertEqual(len(calls),2)
                failure_settings={**settings,"limits":{**settings["limits"],"attempts":4,"total_reserved_tokens":12000}}
                failure_payload={"source_version":vid,"settings":failure_settings}
                failure_preview=client.post(prefix+"/plan",json=failure_payload).json()
                failure_run={**failure_payload,"request_key":"api-failure","expected_plan_id":failure_preview["plan_id"],"approved":True}
                invalid["value"]=True
                failed=client.post(prefix+"/run",json=failure_run)
                self.assertEqual(failed.status_code,400,failed.text)
                failed_id=failed.json()["run_id"]
                failed_status=client.get(prefix+"/runs/"+failed_id).json()
                self.assertEqual(failed_status["state"],"FAILED")
                self.assertTrue(failed_status["retry_available"])
                self.assertEqual(failed_status["progress"]["completed"],0)
                failed_stage=client.get(prefix+"/runs/"+failed_id+"/stages/generate")
                self.assertEqual(failed_stage.status_code,200,failed_stage.text)
                self.assertEqual(failed_stage.json()["state"],"FAILED")
                self.assertEqual(len(failed_stage.json()["evidence"]["retry_request_ids"]),2)
                invalid["value"]=False
                recovered=client.post(prefix+"/run",json={**failure_run,"retry":True})
                self.assertEqual(recovered.status_code,200,recovered.text)
                self.assertEqual(recovered.json()["run"]["state"],"COMPLETE")
                self.assertEqual(len(calls),6)
                background=client.post(prefix+"/run",json={**run,"request_key":"api-background","approved":True,"background":True})
                self.assertEqual(background.status_code,200,background.text)
                self.assertTrue(background.json()["background"])
                background_id=background.json()["run"]["id"]
                for _ in range(100):
                    background_status=client.get(prefix+"/runs/"+background_id).json()
                    if background_status["state"]=="COMPLETE":break
                    time.sleep(.02)
                self.assertEqual(background_status["state"],"COMPLETE")
                self.assertEqual(background_status["progress"]["completed"],4)
                self.assertEqual(len(calls),8)
                cancel["value"]=True
                cancelled=client.post(prefix+"/run",json={**run,"request_key":"api-background-cancel","approved":True,"background":True})
                self.assertEqual(cancelled.status_code,200,cancelled.text)
                cancelled_id=cancelled.json()["run"]["id"]
                for _ in range(100):
                    cancelled_status=client.get(prefix+"/runs/"+cancelled_id).json()
                    if cancelled_status["state"]=="CANCELLED":break
                    time.sleep(.02)
                self.assertEqual(cancelled_status["state"],"CANCELLED")
                self.assertTrue(cancelled_status["retry_available"])
                self.assertEqual(len(calls),10)
                self.assertEqual(client.get(prefix+"/methods",headers={"origin":"https://example.invalid"}).status_code,403)
            # No live request or credential read from real environment.
