import hashlib,json,tempfile,unittest
from pathlib import Path
from xmodel_ext.models.selection.local_evaluation import load_exposed_dev,compare_local_dev,render
from xmodel_ext.models.selection.local_runtime import preflight

def write_dev(root,role="DEV_SELECTION"):
    p=root/"dev.jsonl"
    rows=[]
    for d,s,t in [("zh-my","hello","world"),("my-zh","world","hello")]:
        rows.append(dict(id=d,group="pair",role=role,direction=d,source=s,target=t,
                         origin="original_synthetic_candidate",exposure="EXPOSED_CANDIDATE",qualification="PREPARATION_ONLY"))
    p.write_text("".join(json.dumps(r)+"\n" for r in rows))
    return p,hashlib.sha256(p.read_bytes()).hexdigest()

class LocalDevContractTests(unittest.TestCase):
    def test_dev_only_and_file_digest(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            p,h=write_dev(root)
            v=load_exposed_dev(p,expected_file_sha256=h)
            self.assertEqual(len(v.rows),2)
            self.assertIn("Chinese text into Burmese",render(v.rows[0]))
            self.assertIn("Burmese text into Chinese",render(v.rows[1]))
            with self.assertRaises(ValueError):load_exposed_dev(p,expected_file_sha256="a"*64)
            p,h=write_dev(root,"FIT")
            with self.assertRaises(ValueError):load_exposed_dev(p,expected_file_sha256=h)
    def test_unknown_provenance_and_missing_reverse(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,h=write_dev(root)
            rows=[json.loads(x) for x in p.read_text().splitlines()]
            for changed in ([{**rows[0],"exposure":"UNKNOWN"},rows[1]],rows[:1]):
                p.write_text("".join(json.dumps(r)+"\n" for r in changed))
                with self.assertRaises(ValueError):load_exposed_dev(p,expected_file_sha256=hashlib.sha256(p.read_bytes()).hexdigest())

class NativeLocalDevTests(unittest.TestCase):
    def test_actual_two_local_models_diagnostic(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,h=write_dev(root)
            paths=[]
            for role,word in (("teacher",4),("student",3)):
                folder=root/role;folder.mkdir()
                raw=Tokenizer(WordLevel({"[UNK]":0,"[PAD]":1,"[EOS]":2,"hello":3,"world":4,":":5},unk_token="[UNK]"))
                raw.pre_tokenizer=Whitespace()
                tok=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]")
                model=GPT2LMHeadModel(GPT2Config(vocab_size=6,n_positions=128,n_embd=16,n_layer=1,n_head=2,
                         bos_token_id=2,eos_token_id=2,pad_token_id=1,tie_word_embeddings=False)).cpu()
                with torch.no_grad():
                    for param in model.parameters():param.zero_()
                    model.transformer.ln_f.weight.fill_(1)
                    for i in range(6):model.transformer.wte.weight[i,i]=1
                    model.lm_head.weight[word,5]=5
                    model.lm_head.weight[2,word]=5
                model.save_pretrained(folder,safe_serialization=True);tok.save_pretrained(folder)
                del model,tok
                paths.append(folder)
            t,s=paths
            r=compare_local_dev(t,s,p,teacher_registry_digest=preflight(t,"teacher")["registry_digest"],
                student_registry_digest=preflight(s,"student")["registry_digest"],expected_file_sha256=h,max_new_tokens=4)
            self.assertEqual(r["state"],"DIAGNOSTIC_COMPLETE")
            self.assertFalse(r["selection_authorized"]);self.assertFalse(r["training_authorized"])
            self.assertEqual(set(r["directions"]),{"zh-my","my-zh"})
            self.assertEqual(len(r["scores"]["teacher"]["outputs"]),2)
            self.assertTrue(all(x["status"]=="COMPLETE" for role in ("teacher","student") for x in r["scores"][role]["outputs"]),r)
            self.assertIsNone(r["directions"]["zh-my"]["teacher_severe_rate"])
            self.assertNotEqual(r["models"]["teacher"]["content_digest"],r["models"]["student"]["content_digest"])

            # Actual API route, explicit start, durable stage and repeat request.
            from fastapi.testclient import TestClient
            from xmodel_ext.workflow import ApplicationService
            from xmodel_ext.api import create_app
            svc=ApplicationService(root/"state",approved_roots=[root])
            project=svc.create_project("local models","synthetic diagnostic")["id"]
            client=TestClient(create_app(svc),base_url="http://127.0.0.1")
            url=f"/api/v1/projects/{project}/local-dev"
            body={"teacher":str(t),"student":str(s),"dev":str(p),"max_new_tokens":4}
            q=client.post(url+"/plan",json=body);self.assertEqual(q.status_code,200,q.text)
            prepared=q.json();self.assertEqual(prepared["state"],"READY")
            self.assertFalse(prepared["selection_authorized"])
            runbody={**body,"expected_plan_id":prepared["plan_id"],"request_key":"local-native-test","approved":True}
            self.assertEqual(client.post(url+"/run",json={**runbody,"approved":False}).status_code,400)
            self.assertEqual(client.post(url+"/run",json={**runbody,"expected_plan_id":"a"*64}).status_code,400)
            q=client.post(url+"/run",json=runbody);self.assertEqual(q.status_code,200,q.text)
            run=q.json();self.assertEqual(run["state"],"COMPLETE",run)
            self.assertEqual(len(run["stages"]),1)
            artifact=client.get(f"/api/v1/runs/{run['id']}/stages/local_dev_diagnostic")
            self.assertEqual(artifact.status_code,200,artifact.text)
            actual=artifact.json()["result"]
            self.assertEqual(actual["state"],"DIAGNOSTIC_COMPLETE")
            self.assertFalse(actual["application_qualified"])
            self.assertEqual(actual["models"],r["models"])
            self.assertEqual(client.post(url+"/run",json=runbody).json()["id"],run["id"])
            self.assertFalse(svc.store.busy())

            # Hosted teacher uses the same durable diagnostic route; controlled
            # response is not live-provider or application qualification.
            import os
            from unittest.mock import patch
            remote={**body,"teacher":"provider:deepseek-flash"}
            with patch.dict(os.environ,{"XMODEL_EXT_ALLOW_REMOTE":"0","DEEPSEEK_API_KEY":""}):
                held=client.post(url+"/plan",json=remote)
                self.assertEqual(held.status_code,200,held.text)
                self.assertEqual(held.json()["state"],"HOLD")
            response={"id":"controlled-response","model":"deepseek-flash",
                      "choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"world"}}],
                      "usage":{"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}}
            with patch.dict(os.environ,{"XMODEL_EXT_ALLOW_REMOTE":"1","DEEPSEEK_API_KEY":"controlled-test-only"}),patch(
                    "xmodel_ext.data.generation.deepseek._send",return_value=response) as send:
                q=client.post(url+"/plan",json=remote)
                self.assertEqual(q.status_code,200,q.text)
                mixed=q.json()
                self.assertEqual(mixed["state"],"READY")
                self.assertEqual(mixed["teacher"]["live_request"],"NOT_RUN")
                send.assert_not_called()
                self.assertNotIn("controlled-test-only",q.text)
                runbody={**remote,"expected_plan_id":mixed["plan_id"],"request_key":"mixed-native-test","approved":True}
                self.assertEqual(client.post(url+"/run",json={**runbody,"approved":False}).status_code,400)
                send.assert_not_called()
                q=client.post(url+"/run",json=runbody)
                self.assertEqual(q.status_code,200,q.text)
                run=q.json()
                self.assertEqual(run["state"],"COMPLETE",run)
                self.assertEqual(send.call_count,2)
                artifact=client.get(f"/api/v1/runs/{run['id']}/stages/local_dev_diagnostic")
                self.assertEqual(artifact.status_code,200,artifact.text)
                actual=artifact.json()["result"]
                self.assertEqual(actual["models"]["teacher"]["model_id"],"deepseek-flash")
                self.assertFalse(actual["application_qualified"])
                self.assertFalse(actual["training_authorized"])
                self.assertEqual(actual["scores"]["teacher"]["outputs"][0]["response_id"],"controlled-response")
                self.assertEqual(client.post(url+"/run",json=runbody).json()["id"],run["id"])
                self.assertEqual(send.call_count,2)
                self.assertFalse(svc.store.busy())
