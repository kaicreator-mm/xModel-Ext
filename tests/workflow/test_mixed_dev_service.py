"""Controlled mixed DEV orchestration regression, not native inference qualification."""
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
import hashlib,json,os
from xmodel_ext.contracts import DatasetManifest, ModelRef
from xmodel_ext.workflow.state import StateStore
from xmodel_ext.workflow import local_dev
from xmodel_ext.models.selection import local_evaluation as ev

class MixedServiceTests(TestCase):
    def test_mixed_service(self):
        with TemporaryDirectory() as d, ExitStack() as stack:
            root=Path(d);student=root/"student";student.mkdir()
            dev=root/"dev.jsonl";dev.write_text("synthetic fixture")
            store=StateStore(root/"state.sqlite3")
            pid=store.create_project("mixed","diagnostic")["id"]
            svc=SimpleNamespace(root=root,store=store,asset=lambda p:Path(p).resolve(strict=True),_check_native_runtime=lambda:None)
            rows=[dict(id="zh",group="g",direction="zh-my",source="one",target="two"),dict(id="my",group="g",direction="my-zh",source="two",target="one")]
            view=SimpleNamespace(rows=rows,manifest=DatasetManifest("a"*64,"DEV_SELECTION","DEV_SELECTION_EVAL_ONLY","engineering_fixture"),source_digest="b"*64)
            model=ModelRef("student","c"*64,"d"*64,"student")
            calls=[]
            class Student:
                identity=model
                route_digest="e"*64
                def generate(self,req):
                    calls.append("student")
                    return dict(id=req.row_id,status="COMPLETE",text="fixture",generated_tokens=1)
            @contextmanager
            def loaded(*a,**kw):yield Student()
            def score(manifest,rows,src,protocol,subject,outputs,**kw):
                return SimpleNamespace(receipt=protocol,report={"directions":{d:dict(n=1,groups=1,strict_chrfpp=0.,completion_rate=1.,severe_rate=None) for d in ("zh-my","my-zh")}})
            def send(key,body,timeout):
                self.assertEqual(key,"controlled-only")
                self.assertEqual(body["model"],"deepseek-flash")
                calls.append("provider")
                return dict(id="controlled-response",model="deepseek-flash",choices=[dict(finish_reason="stop",message=dict(role="assistant",content="fixture"))],usage=dict(prompt_tokens=8,completion_tokens=1,total_tokens=9))
            for module in (local_dev,ev):
                stack.enter_context(patch.object(module,"load_exposed_dev",return_value=view))
                stack.enter_context(patch.object(module,"preflight",return_value=dict(state="READY_FOR_EXPLICIT_NATIVE_PROBE",registry_digest="f"*64)))
            stack.enter_context(patch.object(ev,"seal_local",return_value=dict(model=asdict(model),seal_digest="1"*64)))
            stack.enter_context(patch.object(ev,"loaded_cpu",side_effect=loaded))
            stack.enter_context(patch.object(ev,"score",side_effect=score))
            stack.enter_context(patch("xmodel_ext.data.generation.deepseek._send",side_effect=send))
            args=(svc,pid,"provider:deepseek-flash",str(student),str(dev),4)
            with patch.dict(os.environ,{"XMODEL_EXT_ALLOW_REMOTE":"0","DEEPSEEK_API_KEY":""}):
                self.assertEqual(local_dev.prepare_local_dev(*args)["state"],"HOLD")
            with patch.dict(os.environ,{"XMODEL_EXT_ALLOW_REMOTE":"1","DEEPSEEK_API_KEY":"controlled-only"}):
                plan=local_dev.prepare_local_dev(*args)
                self.assertEqual(plan["state"],"READY")
                self.assertEqual(plan["teacher"]["live_request"],"NOT_RUN")
                self.assertNotIn("controlled-only",json.dumps(plan))
                for digest,approved in ((plan["plan_id"],False),("0"*64,True)):
                    with self.assertRaises(ValueError):local_dev.execute_local_dev(*args,digest,"key",approved)
                self.assertEqual(calls,[])
                run=local_dev.execute_local_dev(*args,plan["plan_id"],"key",True)
                self.assertEqual(run["state"],"COMPLETE",run)
                self.assertEqual(calls,["student","student","provider","provider"])
                receipt=run["stages"][0]["receipt"]
                raw=(root/"runs"/run["id"]/receipt["path"]).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(),receipt["sha256"])
                result=json.loads(raw)
                self.assertFalse(result["selection_authorized"])
                self.assertFalse(result["training_authorized"])
                self.assertEqual(result["models"]["teacher"]["model_id"],"deepseek-flash")
                self.assertEqual(result["scores"]["teacher"]["outputs"][0]["response_id"],"controlled-response")
                self.assertEqual(local_dev.execute_local_dev(*args,plan["plan_id"],"key",True)["id"],run["id"])
                self.assertEqual(len(calls),4)
                self.assertFalse(store.busy())
                dev.write_text("changed")
                with self.assertRaises(ValueError):local_dev.execute_local_dev(*args,plan["plan_id"],"other",True)
                self.assertEqual(len(calls),4)

    def test_invalid_config(self):
        for key in ("","x"+chr(10)+"y","x"+chr(13)+"y"):
            with patch.dict(os.environ,{"XMODEL_EXT_ALLOW_REMOTE":"1","DEEPSEEK_API_KEY":key}):
                self.assertFalse(local_dev._provider_teacher("provider:deepseek-flash")[1])
        with self.assertRaises(ValueError):local_dev._provider_teacher("provider:other")

if __name__=="__main__":main()
