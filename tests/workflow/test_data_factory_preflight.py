import json,tempfile,unittest
from pathlib import Path
from dataclasses import replace,asdict
from xmodel_ext.contracts import canonical,loads,RecipeDefinition
from xmodel_ext.contracts.data_factory import DataFactoryConfig
from xmodel_ext.data.processing import import_rows
from xmodel_ext.data.registry import DatasetRegistry
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter,VERSION
from xmodel_ext.teacher import TeacherSpec
from xmodel_ext.teacher.batch import TeacherBatchExecutor,BatchLimits
from xmodel_ext.workflow.state import StateStore
from xmodel_ext.workflow.data_factory import factory_recipe,ref_for,preflight_run,CAPS
H="a"*64
NS="engineering_fixture"
class FactoryPreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name)
        self.store=StateStore(root/"state.sqlite")
        self.project=self.store.create_project("fixture","translation")["id"]
        self.reg=DatasetRegistry(self.store.path,root/"assets")
        self.executor=TeacherBatchExecutor(self.store.path)
        source=import_rows(self.project,NS,"translation","FIT",H,[
            dict(id="a",group="a",role="FIT",origin="fixture",direction="zh-my",source="医院",target="original1"),
            dict(id="b",group="b",role="FIT",origin="fixture",direction="zh-my",source="车站",target="original2")])
        manifest=self.reg.publish_typed(self.project,source,name="seed",provenance={"kind":"IMPORT"})
        self.ref=ref_for(self.project,self.reg,manifest["version_id"])
        self.calls=[]
        self.invalid=False
        self.invalid_on=set()
        self.cancel_on_send=False
        def send(key,body,timeout):
            self.calls.append(body)
            if self.cancel_on_send and len(self.calls)==1:
                with self.store._db() as db:
                    rid=db.execute("SELECT id FROM runs WHERE request_key='fixture-run'").fetchone()[0]
                self.store.request_cancel(rid)
            content="not json" if self.invalid or len(self.calls) in self.invalid_on else canonical({"target":["ဆေးရုံ","ဘူတာ"][len(self.calls)%2]}).decode()
            return {"model":body["model"],"id":"fixture-"+str(len(self.calls)),"system_fingerprint":"fixture",
                "choices":[{"message":{"role":"assistant","content":content},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}
        self.provider=DeepSeekAdapter(api_key="fixture-not-real",allow_remote=True,send=send,timeout=1)
        self.teacher=TeacherSpec(self.provider.identity,self.provider.route_digest,VERSION,("structured_generation","text_generation"))
        settings={"method":"response_distillation","kind":"translation","brief":"fixture translation",
            "count":2,"seed_ids":["a","b"],"direction":"zh-my","include_seed_labels":False,"max_new_tokens":512,
            "row_budget":1,"seed":7,"weights":{"zh-my":1},"near_threshold":.85,"check_language":False,
            "limits":asdict(BatchLimits(rows=2,requests=2,attempts=2,input_tokens=2048,output_tokens=512,total_reserved_tokens=6000,call_seconds=2,wall_seconds=60))}
        self.cfg=DataFactoryConfig(self.project,NS,self.teacher.subject,canonical(settings).decode())
    def run_factory(self,**kwargs):
        return preflight_run(self.store,self.reg,self.executor,self.teacher,self.ref,self.cfg,"fixture-run",
             provider_for=lambda r:self.provider,authorize=lambda plan,r:True,token_bound=lambda r:2048,**kwargs)
    def test_pause_resume_and_publish_native(self):
        paused,ref=self.run_factory(pause_after="generate")
        self.assertEqual(paused["state"],"PAUSED");self.assertIsNone(ref)
        self.assertEqual(len(paused["stages"]),1);self.assertEqual(len(self.calls),2)
        self.assertTrue(all("original1" not in x["messages"][0]["content"] and "original2" not in x["messages"][0]["content"] for x in self.calls))
        final,ref=self.run_factory()
        self.assertEqual(final["state"],"COMPLETE")
        self.assertEqual([x["stage_id"] for x in final["stages"]],["generate","screen","compose","publish"])
        self.assertEqual(len(self.calls),2)
        asset=self.reg.load_typed(self.project,ref.version_id)
        self.assertEqual(asset.identity,ref.asset_id);self.assertEqual(len(asset.native()),1)
        self.assertEqual(len(self.reg.query_data_experiences(self.project,method="response_distillation")),1)
        self.assertFalse(self.reg.get_typed(self.project,ref.version_id)["training_authorized"])
    def test_invalid_output_stops_dependents(self):
        self.invalid=True
        with self.assertRaises(ValueError):self.run_factory()
        self.assertEqual(len(self.calls),2)
        self.assertEqual(len(self.reg.list_typed(self.project)),1)
        self.assertEqual(len(self.reg.query_data_experiences(self.project,outcome="NEGATIVE")),1)
    def test_wrong_lineage_role_project(self):
        recipe=factory_recipe();raw=loads(recipe.canonical_json)
        raw["stages"][2]["inputs"]["source"]="stage.generate.candidate"
        with self.assertRaises(ValueError):RecipeDefinition.from_json(canonical(raw).decode())
        raw=loads(recipe.canonical_json);raw["inputs"]["source"]["role"]="RETENTION"
        with self.assertRaises(ValueError):RecipeDefinition.from_json(canonical(raw).decode())
        with self.assertRaises(ValueError):recipe.build_plan("other",NS,{"source":self.ref,"config":self.cfg},{c:"fixture" for c in CAPS},{})

    def test_resume_rejects_damaged_checkpoint(self):
        paused,_=self.run_factory(pause_after="generate")
        ref=paused["stages"][0]["receipt"]["outputs"]["candidate"]
        m=self.reg.get_typed(self.project,ref["version_id"])
        path=self.reg.root/self.project/"v2"/(m["file_sha256"]+".parquet")
        path.write_bytes(b"damaged")
        with self.assertRaises(ValueError):self.run_factory()
        self.assertEqual(len(self.calls),2)
        self.assertEqual(self.store.run(paused["id"])["state"],"PAUSED")

    def test_unseeded_root_generation_and_terminal_replay(self):
        settings=loads(self.cfg.settings_json)
        settings.update(method="hard_cases",seed_ids=None)
        cfg=replace(self.cfg,settings_json=canonical(settings).decode())
        calls=[]
        def send(key,body,timeout):
            calls.append(body)
            data={"source":("医院" if len(calls)==1 else "车站"),"target":"ဆေးရုံ"}
            return {"model":body["model"],"id":"root-"+str(len(calls)),"system_fingerprint":"fixture",
                "choices":[{"message":{"role":"assistant","content":canonical(data).decode()},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}
        p=DeepSeekAdapter(api_key="fixture-not-real",allow_remote=True,send=send,timeout=1)
        opts=dict(provider_for=lambda r:p,authorize=lambda plan,r:True,token_bound=lambda r:2048)
        run,ref=preflight_run(self.store,self.reg,self.executor,self.teacher,None,cfg,"root-run",**opts)
        self.assertEqual(run["state"],"COMPLETE")
        self.assertEqual(len(calls),2)
        self.assertEqual(len(self.reg.load_typed(self.project,ref.version_id).rows),1)
        replay,again=preflight_run(self.store,self.reg,self.executor,self.teacher,None,cfg,"root-run",**opts)
        self.assertEqual(again,ref);self.assertEqual(replay["id"],run["id"]);self.assertEqual(len(calls),2)
        with self.assertRaises(ValueError):preflight_run(self.store,self.reg,self.executor,self.teacher,self.ref,cfg,"wrong-seed",**opts)

    def test_partial_failure_receipt_and_explicit_retry(self):
        settings=loads(self.cfg.settings_json)
        settings["limits"].update(attempts=4,total_reserved_tokens=12000)
        self.cfg=replace(self.cfg,settings_json=canonical(settings).decode())
        self.invalid_on={2}
        with self.assertRaises(ValueError):self.run_factory()
        with self.store._db() as db:
            rid=db.execute("SELECT id FROM runs WHERE request_key='fixture-run'").fetchone()[0]
        failed=self.store.run(rid)
        self.assertEqual(failed["state"],"FAILED")
        event=next(e for e in failed["events"] if e["kind"]=="STAGE_FAILED")
        evidence=event["detail"]["evidence"]
        self.assertEqual((evidence["complete"],evidence["planned"]),(1,2))
        self.assertEqual(len(evidence["retry_request_ids"]),1)
        self.assertIsNotNone(evidence["candidate"])
        with self.assertRaises(ValueError):self.run_factory()
        final,ref=self.run_factory(retry=True)
        self.assertEqual(final["state"],"COMPLETE")
        self.assertEqual(len(self.calls),3)
        self.assertTrue(any(e["kind"]=="RETRY_QUEUED" for e in final["events"]))
        self.assertEqual(len(self.reg.query_data_experiences(self.project,outcome="NEGATIVE")),1)
        self.assertEqual(len(self.reg.query_data_experiences(self.project,outcome="SCOPED_SUCCESS")),1)
        replay,again=self.run_factory()
        self.assertEqual(again,ref);self.assertEqual(len(self.calls),3)

    def test_cancellation_records_blocked_and_explicit_retry_uses_cache(self):
        self.cancel_on_send=True
        with self.assertRaises(ValueError):self.run_factory()
        with self.store._db() as db:
            rid=db.execute("SELECT id FROM runs WHERE request_key='fixture-run'").fetchone()[0]
        cancelled=self.store.run(rid)
        self.assertEqual(cancelled["state"],"CANCELLED")
        self.assertEqual(len(self.calls),2)
        self.assertEqual(len(self.reg.query_data_experiences(self.project,outcome="BLOCKED")),1)
        self.cancel_on_send=False
        final,ref=self.run_factory(retry=True)
        self.assertEqual(final["state"],"COMPLETE")
        self.assertIsNotNone(ref)
        self.assertEqual(len(self.calls),2)

    def test_all_nine_method_business_flows(self):
        cases={
            "self_instruct":("instruction",False,False),
            "seed_expand":("translation",True,True),
            "evol_instruct":("translation",True,True),
            "paraphrase":("translation",True,True),
            "hard_cases":("instruction",False,False),
            "response_distillation":("translation",True,False),
            "back_translation":("translation",True,False),
            "preference":("preference",False,False),
            "reward_task":("reward",False,False),
        }
        for method,(kind,seeded,include_labels) in cases.items():
            with self.subTest(method=method):
                calls=[]
                def send(key,body,timeout):
                    calls.append(body)
                    prompt=body["messages"][0]["content"]
                    fields=json.loads(prompt.split("exactly these string fields: ",1)[1].split(". No Markdown.",1)[0])
                    data={}
                    for field in fields:
                        data[field]="exact" if field=="verifier" else "" if field=="input" else field+" "+str(len(calls))
                    if "chosen" in data:data["chosen"]="better "+str(len(calls))
                    if "rejected" in data:data["rejected"]="worse "+str(len(calls))
                    return {"model":body["model"],"id":method+"-"+str(len(calls)),"system_fingerprint":"fixture",
                        "choices":[{"message":{"role":"assistant","content":canonical(data).decode()},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}
                provider=DeepSeekAdapter(api_key="fixture-not-real",allow_remote=True,send=send,timeout=1)
                settings=loads(self.cfg.settings_json)
                settings.update(method=method,kind=kind,include_seed_labels=include_labels,
                    seed_ids=["a","b"] if seeded else None,direction="zh-my" if kind=="translation" else None,
                    weights={"zh-my":1} if kind=="translation" else None)
                source=self.ref
                if method=="back_translation":
                    corpus=import_rows(self.project,NS,"corpus","FIT",H,[
                        dict(id="a",group="a",role="FIT",origin="fixture",text="ဆေးရုံ"),
                        dict(id="b",group="b",role="FIT",origin="fixture",text="ဘူတာ")])
                    version=self.reg.publish_typed(self.project,corpus,name="corpus",provenance={"kind":"IMPORT"})["version_id"]
                    source=ref_for(self.project,self.reg,version)
                cfg=replace(self.cfg,settings_json=canonical(settings).decode())
                run,ref=preflight_run(self.store,self.reg,self.executor,self.teacher,source if seeded else None,cfg,
                    "method-"+method,provider_for=lambda r:provider,authorize=lambda plan,r:True,token_bound=lambda r:2048)
                self.assertEqual(run["state"],"COMPLETE")
                self.assertEqual(len(calls),2)
                self.assertEqual(len(self.reg.load_typed(self.project,ref.version_id).rows),1)

    def test_reward_task_factory_allows_df13_hex_project_id(self):
        # Deterministic proof for Linux probabilistic failure: project_id starts with 'df13',
        # unseeded reward_task factory runs under 'application' namespace and finishes with
        # legacy_fixture=True after real stage execution.
        from xmodel_ext.workflow.data_factory import build_factory_plan
        pid="df13"+"0"*28
        with self.store._tx() as db:
            db.execute("INSERT INTO projects(id,name,domain) VALUES(?,?,?)",(pid,"df13-hex-reward","translation"))
        method="reward_task"
        calls=[]
        def send(key,body,timeout):
            calls.append(body)
            prompt=body["messages"][0]["content"]
            fields=json.loads(prompt.split("exactly these string fields: ",1)[1].split(". No Markdown.",1)[0])
            data={}
            for field in fields:
                data[field]="exact" if field=="verifier" else "" if field=="input" else field+" "+str(len(calls))
            return {"model":body["model"],"id":method+"-"+str(len(calls)),"system_fingerprint":"fixture",
                    "choices":[{"message":{"role":"assistant","content":canonical(data).decode()},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}}
        provider=DeepSeekAdapter(api_key="fixture-not-real",allow_remote=True,send=send,timeout=1)
        settings=loads(self.cfg.settings_json)
        settings.update(method=method,kind="reward",include_seed_labels=False,
            seed_ids=None,direction=None,weights=None)
        cfg=replace(self.cfg,project=pid,namespace="application",settings_json=canonical(settings).decode())
        _,_,plan=build_factory_plan(None,cfg)
        self.assertEqual(plan.project_id,pid)
        self.assertEqual(plan.namespace,"application")
        self.store.save_plan(plan,executable=True)
        with self.store._db() as db:
            self.assertTrue(self.store._legacy_fixture_allowed(db,plan.identity))
        run,ref=preflight_run(self.store,self.reg,self.executor,self.teacher,None,cfg,
            "reward-task-df13-hex",provider_for=lambda r:provider,authorize=lambda plan,r:True,
            token_bound=lambda r:2048)
        self.assertEqual(run["state"],"COMPLETE")
        self.assertEqual(len(calls),2)
        self.assertEqual(len(self.reg.load_typed(pid,ref.version_id).rows),1)

        # Actual DF13 plan with clean project id is still refused legacy fixture completion.
        from xmodel_ext.contracts import RunSpec
        df13_spec=RunSpec.create(self.project,"engineering_fixture",H,{"student":H},
                                 {"evaluation.generate_score":"v1"},{"scope":"DF13_MATCHED_ARMS_PLAN"})
        self.store.save_plan(df13_spec,executable=True)
        with self.store._db() as db:
            self.assertFalse(self.store._legacy_fixture_allowed(db,df13_spec.identity))

    def test_interrupted_resume_heartbeats_without_teacher_resend(self):
        paused,_=self.run_factory(pause_after="generate")
        rid=paused["id"]
        with self.store._db() as db:
            db.execute("UPDATE runs SET state='RUNNING',owner='factory-preflight',expires=1 WHERE id=?",(rid,))
        self.store.reconcile()
        self.assertEqual(self.store.run(rid)["state"],"RECOVERY_REQUIRED")
        self.store.acknowledge_reaped(rid,"factory-preflight",paused["generation"])
        self.assertEqual(self.store.run(rid)["state"],"INTERRUPTED")
        beats=[];original=self.store.heartbeat
        def heartbeat(*args,**kwargs):
            beats.append(args);return original(*args,**kwargs)
        self.store.heartbeat=heartbeat
        final,ref=self.run_factory()
        self.assertEqual(final["state"],"COMPLETE")
        self.assertIsNotNone(ref)
        self.assertEqual(len(self.calls),2)
        self.assertGreaterEqual(len(beats),4)

    def test_retry_budget_rejected_before_any_new_send(self):
        settings=loads(self.cfg.settings_json)
        settings["limits"].update(attempts=2,total_reserved_tokens=12000)
        self.cfg=replace(self.cfg,settings_json=canonical(settings).decode())
        self.invalid=True
        with self.assertRaises(ValueError):self.run_factory()
        self.assertEqual(len(self.calls),2)
        with self.assertRaises(ValueError) as caught:self.run_factory(retry=True)
        self.assertIn("retry budget insufficient",str(caught.exception))
        self.assertEqual(len(self.calls),2)
        blocked=self.reg.query_data_experiences(self.project,outcome="BLOCKED")
        self.assertEqual(len(blocked),1)
        self.assertIn("before dispatch",blocked[0]["condition"])
        with self.store._db() as db:
            rid=db.execute("SELECT id FROM runs WHERE request_key='fixture-run'").fetchone()[0]
        self.assertEqual(self.store.run(rid)["state"],"FAILED")

    def test_application_service_exact_plan_and_explicit_approval(self):
        from unittest.mock import patch
        from xmodel_ext.workflow.service import ApplicationService
        svc=ApplicationService(Path(self.tmp.name)/"app")
        project=svc.create_project("app fixture","translation")["id"]
        registry=svc._dataset_registry(project)
        seed=import_rows(project,NS,"translation","FIT",H,[
            dict(id="a",group="a",role="FIT",origin="fixture",direction="zh-my",source="医院",target="original1"),
            dict(id="b",group="b",role="FIT",origin="fixture",direction="zh-my",source="车站",target="original2")])
        version=registry.publish_typed(project,seed,name="seed",provenance={"kind":"IMPORT"})["version_id"]
        settings=loads(self.cfg.settings_json)
        with patch("xmodel_ext.data.generation.builder.configured_teacher",return_value=(self.provider,True)):
            plan=svc.data_factory_plan(project,settings,source_version=version)
            self.assertEqual(len(self.calls),0)
            self.assertFalse(plan["training_authorized"])
            with self.assertRaises(ValueError):svc.data_factory_run(project,settings,"svc",source_version=version,expected_plan_id=plan["plan_id"],approved=False)
            with self.assertRaises(ValueError):svc.data_factory_run(project,{**settings,"seed":8},"svc",source_version=version,expected_plan_id=plan["plan_id"],approved=True)
            self.assertEqual(len(self.calls),0)
            result=svc.data_factory_run(project,settings,"svc",source_version=version,expected_plan_id=plan["plan_id"],approved=True)
            self.assertEqual(result["run"]["state"],"COMPLETE")
            self.assertEqual(len(self.calls),2)
            self.assertFalse(result["training_authorized"])
        with patch("xmodel_ext.data.generation.builder.configured_teacher",return_value=(self.provider,False)):
            with self.assertRaises(ValueError):svc.data_factory_run(project,settings,"svc",source_version=version,expected_plan_id=plan["plan_id"],approved=True)
        self.assertEqual(len(self.calls),2)
        self.assertEqual(len(registry.query_data_experiences(project,outcome="BLOCKED")),1)
