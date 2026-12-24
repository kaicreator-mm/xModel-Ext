import tempfile,unittest
from pathlib import Path
from xmodel_ext.contracts import RunSpec
from xmodel_ext.workflow import StateStore, StateConflict

H="a"*64

class StateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"state.sqlite3";self.now=100
        self.s=StateStore(self.path,clock=lambda:self.now)
        self.p=self.s.create_project("test","translation")
        self.plan=RunSpec.create(self.p["id"],"engineering_fixture",H,{"x":H},{"x":"v1"},{"steps":4})
        self.s.save_plan(self.plan,executable=True)
    def new(self,key):return self.s.start(self.plan.identity,key)["id"]
    def test_idempotent_start_and_resource_busy(self):
        a=self.new("a");self.assertEqual(a,self.new("a"));b=self.new("b")
        gen=self.s.claim(a,"worker")
        with self.assertRaises(StateConflict):self.s.claim(b,"other")
        self.s.finish(a,"worker",gen,"COMPLETE",legacy_fixture=True)
        self.assertEqual(self.s.claim(b,"other"),1)
    def test_expired_lease_restart_and_stale_worker(self):
        a=self.new("a");b=self.new("b");g=self.s.claim(a,"worker",ttl=1)
        self.now+=2
        reopened=StateStore(self.path,clock=lambda:self.now);reopened.reconcile()
        self.assertEqual(reopened.run(a)["state"],"RECOVERY_REQUIRED")
        with self.assertRaises(StateConflict):reopened.finish(a,"worker",g,"COMPLETE")
        with self.assertRaises(StateConflict):reopened.claim(b,"other")
        reopened.acknowledge_reaped(a,"worker",g)
        with self.assertRaises(ValueError):reopened.resume(a,verify_checkpoint=lambda _:False)
        reopened.resume(a,verify_checkpoint=lambda _:True)
        self.assertEqual(reopened.claim(a,"new"),g+1)
        with self.assertRaises(StateConflict):reopened.heartbeat(a,"worker",g)
    def test_cancel_and_receipt_commit(self):
        a=self.new("a");g=self.s.claim(a,"worker")
        r={"digest":H}
        with self.assertRaises(ValueError):self.s.stage(a,"worker",g,"s",r,verify_artifact=lambda _:False)
        self.s.stage(a,"worker",g,"s",r,verify_artifact=lambda _:True)
        self.s.stage(a,"worker",g,"s",r,verify_artifact=lambda _:True)
        self.assertEqual(len(self.s.run(a)["stages"]),1)
        self.s.request_cancel(a);self.assertTrue(self.s.cancelled(a,"worker",g))
        with self.assertRaises(StateConflict):self.s.stage(a,"worker",g,"s2",r,verify_artifact=lambda _:True)
        with self.assertRaises(StateConflict):self.s.finish(a,"worker",g,"COMPLETE")
        self.s.finish(a,"worker",g,"CANCELLED")
        self.assertFalse(self.s.busy())
    def test_explicit_retry_and_failure_evidence(self):
        a=self.new("a");g=self.s.claim(a,"worker")
        self.s.record_failure(a,"worker",g,"generate",{"complete":0,"planned":1})
        self.s.finish(a,"worker",g,"FAILED","generate failed")
        with self.assertRaises(StateConflict):self.s.claim(a,"worker")
        with self.assertRaises(ValueError):self.s.retry(a,verify_checkpoint=lambda _:False)
        self.s.retry(a,verify_checkpoint=lambda _:True)
        self.assertEqual(self.s.run(a)["state"],"QUEUED")
        events=self.s.run(a)["events"]
        self.assertEqual([x["kind"] for x in events[-3:]],["STAGE_FAILED","FAILED","RETRY_QUEUED"])
        self.assertEqual(self.s.claim(a,"new-worker"),g+1)

    def test_unqualified_plan_not_launchable(self):
        spec=RunSpec.create(self.p["id"],"application",H,{},{"x":"v1"},{})
        self.s.save_plan(spec)
        with self.assertRaises(StateConflict):self.s.start(spec.identity,"blocked")

    def test_legacy_fixture_gate_allows_df13_hex_fields_and_refuses_real_df13(self):
        pid="df13"+"0"*28
        with self.s._tx() as db:
            db.execute("INSERT INTO projects(id,name,domain) VALUES(?,?,?)",(pid,"hex-df13-project","translation"))
        df13_recipe="df13"+"0"*60
        df13_input="df13"+"a"*60
        factory_adapters={"data.factory_generate_root":"factory-v4","data.factory_screen":"factory-v4",
                          "data.factory_compose":"factory-v4","data.factory_publish":"factory-v4"}

        # Factory RunSpec (application namespace) whose project_id, recipe_digest and
        # input identity hex all contain 'df13' -> legacy_fixture allowed, bare still refused.
        fspec=RunSpec.create(pid,"application",df13_recipe,{"config":df13_input},factory_adapters,{})
        self.s.save_plan(fspec,executable=True)
        fid=self.s.start(fspec.identity,"factory-df13-hex")["id"]
        fg=self.s.claim(fid,"w-factory",ttl=60)
        with self.s._db() as db:
            self.assertTrue(self.s._legacy_fixture_allowed(db,fspec.identity))
        with self.assertRaises(StateConflict):self.s.finish(fid,"w-factory",fg,"COMPLETE")
        self.s.finish(fid,"w-factory",fg,"COMPLETE",legacy_fixture=True)
        self.assertEqual(self.s.run(fid)["state"],"COMPLETE")

        # Seeded factory shape (config + source inputs) with df13 hex project/digests also allowed.
        f2=RunSpec.create(pid,"application",df13_recipe,{"config":df13_input,"source":H},
                          {k:v for k,v in {"data.factory_generate":"factory-v4","data.factory_screen":"factory-v4",
                                           "data.factory_compose":"factory-v4","data.factory_publish":"factory-v4"}.items()},
                          {})
        self.s.save_plan(f2,executable=True)
        f2id=self.s.start(f2.identity,"factory-seeded-df13-hex")["id"]
        f2g=self.s.claim(f2id,"w-f2",ttl=60)
        self.s.finish(f2id,"w-f2",f2g,"COMPLETE",legacy_fixture=True)
        self.assertEqual(self.s.run(f2id)["state"],"COMPLETE")

        # Legacy engineering_fixture graph fixture with df13 hex project/recipe/input and
        # sha256 training.* adapter version is still allowed.
        gspec=RunSpec.create(pid,"engineering_fixture",df13_recipe,{"fit":df13_input},
                             {"training.lora_sft":H,"evaluation.generate_score":"v1"},{"steps":4})
        self.s.save_plan(gspec,executable=True)
        gid=self.s.start(gspec.identity,"fixture-df13-hex")["id"]
        gg=self.s.claim(gid,"w-fixture",ttl=60)
        self.s.finish(gid,"w-fixture",gg,"COMPLETE",legacy_fixture=True)
        self.assertEqual(self.s.run(gid)["state"],"COMPLETE")

        # Actual DF13 / native plans refuse legacy_fixture=True via structured fields.
        df13_cases=[
            ("params-scope",RunSpec.create(self.p["id"],"engineering_fixture",H,{"x":H},{"evaluation.generate_score":"v1"},
                                          {"scope":"DF13_MATCHED_ARMS_PLAN","max_steps":4})),
            ("params-route",RunSpec.create(self.p["id"],"engineering_fixture",H,{"x":H},{"evaluation.generate_score":"v1"},
                                          {"route":"trl-peft-cuda-fp32-v1","max_steps":4})),
            ("worker-adapter",RunSpec.create(self.p["id"],"engineering_fixture",H,{"x":H},{"train":"t03b-native"},
                                            {"max_steps":4})),
            ("df13-adapter-prefix",RunSpec.create(self.p["id"],"engineering_fixture",H,{"x":H},{"native":"df13-cuda-v1"},
                                                 {"max_steps":4})),
            ("lora-training-adapter",RunSpec.create(self.p["id"],"engineering_fixture",H,{"x":H},
                                                  {"training.lora_sft":"lora-sft-v1"},{"rank":4,"max_steps":4})),
            ("native-training-version",RunSpec.create(self.p["id"],"engineering_fixture",H,{"x":H},
                                                     {"evaluation.generate_score":"native-training-v1"},{"max_steps":4})),
            ("app-native-plan-with-df13-pid",RunSpec.create(pid,"application",H,{"student":H},
                                                           {"evaluation.generate_score":"native-training-v1"},{"max_steps":4})),
            ("spoofed-factory-cap-version",RunSpec.create(pid,"application",H,{"config":H},
                {"data.factory_generate":"t03-native"},{"max_steps":4})),
            ("factory-cap-nonempty-params",RunSpec.create(pid,"application",H,{"config":H},factory_adapters,{"max_steps":4})),
        ]
        for i,(label,spec) in enumerate(df13_cases):
            with self.subTest(label=label):
                self.s.save_plan(spec,executable=True)
                rid=self.s.start(spec.identity,"refuse-%d-%s"%(i,label))["id"]
                owner="w-df13-%d"%i
                g=self.s.claim(rid,owner,ttl=60)
                with self.s._db() as db:
                    self.assertFalse(self.s._legacy_fixture_allowed(db,spec.identity))
                with self.assertRaises(StateConflict):
                    self.s.finish(rid,owner,g,"COMPLETE",legacy_fixture=True)
                self.assertEqual(self.s.run(rid)["state"],"RUNNING")
                self.s.finish(rid,owner,g,"FAILED","expected refusal cleanup")
                self.assertEqual(self.s.run(rid)["state"],"FAILED")
