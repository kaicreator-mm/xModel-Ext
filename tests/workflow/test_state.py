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
