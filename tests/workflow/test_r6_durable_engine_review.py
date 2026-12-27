"""R6 06A independent review regression tests (P1/P2 + append-only invariants).

Covers:
- P1-1 fail_dag_task/abort_dag_attempt worker identity + 07B lease_generation fencing.
- P1-2 cancel-vs-finish transaction order (cancel committed first always -> CANCELLED).
- P1-3 verify_dag_task_receipt on resume & COMPLETE; deleted artifact never COMPLETEs;
  explicit retry creates new attempt without overwriting stage_receipts or old attempts.
- P1-4 per-task condition type error isolation (no worker crash / no SQL-only BLOCKED),
  deep-merged facts on retry fixing condition and completing healthy branches.
- P2-5 single-task retry reset scope (CANCELLED downstream, unrelated BLOCKED, field
  cleanup, independent healthy SUCCEEDED branches untouched).
- P2-7 deep facts merge on resume/retry and worker-vs-external-completion race causing
  StateConflict exiting 0 with no worker-failure file.
"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "workflow"))

from xmodel_ext.contracts import canonical, digest
from xmodel_ext.contracts.legacy import ContractError
from xmodel_ext.contracts.template_graph import DAG_SCHEMA
from xmodel_ext.workflow import service as service_mod
from xmodel_ext.workflow.engine import run_dag_graph, verify_dag_task_receipt
from xmodel_ext.workflow.service import ApplicationService, RunSupervisor
from xmodel_ext.workflow.state import StateConflict, StateStore

from test_r6_durable_engine import eng_node, external_node, seed_raw_dag


class ReviewStoreEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clock = [1000.0]
        self.store = StateStore(self.root / "workspace.sqlite3", clock=lambda: self.clock[0])
        self.pid = self.store.create_project("rev-a", "domain")["id"]

    def test_p1_1_fail_and_abort_fenced_on_lease_expiry_worker_identity_and_status(self):
        g = {"schema": DAG_SCHEMA,
             "nodes": [{"id": "t1", "kind": "capability", "capability": "engineering.pass"}],
             "dependencies": {"t1": []}}
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "p1-1")
        rid = row["id"]
        # runs lease ttl=60 (expires 1060); 07B CPU lease ttl=10 (expires 1010).
        gen1 = self.store.claim(rid, "w1", ttl=60)
        lm = self.store.leases
        job_id = "dj-p1-1-job"
        lm.enqueue(job_id, self.pid, kind="cpu", run_id=rid)
        gr = lm.acquire(job_id, owner="w1", ttl_seconds=10)
        att = self.store.begin_dag_attempt(
            rid, "w1", gen1, "t1", job_id=job_id, lease_generation=gr.generation,
            lease_id=gr.lease_id, lease_owner="w1", input_digest=digest({"i": 1}),
            expires_at=gr.expires_at)

        # Advance clock past 07B lease expiry but BEFORE runs lease expiry -> _owned on
        # runs still passes; 07B fencing must be what blocks fail/abort writes!
        self.clock[0] = 1011.0
        self.assertEqual(self.store.run(rid)["state"], "RUNNING")
        n_ev = len(self.store.run(rid)["events"])

        with self.assertRaises(StateConflict):
            self.store.fail_dag_task(rid, "w1", gen1, "t1", att["attempt_id"], "Boom",
                                     "expired 07B lease must not write FAILED")
        with self.assertRaises(StateConflict):
            self.store.abort_dag_attempt(rid, "w1", gen1, att["attempt_id"],
                                         attempt_status="CANCELLED", task_status="CANCELLED")
        # Escalating attempt/task to SUCCEEDED via abort must be rejected outright.
        with self.assertRaises((StateConflict, ValueError)):
            self.store.abort_dag_attempt(rid, "w1", gen1, att["attempt_id"],
                                         attempt_status="INTERRUPTED", task_status="SUCCEEDED")

        self.assertEqual(self.store.dag_tasks(rid)[0]["status"], "RUNNING")
        self.assertEqual(self.store.dag_attempts(rid)[0]["status"], "RUNNING")
        self.assertEqual(len(self.store.run(rid)["events"]), n_ev,
                         "rejected fail/abort attempts appended zero events")

        # Reconciler (which verifies lease staleness) can clean expired attempt to
        # INTERRUPTED + PENDING without marking it FAILED/CANCELLED.
        cleaned = self.store.reconcile_dag_attempts(rid)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(self.store.dag_attempts(rid)[0]["status"], "INTERRUPTED")
        self.assertEqual(self.store.dag_tasks(rid)[0]["status"], "PENDING")

        # Cross-worker identity: new worker w2 claims run; old att (worker_owner w1) cannot
        # be failed/aborted by w2 even when att row were still RUNNING (checked identity).
        self.clock[0] = 1100.0
        self.store.reconcile()
        if self.store.run(rid)["state"] == "RECOVERY_REQUIRED":
            self.store.acknowledge_reaped(rid, "w1", gen1)
        self.store.resume_dag_run(rid)
        gen2 = self.store.claim(rid, "w2", ttl=60)
        lm.enqueue("dj-p1-1-job2", self.pid, kind="cpu", run_id=rid)
        gr2 = lm.acquire("dj-p1-1-job2", owner="w2", ttl_seconds=60)
        att2 = self.store.begin_dag_attempt(
            rid, "w2", gen2, "t1", job_id="dj-p1-1-job2", lease_generation=gr2.generation,
            lease_id=gr2.lease_id, lease_owner="w2", input_digest=digest({"i": 2}),
            expires_at=gr2.expires_at)
        # w1 (not current runs owner) cannot fail/abort att2 either.
        with self.assertRaises(StateConflict):
            self.store.fail_dag_task(rid, "w1", gen1, "t1", att2["attempt_id"], "X", "y")
        with self.assertRaises(StateConflict):
            self.store.abort_dag_attempt(rid, "w1", gen1, att2["attempt_id"])

        # Positive control: current owner w2 with live 07B lease CAN fail its own attempt.
        ok_fail = self.store.fail_dag_task(rid, "w2", gen2, "t1", att2["attempt_id"],
                                           "RealFailure", "boom")
        self.assertTrue(ok_fail["changed"])
        self.assertEqual(self.store.dag_tasks(rid)[0]["status"], "FAILED")
        kinds = [e["kind"] for e in self.store.run(rid)["events"]]
        self.assertIn("TASK_FAILED", kinds)

    def test_p1_2_cancel_committed_before_finish_always_wins_failed_and_complete(self):
        g = {"schema": DAG_SCHEMA,
             "nodes": [{"id": "a", "kind": "capability"}, {"id": "b", "kind": "capability"}],
             "dependencies": {"a": [], "b": []}}
        for target_state in ("FAILED", "COMPLETE"):
            row, _, _ = seed_raw_dag(self.store, self.pid, g, "p1-2-" + target_state)
            rid = row["id"]
            gen = self.store.claim(rid, "w1", ttl=60)
            lm = self.store.leases
            jid = "dj-p12-" + target_state
            lm.enqueue(jid, self.pid, kind="cpu", run_id=rid)
            gr = lm.acquire(jid, owner="w1", ttl_seconds=60)
            att = self.store.begin_dag_attempt(
                rid, "w1", gen, "a", job_id=jid, lease_generation=gr.generation,
                lease_id=gr.lease_id, lease_owner="w1", input_digest=digest({"in": "a"}),
                expires_at=gr.expires_at)
            rdir = self.root / "runs" / rid
            art_path = rdir / "a.json"
            art_path.parent.mkdir(parents=True, exist_ok=True)
            body = {"format": "r6-06a-dag-task-artifact-v1", "task_id": "a", "run_id": rid,
                    "plan_digest": self.store.dag_run(rid)["plan_digest"],
                    "input_digest": att["input_digest"], "outputs": {"ok": 1}}
            raw = canonical(body)
            art_path.write_bytes(raw)
            import hashlib
            rc = {"format": "r6-06a-task-receipt-v1", "run_id": rid, "plan_id": row["plan_id"],
                  "plan_digest": body["plan_digest"], "task_id": "a", "stage_id": "a",
                  "attempt": 1, "status": "SUCCEEDED", "source": "cpu_handler",
                  "input_digest": att["input_digest"], "outputs": {"ok": 1},
                  "output_digest": digest({"ok": 1}), "training_authorized": False,
                  "artifact": {"path": "a.json", "sha256": hashlib.sha256(raw).hexdigest(),
                               "bytes": len(raw)}}
            self.store.commit_dag_task(rid, "w1", gen, "a", rc, attempt_id=att["attempt_id"],
                                       verify_artifact=lambda r: verify_dag_task_receipt(
                                           rdir, rid, row["plan_id"], "a", r))
            lm.release(jid, "w1", gr.generation, state="SUCCEEDED")

            # Cancel lands first in DB (cancel_requested=1 committed while run RUNNING).
            c = self.store.cancel_dag_run(rid)
            self.assertTrue(c["cancel_requested"] if "cancel_requested" in c else True)
            self.assertEqual(self.store.run(rid)["cancel_requested"], 1)

            nt = None
            vf = None
            if target_state == "COMPLETE":
                nt = {"status": "COMPLETE", "run_id": rid, "plan_id": row["plan_id"], "exit_code": 0}
                vf = lambda x: True
            out = self.store.finish_dag_run(rid, "w1", gen, target_state, "attempt after cancel",
                                            native_terminal=nt, verify_artifact=vf,
                                            run_dir=rdir)
            self.assertEqual(out["state"], "CANCELLED",
                             target_state + " after cancel_requested must become CANCELLED")
            final = self.store.run(rid)
            self.assertEqual(final["state"], "CANCELLED")
            self.assertEqual(self.store.dag_run(rid)["outcome"], "CANCELLED")
            statuses = {t["task_id"]: t["status"] for t in self.store.dag_tasks(rid)}
            self.assertEqual(statuses, {"a": "SUCCEEDED", "b": "CANCELLED"})
            self.assertEqual(final["events"][-1]["kind"], "CANCELLED")
            self.assertEqual([e["kind"] for e in final["events"] if e["kind"] in ("FAILED", "COMPLETE")], [])
            kinds = [e["kind"] for e in final["events"]]
            self.assertLess(kinds.index("CANCEL_REQUESTED"), kinds.index("CANCELLED"))

        # Opposite direction: COMPLETE committed first -> later cancel is a no-op.
        g_solo = {"schema": DAG_SCHEMA,
                  "nodes": [eng_node("solo", params={"emit": {"v": 1}})],
                  "dependencies": {"solo": []}}
        row2, _, _ = seed_raw_dag(self.store, self.pid, g_solo, "p1-2-complete-first")
        rid2 = row2["id"]
        rdir2 = self.root / "runs" / rid2
        gen2 = self.store.claim(rid2, "w1", ttl=60)
        res2 = run_dag_graph(g_solo, store=self.store, run_id=rid2, owner="w1",
                             generation=gen2, run_dir=rdir2)
        self.assertEqual(res2["state"], "COMPLETE")
        self.store.cancel_dag_run(rid2)
        self.assertEqual(self.store.run(rid2)["state"], "COMPLETE")

        # Cancel requested inside a running task's own handler before finish -> CANCELLED.
        def self_cancel_handler(ctx):
            self.store.cancel_dag_run(ctx.run_id)
            return {"ran": True}

        g_sc = {"schema": DAG_SCHEMA,
                "nodes": [{"id": "sc", "kind": "capability", "capability": "test.self_cancel",
                           "parameters": {}}],
                "dependencies": {"sc": []}}
        row3, _, _ = seed_raw_dag(self.store, self.pid, g_sc, "p1-2-handler-cancel")
        out3 = run_dag_graph(g_sc, store=self.store, run_id=row3["id"], owner="w1",
                             generation=self.store.claim(row3["id"], "w1"),
                             run_dir=self.root / "runs" / row3["id"],
                             handlers={"test.self_cancel": self_cancel_handler})
        self.assertEqual(out3["state"], "CANCELLED")
        self.assertEqual(self.store.run(row3["id"])["state"], "CANCELLED")
        self.assertEqual(self.store.run(row3["id"])["events"][-1]["kind"], "CANCELLED")

    def test_p1_3_resume_and_complete_verify_artifacts_deleted_file_never_completes(self):
        from unittest import mock
        g = {
            "schema": DAG_SCHEMA,
            "nodes": [
                eng_node("a", params={"emit": {"a": 1}}),
                eng_node("b", params={"emit": {"b": 1}}),
            ],
            "dependencies": {"a": [], "b": []},
        }
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "p1-3-delete-art")
        rid = row["id"]
        run_dir = self.root / "runs-p13" / rid
        calls = {"a": 0, "b": 0}
        a_fail_on_recovery = {"on": False}

        def h(ctx):
            calls[ctx.task_id] += 1
            if ctx.task_id == "b" and calls["b"] == 1:
                raise RuntimeError("b transient failure on run 1")
            if ctx.task_id == "a" and a_fail_on_recovery["on"]:
                raise RuntimeError("a cannot reproduce verified artifact")
            return {"tag": ctx.task_id, "call": calls[ctx.task_id]}

        handlers = {"engineering.cpu_scripted": h}
        r1 = run_dag_graph(g, store=self.store, run_id=rid, owner="w1",
                           generation=self.store.claim(rid, "w1"), run_dir=run_dir,
                           handlers=handlers)
        self.assertEqual(r1["state"], "FAILED")
        self.assertEqual(r1["tasks"]["a"], "SUCCEEDED")
        self.assertEqual(r1["tasks"]["b"], "FAILED")

        a_rc1 = self.store.dag_stage_receipts(rid)["a"]
        self.assertEqual(a_rc1["attempt"], 1)
        a_art = run_dir / a_rc1["artifact"]["path"]
        self.assertTrue(a_art.is_file())
        a_art.unlink()
        with self.store._db() as db:
            sr_before = db.execute("SELECT receipt_json FROM stage_receipts WHERE run_id=? AND stage_id='a'",
                                   (rid,)).fetchone()["receipt_json"]
        att1_before = self.store.dag_attempts(rid, task_id="a")[0]
        self.assertEqual(att1_before["status"], "SUCCEEDED")
        att1_json_before = att1_before["receipt_json"]
        self.assertIsNotNone(att1_json_before)

        # 1. resume_dag_run from FAILED is supported (no run not resumable).
        resumed = self.store.resume_dag_run(rid)
        self.assertEqual(resumed["state"], "QUEUED")

        # 2. Resume recovery verification fails closed: verify_dag_task_receipt is called
        # on SUCCEEDED a, returns False, a marked FAILED, NEVER re-executed silently and
        # NEVER reaches COMPLETE even though handler h would otherwise succeed.
        gen2 = self.store.claim(rid, "w2")
        import xmodel_ext.workflow.engine as engine_mod
        real_verify = engine_mod.verify_dag_task_receipt
        verify_calls = []

        def spy_verify(run_d, r_id, p_id, t_id, rec):
            ok = real_verify(run_d, r_id, p_id, t_id, rec)
            verify_calls.append((t_id, ok))
            return ok

        with mock.patch.object(engine_mod, "verify_dag_task_receipt", side_effect=spy_verify):
            r2 = run_dag_graph(g, store=self.store, run_id=rid, owner="w2", generation=gen2,
                               run_dir=run_dir, handlers=handlers)
        self.assertIn(("a", False), verify_calls,
                      "resume must call verify_dag_task_receipt and detect deleted artifact")
        self.assertEqual(calls["a"], 1,
                         "resume must NOT silently re-execute a task whose SUCCEEDED artifact was deleted")
        self.assertNotEqual(r2["state"], "COMPLETE")
        self.assertEqual(r2["state"], "FAILED")
        self.assertEqual(r2["tasks"]["a"], "FAILED")
        self.assertEqual(r2["tasks"]["b"], "SUCCEEDED", "independent branch b still progresses")
        t_a_bad = next(x for x in self.store.dag_tasks(rid) if x["task_id"] == "a")
        self.assertEqual((t_a_bad["output"] or {}).get("code"), "RECEIPT_VERIFICATION_FAILED")
        kinds = [e["kind"] for e in self.store.run(rid)["events"]]
        self.assertIn("TASK_RECEIPT_INVALID", kinds)
        self.assertEqual(kinds.count("COMPLETE"), 0, "no COMPLETE event while artifact could not verify")

        # Historical attempts & legacy stage_receipts remain append-only (untouched by failed resume).
        atts_a_mid = self.store.dag_attempts(rid, task_id="a")
        self.assertEqual([(x["attempt"], x["status"]) for x in atts_a_mid],
                         [(1, "SUCCEEDED")])
        self.assertEqual(atts_a_mid[0]["receipt_json"], att1_json_before)
        with self.store._db() as db:
            sr_mid = db.execute("SELECT receipt_json FROM stage_receipts WHERE run_id=? AND stage_id='a'",
                                (rid,)).fetchone()["receipt_json"]
        self.assertEqual(sr_mid, sr_before)

        # 3. Explicit retry authorizes recovery: fresh attempt 2 writes verified artifact
        # -> COMPLETE; attempt 1 history and stage_receipts original row never overwritten.
        self.store.retry_dag_run(rid, task_id="a")
        b_calls_before_retry = calls["b"]
        gen3 = self.store.claim(rid, "w3")
        r3 = run_dag_graph(g, store=self.store, run_id=rid, owner="w3", generation=gen3,
                           run_dir=run_dir, handlers=handlers)
        self.assertEqual(r3["state"], "COMPLETE", r3.get("detail"))
        self.assertEqual(calls["a"], 2, "explicit retry executed a as a new attempt")
        self.assertEqual(calls["b"], b_calls_before_retry, "healthy SUCCEEDED b not re-run")
        atts_a_final = self.store.dag_attempts(rid, task_id="a")
        self.assertEqual([(x["attempt"], x["status"]) for x in atts_a_final],
                         [(1, "SUCCEEDED"), (2, "SUCCEEDED")])
        self.assertEqual(atts_a_final[0]["receipt_json"], att1_json_before)
        t_a_final = next(t for t in self.store.dag_tasks(rid) if t["task_id"] == "a")
        self.assertEqual(t_a_final["receipt_digest"], atts_a_final[1]["receipt_digest"])
        cur_rc = self.store.dag_stage_receipts(rid)["a"]
        self.assertEqual(cur_rc["attempt"], 2)
        self.assertTrue(verify_dag_task_receipt(run_dir, rid, row["plan_id"], "a", cur_rc))
        self.assertTrue((run_dir / cur_rc["artifact"]["path"]).is_file())
        with self.store._db() as db:
            sr_final = db.execute("SELECT receipt_json FROM stage_receipts WHERE run_id=? AND stage_id='a'",
                                  (rid,)).fetchone()["receipt_json"]
        self.assertEqual(sr_final, sr_before, "stage_receipts still original immutable row after COMPLETE")
        self.assertEqual([e["kind"] for e in self.store.run(rid)["events"]].count("COMPLETE"), 1)

    def test_p1_3b_direct_complete_and_terminal_verify_reject_deleted_artifact(self):
        import hashlib
        g = {"schema": DAG_SCHEMA,
             "nodes": [eng_node("solo", params={"emit": {"x": 1}})],
             "dependencies": {"solo": []}}
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "p1-3b")
        rid = row["id"]
        run_dir = self.root / "runs-p13b" / rid
        gen = self.store.claim(rid, "w1", ttl=60)
        lm = self.store.leases
        jid = "dj-p13b"
        lm.enqueue(jid, self.pid, kind="cpu", run_id=rid)
        gr = lm.acquire(jid, owner="w1", ttl_seconds=60)
        att = self.store.begin_dag_attempt(
            rid, "w1", gen, "solo", job_id=jid, lease_generation=gr.generation,
            lease_id=gr.lease_id, lease_owner="w1", input_digest=digest({"in": "s"}),
            expires_at=gr.expires_at)
        pdg = self.store.dag_run(rid)["plan_digest"]
        body = {"format": "r6-06a-dag-task-artifact-v1", "task_id": "solo", "run_id": rid,
                "plan_digest": pdg, "input_digest": att["input_digest"], "outputs": {"x": 1}}
        raw = canonical(body)
        ap = run_dir / "solo-art.json"
        ap.parent.mkdir(parents=True, exist_ok=True)
        ap.write_bytes(raw)
        rc = {"format": "r6-06a-task-receipt-v1", "run_id": rid, "plan_id": row["plan_id"],
              "plan_digest": pdg, "task_id": "solo", "stage_id": "solo", "attempt": 1,
              "status": "SUCCEEDED", "source": "cpu_handler", "input_digest": att["input_digest"],
              "outputs": {"x": 1}, "output_digest": digest({"x": 1}), "training_authorized": False,
              "artifact": {"path": "solo-art.json", "sha256": hashlib.sha256(raw).hexdigest(),
                           "bytes": len(raw)}}
        self.store.commit_dag_task(rid, "w1", gen, "solo", rc, attempt_id=att["attempt_id"],
                                   verify_artifact=lambda r: verify_dag_task_receipt(
                                       run_dir, rid, row["plan_id"], "solo", r))

        ap.unlink()
        nt = self.store.build_dag_native_terminal(rid, gen, run_dir)
        with self.assertRaises(StateConflict):
            self.store.finish_dag_run(
                rid, "w1", gen, "COMPLETE", "try complete after delete",
                native_terminal=nt,
                verify_artifact=lambda x: self.store.verify_dag_native_terminal(run_dir, x),
                run_dir=run_dir)
        self.assertEqual(self.store.run(rid)["state"], "RUNNING",
                         "refused COMPLETE rolled back; run must not be COMPLETE")
        self.assertEqual([e["kind"] for e in self.store.run(rid)["events"]].count("COMPLETE"), 0)
        self.assertFalse(self.store.verify_dag_native_terminal(run_dir, nt))
        ap.write_bytes(raw)
        self.assertTrue(verify_dag_task_receipt(run_dir, rid, row["plan_id"], "solo", rc))
        self.assertTrue(self.store.verify_dag_native_terminal(run_dir, nt))

    def test_p1_4_condition_type_error_isolated_events_and_retry_with_deep_facts(self):
        pid = self.pid
        svc = ApplicationService(str(self.root / "svc"), approved_roots=[str(self.root)])
        self.addCleanup(svc.close)
        pid = svc.create_project("cond-iso", "d")["id"]

        # Use custom raw DAG persisted via StateStore on svc.store (no PlanAuthorityStore needed).
        nodes = [
            eng_node("cond_bad",
                     cond={"all": [{"fact": "signal.threshold", "op": "gt", "value": 5},
                                   {"fact": "signal.other", "op": "eq", "value": 1}]},
                     params={"emit": {"cond_ok": True}}),
            eng_node("child_of_bad", deps=["cond_bad"], params={"emit": {"c": 1}}),
            eng_node("healthy_branch", params={"emit": {"healthy": True}}),
        ]
        graph = {"schema": DAG_SCHEMA, "nodes": nodes,
                 "dependencies": {"cond_bad": [], "child_of_bad": ["cond_bad"],
                                  "healthy_branch": []}}
        s = svc.store
        row, pdg, _ = seed_raw_dag(s, pid, graph, "cond-err-run",
                                   facts={"signal": {"threshold": "not-a-number", "other": 1}})
        rid = row["id"]
        # Persist minimal plan_dag submission.json so legacy-compatible service methods work.
        from xmodel_ext.workflow.service import _atomic_write_json, _run_dir_for
        run_dir = _run_dir_for(svc, rid)
        run_dir.mkdir(parents=True, exist_ok=True)
        sub = {"version": service_mod.RUN_SERVICE_VERSION, "run_id": rid, "project_id": pid,
               "request_key": "cond-err-run", "kind": "plan_dag", "scope": service_mod._DAG_SCOPE,
               "namespace": "engineering_fixture", "expected_plan_digest": pdg,
               "plan_digest": pdg, "plan_id": row["plan_id"],
               "stage_order": ["cond_bad", "child_of_bad", "healthy_branch"],
               "summary": {}, "summary_digest": digest({}), "binding": {"kind": "plan_dag"},
               "binding_digest": digest({"kind": "plan_dag"}), "native_training": False}
        sub["submission_digest"] = digest(sub)
        _atomic_write_json(run_dir / "submission.json", sub, exclusive=True)
        # Write svc options handler binding? capability engineering.cpu_scripted is built-in.

        sup = RunSupervisor(svc, lease_ttl=20, poll_interval=0.05)
        self.addCleanup(sup.stop, 10.0)
        first = sup.supervise_run(rid)
        self.assertEqual(first["state"], "FAILED", first.get("detail"))
        self.assertEqual(sup.exit_codes.get(rid), 0,
                         "condition type error must not crash worker (exit code must be 0)")
        self.assertFalse(list(run_dir.glob("worker-failure-*.json")),
                         "condition error is per-task failure, not worker crash failure file")

        full = svc.project_run_status(pid, rid)
        tmap = {t["task_id"]: t for t in full["tasks"]}
        self.assertEqual(tmap["cond_bad"]["status"], "FAILED")
        self.assertEqual((tmap["cond_bad"]["output"] or {}).get("code"), "CONDITION_EVALUATION_ERROR")
        self.assertIs(tmap["cond_bad"]["output"].get("condition_error"), True)
        self.assertEqual(tmap["cond_bad"]["output"].get("status"), "FAILED")
        self.assertEqual(tmap["child_of_bad"]["status"], "BLOCKED")
        self.assertEqual(tmap["healthy_branch"]["status"], "SUCCEEDED",
                         "unrelated healthy branch must not be failed/blocked by condition error")
        # No fake attempt for gate evaluation failure.
        self.assertEqual(s.dag_attempts(rid, task_id="cond_bad"), [])
        # Events exist for condition failure AND downstream BLOCKED (no silent SQL BLOCKED).
        evs = full["events"]
        tf_evs = [e for e in evs if e["kind"] == "TASK_FAILED" and e["detail"].get("task_id") == "cond_bad"]
        self.assertEqual(len(tf_evs), 1)
        self.assertTrue(tf_evs[0]["detail"].get("condition_error"))
        tb_evs = [e for e in evs if e["kind"] == "TASK_BLOCKED" and e["detail"].get("task_id") == "child_of_bad"]
        self.assertEqual(len(tb_evs), 1, "BLOCKED task must have explicit TASK_BLOCKED event")
        self.assertEqual(evs[-1]["kind"], "FAILED")
        self.assertEqual([e["kind"] for e in evs].count("FAILED"), 1)

        # Retry ONLY cond_bad with fixed nested facts -> deep merge must preserve signal.other.
        acted = svc.dag_run_action(pid, rid, "retry", task_id="cond_bad",
                                   facts={"signal": {"threshold": 10}}, background=False)
        self.assertEqual(acted["state"], "QUEUED")
        facts_now = s.dag_run(rid)["facts"]
        self.assertEqual(facts_now["signal"], {"threshold": 10, "other": 1},
                         "facts must deep-merge preserving nested signal.other")
        # Also check all reset rows cleared output/receipt/wait/block.
        for tid in ("cond_bad", "child_of_bad"):
            t = next(x for x in s.dag_tasks(rid) if x["task_id"] == tid)
            self.assertEqual(t["status"], "PENDING")
            self.assertIsNone(t["output"])
            self.assertIsNone(t["receipt_digest"])
            self.assertIsNone(t["wait_reason"])
            self.assertIsNone(t["block_reason"])
        # Healthy branch untouched and never re-run.
        th = next(x for x in s.dag_tasks(rid) if x["task_id"] == "healthy_branch")
        self.assertEqual(th["status"], "SUCCEEDED")

        fin = svc.supervise_dag_run(rid)
        self.assertEqual(fin["state"], "COMPLETE", fin.get("detail"))
        self.assertEqual({t["task_id"]: t["status"] for t in fin["tasks"]},
                         {"cond_bad": "SUCCEEDED", "child_of_bad": "SUCCEEDED",
                          "healthy_branch": "SUCCEEDED"})
        # cond_bad executed exactly once (its gate failure never created a fake attempt).
        self.assertEqual(len(s.dag_attempts(rid, task_id="cond_bad")), 1)

    def test_p2_5_retry_scope_clears_fields_and_cancelled_downstream_preserves_healthy(self):
        # Part A: single FAILED target retry resets its BLOCKED chain + unrelated BLOCKED,
        # clears all residual fields, leaves SUCCEEDED/SKIPPED healthy branches intact.
        g = {
            "schema": DAG_SCHEMA,
            "nodes": [
                eng_node("f", params={"fail_with": "f_boom"}),
                eng_node("d1", deps=["f"], params={"emit": {"d": 1}}),
                eng_node("d2", deps=["d1"], params={"emit": {"d2": 1}}),
                eng_node("skip_src", cond={"fact": "signal.no", "op": "eq", "value": True},
                         params={"emit": {"s": 1}}),
                eng_node("ub", deps=["skip_src"], join="all_success", params={"emit": {"u": 1}}),
                eng_node("h", params={"emit": {"h": 1}}),
            ],
            "dependencies": {"f": [], "d1": ["f"], "d2": ["d1"], "skip_src": [],
                             "ub": ["skip_src"], "h": []},
        }
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "p2-5-a", facts={"signal": {"no": False}})
        rid = row["id"]
        rdir = self.root / "runs-p25a" / rid
        r1 = run_dag_graph(g, store=self.store, run_id=rid, owner="w1",
                           generation=self.store.claim(rid, "w1"), run_dir=rdir)
        self.assertEqual(r1["state"], "FAILED", r1)
        tmap_before = {t["task_id"]: t for t in self.store.dag_tasks(rid)}
        self.assertEqual(tmap_before["f"]["status"], "FAILED")
        self.assertEqual(tmap_before["d1"]["status"], "BLOCKED")
        self.assertEqual(tmap_before["d2"]["status"], "BLOCKED")
        self.assertEqual(tmap_before["ub"]["status"], "BLOCKED",
                         "ub is an unrelated BLOCKED task not downstream of f")
        self.assertEqual(tmap_before["skip_src"]["status"], "SKIPPED")
        self.assertEqual(tmap_before["h"]["status"], "SUCCEEDED")
        self.assertIsNotNone(tmap_before["d1"]["output"])
        self.assertIsNotNone(tmap_before["d1"]["block_reason"])

        self.store.retry_dag_run(rid, task_id="f")
        self.assertEqual(self.store.run(rid)["state"], "QUEUED")
        tmap_after = {t["task_id"]: t for t in self.store.dag_tasks(rid)}
        for tid in ("f", "d1", "d2", "ub"):
            t = tmap_after[tid]
            self.assertEqual(t["status"], "PENDING", f"{tid} must be reset to PENDING")
            self.assertIsNone(t["output"], f"{tid} residual output must be cleared")
            self.assertIsNone(t["receipt_digest"], f"{tid} residual receipt_digest must be cleared")
            self.assertIsNone(t["wait_reason"], f"{tid} residual wait_reason must be cleared")
            self.assertIsNone(t["block_reason"], f"{tid} residual block_reason must be cleared")
            self.assertIsNone(t.get("skip_reason"))
        # Independent healthy branches SUCCEEDED / policy SKIPPED are preserved untouched.
        self.assertEqual(tmap_after["h"]["status"], "SUCCEEDED")
        self.assertIsNotNone(tmap_after["h"]["receipt_digest"])
        self.assertIsNotNone(tmap_after["h"]["output"])
        self.assertEqual(tmap_after["skip_src"]["status"], "SKIPPED")
        self.assertIsNotNone(tmap_after["skip_src"]["receipt_digest"])
        evs = self.store.run(rid)["events"]
        requeued_ids = {e["detail"]["task_id"] for e in evs if e["kind"] == "TASK_REQUEUED"}
        self.assertTrue({"f", "d1", "d2", "ub"}.issubset(requeued_ids),
                        "every reset task has a TASK_REQUEUED event")

        # Part B: single-task retry from run CANCELLED resets CANCELLED downstream.
        gb = {
            "schema": DAG_SCHEMA,
            "nodes": [eng_node("prep", params={"emit": {"p": 1}}), external_node("ext", ["prep"]),
                      eng_node("post", deps=["ext"], params={"emit": {"post": 1}})],
            "dependencies": {"prep": [], "ext": ["prep"], "post": ["ext"]},
        }
        rowb, _, _ = seed_raw_dag(self.store, self.pid, gb, "p2-5-b")
        rbid = rowb["id"]
        rbdir = self.root / "runs-p25b" / rbid
        rb1 = run_dag_graph(gb, store=self.store, run_id=rbid, owner="w1",
                            generation=self.store.claim(rbid, "w1"), run_dir=rbdir)
        self.assertEqual(rb1["state"], "WAITING_EXTERNAL")
        prep_digest = next(t["receipt_digest"] for t in self.store.dag_tasks(rbid)
                           if t["task_id"] == "prep")

        self.store.cancel_dag_run(rbid)
        self.assertEqual(self.store.run(rbid)["state"], "CANCELLED")
        st_cancel = {t["task_id"]: t["status"] for t in self.store.dag_tasks(rbid)}
        self.assertEqual(st_cancel, {"prep": "SUCCEEDED", "ext": "CANCELLED", "post": "CANCELLED"})

        self.store.retry_dag_run(rbid, task_id="ext")
        self.assertEqual(self.store.run(rbid)["state"], "QUEUED")
        self.assertEqual(self.store.run(rbid)["cancel_requested"], 0)
        st_after = {t["task_id"]: t for t in self.store.dag_tasks(rbid)}
        for tid in ("ext", "post"):
            t = st_after[tid]
            self.assertEqual(t["status"], "PENDING", f"{tid} CANCELLED downstream must reset to PENDING")
            self.assertIsNone(t["output"])
            self.assertIsNone(t["receipt_digest"])
            self.assertIsNone(t["wait_reason"])
            self.assertIsNone(t["block_reason"])
        self.assertEqual(st_after["prep"]["status"], "SUCCEEDED")
        self.assertEqual(st_after["prep"]["receipt_digest"], prep_digest,
                         "healthy SUCCEEDED branch receipt unchanged across cancelled task retry")

    def test_p2_7_resume_and_retry_deep_facts_and_external_race_exit_zero_no_failure_file(self):
        # Deep facts on resume_dag_run:
        g = {"schema": DAG_SCHEMA,
             "nodes": [eng_node("n1", cond={"all": [{"fact": "signal.go", "op": "eq", "value": True},
                                                   {"fact": "signal.v", "op": "eq", "value": 2}]})],
             "dependencies": {"n1": []}}
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "deep-facts",
                                 facts={"signal": {"go": True}})
        rid = row["id"]
        rdir = self.root / "runs-df" / rid
        # Initial facts missing signal.v -> condition fact missing -> park PAUSED.
        res1 = run_dag_graph(g, store=self.store, run_id=rid, owner="w1",
                             generation=self.store.claim(rid, "w1"), run_dir=rdir)
        self.assertEqual(res1["state"], "PAUSED")
        self.assertEqual(self.store.dag_tasks(rid)[0]["wait_reason"], "CONDITION_FACT_MISSING")
        self.store.resume_dag_run(rid, facts={"signal": {"v": 2}})
        merged_facts = self.store.dag_run(rid)["facts"]
        self.assertEqual(merged_facts["signal"], {"go": True, "v": 2},
                         "resume facts must deep-merge keeping nested signal.go")
        gen2 = self.store.claim(rid, "w2")
        res2 = run_dag_graph(g, store=self.store, run_id=rid, owner="w2", generation=gen2,
                             run_dir=rdir)
        self.assertEqual(res2["state"], "COMPLETE")

        # Worker vs external completion race -> child StateConflict exits 0, no worker-failure.
        svc = ApplicationService(str(self.root / "race-svc"), approved_roots=[str(self.root)])
        self.addCleanup(svc.close)
        spid = svc.create_project("race", "d")["id"]
        rg = {"schema": DAG_SCHEMA,
              "nodes": [eng_node("slow", params={"wait_marker": "go-race.txt"})],
              "dependencies": {"slow": []}}
        rrow, rpdg, _ = seed_raw_dag(svc.store, spid, rg, "race-key")
        rrid = rrow["id"]
        rdir_svc = service_mod._run_dir_for(svc, rrid)
        rdir_svc.mkdir(parents=True, exist_ok=True)
        sub = {"version": service_mod.RUN_SERVICE_VERSION, "run_id": rrid, "project_id": spid,
               "request_key": "race-key", "kind": "plan_dag", "scope": service_mod._DAG_SCOPE,
               "namespace": "engineering_fixture", "expected_plan_digest": rpdg,
               "plan_digest": rpdg, "plan_id": rrow["plan_id"], "stage_order": ["slow"],
               "summary": {}, "summary_digest": digest({}), "binding": {"kind": "plan_dag"},
               "binding_digest": digest({"kind": "plan_dag"}), "native_training": False}
        sub["submission_digest"] = digest(sub)
        service_mod._atomic_write_json(rdir_svc / "submission.json", sub, exclusive=True)

        sup = RunSupervisor(svc, lease_ttl=30, poll_interval=0.05)
        self.addCleanup(sup.stop, 10.0)
        results = []

        def run_sup():
            results.append(sup.supervise_run(rrid))

        import threading
        t = threading.Thread(target=run_sup, daemon=True)
        t.start()
        # Wait until worker is executing slow (waiting marker file written).
        deadline = time.monotonic() + 20.0
        marker = rdir_svc / "dag-waiting-slow-1.json"
        while not marker.is_file() and time.monotonic() < deadline:
            time.sleep(0.03)
        self.assertTrue(marker.is_file(), "worker child reached blocking task handler")
        # External actor commits run FAILED via public StateStore.finish using current owner/gen
        # BEFORE worker finishes (external completion wins transaction race).
        cur = svc.store.run(rrid)
        svc.store.finish(rrid, cur["owner"], cur["generation"], "FAILED", "external winner finished")
        t.join(20.0)
        self.assertFalse(t.is_alive(), "supervise_run thread returned")
        self.assertEqual(sup.exit_codes.get(rrid), 0,
                         "losing worker hitting StateConflict after external finish must exit 0")
        self.assertFalse(list(rdir_svc.glob("worker-failure-*.json")),
                         "no worker-failure file written on concurrent external completion")
        final = svc.store.run(rrid)
        self.assertEqual(final["state"], "FAILED")
        self.assertEqual(final["detail"], "external winner finished")
        self.assertEqual(final["events"][-1]["kind"], "FAILED")


class ServerLogRedactionParityTests(unittest.TestCase):
    """R4 review (06B P2): the server redacts secrets embedded in log/detail VALUES.

    Expected strings are frozen from the client's redactLogText (apps/web/src/api.ts)
    so both layers stay pattern-for-pattern equivalent and idempotent.
    """
    _VECTORS = (
        ("password: 'quoted-secret' x=\"a b\" token=abc {\"api_key\": \"k\"}",
         "password: \"***REDACTED***\" x=\"a b\" token=***REDACTED*** {\"api_key\": \"***REDACTED***\"}"),
        ("password: 'quoted-secret' token=abc Bearer abcd1234",
         "password: \"***REDACTED***\" token=***REDACTED*** Bearer ***REDACTED***"),
        ("token=supersecret123 api_key=abcd1234 Authorization: Bearer QmVhcmVyLXNlY3JldA"
         " https://deploy:pwned-pass@host.invalid/repo sk-live-abcdefghijklmnop"
         " ghp_zzzzzzzzzzzzzzzzzzzz AKIAQQQQQQQQQQQQQQQQ"
         " -----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY----- tail-note",
         "token=***REDACTED*** api_key=***REDACTED*** Authorization: ***REDACTED*** ***REDACTED***"
         " https://deploy:***REDACTED***@host.invalid/repo ***REDACTED*** ***REDACTED***"
         " ***REDACTED*** ***REDACTED*** tail-note"),
        ("rows=12 loss=0.5 tokens_per_step=256 step 3/4 ok", "rows=12 loss=0.5 tokens_per_step=256 step 3/4 ok"),
    )

    def test_server_value_redaction_matches_frozen_client_vectors_and_is_idempotent(self):
        for source, expected in self._VECTORS:
            with self.subTest(source=source[:40]):
                once = service_mod._redact_log_text(source)
                self.assertEqual(once, expected)
                self.assertEqual(service_mod._redact_log_text(once), expected)
                self.assertEqual(service_mod._redact_dag_detail({"text": source, "n": 7}),
                                 {"text": expected, "n": 7})

    def test_redaction_never_touches_structured_non_string_values(self):
        detail = {"metrics": [{"step": 3, "loss": 0.5, "ok": True, "none": None}],
                  "password": "hunter2", "TEXT": "token=abc"}
        self.assertEqual(service_mod._redact_dag_detail(detail),
                         {"metrics": [{"step": 3, "loss": 0.5, "ok": True, "none": None}],
                          "password": "***REDACTED***", "TEXT": "token=***REDACTED***"})

    # Delta-4 review (06B P3): decisions frozen from the client's redactSecrets
    # (sensitiveDagKey + safeTokenCountKey) over the same key list, True = whole value redacted.
    _KEY_DECISIONS = {
        "password": True, "passwd": True, "secret": True, "private_key": True, "privatekey": True,
        "passphrase": True, "api_key": True, "apikey": True, "credential": True, "hmac": True,
        "token": True, "authorization": True, "cookie": True, "client_secret": True, "access_key": True,
        "auth": True, "pwd": True, "bearer": True, "AUTH": True, "Pwd": True, "BEARER": True,
        "Cookie": True, "Authorization": True, "session_cookie": True, "http_authorization": True,
        "max_tokens": True, "tokens": True, "token_count": True, "n_tokens": True, "num_tokens": True,
        "tokens_used": True, "total_tokens": True, "supervised_tokens": True, "generated_tokens": True,
        "prompt_tokens": True, "new_tokens": True, "input_tokens": True, "output_tokens": True,
        "training_authorization": True, "tokenizer": True, "tokenzier": True, "Token_Count": True,
        "MAX_TOKENS": True, "Tokens": True, "api_keys": True, "bearer_token": True,
        "training_authorized": False, "authority": False, "authenticity": False, "authenticity_basis": False,
        "authorities": False, "authority_semantics": False, "csrf": False, "session": False,
        "note": False, "text": False, "rows": False, "count": False, "public_key": False, "key": False,
        "authored_by": False, "pwds": False,
    }
    _SAFE_COUNTERS = ("max_tokens", "tokens", "token_count", "n_tokens", "num_tokens", "tokens_used",
                      "total_tokens", "supervised_tokens")

    def test_server_key_redaction_matches_frozen_client_decisions(self):
        value = "value-1234567890"
        for key, redacted in self._KEY_DECISIONS.items():
            with self.subTest(key=key):
                out = service_mod._redact_dag_detail({key: value, "n": 7})
                self.assertEqual(out[key], "***REDACTED***" if redacted else value)
                self.assertEqual(out["n"], 7)
        # Only the client's safe token-count keys keep numeric/null values; any other
        # "token"-named counter (generated_tokens, ...) is redacted whole on both layers.
        for key in self._SAFE_COUNTERS:
            self.assertEqual(service_mod._redact_dag_detail({key: 7})[key], 7, key)
            self.assertIsNone(service_mod._redact_dag_detail({key: None})[key], key)
            self.assertEqual(service_mod._redact_dag_detail({key: "7"})[key], "***REDACTED***", key)
        for key in ("generated_tokens", "prompt_tokens", "new_tokens", "input_tokens", "output_tokens",
                    "tokenizer", "api_keys", "bearer_token", "session_cookie", "http_authorization"):
            self.assertEqual(service_mod._redact_dag_detail({key: 7})[key], "***REDACTED***", key)
            self.assertEqual(service_mod._redact_dag_detail({key: None})[key], "***REDACTED***", key)


if __name__ == "__main__":
    unittest.main()
