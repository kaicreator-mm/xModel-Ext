"""R6 06A P2 closeout tests (stage_result deep links, FAILED resume actions, reconcile hygiene)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "workflow"))

from xmodel_ext.api import create_app
from xmodel_ext.contracts import canonical, digest
from xmodel_ext.contracts.template_graph import DAG_SCHEMA
from xmodel_ext.workflow.engine import run_dag_graph
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.workflow.state import StateStore

from test_r6_durable_engine import eng_node, external_node, seed_raw_dag


class P2CloseoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.svc = ApplicationService(str(self.root / "app"), approved_roots=[str(self.root)])
        self.addCleanup(self.svc.close)
        self.pid = self.svc.create_project("p2-close", "d")["id"]

    def test_p2_1_stage_result_and_run_stages_current_receipts_and_external_outputs(self):
        client = TestClient(create_app(self.svc, allowed_hosts=("testserver", "127.0.0.1")))

        # Part A: task retried -> new attempt 2 receipt & artifact is current; old attempt 1
        # artifact deleted -> store.run()['stages'] and stage_result must use attempt 2 (no 404).
        g = {"schema": DAG_SCHEMA, "nodes": [
            eng_node("a", params={"emit": {"v": 1}}),
            eng_node("b", params={"emit": {"v": 2}})], "dependencies": {"a": [], "b": []}}
        row, _, _ = seed_raw_dag(self.svc.store, self.pid, g, "p2-stage-cur")
        rid = row["id"]
        rdir = self.svc.root / "runs" / rid
        calls = {"a": 0, "b": 0}

        def h(ctx):
            calls[ctx.task_id] += 1
            if ctx.task_id == "b" and calls["b"] == 1:
                raise RuntimeError("b fails once")
            return {"task": ctx.task_id, "n": calls[ctx.task_id]}

        run_dag_graph(g, store=self.svc.store, run_id=rid, owner="w1",
                      generation=self.svc.store.claim(rid, "w1"), run_dir=rdir, handlers={"engineering.cpu_scripted": h})
        a1_rc = self.svc.store.dag_stage_receipts(rid)["a"]
        a1_path = rdir / a1_rc["artifact"]["path"]
        a1_path.unlink()  # old attempt 1 artifact file removed

        # Authorize retry of failed b plus a: delete+resume fails a verification -> retry a -> complete.
        self.svc.store.resume_dag_run(rid)
        run_dag_graph(g, store=self.svc.store, run_id=rid, owner="w2",
                      generation=self.svc.store.claim(rid, "w2"), run_dir=rdir,
                      handlers={"engineering.cpu_scripted": h})
        self.svc.store.retry_dag_run(rid, task_id="a")
        run_dag_graph(g, store=self.svc.store, run_id=rid, owner="w3",
                      generation=self.svc.store.claim(rid, "w3"), run_dir=rdir,
                      handlers={"engineering.cpu_scripted": h})

        st_row = self.svc.store.run(rid)
        self.assertEqual(st_row["state"], "COMPLETE")
        a_entry = next(s for s in st_row["stages"] if s["stage_id"] == "a")
        self.assertEqual(a_entry["receipt"].get("attempt"), 2,
                         "store.run()['stages'] exposes current attempt 2 receipt, not attempt 1")
        self.assertFalse(a1_path.exists(), "attempt 1 artifact file still absent on disk")

        sr = self.svc.stage_result(rid, "a")
        self.assertEqual(sr["receipt"].get("attempt"), 2)
        self.assertEqual(sr["result"]["outputs"], {"task": "a", "n": 2},
                         "stage_result deep link resolves current attempt 2 artifact without 404")
        http_sr = client.get(f"/api/v1/runs/{rid}/stages/a")
        self.assertEqual(http_sr.status_code, 200, http_sr.text)
        self.assertEqual(http_sr.json()["result"]["outputs"], {"task": "a", "n": 2})

        # Part B: external SUCCEEDED receipt has no artifact.path -> returns outputs directly.
        gx = {"schema": DAG_SCHEMA, "nodes": [
            eng_node("x", params={"emit": {"x": 1}}), external_node("ext", ["x"])],
            "dependencies": {"x": [], "ext": ["x"]}}
        rx, _, _ = seed_raw_dag(self.svc.store, self.pid, gx, "p2-stage-ext")
        rxid = rx["id"]
        # Prepare plan_dag submission via svc flow not needed for stage_result (uses store + run_dir).
        rdir_x = self.svc.root / "runs" / rxid
        run_dag_graph(gx, store=self.svc.store, run_id=rxid, owner="w1",
                      generation=self.svc.store.claim(rxid, "w1"), run_dir=rdir_x)
        # Use service helper path directly by setting state and handoff via store+service accept:
        # Use a full plan flow through service helpers is overkill; commit external return via store
        # and then verify service.stage_result handles no artifact.path receipt.
        from xmodel_ext.workflow.engine import build_external_task_receipt, verify_dag_task_receipt
        hid = next(t["handoff_id"] for t in self.svc.store.dag_tasks(rxid) if t["task_id"] == "ext")
        mdg = digest({"m": "ext-out"})
        from xmodel_ext.workflow.service import _handoff_preview_digest
        pv_id = _handoff_preview_digest(hid, mdg, "1", digest({"ret": 9}))
        self.svc.store.preview_dag_handoff(hid, manifest_digest=mdg, mapping_revision=1,
            preview_digest=pv_id, preview_payload={"manifest_digest": mdg, "payload_digest": digest({"ret": 9}),
                                                  "payload": {"ret": 9}, "mapping_revision": 1})
        rrow_x = self.svc.store.run(rxid)
        dr_x = self.svc.store.dag_run(rxid)
        outputs = {"ret": 9}
        ext_rc = build_external_task_receipt(
            run_id=rxid, plan_id=rrow_x["plan_id"], plan_digest=dr_x["plan_digest"],
            graph_digest=dr_x["graph_digest"], task_id="ext", input_digest=digest({"i": "e"}),
            upstream_receipt_digests=[], outputs=outputs, source="external_return",
            handoff_id=hid, manifest_digest=mdg)
        self.assertNotIn("path", ext_rc["artifact"])
        self.svc.store.commit_external_task_result(
            rxid, "ext", ext_rc, source="external_return",
            verify_artifact=lambda r: verify_dag_task_receipt(rdir_x, rxid, rrow_x["plan_id"], "ext", r),
            handoff_id=hid, preview_digest=pv_id, manifest_digest=mdg, mapping_revision="1",
            run_dir=rdir_x)

        sr_ext = self.svc.stage_result(rxid, "ext")
        self.assertEqual(sr_ext["result"], outputs, "external stage_result returns outputs directly")
        http_ext = client.get(f"/api/v1/runs/{rxid}/stages/ext")
        self.assertEqual(http_ext.status_code, 200, http_ext.text)
        self.assertEqual(http_ext.json()["result"], outputs)
        # Unknown stage still raises KeyError (404 contract preserved).
        with self.assertRaises(KeyError):
            self.svc.stage_result(rxid, "does_not_exist")
        self.assertEqual(client.get(f"/api/v1/runs/{rxid}/stages/does_not_exist").status_code, 404)

    def test_p2_2_failed_resume_actions_consistency_and_cancelled_requeue(self):
        nodes = [
            eng_node("f", params={"fail_with": "boom"}),
            eng_node("down", deps=["f"], params={"emit": {"d": 1}}),
            eng_node("ok", params={"emit": {"ok": 1}}),
        ]
        from xmodel_ext.contracts.template_graph import TemplateRevision
        t = TemplateRevision(
            project_id=self.pid, template_id="p2-actions", revision=1, title="P2 act",
            slots=[{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            nodes=nodes, parameters={"seed": {"type": "integer", "default": 0, "minimum": 0}},
            metadata={"task_type": "data"})
        self.svc.template_save(self.pid, t.to_dict())
        prev = self.svc.plan_compiler_preview(self.pid, {"template": t.to_dict()}, {})
        pdg, pfdg = prev["plan_digest"], prev["preflight_digest"]
        plid = prev["plan"]["plan_id"]
        self.svc.plan_compiler_save(self.pid, {"template": t.to_dict()}, {}, preview_digest=pdg)
        conf = self.svc.plan_compiler_confirm(self.pid, plid, plan_digest=pdg,
                                              preflight_digest=pfdg, confirmed=True)
        hold = self.svc.plan_compiler_run_submit(self.pid, plid, plan_digest=pdg,
                                                 preflight_digest=pfdg, confirmed=True,
                                                 request_key="p2-act-k", confirmation_id=conf["confirmation_id"])
        disp = self.svc.plan_compiler_dispatch(self.pid, plid, run_id=hold["run_id"],
                                               confirmed=True, background=False)
        rid = disp["run_id"]
        fin1 = self.svc.supervise_dag_run(rid)
        self.assertEqual(fin1["state"], "FAILED")
        self.assertIn("resume", fin1["available_actions"])
        self.assertIn("retry", fin1["available_actions"])
        self.assertIs(fin1["resume_available"], True)
        self.assertIs(fin1["retry_available"], True)
        self.assertIs(fin1["cancel_available"], False)

        # Mark one task CANCELLED (concurrent branch cancellation) alongside FAILED run and
        # verify resume_dag_run FAILED requeue includes CANCELLED too.
        with self.svc.store._tx() as db:
            db.execute("UPDATE dag_tasks SET status='CANCELLED',wait_reason='CANCELLED' "
                       "WHERE run_id=? AND task_id='ok'", (rid,))
        resumed = self.svc.store.resume_dag_run(rid)
        self.assertEqual(resumed["state"], "QUEUED")
        tmap = {x["task_id"]: x for x in self.svc.store.dag_tasks(rid)}
        self.assertEqual(tmap["ok"]["status"], "PENDING",
                         "resume_dag_run from FAILED must also requeue CANCELLED tasks")
        self.assertIsNone(tmap["ok"]["wait_reason"])

        # CANCELLED runs still not directly resumable via resume action flag.
        self.svc.store.cancel_dag_run(rid)
        vc = self.svc.project_run_status(self.pid, rid)
        self.assertEqual(vc["state"], "CANCELLED")
        self.assertIs(vc["resume_available"], False)
        self.assertNotIn("resume", vc["available_actions"])
        self.assertIn("retry", vc["available_actions"])

    def test_p2_3_reconcile_no_illegal_interrupt_or_post_terminal_events_abort_no_empty_event(self):
        # 1. reconcile_dag_after_exit on terminal run with leftover RUNNING task_attempt:
        #    must NOT write dag_tasks status='INTERRUPTED', must NOT write outcome='INTERRUPTED',
        #    and must append ZERO events after terminal event (idempotent on repeat).
        g = {"schema": DAG_SCHEMA,
             "nodes": [eng_node("s", params={"emit": {"s": 1}})], "dependencies": {"s": []}}
        row, _, _ = seed_raw_dag(self.svc.store, self.pid, g, "p2-recon")
        rid = row["id"]
        rdir = self.svc.root / "runs" / rid
        gen = self.svc.store.claim(rid, "w1", ttl=60)
        lm = self.svc.store.leases
        jid = "dj-p2-recon"
        lm.enqueue(jid, self.pid, kind="cpu", run_id=rid)
        gr = lm.acquire(jid, owner="w1", ttl_seconds=60)
        att = self.svc.store.begin_dag_attempt(
            rid, "w1", gen, "s", job_id=jid, lease_generation=gr.generation,
            lease_id=gr.lease_id, lease_owner="w1", input_digest=digest({"i": 1}),
            expires_at=gr.expires_at)
        # External actor finishes run FAILED while attempt still RUNNING -> then reconcile_after_exit.
        self.svc.store.finish(rid, "w1", gen, "FAILED", "external terminal before attempt cleanup")
        self.svc.store.reconcile_dag_after_exit(rid)
        snap1 = self.svc.store.run(rid)
        self.assertEqual(snap1["state"], "FAILED")
        self.assertEqual(snap1["events"][-1]["kind"], "FAILED")
        self.assertNotIn("INTERRUPTED", [t["status"] for t in self.svc.store.dag_tasks(rid)],
                         "reconcile_dag_after_exit must never write dag_tasks status INTERRUPTED")
        self.assertNotEqual(self.svc.store.dag_run(rid)["outcome"], "INTERRUPTED",
                            "dag_runs.outcome must never be INTERRUPTED")
        # Repeat -> completely idempotent, still zero new events and no INTERRUPTED task.
        self.svc.store.reconcile_dag_after_exit(rid)
        self.svc.store.reconcile_dag_after_exit(rid)
        snap2 = self.svc.store.run(rid)
        self.assertEqual(snap2["events"], snap1["events"], "reconcile after terminal appends no events")
        self.assertNotIn("INTERRUPTED", [t["status"] for t in self.svc.store.dag_tasks(rid)])

        # Also non-terminal INTERRUPTED run with pause_requested -> PAUSED and outcome stays None/NULL.
        g2 = {"schema": DAG_SCHEMA,
              "nodes": [eng_node("n", params={"emit": {"n": 1}})], "dependencies": {"n": []}}
        row2, _, _ = seed_raw_dag(self.svc.store, self.pid, g2, "p2-recon-nonterm")
        rid2 = row2["id"]
        gen2 = self.svc.store.claim(rid2, "w2", ttl=60)
        # Set pause_requested and simulate worker exit INTERRUPTED with RUNNING attempt.
        lm.enqueue("dj-p2-recon2", self.pid, kind="cpu", run_id=rid2)
        gr2 = lm.acquire("dj-p2-recon2", owner="w2", ttl_seconds=60)
        att2 = self.svc.store.begin_dag_attempt(
            rid2, "w2", gen2, "n", job_id="dj-p2-recon2", lease_generation=gr2.generation,
            lease_id=gr2.lease_id, lease_owner="w2", input_digest=digest({"i": 2}),
            expires_at=gr2.expires_at)
        with self.svc.store._tx() as db:
            db.execute("UPDATE dag_runs SET pause_requested=1 WHERE run_id=?", (rid2,))
            db.execute("UPDATE runs SET state='INTERRUPTED',owner=NULL,expires=NULL WHERE id=?", (rid2,))
        self.svc.store.reconcile_dag_after_exit(rid2)
        self.assertEqual(self.svc.store.run(rid2)["state"], "PAUSED")
        self.assertIsNone(self.svc.store.dag_run(rid2)["outcome"])

        # 2. abort_dag_attempt when task NOT changed must not emit empty TASK_* event.
        row3, _, _ = seed_raw_dag(self.svc.store, self.pid,
                                  {"schema": DAG_SCHEMA,
                                   "nodes": [eng_node("t", params={"emit": {"t": 1}})],
                                   "dependencies": {"t": []}}, "p2-abort")
        rid3 = row3["id"]
        gen3 = self.svc.store.claim(rid3, "w3", ttl=60)
        lm.enqueue("dj-p2-abort", self.pid, kind="cpu", run_id=rid3)
        gr3 = lm.acquire("dj-p2-abort", owner="w3", ttl_seconds=60)
        att3 = self.svc.store.begin_dag_attempt(
            rid3, "w3", gen3, "t", job_id="dj-p2-abort", lease_generation=gr3.generation,
            lease_id=gr3.lease_id, lease_owner="w3", input_digest=digest({"i": 3}),
            expires_at=gr3.expires_at)
        # Case a: task_status=None -> attempt aborted but task unchanged -> no TASK_* event.
        n_ev_a = len(self.svc.store.run(rid3)["events"])
        r_ab = self.svc.store.abort_dag_attempt(rid3, "w3", gen3, att3["attempt_id"],
                                                attempt_status="INTERRUPTED", task_status=None)
        self.assertTrue(r_ab["changed"])
        self.assertFalse(r_ab["task_changed"])
        self.assertEqual(len(self.svc.store.run(rid3)["events"]), n_ev_a,
                         "abort without task change must not append empty TASK_* event")

        # Case b: task row already non-RUNNING (externally settled) while attempt RUNNING -> no task mutation & no empty event.
        lm.enqueue("dj-p2-abort-b", self.pid, kind="cpu", run_id=rid3)
        self.svc.store.reconcile_dag_attempts(rid3, include_live=True)
        gr3b = lm.acquire("dj-p2-abort-b", owner="w3", ttl_seconds=60)
        att3b = self.svc.store.begin_dag_attempt(
            rid3, "w3", gen3, "t", job_id="dj-p2-abort-b", lease_generation=gr3b.generation,
            lease_id=gr3b.lease_id, lease_owner="w3", input_digest=digest({"i": 4}),
            expires_at=gr3b.expires_at)
        with self.svc.store._tx() as db:
            db.execute("UPDATE dag_tasks SET status='CANCELLED' WHERE run_id=? AND task_id='t'", (rid3,))
        n_ev_b = len(self.svc.store.run(rid3)["events"])
        r_b = self.svc.store.abort_dag_attempt(rid3, "w3", gen3, att3b["attempt_id"],
                                               attempt_status="INTERRUPTED", task_status="PENDING")
        self.assertFalse(r_b["task_changed"])
        self.assertEqual(self.svc.store.dag_tasks(rid3)[0]["status"], "CANCELLED",
                         "non-RUNNING task status must not be overwritten by stale attempt abort")
        self.assertEqual(len(self.svc.store.run(rid3)["events"]), n_ev_b)
        # Release rid3 run ownership before claiming positive-control run (single RUNNING slot).
        self.svc.store.cancel_owned_dag_run(rid3, "w3", gen3, "cleanup case b fixture run")

        # Positive control: task actually changes -> exactly one matching event.
        row4, _, _ = seed_raw_dag(self.svc.store, self.pid,
                                  {"schema": DAG_SCHEMA,
                                   "nodes": [eng_node("z", params={"emit": {"z": 1}})],
                                   "dependencies": {"z": []}}, "p2-abort-pos")
        rid4 = row4["id"]
        gen4 = self.svc.store.claim(rid4, "w4", ttl=60)
        lm.enqueue("dj-p2-abort-pos", self.pid, kind="cpu", run_id=rid4)
        gr4 = lm.acquire("dj-p2-abort-pos", owner="w4", ttl_seconds=60)
        att4 = self.svc.store.begin_dag_attempt(
            rid4, "w4", gen4, "z", job_id="dj-p2-abort-pos", lease_generation=gr4.generation,
            lease_id=gr4.lease_id, lease_owner="w4", input_digest=digest({"i": 5}),
            expires_at=gr4.expires_at)
        n_ev_c = len(self.svc.store.run(rid4)["events"])
        r_pos = self.svc.store.abort_dag_attempt(rid4, "w4", gen4, att4["attempt_id"],
                                                 attempt_status="CANCELLED", task_status="CANCELLED")
        self.assertTrue(r_pos["task_changed"])
        self.assertEqual(self.svc.store.dag_tasks(rid4)[0]["status"], "CANCELLED")
        evs_new = self.svc.store.run(rid4)["events"][n_ev_c:]
        self.assertEqual([e["kind"] for e in evs_new], ["TASK_CANCELLED"])


    def test_p2_1b_legacy_test_worker_stage_result_deep_link_unchanged(self):
        # Legacy test_worker receipts have top-level path/bytes/sha256 and no artifact dict;
        # stage_result must keep exact legacy file-read path (HTTP 200, never 409).
        from xmodel_ext.workflow.service import _TEST_STAGE_IDS
        cfg = {"stage_steps": {"stage_a": 1, "stage_b": 2, "stage_c": 3},
               "step_tokens": {"1": 5, "2": 6, "3": 7}}
        pf = self.svc.run_plan_preflight(self.pid, kind="test_worker", _test_binding=cfg)
        self.assertEqual(pf["state"], "PLANNABLE", pf.get("reasons"))
        sub = self.svc.submit_run(self.pid, "legacy-stage-deep", expected_plan_digest=pf["plan_digest"],
                                  expected_preflight_digest=pf["preflight_digest"],
                                  confirmed=True, background=False)
        fin = self.svc.supervise_run(sub["run_id"])
        self.assertEqual(fin["state"], "COMPLETE", fin.get("detail"))
        rid = sub["run_id"]
        client = TestClient(create_app(self.svc, allowed_hosts=("testserver", "127.0.0.1")))
        for sid in _TEST_STAGE_IDS:
            sr = self.svc.stage_result(rid, sid)
            self.assertEqual(sr["stage_id"], sid)
            self.assertEqual(sr["result"]["stage_id"], sid)
            self.assertEqual(sr["result"]["format"], "r45-stage-artifact-v1")
            r = client.get(f"/api/v1/runs/{rid}/stages/{sid}")
            self.assertEqual(r.status_code, 200, f"{sid} legacy deep link failed: {r.status_code} {r.text}")
            self.assertEqual(r.json()["result"]["stage_id"], sid)


if __name__ == "__main__":
    unittest.main()
