"""R6 06A durable execution engine unit and fault-injection/replay tests (CPU only).

Covers planDigest+requestKey -> Run+Attempt+Event, double-click idempotency and
conflict rejection, power-loss / worker kill / crash-after-commit replay, service
restart durability, duplicate task commits, cancel race transaction arbitration,
conditional policy skip vs failure propagation, external waits with lease release
and human gates, and stale/expired worker + 07B lease_generation fencing.

Never starts real training or touches GPU/V100 queues.
"""
import hashlib
import json
import os
import signal
import tempfile
import threading
import time
import unittest
from pathlib import Path

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.contracts import RunSpec, canonical, digest
from xmodel_ext.contracts.template_graph import DAG_SCHEMA, is_policy_skip, policy_skip_receipt, TemplateRevision
from xmodel_ext.workflow import service as service_mod
from xmodel_ext.workflow.engine import (
    build_external_task_receipt,
    run_dag_graph,
    prepare_dag_graph,
    verify_dag_task_receipt,
)
from xmodel_ext.workflow.service import ApplicationService, RunSupervisor
from xmodel_ext.workflow.state import StateConflict, StateStore


def eng_node(nid, *, deps=(), depends_raw=None, cond=None, params=None, join=None):
    n = {
        "id": nid, "kind": "capability", "capability": "engineering.cpu_scripted",
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"out": {"type": "DatasetRevision"}},
        "inputs": {}, "parameters": params if params is not None else {"emit": {"tag": nid}},
    }
    if depends_raw is not None:
        n["depends_on"] = depends_raw
    elif deps:
        n["depends_on"] = list(deps)
    if cond is not None:
        n["condition"] = cond
    if join is not None:
        n["join"] = join
    return n


def external_node(nid, deps, channel="local_folder"):
    return {
        "id": nid, "kind": "external", "depends_on": list(deps),
        "handoff": {"channel": channel},
        "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
        "output_ports": {"receipt": {"type": "DatasetRevision"}}, "inputs": {},
    }


def human_node(nid, deps):
    return {
        "id": nid, "kind": "human", "depends_on": list(deps),
        "human": {"review_kind": "manual_review"},
        "output_ports": {"receipt": {"type": "DatasetRevision"}},
        "inputs": {}, "parameters": {},
    }


def make_engine_run_spec(project_id, plan_digest, graph_digest):
    return RunSpec.create(project_id, "engineering_fixture", digest({"engine": "06a-test"}),
                          {"plan_digest": plan_digest}, {"dag.engine": "r6-06a-dag-engine-v1"},
                          {"plan_digest": plan_digest, "graph_digest": graph_digest,
                           "scope": "R6_06A_DAG"})


def make_plan_digest(tag="plan-a"):
    return digest({"test-plan": tag})


def seed_raw_dag(store, project_id, graph, request_key, *, plan_digest=None, facts=None,
                 run_id=None, task_specs=None):
    plan_digest = plan_digest or make_plan_digest()
    prepared = prepare_dag_graph(graph)
    spec = make_engine_run_spec(project_id, plan_digest, prepared["graph_digest"])
    internal_key = digest({"r6-06a-test-internal-key": True, "project_id": project_id,
                           "public_request_key": request_key})
    req_digest = digest({"project_id": project_id, "plan_digest": plan_digest,
                         "public_request_key": request_key})
    meta = {
        "project_id": project_id, "plan_digest": plan_digest, "plan_id": "plan-" + plan_digest[:8],
        "graph_digest": prepared["graph_digest"], "graph": graph,
        "public_request_key": request_key, "request_digest": req_digest,
        "facts": facts or {}, "options": {},
    }
    if task_specs is None:
        task_specs = [{"task_id": n["id"], "kind": n.get("kind") or "capability",
                       "human_gate": 1 if n.get("kind") == "human" else 0}
                      for n in prepared["nodes"]]
    row = store.start_dag_run(spec, internal_key, meta, task_specs, run_id=run_id)
    return row, plan_digest, graph


def run_in_process(store, run_id, graph, run_dir, *, owner="worker-a", facts=None, handlers=None):
    row = store.claim(run_id, owner, ttl=60)
    return run_dag_graph(graph, store=store, run_id=run_id, owner=owner, generation=row,
                         run_dir=run_dir, facts=facts, handlers=handlers)


class DurableEngineCoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clock = [1000.0]
        self.store = StateStore(self.root / "workspace.sqlite3", clock=lambda: self.clock[0])
        self.pid = self.store.create_project("core-a", "domain")["id"]
        self.other_pid = self.store.create_project("core-b", "domain")["id"]

    def _receipt(self, row, task_id, outputs, attempt=1):
        return {
            "format": "r6-06a-task-receipt-v1", "run_id": row["id"], "plan_id": row["plan_id"],
            "plan_digest": self.store.dag_run(row["id"])["plan_digest"],
            "graph_digest": self.store.dag_run(row["id"])["graph_digest"],
            "task_id": task_id, "stage_id": task_id, "attempt": attempt, "status": "SUCCEEDED",
            "source": "cpu_handler", "handler": "engineering.pass",
            "input_digest": digest({"in": task_id, "attempt": attempt}),
            "outputs": outputs, "output_digest": digest(outputs),
            "artifact": {"path": "unused", "sha256": "0" * 64, "bytes": 1},
            "training_authorized": False, "cpu_engineering": True, "native_training": False,
        }

    def test_acquire_task_lease_exception_paths_no_nameerror_and_no_cross_owner_theft(self):
        from unittest import mock
        from xmodel_ext.workflow import engine as engine_mod
        from xmodel_ext.workflow.leases import LeaseUnavailable

        g = {"schema": DAG_SCHEMA,
             "nodes": [{"id": "t1", "kind": "capability",
                        "capability": "engineering.cpu_scripted", "parameters": {"emit": {"ok": 1}}}],
             "dependencies": {"t1": []}}
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "lease-exc-paths")
        rid = row["id"]
        job_id = engine_mod.dag_task_job_id(rid, "t1")
        lm = self.store.leases
        run_dir = self.root / "runs-lease-exc" / rid

        # Case A: REAL live unexpired 07B lease held by another owner token -> TASK_LEASE_BUSY
        # LeaseUnavailable result, never stolen/released, and full run_dag_graph parks cleanly.
        lm.enqueue(job_id, self.pid, kind="cpu", run_id=rid)
        held = lm.acquire(job_id, owner="external-live-holder", ttl_seconds=60)
        grant_or_none, err = engine_mod._acquire_task_cpu_lease(
            self.store, job_id, self.pid, rid, "worker-current", 60, None)
        self.assertIsNone(grant_or_none)
        self.assertIsInstance(err, LeaseUnavailable)
        self.assertEqual(err.code, "TASK_LEASE_BUSY")
        self.assertTrue(lm.can_commit(job_id, "external-live-holder", held.generation),
                        "another live owner's lease must never be force-released")

        res = run_in_process(self.store, rid, g, run_dir)
        self.assertEqual(res["state"], "PAUSED", res)
        self.assertEqual(res["tasks"]["t1"], "PENDING")
        t1_row = next(t for t in self.store.dag_tasks(rid) if t["task_id"] == "t1")
        self.assertEqual(t1_row["wait_reason"], "TASK_LEASE_BUSY")
        self.assertIsNone(self.store.run(rid)["owner"], "parked run releases runs lease cleanly")
        self.assertTrue(lm.can_commit(job_id, "external-live-holder", held.generation))

        # Case B: bottom acquire except (LeaseUnavailable, StateConflict) paths hit directly
        # on a fresh unoccupied job_id so flow reaches lm.acquire.
        job_b = engine_mod.dag_task_job_id(rid, "t_case_b")
        lm.enqueue(job_b, self.pid, kind="cpu", run_id=rid)
        for injected in (LeaseUnavailable("APPROVAL_REQUIRED", "forced acquire denial", {}),
                         StateConflict("forced acquire StateConflict")):
            with mock.patch.object(lm, "acquire", side_effect=injected):
                g_none, e_out = engine_mod._acquire_task_cpu_lease(
                    self.store, job_b, self.pid, rid, "worker-current", 60, None)
            self.assertIsNone(g_none)
            self.assertIs(e_out, injected, "must return original exception, never NameError")

        # Full in-process run with acquire raising LeaseUnavailable -> parks cleanly, no crash.
        self.store.resume_dag_run(rid)
        with mock.patch.object(lm, "acquire",
                               side_effect=LeaseUnavailable("TASK_LEASE_BUSY", "forced", {})):
            gen = self.store.claim(rid, "w2")
            out_b = run_dag_graph(g, store=self.store, run_id=rid, owner="w2", generation=gen,
                                  run_dir=run_dir)
        self.assertEqual(out_b["state"], "PAUSED")
        ev_kinds = [e["kind"] for e in self.store.run(rid)["events"]]
        self.assertNotIn("STAGE_FAILED", ev_kinds,
                         "infrastructure lease wait must not be recorded as task STAGE_FAILED")

        # Case C: lm.release raising StateConflict inside orphaned own-run attempt lease
        # retirement is caught (no NameError). Needs a task_attempts row for (job, gen).
        row_c, _, _ = seed_raw_dag(self.store, self.pid, g, "lease-exc-case-c")
        rid_c = row_c["id"]
        gen_c = self.store.claim(rid_c, "w-self")
        job2 = engine_mod.dag_task_job_id(rid_c, "t1")
        lm.enqueue(job2, self.pid, kind="cpu", run_id=rid_c)
        held_own = lm.acquire(job2, owner="w-self", ttl_seconds=60)
        att_c = self.store.begin_dag_attempt(
            rid_c, "w-self", gen_c, "t1", job_id=job2, lease_generation=held_own.generation,
            lease_id=held_own.lease_id, lease_owner="w-self",
            input_digest=digest({"in": "case-c"}), expires_at=held_own.expires_at)
        self.assertIsNotNone(att_c)
        with mock.patch.object(lm, "release", side_effect=StateConflict("simulated release race")):
            g2, e2 = engine_mod._acquire_task_cpu_lease(
                self.store, job2, self.pid, rid_c, "w-self", 60, None)
        self.assertIsNone(g2)
        self.assertIsInstance(e2, LeaseUnavailable)
        self.assertTrue(lm.can_commit(job2, "w-self", held_own.generation))

        # Case D: lm.retry raising StateConflict race is caught and proceeds to acquire cleanly.
        job3 = "dj-retry-race-test"
        lm.enqueue(job3, self.pid, kind="cpu", run_id=rid)
        held3 = lm.acquire(job3, owner="w-self", ttl_seconds=60)
        lm.release(job3, "w-self", held3.generation, state="FAILED", reason="prep_failed")
        self.assertEqual(lm.get_job(job3)["state"], "FAILED")
        with mock.patch.object(lm, "retry", side_effect=StateConflict("simulated retry race")):
            g3, e3 = engine_mod._acquire_task_cpu_lease(
                self.store, job3, self.pid, rid, "w-self", 60, None)
        # retry was skipped -> acquire on non-QUEUED job raises LeaseUnavailable, caught and returned.
        self.assertIsNone(g3)
        self.assertIsInstance(e3, (LeaseUnavailable, StateConflict))

    def test_plan_digest_request_key_double_click_conflict_and_thread_race(self):
        g = {"schema": DAG_SCHEMA,
             "nodes": [{"id": "n1", "kind": "capability"}, {"id": "n2", "kind": "capability"}],
             "dependencies": {"n1": [], "n2": ["n1"]}}
        row, pdg, _ = seed_raw_dag(self.store, self.pid, g, "double-click")
        self.assertEqual(row["state"], "QUEUED")
        ev_before = len(self.store.run(row["id"])["events"])

        replay, _, _ = seed_raw_dag(self.store, self.pid, g, "double-click")
        self.assertEqual(replay["id"], row["id"])
        self.assertEqual(len(self.store.run(row["id"])["events"]), ev_before,
                         "idempotent replay appends zero events")

        # Same request_key with different plan_digest -> conflict (reuses _start_tx plan binding).
        other_spec = make_engine_run_spec(self.pid, make_plan_digest("other"), digest({"g": 2}))
        meta_other = {
            "project_id": self.pid, "plan_digest": make_plan_digest("other"), "plan_id": "plan-x",
            "graph_digest": digest({"g": 2}), "graph": g, "public_request_key": "double-click",
            "request_digest": digest({"other": 1}),
        }
        with self.assertRaises(StateConflict):
            self.store.start_dag_run(other_spec, row["request_key"], meta_other,
                                     [{"task_id": "n1"}])

        # Same request_key with different content binding -> conflict.
        meta_bad_content = {
            "project_id": self.pid, "plan_digest": pdg, "plan_id": "plan-1",
            "graph_digest": digest({"g": 1}), "graph": g, "public_request_key": "double-click",
            "request_digest": digest({"different": True}),
        }
        with self.assertRaises(StateConflict):
            self.store.start_dag_run(make_engine_run_spec(self.pid, pdg, digest({"g": 1})),
                                     "internal-other", meta_bad_content, [{"task_id": "n1"}])

        # Different request_key on same planDigest creates an independent Run.
        r2, _, _ = seed_raw_dag(self.store, self.pid, g, "second-run")
        self.assertNotEqual(r2["id"], row["id"])

        # Project-scoped keys: same public request_key in another project succeeds.
        r_other, _, _ = seed_raw_dag(self.store, self.other_pid, g, "double-click")
        self.assertNotEqual(r_other["id"], row["id"])
        self.assertIsNone(self.store.dag_run_by_request(self.other_pid, "second-run"))

        # Concurrent double-click: 12 threads race the same key -> one Run, one init event.
        results = []
        errors = []

        def worker():
            try:
                r, _, _ = seed_raw_dag(self.store, self.pid, g, "race-key")
                results.append(r["id"])
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        self.assertEqual(errors, [])
        self.assertEqual(len(set(results)), 1, results)
        self.assertEqual(len(results), 12)
        rid = results[0]
        evs = [e for e in self.store.run(rid)["events"] if e["kind"] == "DAG_DISPATCHED"]
        self.assertEqual(len(evs), 1)
        self.assertEqual(len(self.store.dag_tasks(rid)), 2)

    def test_expired_and_stale_worker_and_lease_generation_cannot_write(self):
        g = {"schema": DAG_SCHEMA, "nodes": [{"id": "t1", "kind": "capability"}],
             "dependencies": {"t1": []}}
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "stale-run")
        rid = row["id"]
        gen1 = self.store.claim(rid, "w1", ttl=10)
        self.assertEqual(gen1, 1)
        job_id = "dj-test-stale-1"
        self.store.leases.enqueue(job_id, self.pid, kind="cpu", run_id=rid)
        g1 = self.store.leases.acquire(job_id, owner="w1", ttl_seconds=10)
        att1 = self.store.begin_dag_attempt(
            rid, "w1", gen1, "t1", job_id=job_id, lease_generation=g1.generation,
            lease_id=g1.lease_id, lease_owner="w1", input_digest=digest({"in": 1}),
            expires_at=g1.expires_at)
        rc1 = self._receipt(row, "t1", {"v": 1}, attempt=1)

        # Advance clock past both runs lease and 07B CPU lease expiry WITHOUT reconcile.
        self.clock[0] = 1010.5
        with self.assertRaises(StateConflict):
            self.store.commit_dag_task(rid, "w1", gen1, "t1", rc1, attempt_id=att1["attempt_id"],
                                       verify_artifact=lambda r: True)
        with self.assertRaises(StateConflict):
            self.store.stage(rid, "w1", gen1, "t1", rc1, verify_artifact=lambda r: True)
        with self.assertRaises(StateConflict):
            self.store.finish(rid, "w1", gen1, "FAILED", "stale write")
        with self.assertRaises(StateConflict):
            self.store.park_dag_run(rid, "w1", gen1, "PAUSED", "stale park")
        with self.assertRaises(StateConflict):
            self.store.fail_dag_task(rid, "w1", gen1, "t1", att1["attempt_id"], "X", "y")
        self.assertEqual(self.store.run(rid)["stages"], [], "expired worker wrote no receipt")
        self.assertEqual(self.store.dag_tasks(rid)[0]["status"], "RUNNING")

        # Reconcile expires run -> RECOVERY_REQUIRED; acknowledge_reaped after process exit.
        self.store.reconcile()
        self.assertEqual(self.store.run(rid)["state"], "RECOVERY_REQUIRED")
        self.store.acknowledge_reaped(rid, "w1", gen1)
        self.assertEqual(self.store.run(rid)["state"], "INTERRUPTED")
        self.assertEqual(self.store.dag_tasks(rid)[0]["status"], "PENDING")
        old_attempt = self.store.dag_attempts(rid)[0]
        self.assertEqual(old_attempt["status"], "INTERRUPTED")

        # Resume and re-claim by a new worker generation (w2, gen=2).
        self.store.resume_dag_run(rid)
        gen2 = self.store.claim(rid, "w2", ttl=30)
        self.assertEqual(gen2, 2)
        # Old worker tries to write under its old identity OR forged new owner with old attempt_id.
        with self.assertRaises(StateConflict):
            self.store.commit_dag_task(rid, "w1", gen1, "t1", rc1, attempt_id=att1["attempt_id"],
                                       verify_artifact=lambda r: True)
        with self.assertRaises(StateConflict):
            self.store.commit_dag_task(rid, "w2", gen2, "t1", rc1, attempt_id=att1["attempt_id"],
                                       verify_artifact=lambda r: True)

        # w2 acquires new 07B lease on the SAME job_id -> lease_generation must increase.
        self.store.leases.reconcile()
        self.store.leases.retry(job_id)
        g2 = self.store.leases.acquire(job_id, owner="w2", ttl_seconds=30)
        self.assertGreater(g2.generation, g1.generation)
        att2 = self.store.begin_dag_attempt(
            rid, "w2", gen2, "t1", job_id=job_id, lease_generation=g2.generation,
            lease_id=g2.lease_id, lease_owner="w2", input_digest=digest({"in": 1}),
            expires_at=g2.expires_at)
        self.assertEqual(att2["attempt"], 2)

        # Simulate a newer 07B lease superseding g2's generation before commit:
        # force job_queue lease_generation mismatch by acquiring on another owner is blocked
        # by live lease, so directly verify _verify_task_lease_tx fencing with a bumped generation.
        with self.store._tx() as db:
            db.execute("UPDATE job_queue SET lease_generation=lease_generation+1 WHERE job_id=?",
                       (job_id,))
        rc2 = self._receipt(row, "t1", {"v": 2}, attempt=2)
        with self.assertRaises(StateConflict):
            self.store.commit_dag_task(rid, "w2", gen2, "t1", rc2, attempt_id=att2["attempt_id"],
                                       verify_artifact=lambda r: True)
        # Restore correct generation -> commit succeeds once.
        with self.store._tx() as db:
            db.execute("UPDATE job_queue SET lease_generation=? WHERE job_id=?",
                       (g2.generation, job_id))
        ok = self.store.commit_dag_task(rid, "w2", gen2, "t1", rc2, attempt_id=att2["attempt_id"],
                                        verify_artifact=lambda r: True)
        self.assertTrue(ok["committed"])
        atts = self.store.dag_attempts(rid)
        self.assertEqual([(a["attempt"], a["status"]) for a in atts],
                         [(1, "INTERRUPTED"), (2, "SUCCEEDED")])

    def test_duplicate_task_commit_idempotent_and_conflicting_rejected(self):
        g = {"schema": DAG_SCHEMA, "nodes": [{"id": "t1", "kind": "capability"}],
             "dependencies": {"t1": []}}
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "dup-task")
        rid = row["id"]
        gen = self.store.claim(rid, "w1")
        self.store.leases.enqueue("dj-dup-real", self.pid, kind="cpu", run_id=rid)
        gr = self.store.leases.acquire("dj-dup-real", owner="w1")
        att = self.store.begin_dag_attempt(
            rid, "w1", gen, "t1", job_id="dj-dup-real", lease_generation=gr.generation,
            lease_id=gr.lease_id, lease_owner="w1", input_digest=digest({"in": 1}),
            expires_at=gr.expires_at)
        rc = self._receipt(row, "t1", {"ok": True})
        c1 = self.store.commit_dag_task(rid, "w1", gen, "t1", rc, attempt_id=att["attempt_id"],
                                        verify_artifact=lambda r: True)
        self.assertTrue(c1["committed"])
        n_events = len(self.store.run(rid)["events"])
        c2 = self.store.commit_dag_task(rid, "w1", gen, "t1", rc, attempt_id=att["attempt_id"],
                                        verify_artifact=lambda r: True)
        self.assertFalse(c2["committed"])
        self.assertTrue(c2["duplicate"])
        self.assertEqual(len(self.store.run(rid)["events"]), n_events)
        with self.assertRaises(StateConflict):
            self.store.commit_dag_task(rid, "w1", gen, "t1", {**rc, "outputs": {"evil": 1}},
                                       attempt_id=att["attempt_id"], verify_artifact=lambda r: True)
        self.assertEqual(len(self.store.run(rid)["stages"]), 1)

    def test_cancel_race_transaction_order_arbitration(self):
        g = {"schema": DAG_SCHEMA,
             "nodes": [{"id": "a", "kind": "capability"}, {"id": "b", "kind": "capability"}],
             "dependencies": {"a": [], "b": []}}
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "cancel-race-a")
        rid = row["id"]
        gen = self.store.claim(rid, "w1")
        att = self.store.begin_dag_attempt(
            rid, "w1", gen, "a", job_id="dj-c-race", lease_generation=1, lease_id="l1",
            lease_owner="w1", input_digest=digest({"i": 1}), expires_at=self.clock[0] + 60)

        # 1. Cancel request lands BEFORE commit -> commit refused, ack finishes CANCELLED.
        res_cancel = self.store.cancel_dag_run(rid)
        self.assertTrue(res_cancel["pending_ack"])
        rc = self._receipt(row, "a", {"late": True})
        with self.assertRaises(StateConflict):
            self.store.commit_dag_task(rid, "w1", gen, "a", rc, attempt_id=att["attempt_id"],
                                       verify_artifact=lambda r: True)
        self.store.cancel_owned_dag_run(rid, "w1", gen, "cancel ack")
        final_a = self.store.run(rid)
        self.assertEqual(final_a["state"], "CANCELLED")
        self.assertEqual(final_a["stages"], [])
        statuses = {t["task_id"]: t["status"] for t in self.store.dag_tasks(rid)}
        self.assertEqual(statuses, {"a": "CANCELLED", "b": "CANCELLED"})
        kinds = [e["kind"] for e in final_a["events"]]
        self.assertEqual(kinds.count("CANCEL_REQUESTED"), 1)
        self.assertEqual(kinds.count("CANCELLED"), 1)

        # 2. Completion lands BEFORE cancel -> cancel is a no-op and COMPLETE stands.
        r3, _, _ = seed_raw_dag(self.store, self.pid, {
            "schema": DAG_SCHEMA, "nodes": [{"id": "only", "kind": "capability",
                                             "capability": "engineering.pass", "parameters": {}}],
            "dependencies": {"only": []}}, "cancel-after-complete")
        gen3 = self.store.claim(r3["id"], "w1")
        out = run_dag_graph({"schema": DAG_SCHEMA,
                             "nodes": [{"id": "only", "kind": "capability",
                                        "capability": "engineering.pass", "parameters": {}}],
                             "dependencies": {"only": []}},
                            store=self.store, run_id=r3["id"], owner="w1", generation=gen3,
                            run_dir=self.root / "runs3" / r3["id"])
        self.assertEqual(out["state"], "COMPLETE")
        c = self.store.cancel_dag_run(r3["id"])
        self.assertTrue(c["already_terminal"])
        after = self.store.run(r3["id"])
        self.assertEqual(after["state"], "COMPLETE")
        self.assertEqual(after["events"][-1]["kind"], "COMPLETE")

    def test_transitive_block_never_masked_as_policy_skip(self):
        g = {
            "schema": DAG_SCHEMA,
            "nodes": [
                eng_node("fail_root", params={"fail_with": "root_failed"}),
                eng_node("b1", deps=["fail_root"],
                         cond={"fact": "signal.on", "op": "eq", "value": True}),
                eng_node("b2", deps=["b1"],
                         cond={"fact": "signal.on", "op": "eq", "value": True}),
            ],
            "dependencies": {"fail_root": [], "b1": ["fail_root"], "b2": ["b1"]},
        }
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "transitive-block",
                                 facts={"signal": {"on": False}})
        run_dir = self.root / "runs-tb" / row["id"]
        res = run_in_process(self.store, row["id"], g, run_dir)
        self.assertEqual(res["state"], "FAILED")
        self.assertEqual(res["tasks"], {"fail_root": "FAILED", "b1": "BLOCKED", "b2": "BLOCKED"},
                         "false conditions downstream of failure never convert to policy SKIPPED")
        for t in self.store.dag_tasks(row["id"])[1:]:
            self.assertFalse(is_policy_skip(t["output"]))

    def test_policy_skip_vs_failure_and_condition_fact_missing(self):
        g = {
            "schema": DAG_SCHEMA,
            "nodes": [
                eng_node("cond", cond={"fact": "signal.go", "op": "eq", "value": True},
                         params={"emit": {"should": "not run"}}),
                eng_node("join_ok", depends_raw=[{"node": "cond", "conditional": True}],
                         join="success_or_explicit_policy_skip", params={"emit": {"j": 1}}),
                eng_node("fail", params={"fail_with": "branch_boom"}),
                eng_node("fail_cond_child", deps=["fail"],
                         cond={"fact": "signal.go", "op": "eq", "value": True},
                         params={"emit": {"never": True}}),
                eng_node("indep", params={"emit": {"ok": True}}),
                eng_node("need_fact", cond={"fact": "signal.later", "op": "eq", "value": 7}),
            ],
            "dependencies": {"cond": [], "join_ok": ["cond"], "fail": [], "fail_cond_child": ["fail"],
                             "indep": [], "need_fact": []},
        }
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "gates-1",
                                 facts={"signal": {"go": False}})
        run_dir = self.root / "runs-gates" / row["id"]
        res = run_in_process(self.store, row["id"], g, run_dir)
        self.assertEqual(res["state"], "PAUSED", "missing condition fact holds run PAUSED, not skip")
        ts = res["tasks"]
        self.assertEqual(ts["cond"], "SKIPPED")
        self.assertEqual(ts["join_ok"], "SUCCEEDED")
        self.assertEqual(ts["fail"], "FAILED")
        self.assertEqual(ts["fail_cond_child"], "BLOCKED", "failure masks never policy skip")
        self.assertEqual(ts["indep"], "SUCCEEDED")
        self.assertEqual(ts["need_fact"], "PENDING")
        tmap = {t["task_id"]: t for t in self.store.dag_tasks(row["id"])}
        self.assertTrue(is_policy_skip(tmap["cond"]["output"]))
        self.assertEqual(tmap["cond"]["output"]["code"], "POLICY_SKIP")
        # Policy-skipped tasks never create fake task_attempts or success stage_receipts.
        self.assertEqual(self.store.dag_attempts(row["id"], task_id="cond"), [])
        committed_ids = {s["stage_id"] for s in self.store.run(row["id"])["stages"]}
        self.assertNotIn("cond", committed_ids)
        self.assertNotIn("fail_cond_child", committed_ids)
        self.assertEqual(tmap["need_fact"]["wait_reason"], "CONDITION_FACT_MISSING")

        # Resume with missing fact supplied -> need_fact runs; overall run FAILED because fail failed.
        self.store.resume_dag_run(row["id"], facts={"signal": {"later": 7}})
        res2 = run_in_process(self.store, row["id"], g, run_dir, owner="worker-b")
        self.assertEqual(res2["state"], "FAILED")
        self.assertEqual(res2["tasks"]["need_fact"], "SUCCEEDED")
        self.assertEqual(res2["tasks"]["cond"], "SKIPPED")

    def test_retry_creates_new_attempt_preserves_history_and_prefix(self):
        g = {
            "schema": DAG_SCHEMA,
            "nodes": [
                eng_node("L1"), eng_node("L2", deps=["L1"]), eng_node("L3", deps=["L2"]),
                eng_node("R1"), eng_node("R2", deps=["R1"]),
            ],
            "dependencies": {"L1": [], "L2": ["L1"], "L3": ["L2"], "R1": [], "R2": ["R1"]},
        }
        for n in g["nodes"]:
            n["capability"] = "test.custom"
        row, _, _ = seed_raw_dag(self.store, self.pid, g, "retry-run")
        run_dir = self.root / "runs-retry" / row["id"]
        calls = {}

        def handler(ctx):
            calls[ctx.task_id] = calls.get(ctx.task_id, 0) + 1
            if ctx.task_id == "L2" and calls[ctx.task_id] == 1:
                raise RuntimeError("transient engineering failure")
            return {"node": ctx.task_id, "call": calls[ctx.task_id]}

        handlers = {"test.custom": handler}
        r1 = run_in_process(self.store, row["id"], g, run_dir, handlers=handlers)
        self.assertEqual(r1["state"], "FAILED")
        self.assertEqual(r1["tasks"]["L2"], "FAILED")
        self.assertEqual(r1["tasks"]["L3"], "BLOCKED")
        self.assertEqual(r1["tasks"]["R2"], "SUCCEEDED")
        self.assertEqual(r1["tasks"]["L1"], "SUCCEEDED")

        # Retry only failed task L2 -> resets L2 and BLOCKED downstream L3 only.
        self.store.retry_dag_run(row["id"], task_id="L2")
        ts = {t["task_id"]: t["status"] for t in self.store.dag_tasks(row["id"])}
        self.assertEqual(ts["L2"], "PENDING")
        self.assertEqual(ts["L3"], "PENDING")
        self.assertEqual(ts["L1"], "SUCCEEDED")
        self.assertEqual(ts["R1"], "SUCCEEDED")
        self.assertEqual(ts["R2"], "SUCCEEDED")

        r2 = run_in_process(self.store, row["id"], g, run_dir, owner="worker-2", handlers=handlers)
        self.assertEqual(r2["state"], "COMPLETE")
        # SUCCEEDED prefix tasks were never re-invoked; L2 invoked exactly twice (two attempts).
        self.assertEqual(calls, {"L1": 1, "R1": 1, "R2": 1, "L2": 2, "L3": 1})
        l2_attempts = self.store.dag_attempts(row["id"], task_id="L2")
        self.assertEqual([(a["attempt"], a["status"]) for a in l2_attempts],
                         [(1, "FAILED"), (2, "SUCCEEDED")])


class SupervisorFaultInjectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.svc = ApplicationService(str(self.root / "app"), approved_roots=[str(self.root)])
        self.addCleanup(self._cleanup)
        self.supervisors = []

    def _cleanup(self):
        for sup in self.supervisors:
            try:
                sup.stop(timeout=10.0)
            except Exception:
                pass
        self.svc.stop_run_supervisor(timeout=15.0)
        self.svc.close()

    def _new_service(self):
        s = ApplicationService(str(self.svc.root), approved_roots=[str(self.root)])
        self._extra_services = getattr(self, "_extra_services", [])
        self._extra_services.append(s)
        self.addCleanup(lambda: s.close())
        return s

    def _pin_plan(self, svc, pid, nodes, template_id="eng-fault-dag", parameters=None):
        t = TemplateRevision(
            project_id=pid, template_id=template_id, revision=1, title="Eng fault DAG",
            slots=[{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            nodes=nodes,
            parameters=parameters or {"seed": {"type": "integer", "default": 0, "minimum": 0}},
            metadata={"task_type": "data"})
        svc.template_save(pid, t.to_dict())
        prev = svc.plan_compiler_preview(pid, {"template": t.to_dict()}, {})
        self.assertEqual(prev["preflight"]["state"], "READY", prev.get("preflight", {}).get("issues"))
        pdg, pfdg = prev["plan_digest"], prev["preflight_digest"]
        plan_id = prev["plan"]["plan_id"]
        svc.plan_compiler_save(pid, {"template": t.to_dict()}, {}, preview_digest=pdg)
        conf = svc.plan_compiler_confirm(pid, plan_id, plan_digest=pdg, preflight_digest=pfdg,
                                         confirmed=True, request_key="cf-" + template_id)
        return plan_id, pdg, pfdg, conf["confirmation_id"]

    def _dispatch(self, svc, pid, plan_id, pdg, pfdg, cid, request_key, *, facts=None, faults=None):
        hold = svc.plan_compiler_run_submit(pid, plan_id, plan_digest=pdg, preflight_digest=pfdg,
                                            confirmed=True, request_key=request_key,
                                            confirmation_id=cid)
        self.assertEqual(hold["state"], "HOLD")
        disp = svc.plan_compiler_dispatch(pid, plan_id, run_id=hold["run_id"], confirmed=True,
                                          background=False, facts=facts or {})
        if faults:
            svc.set_dag_test_faults(disp["run_id"], faults)
        return disp["run_id"]

    def _wait(self, cond, timeout=20.0, msg="condition timeout"):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            last = cond()
            if last:
                return last
            time.sleep(0.05)
        raise AssertionError(f"{msg} (last={last!r})")

    def _handler_calls(self, run_id):
        p = self.svc.root / "runs" / run_id / "dag-handler-calls.jsonl"
        if not p.is_file():
            return []
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    def test_power_loss_kill_worker_mid_task_restart_and_resume_replay(self):
        pid = self.svc.create_project("pl", "d")["id"]
        nodes = [
            eng_node("a", params={"emit": {"a": 1}}),
            eng_node("b", deps=["a"], params={"wait_marker": "go-b.txt", "emit": {"b": 2}}),
            eng_node("c", deps=["b"], params={"emit": {"c": 3}}),
        ]
        plan_id, pdg, pfdg, cid = self._pin_plan(self.svc, pid, nodes, "pl-kill-mid")
        rid = self._dispatch(self.svc, pid, plan_id, pdg, pfdg, cid, "pl-key-1")

        sup = RunSupervisor(self.svc, lease_ttl=15, poll_interval=0.05)
        self.supervisors.append(sup)
        sup.start()

        run_dir = self.svc.root / "runs" / rid
        marker = self._wait(lambda: (run_dir / "dag-waiting-b-1.json").is_file() and
                            (run_dir / "dag-waiting-b-1.json"),
                            msg="task b started and blocked on marker")
        # Task a must already be durably committed before b started.
        self._wait(lambda: any(t["task_id"] == "a" and t["status"] == "SUCCEEDED"
                               for t in self.svc.store.dag_tasks(rid)), msg="a committed")

        # Hard-kill worker process abruptly (simulated power loss, no cleanup/atexit).
        proc_info = json.loads((run_dir / "worker-process.json").read_text(encoding="utf-8"))
        wpid = proc_info["pid"]
        os.kill(wpid, signal.SIGKILL if hasattr(signal, "SIGKILL") else 9)

        # Supervisor observes child exit and records INTERRUPTED; orphan files left on disk.
        self._wait(lambda: self.svc.store.run(rid)["state"] == "INTERRUPTED",
                   msg="supervisor reconciled killed worker to INTERRUPTED")
        sup.stop(timeout=15)
        self.svc.stop_run_supervisor(timeout=15)

        self.assertFalse(service_mod._pid_alive(wpid))
        # Plant fake orphan staging directory claiming success -> must never be trusted.
        orphan = run_dir / "staging" / ".staging-orphan-fake"
        orphan.mkdir(parents=True, exist_ok=True)
        (orphan / "manifest.json").write_bytes(b'{"status":"COMPLETE","plan_id":"fake"}')
        calls_before = self._handler_calls(rid)
        self.assertEqual([c["task_id"] for c in calls_before].count("a"), 1)
        self.assertEqual([c["task_id"] for c in calls_before].count("b"), 1)

        # Fresh ApplicationService instance on same root (simulates host/service restart).
        svc2 = self._new_service()
        st = svc2.project_run_status(pid, rid)
        self.assertEqual(st["state"], "INTERRUPTED")
        self.assertTrue(st["recovery_required"])
        st_tasks = {t["task_id"]: t["status"] for t in st["tasks"]}
        self.assertEqual(st_tasks["a"], "SUCCEEDED")
        self.assertIn(st_tasks["b"], ("PENDING", "RUNNING"))  # reconciled to PENDING on resume

        # Release external marker for b and resume through legacy-compatible service path.
        (run_dir / "go-b.txt").write_bytes(b"go")
        resumed = svc2.resume_project_run(pid, rid, expected_plan_digest=pdg, background=False)
        self.assertEqual(resumed["state"], "QUEUED")
        self.assertEqual(resumed["tasks"][1]["attempt"] if "attempt" in resumed["tasks"][1] else 0, 1)

        fin = svc2.supervise_dag_run(rid)
        self.assertEqual(fin["state"], "COMPLETE", fin["detail"])
        self.assertEqual(fin["outcome"], "SUCCEEDED")
        self.assertEqual({t["task_id"]: t["status"] for t in fin["tasks"]},
                         {"a": "SUCCEEDED", "b": "SUCCEEDED", "c": "SUCCEEDED"})

        # a never re-executed after power loss (prefix reused from verified receipt); b ran twice.
        calls_after = self._handler_calls(rid)
        self.assertEqual([c["task_id"] for c in calls_after].count("a"), 1, calls_after)
        self.assertEqual([c["task_id"] for c in calls_after].count("b"), 2, calls_after)
        self.assertEqual([c["task_id"] for c in calls_after].count("c"), 1)

        atts_b = svc2.store.dag_attempts(rid, task_id="b")
        self.assertEqual([(a["attempt"], a["status"]) for a in atts_b],
                         [(1, "INTERRUPTED"), (2, "SUCCEEDED")])
        self.assertNotEqual(atts_b[1]["job_id"], atts_b[0]["job_id"])
        self.assertNotEqual(atts_b[1]["lease_id"], atts_b[0]["lease_id"])
        self.assertGreater(atts_b[1]["worker_generation"], atts_b[0]["worker_generation"])
        # Orphan staging directory still never counted as a stage receipt.
        self.assertEqual(len(fin["stages"]), 3)
        ev_kinds = [e["kind"] for e in fin["events"]]
        self.assertEqual(ev_kinds.count("COMPLETE"), 1)
        self.assertIn("INTERRUPTED", ev_kinds)
        self.assertLess(ev_kinds.index("INTERRUPTED"), len(ev_kinds) - 1)

    def test_kill_after_durable_commit_replay_does_not_reexecute_task(self):
        pid = self.svc.create_project("ac", "d")["id"]
        nodes = [
            eng_node("a", params={"emit": {"a": 1}}),
            eng_node("b", deps=["a"], params={"emit": {"b": 1}}),
        ]
        plan_id, pdg, pfdg, cid = self._pin_plan(self.svc, pid, nodes, "kill-after-commit")
        rid = self._dispatch(self.svc, pid, plan_id, pdg, pfdg, cid, "ka-key-1",
                             faults={"kill_after_task": "a"})

        sup = RunSupervisor(self.svc, lease_ttl=20, poll_interval=0.05)
        self.supervisors.append(sup)
        first = sup.supervise_run(rid)
        self.assertEqual(first["state"], "INTERRUPTED", first.get("detail"))
        # a's receipt WAS durably committed before the crash.
        ts = {t["task_id"]: t["status"] for t in self.svc.store.dag_tasks(rid)}
        self.assertEqual(ts["a"], "SUCCEEDED")
        self.assertIn("b", ts)
        self.assertEqual(len(first["stages"]), 1)

        svc2 = self._new_service()
        resumed = svc2.resume_project_run(pid, rid, expected_plan_digest=pdg, background=False)
        self.assertEqual(resumed["state"], "QUEUED")
        # Fault file was persisted; clear fault injection before replay.
        svc2.set_dag_test_faults(rid, {})
        fin = svc2.supervise_dag_run(rid)
        self.assertEqual(fin["state"], "COMPLETE", fin["detail"])
        calls = self._handler_calls(rid)
        self.assertEqual([c["task_id"] for c in calls].count("a"), 1,
                         "committed task a must not run its handler again after crash")
        self.assertEqual([c["task_id"] for c in calls].count("b"), 1)
        self.assertEqual(len(svc2.store.dag_attempts(rid, task_id="a")), 1)

    def test_subprocess_cancel_race_releases_worker_and_blocks_task_success(self):
        pid = self.svc.create_project("cr", "d")["id"]
        nodes = [
            eng_node("s", params={"wait_marker": "release-s.txt", "emit": {"s": 1}}),
            eng_node("t", deps=["s"], params={"emit": {"t": 1}}),
        ]
        plan_id, pdg, pfdg, cid = self._pin_plan(self.svc, pid, nodes, "subprocess-cancel")
        rid = self._dispatch(self.svc, pid, plan_id, pdg, pfdg, cid, "cr-key-1")

        sup = RunSupervisor(self.svc, lease_ttl=15, poll_interval=0.05)
        self.supervisors.append(sup)
        sup.start()
        run_dir = self.svc.root / "runs" / rid
        self._wait(lambda: (run_dir / "dag-waiting-s-1.json").is_file(), msg="task s blocking")
        wpid = json.loads((run_dir / "worker-process.json").read_text(encoding="utf-8"))["pid"]

        # Cancel via project run service path (same as POST /runs/{id}/cancel).
        c = self.svc.cancel_project_run(pid, rid)
        self.assertTrue(c["cancel_requested"])
        self._wait(lambda: self.svc.store.run(rid)["state"] == "CANCELLED",
                   msg="run reached CANCELLED after cancel race", timeout=25.0)
        sup.stop(timeout=15)

        self.assertFalse(service_mod._pid_alive(wpid), "worker process terminated after cancel")
        final = self.svc.project_run_status(pid, rid)
        self.assertEqual(final["state"], "CANCELLED")
        self.assertEqual(final["outcome"], "CANCELLED")
        self.assertEqual({t["task_id"]: t["status"] for t in final["tasks"]},
                         {"s": "CANCELLED", "t": "CANCELLED"})
        self.assertEqual(final["stages"], [], "cancelled running task never published receipt")
        ev_kinds = [e["kind"] for e in final["events"]]
        self.assertEqual(ev_kinds[-1], "CANCELLED", "terminal CANCELLED event is last in ledger")
        self.assertEqual(ev_kinds.count("CANCELLED"), 1)

        # Cancelled run cannot resume directly, but explicit retry creates new attempt and runs.
        with self.assertRaises(StateConflict):
            self.svc.store.resume_dag_run(rid)
        (run_dir / "release-s.txt").write_bytes(b"release")
        retried = self.svc.retry_project_run(pid, rid, expected_plan_digest=pdg, background=False)
        self.assertEqual(retried["state"], "QUEUED")
        fin = self.svc.supervise_dag_run(rid)
        self.assertEqual(fin["state"], "COMPLETE", fin["detail"])
        atts_s = self.svc.store.dag_attempts(rid, task_id="s")
        self.assertEqual([(a["attempt"], a["status"]) for a in atts_s],
                         [(1, "CANCELLED"), (2, "SUCCEEDED")])

    def test_kill_before_commit_orphan_artifact_ignored_and_reexecuted(self):
        pid = self.svc.create_project("bc", "d")["id"]
        nodes = [
            eng_node("a", params={"emit": {"a": 1}}),
            eng_node("b", deps=["a"], params={"emit": {"b": 1}}),
        ]
        plan_id, pdg, pfdg, cid = self._pin_plan(self.svc, pid, nodes, "kill-before-commit")
        rid = self._dispatch(self.svc, pid, plan_id, pdg, pfdg, cid, "kbc-key-1",
                             faults={"kill_before_commit": "b", "half_write_task": "b"})

        sup = RunSupervisor(self.svc, lease_ttl=20, poll_interval=0.05)
        self.supervisors.append(sup)
        first = sup.supervise_run(rid)
        self.assertEqual(first["state"], "INTERRUPTED")
        # b handler ran and wrote artifact/staging files, but receipt was never committed.
        self.assertEqual({t["task_id"]: t["status"] for t in self.svc.store.dag_tasks(rid)},
                         {"a": "SUCCEEDED", "b": "PENDING"})
        self.assertEqual([s["stage_id"] for s in self.svc.store.run(rid)["stages"]], ["a"])
        run_dir = self.svc.root / "runs" / rid
        committed_before = {s["receipt"]["artifact"]["path"] for s in first["stages"]}
        orphan_artifacts = [p for p in (run_dir / "dag-artifacts").glob("*.json")
                            if p.relative_to(run_dir).as_posix() not in committed_before]
        self.assertEqual(len(orphan_artifacts), 1,
                         "exactly one uncommitted artifact for b exists on disk after crash")
        stg_files = list((run_dir / "staging").glob("*"))
        self.assertTrue(stg_files, "half-written staging files exist after crash")

        # Resume -> b re-executes in a NEW attempt and writes a different artifact path; orphan files
        # are never referenced as committed receipts.
        self.svc.set_dag_test_faults(rid, {})
        self.svc.store.resume_dag_run(rid)
        fin = self.svc.supervise_dag_run(rid)
        self.assertEqual(fin["state"], "COMPLETE", fin["detail"])
        self.assertEqual(len(fin["stages"]), 2)
        b_att = self.svc.store.dag_attempts(rid, task_id="b")
        self.assertEqual([(a["attempt"], a["status"]) for a in b_att],
                         [(1, "INTERRUPTED"), (2, "SUCCEEDED")])
        b_s2 = next(s for s in fin["stages"] if s["stage_id"] == "b")["receipt"]
        committed_rel = b_s2["artifact"]["path"]
        committed_paths = {s["receipt"]["artifact"]["path"] for s in fin["stages"]}
        for orphan in orphan_artifacts:
            rel = orphan.relative_to(run_dir).as_posix()
            self.assertNotIn(rel, committed_paths, "orphan uncommitted file never referenced")

    def test_subprocess_07b_lease_contention_parks_cleanly_and_recovers_without_crash(self):
        from xmodel_ext.workflow.engine import dag_task_job_id
        pid = self.svc.create_project("lc", "d")["id"]
        nodes = [eng_node("t1", params={"emit": {"done": True}})]
        plan_id, pdg, pfdg, cid = self._pin_plan(self.svc, pid, nodes, "lease-contention")
        rid = self._dispatch(self.svc, pid, plan_id, pdg, pfdg, cid, "lc-key-1")

        # Occupy this task's exact 07B CPU job under another live owner token.
        job_id = dag_task_job_id(rid, "t1")
        lm = self.svc.store.leases
        lm.enqueue(job_id, pid, kind="cpu", run_id=rid)
        held = lm.acquire(job_id, owner="external-other-worker", ttl_seconds=60)

        sup = RunSupervisor(self.svc, lease_ttl=20, poll_interval=0.05)
        self.supervisors.append(sup)
        out = sup.supervise_run(rid)
        self.assertEqual(out["state"], "PAUSED", f"lease contention must park, not crash run: {out.get('detail')}")
        self.assertEqual(sup.exit_codes.get(rid), 0, "worker child must exit cleanly with code 0")
        self.assertIsNone(self.svc.store.run(rid)["owner"])
        self.assertTrue(lm.can_commit(job_id, "external-other-worker", held.generation),
                        "other live owner's 07B lease untouched by contending DAG worker")
        t1 = next(t for t in self.svc.store.dag_tasks(rid) if t["task_id"] == "t1")
        self.assertEqual(t1["status"], "PENDING")
        self.assertEqual(t1["wait_reason"], "TASK_LEASE_BUSY")
        self.assertEqual([e for e in self.svc.store.run(rid)["events"] if e["kind"] == "STAGE_FAILED"], [])

        # External holder finishes and releases lease; resume run -> task succeeds with clean lease
        # and worker child exits naturally with exit code 0 (not killed as stale by supervisor).
        lm.release(job_id, "external-other-worker", held.generation, state="SUCCEEDED",
                   reason="external_work_done")
        resumed = self.svc.resume_project_run(pid, rid, expected_plan_digest=pdg, background=False)
        self.assertEqual(resumed["state"], "QUEUED")
        fin_raw = sup.supervise_run(rid)
        self.assertEqual(fin_raw["state"], "COMPLETE", fin_raw.get("detail"))
        self.assertEqual(sup.exit_codes.get(rid), 0, "completing worker child must exit with code 0")
        fin = self.svc.project_run_status(pid, rid)
        self.assertEqual(fin["state"], "COMPLETE")
        self.assertEqual(fin["tasks"][0]["status"], "SUCCEEDED")

    def test_external_wait_releases_slot_and_duplicate_returns_and_human_gate(self):
        pid = self.svc.create_project("ext", "d")["id"]
        nodes = [
            eng_node("prep", params={"emit": {"prepared": True}}),
            external_node("ext", ["prep"], "local_folder"),
            eng_node("post", deps=["ext"], params={"emit": {"post_done": True}}),
        ]
        plan_id, pdg, pfdg, cid = self._pin_plan(self.svc, pid, nodes, "ext-hold-plan")
        rid = self._dispatch(self.svc, pid, plan_id, pdg, pfdg, cid, "ext-key-1")

        # First run parks WAITING_EXTERNAL, releasing run lease so other runs can claim.
        v1 = self.svc.supervise_dag_run(rid)
        self.assertEqual(v1["state"], "WAITING_EXTERNAL")
        self.assertIsNone(self.svc.store.run(rid)["owner"])
        self.assertIsNone(self.svc.store.run(rid)["expires"])
        ts = {t["task_id"]: t["status"] for t in v1["tasks"]}
        self.assertEqual(ts, {"prep": "SUCCEEDED", "ext": "WAITING_EXTERNAL", "post": "PENDING"})
        handoff_id = next(h["handoff_id"] for h in v1["handoffs"] if h["task_id"] == "ext")

        # Independent run B runs while run A waits externally (branch/run independence).
        rid_b = self._dispatch(self.svc, pid, plan_id, pdg, pfdg, cid, "ext-key-other-run")
        vb = self.svc.supervise_dag_run(rid_b)
        self.assertEqual(vb["state"], "WAITING_EXTERNAL")
        self.assertEqual(self.svc.store.run(rid_b)["state"], "WAITING_EXTERNAL")
        # Cancel run B from WAITING_EXTERNAL directly -> CANCELLED and handoff CANCELLED.
        cb = self.svc.cancel_project_run(pid, rid_b)
        self.assertEqual(cb["state"], "CANCELLED")

        # External handoff preview -> accept -> preview-before-accept enforced.
        mdg = digest({"manifest": "return-1"})
        payload = {"returned_rows": 12, "dataset_ref": "ds-test-v1"}
        # Accept before preview must fail.
        r_early = self._accept_status(pid, rid, "ext", payload=payload, manifest_digest=mdg)
        self.assertEqual(r_early["status_code"], 409)
        self.assertIn("HANDOFF_PREVIEW_REQUIRED", r_early["body"].get("reasons", []))

        prev = self.svc.dag_handoff_preview(pid, rid, "ext", manifest_digest=mdg,
                                            mapping_revision=1, payload=payload)
        self.assertEqual(prev["state"], "PENDING")
        acc1 = self.svc.dag_handoff_accept(pid, rid, "ext", preview_digest=prev["preview_digest"],
                                           payload=payload, background=False)
        self.assertEqual(acc1["state"], "QUEUED", "external return requeues run for remaining tasks")
        self.assertFalse(acc1["duplicate"])

        # Duplicate return BEFORE downstream finishes -> idempotent no duplicate event/attempt.
        ev_count = len(acc1["events"])
        acc_dup_early = self.svc.dag_handoff_accept(
            pid, rid, "ext", preview_digest=prev["preview_digest"], payload=payload, background=False)
        self.assertTrue(acc_dup_early["duplicate"])
        self.assertEqual(len(acc_dup_early["events"]), ev_count)

        # Conflicting duplicate return (different content) -> 409 and original receipt kept.
        r_conf = self._accept_status(pid, rid, "ext", payload={"returned_rows": 999},
                                     preview_digest=prev["preview_digest"], manifest_digest=mdg)
        self.assertEqual(r_conf["status_code"], 409)

        fin = self.svc.supervise_dag_run(rid)
        self.assertEqual(fin["state"], "COMPLETE", fin["detail"])
        # Late duplicate external return AFTER run COMPLETE -> still idempotent 200 duplicate.
        late_dup = self.svc.dag_handoff_accept(pid, rid, "ext",
                                               preview_digest=prev["preview_digest"],
                                               payload=payload, background=False)
        self.assertTrue(late_dup["duplicate"])
        self.assertEqual(late_dup["state"], "COMPLETE")
        self.assertEqual(len(late_dup["events"]), len(fin["events"]))
        self.assertEqual(len(self.svc.store.dag_attempts(rid, task_id="ext")), 1)
        ext_task = next(t for t in fin["tasks"] if t["task_id"] == "ext")
        self.assertEqual(ext_task["outputs"], payload)
        # Downstream handler received external task's returned output in upstream view.
        self.assertEqual(ext_task["status"], "SUCCEEDED")
        ev_kinds = [e["kind"] for e in fin["events"]]
        self.assertEqual(ev_kinds[-1], "COMPLETE")
        self.assertEqual(ev_kinds.count("COMPLETE"), 1)

        # Human gate flow: human task PAUSED -> run PAUSED -> human_decision completes run.
        nodes_h = [eng_node("h_in", params={"emit": {"x": 1}}), human_node("hg", ["h_in"]),
                   eng_node("h_out", deps=["hg"], params={"emit": {"y": 2}})]
        h_plan_id, hpdg, hpfdg, hcid = self._pin_plan(self.svc, pid, nodes_h, "human-gate-plan")
        h_rid = self._dispatch(self.svc, pid, h_plan_id, hpdg, hpfdg, hcid, "hg-key-1")
        hv = self.svc.supervise_dag_run(h_rid)
        self.assertEqual(hv["state"], "PAUSED")
        self.assertEqual(hv["park_reason"], "HUMAN_GATE")
        self.assertIsNone(self.svc.store.run(h_rid)["owner"])
        acted = self.svc.dag_run_action(pid, h_rid, "human_decision", task_id="hg",
                                        decision={"decision": "approve", "note": "ok"},
                                        background=False)
        self.assertEqual(acted["state"], "QUEUED")
        hfin = self.svc.supervise_dag_run(h_rid)
        self.assertEqual(hfin["state"], "COMPLETE")
        hg_t = next(t for t in hfin["tasks"] if t["task_id"] == "hg")
        self.assertEqual(hg_t["outputs"], {"decision": "approve", "note": "ok"})

    def _accept_status(self, project_id, run_id, task_id, *, payload, preview_digest=None,
                       manifest_digest=None):
        try:
            body = self.svc.dag_handoff_accept(
                project_id, run_id, task_id, preview_digest=preview_digest,
                manifest_digest=manifest_digest, payload=payload, background=False)
            return {"status_code": 200, "body": body}
        except Exception as exc:
            status = getattr(exc, "status_code", 409 if isinstance(exc, StateConflict) else 400)
            body = getattr(exc, "body", {"detail": str(exc)})
            return {"status_code": status, "body": body}


if __name__ == "__main__":
    unittest.main()
