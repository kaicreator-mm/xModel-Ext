import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scheduler import Scheduler, FileLock, read_json, main as scheduler_main  # noqa: E402

FAKE = HERE / "fake_runner.py"


def make_dag(tasks, queues):
    return {"schema": 1, "queues": queues, "tasks": tasks}


class BaseCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r4849-test-")
        self.root = Path(self.tmp.name) / "root"
        self.root.mkdir(parents=True)
        self.plan_path = Path(self.tmp.name) / "plan.json"
        self.dag_path = Path(self.tmp.name) / "dag.json"
        self.set_plan({})

    def tearDown(self):
        self.tmp.cleanup()

    def set_plan(self, plan):
        self.plan_path.write_text(json.dumps(plan), encoding="utf-8")
        os.environ["FAKE_PLAN"] = str(self.plan_path)

    def set_dag(self, tasks, queues):
        self.dag_path.write_text(json.dumps(make_dag(tasks, queues)), encoding="utf-8")

    def sched(self, **kw):
        kw.setdefault("cpu_workers", 2)
        kw.setdefault("gpu_workers", 1)
        kw.setdefault("poll_s", 0.02)
        return Scheduler(self.root, self.dag_path, FAKE, **kw)

    def executions(self):
        p = self.root / "executions.log"
        if not p.exists():
            return []
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


class TestScheduler(BaseCase):
    def test_normal_order_and_worker_limits(self):
        tasks = [
            {"id": "T1", "queue": "CPU", "depends": [], "gate": "always"},
            {"id": "T2", "queue": "CPU", "depends": ["T1"], "gate": "always"},
            {"id": "T3", "queue": "CPU", "depends": ["T1"], "gate": "always"},
            {"id": "T4", "queue": "GPU", "depends": ["T1"], "gate": "always"},
            {"id": "T5", "queue": "CPU", "depends": ["T2", "T3", "T4"], "gate": "always"},
        ]
        queues = {"Q_CPU": ["T1", "T2", "T3", "T5"], "Q_GPU": ["T4"]}
        self.set_dag(tasks, queues)
        self.set_plan({"T1": {"sleep": 0.05}, "T2": {"sleep": 0.1}, "T3": {"sleep": 0.1},
                       "T4": {"sleep": 0.1}, "T5": {"sleep": 0.02}})
        s = self.sched()
        rc = s.run()
        self.assertEqual(rc, 0)
        st = read_json(self.root / "state.json")["tasks"]
        self.assertTrue(all(v["status"] == "DONE" for v in st.values() if isinstance(v, dict) and "status" in v))
        ex = self.executions()
        order = [e["task"] for e in ex]
        self.assertLess(order.index("T1"), order.index("T2"))
        self.assertLess(order.index("T2"), order.index("T5"))
        # receipts exist, progress has START/FINISH
        for t in ("T1", "T2", "T3", "T4", "T5"):
            self.assertTrue((self.root / "receipts" / f"{t}.json").exists())
        prog = [json.loads(l) for l in (self.root / "progress.jsonl").read_text().splitlines()]
        self.assertEqual(sum(1 for p in prog if p["event"] == "START"), 5)
        self.assertEqual(sum(1 for p in prog if p["event"] == "FINISH"), 5)

    def test_downstream_first_ordering(self):
        # T1 unlocks 3 tasks, T2 unlocks 0; both ready and only 1 CPU worker -> T1 must run first
        tasks = [
            {"id": "T1", "queue": "CPU", "depends": [], "gate": "always"},
            {"id": "T2", "queue": "CPU", "depends": [], "gate": "always"},
            {"id": "T3", "queue": "CPU", "depends": ["T1"], "gate": "always"},
            {"id": "T4", "queue": "CPU", "depends": ["T1"], "gate": "always"},
            {"id": "T5", "queue": "CPU", "depends": ["T1"], "gate": "always"},
        ]
        queues = {"Q_CPU": ["T1", "T2", "T3", "T4", "T5"]}
        self.set_dag(tasks, queues)
        self.set_plan({t: {"sleep": 0.03} for t in ["T1", "T2", "T3", "T4", "T5"]})
        s = self.sched(cpu_workers=1)
        self.assertEqual(s.run(), 0)
        ex = self.executions()
        self.assertEqual(ex[0]["task"], "T1")
        self.assertEqual(ex[1]["task"], "T2")

    def test_upstream_failure_blocks_only_downstream(self):
        tasks = [
            {"id": "T1", "queue": "CPU", "depends": [], "gate": "always"},
            {"id": "T2", "queue": "CPU", "depends": ["T1"], "gate": "always"},
            {"id": "T3", "queue": "CPU", "depends": [], "gate": "always"},
        ]
        queues = {"Q_CPU": ["T1", "T2", "T3"]}
        self.set_dag(tasks, queues)
        self.set_plan({"T1": {"status": "FAILED", "note": "boom"}, "T2": {}, "T3": {}})
        s = self.sched()
        rc = s.run()
        self.assertEqual(rc, 4)
        st = read_json(self.root / "state.json")["tasks"]
        self.assertEqual(st["T1"]["status"], "FAILED")
        self.assertEqual(st["T2"]["status"], "BLOCKED")
        self.assertEqual(st["T3"]["status"], "DONE")
        self.assertNotIn("T2", [e["task"] for e in self.executions()])

    def test_negative_gate_skips_with_evidence_and_unlocks(self):
        tasks = [
            {"id": "T1", "queue": "CPU", "depends": [], "gate": "always"},
            {"id": "T2", "queue": "CPU", "depends": ["T1"], "gate": "rank"},
            {"id": "T3", "queue": "CPU", "depends": ["T2"], "gate": "always"},
        ]
        queues = {"Q_CPU": ["T1", "T2", "T3"]}
        self.set_dag(tasks, queues)

        def gate(dag, root, state, task):
            if task["gate"] == "rank":
                return False, "rank gate negative", {"evidence": "gate48.json#rank_supported=false"}
            return True, "mandatory", {}

        self.set_plan({t: {} for t in ("T1", "T2", "T3")})
        s = self.sched(gate_fn=gate)
        rc = s.run()
        # T3 depends on SKIPPED-by-gate -> allowed -> DONE
        self.assertEqual(rc, 0)
        st = read_json(self.root / "state.json")["tasks"]
        self.assertEqual(st["T2"]["status"], "SKIPPED")
        self.assertEqual(st["T2"]["gate"], "rank")
        self.assertIn("evidence", st["T2"]["gate_evidence"])
        self.assertEqual(st["T3"]["status"], "DONE")
        self.assertNotIn("T2", [e["task"] for e in self.executions()])
        rcpt = read_json(self.root / "receipts" / "T2.json")
        self.assertEqual(rcpt["status"], "SKIPPED")

    def test_gate_missing_evidence_blocked_and_pending_review_hold(self):
        tasks = [
            {"id": "T1", "queue": "CPU", "depends": [], "gate": "always"},
            {"id": "T2", "queue": "CPU", "depends": ["T1"], "gate": "rank"},
            {"id": "T3", "queue": "CPU", "depends": ["T1"], "gate": "language"},
        ]
        queues = {"Q_CPU": ["T1", "T2", "T3"]}
        self.set_dag(tasks, queues)

        def gate(dag, root, state, task):
            if task["gate"] == "rank":
                return None, "missing rank evidence", {"task": "R48C13"}
            if task["gate"] == "language":
                return None, "pending review", {"HOLD": True}
            return True, "mandatory", {}

        self.set_plan({"T1": {}})
        s = self.sched(gate_fn=gate)
        rc = s.run()
        self.assertEqual(rc, 4)
        st = read_json(self.root / "state.json")["tasks"]
        self.assertEqual(st["T2"]["status"], "BLOCKED")
        self.assertEqual(st["T3"]["status"], "HOLD")

    def test_root_lock_conflict(self):
        tasks = [{"id": "T1", "queue": "CPU", "depends": [], "gate": "always"}]
        self.set_dag(tasks, {"Q_CPU": ["T1"]})
        self.set_plan({"T1": {"sleep": 0.2}})
        s1 = self.sched()
        s2 = self.sched()
        s1.acquire_root_lock()
        try:
            with self.assertRaises(RuntimeError) as cm:
                s2.run(once=True)
            self.assertIn("LOCK_CONFLICT", str(cm.exception))
        finally:
            s1.release_root_lock()

    def test_duplicate_start_task_lock(self):
        root = self.root
        lk = FileLock(root / "locks" / "runner-T1.lock")
        self.assertTrue(lk.acquire(blocking=False))
        try:
            import subprocess
            cmd = [sys.executable, str(FAKE), "--task", "T1", "--root", str(root), "--attempt", "1"]
            env = dict(os.environ, FAKE_PLAN=str(self.plan_path))
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertIn("DUPLICATE_START", r.stderr)
        finally:
            lk.release()

    def test_cache_mismatch_fails_task(self):
        tasks = [{"id": "T1", "queue": "CPU", "depends": [], "gate": "always"}]
        self.set_dag(tasks, {"Q_CPU": ["T1"]})
        self.set_plan({"T1": {"status": "FAILED", "note": "cache_mismatch: lock.json sha differs"}})
        s = self.sched()
        # fake runner returns FAILED with exit 1
        rc = s.run()
        self.assertEqual(rc, 4)
        rcpt = read_json(self.root / "receipts" / "T1.json")
        self.assertEqual(rcpt["status"], "FAILED")
        self.assertIn("cache_mismatch", rcpt["note"])

    def test_oom_retry_new_attempt(self):
        tasks = [{"id": "T1", "queue": "GPU", "depends": [], "gate": "always"}]
        self.set_dag(tasks, {"Q_GPU": ["T1"]})
        self.set_plan({"T1": {"oom_attempts": 1}})
        s = self.sched()
        rc = s.run()
        self.assertEqual(rc, 0)
        ex = self.executions()
        self.assertEqual([(e["task"], e["attempt"]) for e in ex], [("T1", 1), ("T1", 2)])
        self.assertTrue((self.root / "tasks" / "T1" / "attempt-1").is_dir())
        self.assertTrue((self.root / "tasks" / "T1" / "attempt-2").is_dir())
        rcpt = read_json(self.root / "receipts" / "T1.json")
        self.assertEqual(rcpt["status"], "DONE")
        self.assertEqual(rcpt["attempt"], 2)

    def test_resume_dead_runner_from_partial_checkpoint(self):
        tasks = [{"id": "T1", "queue": "CPU", "depends": [], "gate": "always"}]
        self.set_dag(tasks, {"Q_CPU": ["T1"]})
        self.set_plan({"T1": {"resume_mode": True, "crash_once": True, "sleep": 0.01}})
        s = self.sched()
        # First run crashes after writing partial.json + checkpoint
        rc = s.run()
        self.assertEqual(rc, 4)
        st = read_json(self.root / "state.json")["tasks"]
        self.assertEqual(st["T1"]["status"], "FAILED")
        # attempt-1 has partial and checkpoint; reset task to PENDING/attempt+1? On resume scheduler reuses attempt dir
        # contract: interrupt from last complete checkpoint, change of config writes new attempt.
        s2 = self.sched()
        rec = s2.state["tasks"]["T1"]
        rec["status"] = "PENDING"
        rec["attempt"] = 2
        s2._save_state()
        rc2 = s2.run()
        self.assertEqual(rc2, 0)
        ex = self.executions()
        self.assertEqual(len(ex), 2)
        adir2 = self.root / "tasks" / "T1" / "attempt-2"
        ck = read_json(adir2 / "checkpoint.json")
        self.assertEqual(ck["completed"], 1)
        rcpt = read_json(self.root / "receipts" / "T1.json")
        self.assertEqual(rcpt["status"], "DONE")
        self.assertTrue(rcpt["resume"])

    def test_dry_run_does_not_execute(self):
        tasks = [{"id": "T1", "queue": "CPU", "depends": [], "gate": "always"}]
        self.set_dag(tasks, {"Q_CPU": ["T1"]})
        self.set_plan({"T1": {"sleep": 0.2}})
        s = self.sched(dry_run=True)
        rc = s.run(once=True)
        self.assertEqual(rc, 0)
        self.assertEqual(self.executions(), [])

    def test_r47_unfinished_limits_cpu_but_not_independent_research(self):
        tasks = [
            {"id": "R48C00", "queue": "CPU", "depends": [], "gate": "always"},
            {"id": "R48C01", "queue": "CPU", "depends": ["A100"], "gate": "always"},
            {"id": "R48C02", "queue": "CPU", "depends": ["R48C00"], "gate": "always"},
            {"id": "R48C99", "queue": "CPU", "depends": [], "gate": "always"},
        ]
        queues = {"Q_CPU": ["R48C00", "R48C01", "R48C02", "R48C99"]}
        self.set_dag(tasks, queues)
        self.set_plan({"R48C00": {}, "R48C02": {}, "R48C99": {}})
        s = self.sched(cpu_workers=2)
        self.assertEqual(s.effective_cpu_workers(), 1)
        self.assertEqual(s.run(), 4)
        st = read_json(self.root / "state.json")["tasks"]
        self.assertEqual(st["R48C01"]["status"], "BLOCKED")
        self.assertEqual(st["R48C00"]["status"], "DONE")
        self.assertEqual(st["R48C02"]["status"], "DONE")
        self.assertEqual(st["R48C99"]["status"], "DONE")
        self.assertNotIn("R48C01", [e["task"] for e in self.executions()])

        s2 = self.sched(cpu_workers=2)
        s2.state["tasks"]["R48C01"]["status"] = "DONE"
        self.assertEqual(s2.effective_cpu_workers(), 2)

    def test_cpu_children_hide_cuda_and_limit_blas_threads(self):
        tasks = [
            {"id": "T1", "queue": "CPU", "depends": [], "gate": "always"},
            {"id": "T2", "queue": "GPU", "depends": [], "gate": "always"},
        ]
        self.set_dag(tasks, {"Q_CPU": ["T1"], "Q_GPU": ["T2"]})
        self.set_plan({"T1": {}, "T2": {}})
        s = self.sched(child_env={"R48R49_TEST_CHILD": "yes"})
        self.assertEqual(s.run(), 0)
        envs = {e["task"]: e for e in self.executions()}
        self.assertEqual(envs["T1"]["cuda_visible_devices"], "")
        self.assertEqual(envs["T1"]["omp_num_threads"], "1")
        self.assertEqual(envs["T1"]["mkl_num_threads"], "1")
        self.assertNotEqual(envs["T2"]["cuda_visible_devices"], "")
        self.assertEqual(envs["T1"]["test_marker"], "yes")

    def test_gpu_lease_competition_prevents_double_dispatch(self):
        tasks = [{"id": "T1", "queue": "GPU", "depends": [], "gate": "always"}]
        self.set_dag(tasks, {"Q_GPU": ["T1"]})
        self.set_plan({"T1": {"sleep": 0.05}})
        s = self.sched()
        s.refresh()
        contender = FileLock(self.root / "locks" / "gpu-scheduler.lock")
        self.assertTrue(contender.acquire())
        try:
            self.assertEqual(s.dispatch(), [])
            self.assertNotIn("T1", s.procs)
        finally:
            contender.release()
        self.assertEqual(s.dispatch(), ["T1"])
        self.assertIn("T1", s.procs)
        while s.procs:
            time.sleep(0.02)
            s.poll_children()
        self.assertEqual(read_json(self.root / "receipts" / "T1.json")["status"], "DONE")
    def test_reset_task_archives_failed_receipt_and_survives_restart(self):
        tasks = [{"id": "T1", "queue": "CPU", "depends": [], "gate": "always"}]
        self.set_dag(tasks, {"Q_CPU": ["T1"]})
        self.set_plan({"T1": {"status": "FAILED", "note": "boom"}})
        self.assertEqual(self.sched().run(), 4)
        rc = scheduler_main(["--root", str(self.root), "--dag", str(self.dag_path),
                             "--runner", str(FAKE), "--reset-task", "T1"])
        self.assertEqual(rc, 0)
        self.assertFalse((self.root / "receipts" / "T1.json").exists())
        archived = self.root / "receipts" / "T1.before-reset-attempt-1.json"
        self.assertEqual(read_json(archived)["status"], "FAILED")
        restarted = self.sched()
        self.assertEqual(restarted.state["tasks"]["T1"]["status"], "PENDING")
        self.assertEqual(restarted.state["tasks"]["T1"]["attempt"], 2)

    def test_unknown_result_status_fails_closed(self):
        tasks = [{"id": "T1", "queue": "CPU", "depends": [], "gate": "always"}]
        self.set_dag(tasks, {"Q_CPU": ["T1"]})
        self.set_plan({"T1": {"status": "UNVERIFIED", "note": "unknown state"}})
        s = self.sched()
        self.assertEqual(s.run(), 4)
        receipt = read_json(self.root / "receipts" / "T1.json")
        self.assertEqual(receipt["status"], "FAILED")
        self.assertEqual(receipt["error"], "invalid_status")
        self.assertIn("invalid result status", receipt["note"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
