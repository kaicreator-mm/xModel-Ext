"""R6 delta P1-02: engine fail-fast for handler-less ready tasks + real-handler unit contracts.

A ready task with no bound handler used to park the run forever in NO_CPU_HANDLER. It now
fails fast with an auditable event; its dependents block through the normal gate and the
run ends FAILED. Handler helpers (arm composition, evaluation rows, arm settings) are pure
and are pinned here; the real CPU closed loop lives in tests/api/test_r6_real_cpu_closed_loop_api.py.
"""
import tempfile
import unittest
from pathlib import Path

from xmodel_ext.contracts.template_graph import DAG_SCHEMA
from xmodel_ext.workflow import handlers as H
from xmodel_ext.workflow.engine import run_dag_graph
from xmodel_ext.workflow.handlers import HandlerError
from xmodel_ext.workflow.state import StateStore

ROOT = Path(__file__).resolve().parents[2]


def _engine_helpers():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_r6_engine_helpers_fail_fast", ROOT / "tests" / "workflow" / "test_r6_durable_engine.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _engine_helpers()
seed_raw_dag, run_in_process = E.seed_raw_dag, E.run_in_process


class EngineNoHandlerFailFastTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clock = [1000.0]
        self.store = StateStore(self.root / "workspace.sqlite3", clock=lambda: self.clock[0])
        self.pid = self.store.create_project("fail-fast", "domain")["id"]

    def test_ready_task_without_handler_fails_fast_instead_of_parking(self):
        graph = {"schema": DAG_SCHEMA, "nodes": [
            {"id": "a", "kind": "capability", "capability": "engineering.cpu_scripted",
             "parameters": {"emit": {"ok": 1}}},
            {"id": "train", "kind": "capability", "capability": "training.j_continue", "depends_on": ["a"]},
            {"id": "z", "kind": "capability", "capability": "engineering.cpu_scripted",
             "parameters": {"emit": {"ok": 2}}, "depends_on": ["train"]},
        ], "dependencies": {"a": [], "train": ["a"], "z": ["train"]}}
        row, _, _ = seed_raw_dag(self.store, self.pid, graph, "no-handler")
        rid = row["id"]
        run_dir = self.root / "runs" / rid
        run_dir.mkdir(parents=True)
        fin = run_in_process(self.store, rid, graph, run_dir)
        self.assertEqual(fin["state"], "FAILED", "the run ends FAILED instead of PAUSED/TASKS_HELD")
        self.assertEqual(fin["tasks"], {"a": "SUCCEEDED", "train": "FAILED", "z": "BLOCKED"})
        tasks = {t["task_id"]: t for t in self.store.dag_tasks(rid)}
        self.assertEqual(tasks["train"]["status"], "FAILED")
        self.assertIn("NO_CPU_HANDLER", tasks["train"]["block_reason"])
        self.assertIn("training.j_continue", tasks["train"]["block_reason"])
        self.assertEqual(tasks["train"]["attempts"] if "attempts" in tasks["train"] else [], [])
        events = []
        after = 0
        while True:
            page = self.store.dag_events(rid, after=after, limit=200)
            items = page if isinstance(page, list) else (page.get("items") or page.get("events") or [])
            if not items:
                break
            events.extend(items)
            after = items[-1].get("sequence", after + 1)
        codes = {(e["kind"], (e.get("detail") or {}).get("code"), (e.get("detail") or {}).get("task_id"))
                 for e in events}
        self.assertIn(("TASK_FAILED", "NO_CPU_HANDLER", "train"), codes)
        self.assertIn(("TASK_BLOCKED", "UPSTREAM_FAILED", "z"), codes)
        with self.store._db() as db:
            gpu = db.execute("SELECT COUNT(*) FROM device_leases WHERE resource_kind='gpu'").fetchone()[0]
            jobs = db.execute("SELECT COUNT(*) FROM job_queue WHERE kind='gpu'").fetchone()[0]
        self.assertEqual((gpu, jobs), (0, 0), "fail-fast never allocates GPU leases or jobs")


class HandlerHelperTests(unittest.TestCase):
    def test_arm_pool_composition_and_insufficient_mobile_rows(self):
        rows = [{"id": f"h{i}", "direction": "zh-my", "stratum": "history"} for i in range(2)] + \
               [{"id": f"m{i}", "direction": "zh-my", "stratum": "mobile"} for i in range(2)] + \
               [{"id": f"H{i}", "direction": "my-zh", "stratum": "history"} for i in range(2)] + \
               [{"id": f"M{i}", "direction": "my-zh", "stratum": "mobile"} for i in range(2)]
        control, info = H._arm_pool(rows, 0.0)
        self.assertFalse(any(H._is_mobile(r) for r in control))
        self.assertEqual(info["actual_mobile_share"], 0.0)
        half, info = H._arm_pool(rows, 0.5)
        self.assertEqual(info["actual_mobile_share"], 0.5)
        self.assertEqual(len(half), 8)
        with self.assertRaises(HandlerError) as cm:
            H._arm_pool([r for r in rows if r["stratum"] == "history"], 0.5)
        self.assertEqual(cm.exception.code, "ARM_DATA_INSUFFICIENT")

    def test_arm_pool_refuses_when_a_direction_is_missing(self):
        rows = [{"id": "a", "direction": "zh-my", "stratum": "history"}]
        with self.assertRaises(HandlerError):
            H._arm_pool(rows, 0.0)

    def test_normalize_eval_rows_rejects_missing_fields_and_duplicates(self):
        ok = H._normalize_eval_rows([{"id": "1", "direction": "zh-my", "source": "a", "target": "b"}])
        self.assertEqual(ok[0]["role"], "DEV_SELECTION")
        self.assertTrue(ok[0]["group"])
        with self.assertRaises(HandlerError):
            H._normalize_eval_rows([{"id": "1", "direction": "zh-my", "source": "a", "target": "b"},
                                    {"id": "1", "direction": "my-zh", "source": "c", "target": "d"}])
        with self.assertRaises(HandlerError):
            H._normalize_eval_rows([{"id": "1", "direction": "zh-my", "source": "", "target": "b"}])
        with self.assertRaises(HandlerError):
            H._normalize_eval_rows([])

    def test_every_execution_handler_factory_is_registered_under_its_capability(self):
        from xmodel_ext.workflow.coverage import HANDLER_CATALOG
        from xmodel_ext.workflow.service import registered_native_dag_handler_names
        registered = set(registered_native_dag_handler_names())
        for name, factory in H.EXECUTION_FACTORIES:
            self.assertIn(name, registered, name)
            self.assertEqual(HANDLER_CATALOG[name].handler, name)
            self.assertEqual(HANDLER_CATALOG[name].kind, "real")
            self.assertTrue(callable(factory))


if __name__ == "__main__":
    unittest.main()
