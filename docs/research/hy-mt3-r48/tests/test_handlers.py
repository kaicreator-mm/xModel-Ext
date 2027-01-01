import ast
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
DAG_PATH = PKG.parent / "hy-mt3-r48-r49-dag.json"
sys.path.insert(0, str(PKG))

import handlers_r48 as H48  # noqa: E402


class FakeCtx:
    def __init__(self, root, documents):
        self.root = Path(root)
        self.documents = documents
        self.written = {}

    def done_json(self, task, name):
        key = (task, name)
        if key not in self.documents:
            raise FileNotFoundError(f"missing {task}/{name}")
        value = self.documents[key]
        if isinstance(value, (str, Path)):
            return json.loads(Path(value).read_text(encoding="utf-8"))
        return value

    def done_artifact(self, task, name):
        value = self.documents[(task, name)]
        return Path(value)

    def write_json(self, name, value):
        self.written[name] = value


def handler_inputs(module):
    """Return task -> all directly read upstream task IDs, including local helpers."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    direct = {}
    calls = {}
    for name, node in functions.items():
        reads = set()
        local_calls = set()
        for child in ast.walk(node):
            if not isinstance(child, ast.Call):
                continue
            fn = child.func
            if isinstance(fn, ast.Name) and fn.id in functions:
                local_calls.add(fn.id)
            is_ctx_read = (isinstance(fn, ast.Attribute)
                           and isinstance(fn.value, ast.Name) and fn.value.id == "ctx"
                           and fn.attr in {"done_json", "done_artifact", "prior_status", "_safe_done_json", "_safe_done_artifact"})
            is_safe_read = isinstance(fn, ast.Name) and fn.id in {"_safe_done_json", "_safe_done_artifact"}
            if (is_ctx_read or is_safe_read) and child.args:
                task_arg = child.args[1] if is_safe_read and len(child.args) > 1 else child.args[0]
                if isinstance(task_arg, ast.Constant) and isinstance(task_arg.value, str):
                    reads.add(task_arg.value)
        direct[name] = reads
        calls[name] = local_calls

    result = {}
    for name in functions:
        if not name.startswith("task_R"):
            continue
        seen_reads = set()
        seen_functions = set()
        stack = [name]
        while stack:
            current = stack.pop()
            if current in seen_functions:
                continue
            seen_functions.add(current)
            seen_reads.update(direct.get(current, set()))
            stack.extend(calls.get(current, set()))
        result[name.removeprefix("task_")] = seen_reads
    return result


def reachable(task, dag):
    seen = set()
    stack = list(dag["tasks"][task]["depends"])
    while stack:
        current = stack.pop()
        if current in seen or current not in dag["tasks"]:
            continue
        seen.add(current)
        stack.extend(dag["tasks"][current]["depends"])
    return seen


class TestHandlerIntegrity(unittest.TestCase):
    def test_no_undefined_names(self):
        ruff = shutil.which("ruff")
        self.assertIsNotNone(ruff, "ruff is required for the undefined-name regression gate")
        result = subprocess.run(
            [ruff, "check", "--select", "F821,F823", "--output-format", "concise",
             str(PKG / "handlers_r48.py"), str(PKG / "handlers_r49.py")],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_all_handler_inputs_are_reachable_in_dag(self):
        import handlers_r49 as H49
        import deployment as D
        spec = json.loads(DAG_PATH.read_text(encoding="utf-8"))
        dag = {"tasks": {t["id"]: t for t in spec["tasks"]}}
        missing = {}
        for module in (H48, H49, D):
            for task, inputs in handler_inputs(module).items():
                unavailable = sorted(inputs - reachable(task, dag))
                if unavailable:
                    missing[task] = unavailable
        self.assertEqual(missing, {})

    def test_revision_2_separates_preflight_from_a100_handoff(self):
        spec = json.loads(DAG_PATH.read_text(encoding="utf-8"))
        tasks = {t["id"]: t for t in spec["tasks"]}
        self.assertEqual(spec["revision"], 2)
        self.assertEqual(spec["entry"], "R48C00")
        self.assertEqual(tasks["R48C00"]["depends"], [])
        self.assertEqual(tasks["R48C02"]["depends"], ["R48C00"])
        self.assertEqual(tasks["R48C01"]["depends"], ["A100"])
        self.assertIn("R48C03", tasks["R48C09"]["depends"])
        self.assertIn("R48C07", tasks["R48C12"]["depends"])
        self.assertIn("R48C01", tasks["R48C14"]["depends"])
        self.assertIn("R48C01", tasks["R49C08"]["depends"])

    def test_r48c09_minimal_real_handler_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            lr = Path(tmp) / "lr.jsonl"
            lr.write_text(json.dumps({
                "multiplier": 3, "lr_rows": 0.0003, "update_ratio_total": 0.05,
                "loss_before": {"my-zh": 1.0, "zh-my": 1.0},
                "loss_after": {"my-zh": 0.9, "zh-my": 0.9},
            }) + "\n", encoding="utf-8")
            docs = {
                ("R48C08", "rank.json"): {"models": {"q07": {"modules": []}}},
                ("R48G04", "lr.jsonl"): lr,
                ("R48G04", "lr_meta.json"): {"layer_grad_norms": [1.0] * 32},
                ("R48C03", "baseline.json"): {"arms": {}},
            }
            ctx = FakeCtx(tmp, docs)
            result = H48.task_R48C09(ctx)
            self.assertEqual(result["status"], "DONE")
            alloc = ctx.written["allocation.json"]
            self.assertEqual(alloc["static_rank_allocation"]["total_units"], 256)
            self.assertEqual(alloc["gradient_allocation"]["total_params"], 256 * 62464)

    def test_r48c12_minimal_real_handler_execution(self):
        docs = {
            ("R48C02", "lock.json"): {},
            ("R48C11", "errors.json"): {
                "predicted_layers": [23, 16, 31, 8],
                "category_predictions": {"numbers": {"layer_scores": {"23": 1.0}}},
            },
            ("R48G06", "edges.json"): {"candidate_edges": [
                {"layer": layer, "rel_change": 1.0} for layer in (4, 8, 16, 23)
            ]},
            ("R48C09", "allocation.json"): {},
            ("R48G04", "lr_meta.json"): {"layer_grad_norms": [1.0] * 32},
            ("R48C07", "masks.json"): {
                "language_mask_layers": [4, 8, 16, 23], "language_mask_score": {"4": 0.5},
            },
        }
        ctx = FakeCtx(".", docs)
        result = H48.task_R48C12(ctx)
        self.assertEqual(result["status"], "DONE")
        predictions = ctx.written["predictions.json"]
        self.assertEqual(len(predictions["schemes"]), 7)
        self.assertTrue(all(s["total_units"] == 256 for s in predictions["schemes"].values()))
    def test_r48_final_uses_validated_handoff_sha_everywhere(self):
        import inspect
        source = inspect.getsource(H48.task_R48C14)
        self.assertNotIn('lock["r47_result_sha"]', source)
        self.assertNotIn("lock['r47_result_sha']", source)
        self.assertGreaterEqual(source.count('handoff["r47_result_sha"]') + source.count("handoff['r47_result_sha']"), 3)
        self.assertIn('sha256_file(ctx.done_artifact("R48C01", "handoff.json"))', source)

    def test_deployment_handlers_use_real_module_entry_points(self):
        import handlers_r49 as H49
        import deployment as D
        ctx = object()
        for task in ("R49C04", "R49G08", "R49G11", "R49C07"):
            name = "task_" + task
            with unittest.mock.patch.object(D, name, return_value={"status": "BLOCKED", "note": "probe"}) as delegated:
                result = getattr(H49, name)(ctx)
                self.assertEqual(result["status"], "BLOCKED")
                delegated.assert_called_once_with(ctx)

    def test_r49_final_binds_handoff_sha_and_real_deployment_outcomes(self):
        import handlers_r49 as H49
        import inspect
        source = inspect.getsource(H49.task_R49C08)
        self.assertNotIn('lock["r47_result_sha"]', source)
        self.assertNotIn("lock['r47_result_sha']", source)
        self.assertGreaterEqual(source.count('handoff["r47_result_sha"]') + source.count("handoff['r47_result_sha']"), 3)
        self.assertIn('q4_doc.get("verification")', source)
        self.assertIn('phone_doc.get("device_status")', source)

    def test_adapter_loading_accepts_raw_base_and_peft_models(self):
        class Wrapped:
            def get_base_model(self):
                return "raw-base"
        raw = object()
        self.assertIs(H48._base_for_adapter(raw), raw)
        self.assertEqual(H48._base_for_adapter(Wrapped()), "raw-base")

    def test_g03_oom_retries_actually_reduce_gradient_batch(self):
        self.assertEqual(H48._r48g03_batch_sizes(1), (8, 4))
        self.assertEqual(H48._r48g03_batch_sizes(2), (4, 2))
        self.assertEqual(H48._r48g03_batch_sizes(3), (2, 1))
        self.assertEqual(H48._r48g03_batch_sizes(4), (2, 1))

    def test_node_runner_missing_or_unknown_status_fails_closed(self):
        import node_runner as N
        for returned in ({}, {"status": "UNVERIFIED"}, None):
            with self.subTest(returned=returned), tempfile.TemporaryDirectory() as tmp:
                dag = Path(tmp) / "dag.json"
                dag.write_text(json.dumps({"tasks": [{"id": "R48C00", "queue": "CPU"}]}), encoding="utf-8")
                argv = ["node_runner.py", "--task", "R48C00", "--root", str(Path(tmp) / "root"),
                        "--attempt", "1", "--dag", str(dag)]
                with unittest.mock.patch.object(N, "dispatch", return_value=returned), \
                        unittest.mock.patch.object(sys, "argv", argv):
                    rc = N.main()
                result = json.loads((Path(tmp) / "root/tasks/R48C00/attempt-1/result.json").read_text())
                self.assertEqual(rc, 1)
                self.assertEqual(result["status"], "FAILED")

    def test_cpu_context_does_not_probe_cuda(self):
        from node_runner import Ctx
        with tempfile.TemporaryDirectory() as tmp:
            dag = Path(tmp) / "dag.json"
            dag.write_text(json.dumps({"tasks": [{"id": "R48C00", "queue": "CPU"}]}), encoding="utf-8")
            ctx = Ctx("R48C00", Path(tmp) / "root", 1, dag)
            facts = ctx.env_facts()
            self.assertEqual(facts["queue"], "CPU")
            self.assertFalse(facts["cuda_probed"])
            self.assertNotIn("cuda_available", facts)


if __name__ == "__main__":
    unittest.main(verbosity=2)
