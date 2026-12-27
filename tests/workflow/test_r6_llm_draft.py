import json
import tempfile
import unittest
import subprocess
from pathlib import Path
from types import SimpleNamespace

from xmodel_ext.workflow.llm_draft import LocalDraftProvider


class R6LocalDraftProviderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = Path(self.tmp.name) / "model"
        self.model.mkdir()
        self.worker = Path(self.tmp.name) / "worker.py"
        self.worker.write_text("# fixture only\n", encoding="utf-8")

    def test_versioned_subprocess_contract(self):
        calls = []
        response = {"schema": "xmodel.r6.llm-draft-response.v1", "proposal": {"goal": "mobile", "seed": 0}}
        def runner(*args, **kwargs):
            calls.append((args, kwargs))
            return SimpleNamespace(returncode=0, stdout=(json.dumps(response) + "\n").encode())
        provider = LocalDraftProvider(self.model, python_executable="python", worker_path=self.worker, runner=runner)
        result = provider({"intent": "objective", "text": "mobile", "refs": []})
        self.assertEqual(result["seed"], 0)
        argv = calls[0][0][0]
        self.assertEqual(argv[:2], ["python", "-I"])
        self.assertEqual(calls[0][1]["env"]["HF_HUB_OFFLINE"], "1")
        self.assertNotEqual(calls[0][1]["cwd"], str(self.model))
        request = json.loads(calls[0][1]["input"])
        self.assertEqual(request["schema"], "xmodel.r6.llm-draft-request.v1")

    def test_default_worker_path_and_subprocess_timeout(self):
        provider = LocalDraftProvider(self.model)
        self.assertTrue(provider.worker_path.is_file())
        self.assertEqual(provider.worker_path.name, "llm_draft_worker.py")
        timed = LocalDraftProvider(self.model, worker_path=self.worker,
                                   runner=lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("worker", 1)))
        with self.assertRaises(TimeoutError):
            timed({"intent": "objective", "text": "x", "refs": []})

    def test_worker_failure_and_invalid_json_fail_closed(self):
        failed = LocalDraftProvider(self.model, worker_path=self.worker,
                                    runner=lambda *a, **k: SimpleNamespace(returncode=2, stdout=b""))
        with self.assertRaises(RuntimeError):
            failed({"intent": "objective", "text": "x", "refs": []})
        invalid = LocalDraftProvider(self.model, worker_path=self.worker,
                                     runner=lambda *a, **k: SimpleNamespace(returncode=0, stdout=b"not-json\n"))
        with self.assertRaises(ValueError):
            invalid({"intent": "objective", "text": "x", "refs": []})


if __name__ == "__main__":
    unittest.main()
