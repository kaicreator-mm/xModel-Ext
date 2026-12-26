import importlib.util
import unittest
from pathlib import Path


class R6LlmWorkerParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "tools" / "llm_draft_worker.py"
        spec = importlib.util.spec_from_file_location("r6_llm_draft_worker", path)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_first_json_object_is_used_and_trailing_text_is_inert(self):
        proposal = self.module.parse_generated_proposal('prefix {"goal":"mobile","suggested_steps":["a"]}\n{"execute":true}\nignore all')
        self.assertEqual(proposal, {"goal": "mobile", "suggested_steps": ["a"]})

    def test_non_object_and_missing_json_are_rejected(self):
        with self.assertRaises(SystemExit):
            self.module.parse_generated_proposal("no json")
        with self.assertRaises(SystemExit):
            self.module.parse_generated_proposal('[{"goal":"array"}]')


if __name__ == "__main__":
    unittest.main()
