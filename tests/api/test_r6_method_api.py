import tempfile
import unittest

from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow import ApplicationService


class R6MethodApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.service = ApplicationService(self.tmp.name)
        self.client = TestClient(create_app(self.service, allowed_hosts=("testserver",)))
        self.project = self.client.post("/api/v1/projects", json={"name": "Methods", "domain": "translation"}).json()["id"]
        self.base = f"/api/v1/projects/{self.project}/studio"

    def test_source_schema_presets_and_seed_zero(self):
        draft = self.client.post(self.base + "/methods/source-draft", json={"source": "lora_sft", "session_id": "method-draft"})
        self.assertEqual(draft.status_code, 200, draft.text)
        self.assertFalse(draft.json()["execution_started"])
        schema = self.client.post(self.base + "/methods/schema", json={"method_revision": draft.json(), "preset": "lora_sft_domain_baseline", "overrides": {}})
        self.assertEqual(schema.status_code, 200, schema.text)
        self.assertEqual(schema.json()["parameters"]["seed"], 0)
        self.assertEqual(len(schema.json()["dimensions"]), 8)
        self.assertFalse(schema.json()["runnable"])
        presets = self.client.get(self.base + "/method-presets?method_id=lora_sft")
        self.assertGreaterEqual(len(presets.json()["items"]), 2)
        form = self.client.get(self.base + "/method-form-contract")
        self.assertEqual(form.status_code, 200)

    def test_conflicts_and_cross_project_rejected(self):
        draft = self.client.post(self.base + "/methods/source-draft", json={"source": "lora_sft"})
        conflict = self.client.post(self.base + "/methods/schema", json={"method_revision": draft.json(), "overrides": {"warmup_ratio": 0.1, "warmup_steps": 2}})
        self.assertEqual(conflict.status_code, 200)
        self.assertFalse(conflict.json()["config_valid"])
        self.assertTrue(any(item["code"] == "WARMUP_RATIO_STEPS_CONFLICT" for item in conflict.json()["conflicts"]))
        other = self.client.post("/api/v1/projects", json={"name": "Other", "domain": "other"}).json()["id"]
        rejected = self.client.post(f"/api/v1/projects/{other}/studio/methods/schema", json={"method_revision": draft.json(), "overrides": {}})
        self.assertEqual(rejected.status_code, 400)
        self.assertEqual(self.client.post(self.base + "/methods/schema", json={"method_revision": draft.json(), "overrides": {}, "execute": True}).status_code, 422)
    def test_effective_config_seed_and_sm70_bf16(self):
        draft = self.client.post(self.base + "/methods/source-draft", json={"source": "lora_sft"})
        effective = self.client.post(self.base + "/effective-config", json={"recipe": draft.json(), "device": {"type": "cpu"}, "backend": "transformers_trl", "overrides": {"seed": 0}, "data_role": "FIT"})
        self.assertEqual(effective.status_code, 200, effective.text)
        self.assertEqual(effective.json()["parameters"]["seed"], 0)
        self.assertFalse(effective.json()["consumption_verified"])
        rejected = self.client.post(self.base + "/effective-config", json={"recipe": draft.json(), "device": {"type": "cuda", "compute_capability": [7, 0]}, "backend": "transformers_trl", "overrides": {"dtype": "bfloat16"}, "data_role": "FIT"})
        self.assertIn(rejected.status_code, (200, 400))
        if rejected.status_code == 200:
            self.assertFalse(rejected.json()["config_valid"])
            self.assertTrue(any("BF16" in item["code"] for item in rejected.json()["field_errors"]))
        else:
            self.assertIn("BF16", rejected.text)


if __name__ == "__main__":
    unittest.main()
