import copy
import tempfile
import unittest

from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow import ApplicationService


class R6TemplateApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.service = ApplicationService(self.tmp.name)
        self.client = TestClient(create_app(self.service, allowed_hosts=("testserver",)))
        self.project = self.client.post("/api/v1/projects", json={"name": "Templates", "domain": "translation"}).json()["id"]
        self.base = f"/api/v1/projects/{self.project}/templates"

    def test_r41_preview_and_early_selection_rejected(self):
        preview = self.client.get(self.base + "/r41-preview")
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(len(preview.json()["template"]["nodes"]), 12)
        self.assertFalse(preview.json()["autostart"])
        self.assertFalse(preview.json()["training_admitted"])
        early = copy.deepcopy(preview.json()["template"])
        for node in early["nodes"]:
            if node["id"] == "C_select":
                node["depends_on"] = [dep for dep in node["depends_on"] if (dep if isinstance(dep, str) else dep["node"]) != "C50"]
                cand = node["inputs"]["candidate"]
                if isinstance(cand, list):
                    node["inputs"]["candidate"] = [x for x in cand if "C50" not in (x if isinstance(x, str) else x.get("ref", ""))]
        invalid = self.client.post(self.base + "/validate", json={"template": early, "strict": True})
        self.assertEqual(invalid.status_code, 200, invalid.text)
        self.assertFalse(invalid.json()["valid"])
        self.assertTrue(any("C50" in str(item) for item in invalid.json()["diagnostics"]))
        automatic = copy.deepcopy(preview.json()["template"])
        automatic["execution"]["adoption_policy"] = "AUTO_REPLACE"
        rejected = self.client.post(self.base + "/validate", json={"template": automatic, "strict": True})
        self.assertFalse(rejected.json()["valid"])
        self.assertTrue(any(item["code"] == "EXECUTION_AUTHORITY_FORBIDDEN" for item in rejected.json()["diagnostics"]))


if __name__ == "__main__":
    unittest.main()
