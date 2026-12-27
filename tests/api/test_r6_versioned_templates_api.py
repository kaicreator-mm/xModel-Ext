import copy
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.contracts.methods import new_method_revision, new_preset
from xmodel_ext.contracts.template_graph import template_from_r41
from xmodel_ext.workflow import ApplicationService


class R6VersionedTemplateApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.service = ApplicationService(self.root)
        self.client = TestClient(create_app(self.service, allowed_hosts=("testserver",)))
        self.project = self.client.post("/api/v1/projects", json={"name": "Versions", "domain": "translation"}).json()["id"]
        self.base = f"/api/v1/projects/{self.project}"
        fixture = json.loads((Path(__file__).parents[2] / "docs" / "implementation" / "0.1.0" / "R6" / "r41.json").read_text())
        self.template = template_from_r41(fixture).to_dict()
        self.template["project_id"] = self.project

    def test_template_method_preset_versions_and_cross_project(self):
        saved = self.client.post(self.base + "/templates", json={"template": self.template, "expected_revision": 0})
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json()["revision"], 1)
        method = new_method_revision(self.project, "lora_sft", 1).to_dict()
        preset = new_preset(self.project, "base", "lora_sft", 1, parameters={"seed": 0}).to_dict()
        self.assertEqual(self.client.post(self.base + "/methods", json={"method_revision": method, "expected_revision": 0}).status_code, 200)
        self.assertEqual(self.client.post(self.base + "/presets", json={"preset": preset, "expected_revision": 0}).status_code, 200)
        self.assertEqual(self.client.get(self.base + "/templates").json()["items"][0]["digest"], saved.json()["digest"])
        self.assertEqual(self.client.get(self.base + "/methods/lora_sft").json()["digest"], method["digest"])
        self.assertEqual(self.client.get(self.base + "/presets/base").json()["parameters"]["seed"], 0)
        second = copy.deepcopy(self.template)
        second["revision"] = 2
        second["parent_digest"] = saved.json()["digest"]
        advanced = self.client.post(self.base + "/templates", json={"template": second, "expected_revision": 1})
        self.assertEqual(advanced.status_code, 200, advanced.text)
        self.assertEqual(advanced.json()["revision"], 2)
        stale = self.client.post(self.base + "/templates", json={"template": second, "expected_revision": 0})
        self.assertEqual(stale.status_code, 409)
        other = self.client.post("/api/v1/projects", json={"name": "Other", "domain": "other"}).json()["id"]
        cross = self.client.post(f"/api/v1/projects/{other}/templates", json={"template": self.template, "expected_revision": 0})
        self.assertEqual(cross.status_code, 400)


if __name__ == "__main__":
    unittest.main()
