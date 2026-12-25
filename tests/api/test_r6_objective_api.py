import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow import ApplicationService


class R6ObjectiveApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.service = ApplicationService(self.tmp.name)
        self.client = TestClient(create_app(self.service, allowed_hosts=("testserver",)))
        created = self.client.post("/api/v1/projects", json={"name": "Mobile", "domain": "translation"})
        self.assertEqual(created.status_code, 201)
        self.project = created.json()["id"]
        self.base = f"/api/v1/projects/{self.project}/objectives/default"
        self.objective = {
            "languages": ["zh", "my"], "domain": "mobile translation", "deployment": "offline-mobile",
            "quality_priorities": ["severe_errors", "domain_quality"], "comparator": None,
        }

    def test_draft_save_version_and_stale_conflict(self):
        draft = self.client.get(self.base)
        self.assertEqual(draft.status_code, 200)
        self.assertEqual(draft.json()["revision"], 0)
        first = self.client.put(self.base, json=self.objective)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json()["revision"], 1)
        second = self.client.put(self.base, json={**self.objective, "expected_revision": 1})
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(second.json()["revision"], 2)
        stale = self.client.put(self.base, json={**self.objective, "expected_revision": 1})
        self.assertEqual(stale.status_code, 409)
        revisions = self.client.get(self.base + "/revisions")
        self.assertEqual([x["revision"] for x in revisions.json()], [2, 1])
        self.assertTrue((Path(self.tmp.name) / "workspace.sqlite3.pre-r6").is_file() is False)

    def test_unknown_project_cross_project_and_strict_fields(self):
        missing = self.client.put("/api/v1/projects/missing/objectives/default", json=self.objective)
        self.assertEqual(missing.status_code, 404)
        foreign = {**self.objective, "comparator": {"project_id": "other", "kind": "model", "id": "J", "revision": 1, "digest": "a" * 64}}
        self.assertEqual(self.client.put(self.base, json=foreign).status_code, 400)
        self.assertEqual(self.client.put(self.base, json={**self.objective, "runnable": True}).status_code, 422)
        self.assertEqual(self.client.put(self.base, json={**self.objective, "languages": "zh,my"}).status_code, 422)
        self.assertEqual(self.client.put(self.base, json=self.objective, content="not-json").status_code, 415)

    def test_cross_project_read_is_not_visible(self):
        self.assertEqual(self.client.put(self.base, json=self.objective).status_code, 200)
        other = self.client.post("/api/v1/projects", json={"name": "Other", "domain": "other"}).json()["id"]
        self.assertEqual(self.client.get(f"/api/v1/projects/{other}/objectives/default").json()["revision"], 0)
        self.assertEqual(self.client.get(f"/api/v1/projects/{other}/objectives/default/revisions").json(), [])


if __name__ == "__main__":
    unittest.main()
