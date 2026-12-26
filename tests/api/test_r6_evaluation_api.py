import tempfile
import unittest

from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow import ApplicationService


class R6EvaluationApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.service = ApplicationService(self.tmp.name)
        self.addCleanup(self.service.close)
        self.client = TestClient(create_app(self.service, allowed_hosts=("testserver",)))
        self.project = self.client.post("/api/v1/projects", json={"name": "Eval", "domain": "translation"}).json()["id"]
        self.base = f"/api/v1/projects/{self.project}/studio"

    def test_protocol_draft_schema_and_independent_version(self):
        draft = self.client.post(self.base + "/eval/source-draft", json={"source": "chrF++；zh-my,my-zh；seed=0；retain baseline"})
        self.assertEqual(draft.status_code, 200, draft.text)
        self.assertFalse(draft.json()["execution_started"])
        schema = self.client.post(self.base + "/eval/schema", json={"eval_method": draft.json(), "selection_policy": draft.json()})
        self.assertEqual(schema.status_code, 200, schema.text)
        self.assertEqual(schema.json()["protocol_digest"], draft.json()["protocol_digest"])
        saved = self.client.post(self.base + "/eval/protocols", json={"eval_method": draft.json(), "selection_policy": draft.json(), "title": "mobile-eval"})
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json()["revision"], 1)
        listed = self.client.get(self.base + "/eval/protocols")
        self.assertEqual(listed.json()["items"][0]["digest"], saved.json()["digest"])
        reopened_service = ApplicationService(self.tmp.name)
        self.addCleanup(reopened_service.close)
        reopened = TestClient(create_app(reopened_service, allowed_hosts=("testserver",)))
        self.assertEqual(reopened.get(self.base + "/eval/protocols").json()["items"][0]["digest"], saved.json()["digest"])
        self.assertEqual(self.client.get(self.base + "/eval-form-contract").status_code, 200)
        other = self.client.post("/api/v1/projects", json={"name": "Other", "domain": "other"}).json()["id"]
        cross = self.client.post(f"/api/v1/projects/{other}/studio/eval/protocols", json={"eval_method": draft.json(), "selection_policy": draft.json()})
        self.assertEqual(cross.status_code, 400, cross.text)


if __name__ == "__main__":
    unittest.main()
