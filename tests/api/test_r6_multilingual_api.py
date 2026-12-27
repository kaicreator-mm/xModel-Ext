import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.data.typed_registry import TrainingAdmissionVerifier, configure_training_admission
from xmodel_ext.workflow import ApplicationService

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from test_r6_multilingual_admission import raw_jsonl, six_train_units  # noqa: E402


class R6MultilingualApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.service = ApplicationService(self.root, approved_roots=[self.root])
        self.client = TestClient(create_app(self.service, allowed_hosts=("testserver",)))
        self.project = self.client.post("/api/v1/projects", json={"name": "Multilingual", "domain": "translation"}).json()["id"]
        self.base = f"/api/v1/projects/{self.project}"

    def test_projection_and_fit_admission(self):
        path = self.root / "master.jsonl"
        path.write_bytes(raw_jsonl(six_train_units(3)))
        preview = self.client.post(self.base + "/imports/preview", json={"kind": "dataset", "source": str(path), "role": "FIT", "license": "CC-BY-4.0"})
        rev = self.client.post(self.base + "/imports/commit", json={"kind": "dataset", "preview_digest": preview.json()["preview_digest"], "request_key": "ml-1"}).json()
        projected = self.client.post(self.base + "/datasets/multilingual/project", json={"dataset_rev": rev, "projection": ["zh-my", "my-zh"], "role": "FIT"})
        self.assertEqual(projected.status_code, 200, projected.text)
        refs = projected.json()["view_refs"]
        ref = refs["zh-my"] if isinstance(refs, dict) else next(item for item in refs if item["direction"] == "zh-my")
        verifier = TrainingAdmissionVerifier(b"fit-startup-admission-key-32bytes!!", authorities=["external-fit-review-board"])
        configure_training_admission(self.service._dataset_registry(self.project), verifier=verifier)
        subject = self.service._dataset_registry(self.project).get_view_admission_subject(self.project, ref)
        credential = verifier.issue(**subject, authority="external-fit-review-board", credential_id="api-fit-1")
        admitted = self.client.post(self.base + "/datasets/multilingual/admission", json={"view_ref": ref, "credential": credential})
        self.assertEqual(admitted.status_code, 200, admitted.text)
        self.assertTrue(admitted.json()["admitted"], admitted.text)
        self.assertFalse(admitted.json()["training_authorized"])
        replay = self.client.post(self.base + "/datasets/multilingual/admission", json={"view_ref": ref, "credential": credential})
        self.assertTrue(replay.json()["admitted"])


if __name__ == "__main__":
    unittest.main()
