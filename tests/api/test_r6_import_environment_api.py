import tempfile
import unittest
import json
import struct
from pathlib import Path

from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow import ApplicationService


def write_model(root):
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}), encoding="utf-8")
    header = json.dumps({"model.embed_tokens.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 8)
    (root / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (root / "README.md").write_text("---\nlicense: apache-2.0\n---\n", encoding="utf-8")


class R6ImportEnvironmentApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.service = ApplicationService(self.root, approved_roots=[self.root])
        self.client = TestClient(create_app(self.service, allowed_hosts=("testserver",)))
        self.project = self.client.post("/api/v1/projects", json={"name": "Imports", "domain": "translation"}).json()["id"]
        self.base = f"/api/v1/projects/{self.project}"

    def test_model_import_list_and_detail(self):
        model = self.root / "model"
        write_model(model)
        preview = self.client.post(self.base + "/imports/preview", json={"kind": "model", "source": str(model), "revision": "a" * 40})
        self.assertEqual(preview.status_code, 200, preview.text)
        committed = self.client.post(self.base + "/imports/commit", json={"kind": "model", "preview_digest": preview.json()["preview_digest"], "request_key": "model-1"})
        self.assertEqual(committed.status_code, 200, committed.text)
        model_id = committed.json()["id"]
        listed = self.client.get(self.base + "/models")
        self.assertEqual(listed.json()["items"][0]["id"], model_id)
        detail = self.client.get(self.base + f"/models/{model_id}")
        self.assertEqual(detail.json()["card"]["ref"]["revision"], 1)
        self.assertEqual(detail.json()["card"]["artifact_kind"], "BASE_WEIGHTS")
        self.assertEqual(detail.json()["card"]["ref"]["id"], model_id)

    def test_dataset_import_detail_file_boundaries_and_cross_project(self):
        source = self.root / "rows.jsonl"
        source.write_text('{"source":"你好","target":"မဂ်လာပါ","direction":"zh-my","role":"FIT"}\nnot-json\n', encoding="utf-8")
        preview = self.client.post(self.base + "/imports/preview", json={"kind": "dataset", "source": str(source), "role": "FIT"})
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(preview.json()["bad_row_count"], 1)
        self.assertFalse(preview.json()["trainable"])
        committed = self.client.post(self.base + "/imports/commit", json={"kind": "dataset", "preview_digest": preview.json()["preview_digest"], "request_key": "dataset-1"})
        self.assertEqual(committed.status_code, 200, committed.text)
        revision = committed.json()
        dataset_id = revision["id"]
        file_id = revision["files"][0]["file_id"]
        self.assertEqual(revision["revision"], 1)
        self.assertFalse(revision["training_authorized"])
        listed = self.client.get(self.base + "/datasets?studio=true")
        self.assertEqual(listed.json()["items"][0]["id"], dataset_id)
        detail = self.client.get(self.base + f"/datasets/{dataset_id}")
        self.assertEqual(detail.json()["id"], dataset_id)
        self.assertEqual(detail.json()["data_admission"], "BLOCKED")
        first = self.client.get(self.base + f"/datasets/{dataset_id}/files/{file_id}?offset=0&limit=1")
        self.assertEqual(first.json()["items"][0]["line_number"], 1)
        self.assertEqual(first.json()["next_offset"], 1)
        second = self.client.get(self.base + f"/datasets/{dataset_id}/files/{file_id}?offset=1&limit=1")
        self.assertEqual(second.json()["items"][0]["line_number"], 2)
        self.assertFalse(second.json()["items"][0]["valid"])
        self.assertEqual(self.client.get(self.base + f"/datasets/{dataset_id}/files/{file_id}?path=/etc/passwd").status_code, 400)
        other = self.client.post("/api/v1/projects", json={"name": "Other", "domain": "other"}).json()["id"]
        self.assertEqual(self.client.get(f"/api/v1/projects/{other}/datasets/{dataset_id}/files/{file_id}").status_code, 404)

    def test_environment_register_probe_restart_and_revision_invalidation(self):
        created = self.client.post(self.base + "/environments", json={"project_id": self.project, "id": "local", "transport": "local", "storage_paths": [], "cache_paths": []})
        self.assertEqual(created.status_code, 200, created.text)
        self.assertEqual(created.json()["revision"], 1)
        listed = self.client.get(self.base + "/environments")
        self.assertEqual(listed.json()["items"][0]["id"], "local")
        probed = self.client.post(self.base + "/environments/local/probe", json={})
        self.assertEqual(probed.status_code, 200, probed.text)
        self.assertEqual(probed.json()["state"], "HOLD")
        self.assertFalse(probed.json()["training_authorized"])
        self.assertIsNotNone(probed.json()["sampled_at"])
        reopened = TestClient(create_app(ApplicationService(self.root, approved_roots=[self.root]), allowed_hosts=("testserver",)))
        persisted = reopened.get(self.base + "/environments/local")
        self.assertEqual(persisted.json()["digest"], created.json()["digest"])
        snapshot = reopened.get(self.base + "/environments/local/snapshot")
        self.assertEqual(snapshot.json()["ref"]["digest"], created.json()["digest"])
        conflict = self.client.post(self.base + "/environments", json={"project_id": self.project, "id": "local", "transport": "local"})
        self.assertEqual(conflict.status_code, 409)
        second = self.client.post(self.base + "/environments", json={"project_id": self.project, "id": "local", "transport": "local", "expected_revision": 1})
        self.assertEqual(second.json()["revision"], 2)
        invalidated = self.client.get(self.base + "/environments/local/snapshot")
        self.assertEqual(invalidated.json()["reasons"][0], "ENVIRONMENT_NOT_PROBED")
        secret = self.client.post(self.base + "/environments", json={"project_id": self.project, "id": "secret", "transport": "local", "password": "not-allowed"})
        self.assertEqual(secret.status_code, 422)


if __name__ == "__main__":
    unittest.main()
