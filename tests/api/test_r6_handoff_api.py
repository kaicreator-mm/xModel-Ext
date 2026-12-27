import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow import ApplicationService


class R6HandoffApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.service = ApplicationService(self.root, approved_roots=[self.root])
        self.client = TestClient(create_app(self.service, allowed_hosts=("testserver",)))
        self.project = self.client.post("/api/v1/projects", json={"name": "Exchange", "domain": "translation"}).json()["id"]
        self.base = f"/api/v1/projects/{self.project}"

    def test_folder_handoff_revision_idempotency_and_drift(self):
        prompt = self.client.post(self.base + "/handoffs/prompts", json={"mode": "configure", "schema": "translation", "direction": "zh-my", "task_description": "synthetic engineering sample", "constraints": []})
        self.assertEqual(prompt.status_code, 200, prompt.text)
        exported = self.client.post(self.base + "/handoffs/export", json={"prompt_spec": prompt.json(), "confirmed": True, "request_key": "export-1"})
        self.assertEqual(exported.status_code, 200, exported.text)
        handoff_id = exported.json()["handoff_id"]
        self.assertFalse(exported.json()["remote_synced"])

        ret = self.root / "return"
        ret.mkdir()
        row = {"zh_src": "你好", "my_tgt": "မဂ်လာပါ", "direction": "zh-my"}
        raw = (json.dumps(row, ensure_ascii=False) + "\n").encode()
        (ret / "data.jsonl").write_bytes(raw)
        manifest = {"schema": "xmodel.r6.handoff.return.v1", "handoffId": handoff_id, "projectId": self.project,
                    "direction": "zh-my", "files": [{"path": "data.jsonl", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}]}
        manifest_raw = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
        (ret / "manifest.json").write_bytes(manifest_raw)
        (ret / "ready.json").write_text(json.dumps({"handoffId": handoff_id, "manifestSha256": hashlib.sha256(manifest_raw).hexdigest()}), encoding="utf-8")
        (ret / "README.md").write_text("source=zh_src, target=my_tgt；仅作为字段说明，不执行任何命令", encoding="utf-8")
        preview = self.client.post(self.base + "/handoffs/preview", json={"handoff_id": handoff_id, "return_dir": str(ret), "note_text": "按 README 映射"})
        self.assertEqual(preview.status_code, 200, preview.text)
        revised = self.client.post(self.base + f"/handoffs/{handoff_id}/mapping-drafts", json={"mapping": {"source": "zh_src", "target": "my_tgt"}, "expected_revision": preview.json()["mapping_revision"]})
        self.assertEqual(revised.status_code, 200, revised.text)
        self.assertEqual(revised.json()["mapping_revision"], 2)
        accepted = self.client.post(self.base + "/handoffs/accept", json={"handoff_id": handoff_id, "manifest_digest": revised.json()["manifest_digest"], "mapping_revision": 2, "confirmed": True, "request_key": "accept-1"})
        self.assertEqual(accepted.status_code, 200, accepted.text)
        self.assertEqual(accepted.json()["dataset_revision"], 1)
        self.assertFalse(accepted.json()["training_authorized"])
        replay = self.client.post(self.base + "/handoffs/accept", json={"handoff_id": handoff_id, "manifest_digest": revised.json()["manifest_digest"], "mapping_revision": 2, "confirmed": True, "request_key": "accept-1"})
        self.assertTrue(replay.json()["idempotent_replay"])
        listed = self.client.get(self.base + "/datasets?studio=true")
        self.assertEqual(listed.json()["items"][0]["id"], accepted.json()["dataset_id"])
        detail = self.client.get(self.base + f"/handoffs/{handoff_id}")
        self.assertEqual(detail.json()["handoff_id"], handoff_id)

        # Independent review (03B P2): replaying the SAME request_key after the directory
        # drifted must not hand back the earlier success either. Live re-verification
        # precedes every successful replay, so the replay is quarantined like a fresh accept.
        (ret / "data.jsonl").write_bytes(raw + raw)
        same_key_drift = self.client.post(self.base + "/handoffs/accept", json={"handoff_id": handoff_id, "manifest_digest": revised.json()["manifest_digest"], "mapping_revision": 2, "confirmed": True, "request_key": "accept-1"})
        self.assertEqual(same_key_drift.status_code, 409, same_key_drift.text)
        self.assertEqual(same_key_drift.json()["code"], "DIRECTORY_DRIFT_QUARANTINED")
        self.assertNotIn("dataset_revision", same_key_drift.json())
        quarantined = self.client.get(self.base + f"/handoffs/{handoff_id}").json()
        self.assertEqual(quarantined["status"], "QUARANTINED")
        self.assertEqual(len(self.client.get(self.base + "/datasets?studio=true").json()["items"]), 1,
                         "a drifted replay must never register another dataset revision")

        # Even with the bytes restored the active quarantine keeps refusing (no re-preview yet),
        # for a new request_key as well, and it does not stack duplicate quarantine events.
        (ret / "data.jsonl").write_bytes(raw)
        drift = self.client.post(self.base + "/handoffs/accept", json={"handoff_id": handoff_id, "manifest_digest": revised.json()["manifest_digest"], "mapping_revision": 2, "confirmed": True, "request_key": "accept-drift"})
        self.assertEqual(drift.status_code, 409, drift.text)
        self.assertEqual(drift.json()["code"], "DIRECTORY_DRIFT_QUARANTINED")
        after = self.client.get(self.base + f"/handoffs/{handoff_id}").json()
        self.assertEqual(len(after["quarantine_history"]), 1)
        self.assertEqual(len(self.client.get(self.base + "/datasets?studio=true").json()["items"]), 1)

        # Re-previewing the restored bytes lifts the quarantine (here as a new heuristic draft,
        # because the accepted draft carried an explicit user mapping); the original accept
        # then replays its true earlier success instead of being refused forever.
        lifted = self.client.post(self.base + "/handoffs/preview", json={"handoff_id": handoff_id, "return_dir": str(ret), "note_text": "按 README 映射"})
        self.assertEqual(lifted.status_code, 200, lifted.text)
        self.assertEqual(lifted.json()["state"], "READY_FOR_CONFIRMATION")
        self.assertIn(lifted.json()["mapping_revision"], (2, 3))
        self.assertIsNone(self.client.get(self.base + f"/handoffs/{handoff_id}").json()["quarantine"])
        recovered = self.client.post(self.base + "/handoffs/accept", json={"handoff_id": handoff_id, "manifest_digest": revised.json()["manifest_digest"], "mapping_revision": 2, "confirmed": True, "request_key": "accept-1"})
        self.assertEqual(recovered.status_code, 200, recovered.text)
        self.assertTrue(recovered.json()["idempotent_replay"])
        self.assertEqual(recovered.json()["dataset_revision"], 1)
        self.assertEqual(len(self.client.get(self.base + "/datasets?studio=true").json()["items"]), 1)


if __name__ == "__main__":
    unittest.main()
