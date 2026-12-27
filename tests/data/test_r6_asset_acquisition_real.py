"""R6 delta P1-01: REAL remote asset import against the public Hugging Face Hub.

No fakes: the real huggingface_hub metadata provider and the real ``hf_hub_download``
fetcher move real bytes from huggingface.co into the application cache. If the Hub is
unreachable the class is skipped with the actual error, never mocked. Set
``XMODEL_EVIDENCE_DIR`` to also write a JSON transcript of what happened.
"""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.data.hub import RemoteSourceError, hf_metadata_provider
from xmodel_ext.workflow.service import ApplicationService

REAL_MODEL = "sshleifer/tiny-gpt2"                          # 4.7 MB, public, ungated
REAL_DATASET = "hf-internal-testing/librispeech_asr_dummy"  # 9.2 MB, one parquet, public, ungated


def _hub_reachable():
    try:
        info = hf_metadata_provider("model", timeout=10)(REAL_MODEL)
        return True, None if info else None
    except RemoteSourceError as exc:
        return False, {"code": exc.code, "http_status": exc.http_status, "message": str(exc)}
    except Exception as exc:  # noqa: BLE001 - report any environment failure verbatim
        return False, {"code": "UNREACHABLE", "message": type(exc).__name__ + ": " + str(exc)[:200]}


def _record(name, body):
    out = os.environ.get("XMODEL_EVIDENCE_DIR")
    if not out:
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / (name + ".json")).write_text(json.dumps(body, ensure_ascii=False, indent=1, default=str),
                                              encoding="utf-8")


class R6RealRemoteImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Other test modules force HF_HUB_OFFLINE=1 at import time (they must never touch the
        # network). This class exists to do the opposite, so it disables offline mode for its
        # own scope only, and restores whatever the surrounding suite had set.
        import huggingface_hub.constants as hub_constants
        cls._saved_offline = hub_constants.HF_HUB_OFFLINE
        hub_constants.HF_HUB_OFFLINE = False
        # One transient lookup failure must not silently skip a real-evidence test: retry a
        # few times, and only skip when the Hub consistently does not answer.
        why = None
        for attempt in range(4):
            ok, why = _hub_reachable()
            if ok:
                break
            time.sleep(2.0 * (attempt + 1))
        if not ok:
            hub_constants.HF_HUB_OFFLINE = cls._saved_offline
            raise unittest.SkipTest("Hugging Face Hub unreachable (recorded, not mocked): " + json.dumps(why))
        cls.reach = {"checked_at": time.time(), "model": REAL_MODEL, "dataset": REAL_DATASET}

    @classmethod
    def tearDownClass(cls):
        import huggingface_hub.constants as hub_constants
        hub_constants.HF_HUB_OFFLINE = cls._saved_offline

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r6-real-hf-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.svc = ApplicationService(str(self.root), approved_roots=[str(self.root)])
        self.client = TestClient(create_app(self.svc, allowed_hosts=("testserver",)))
        self.pid = self.client.post("/api/v1/projects", json={"name": "real", "domain": "translation"}).json()["id"]
        self.base = f"/api/v1/projects/{self.pid}"

    def _preview(self, kind, source, **extra):
        r = self.client.post(self.base + "/imports/preview", json={"kind": kind, "source": source, **extra})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def _acquire(self, kind, digest, key):
        r = self.client.post(self.base + "/imports/acquire", json={
            "kind": kind, "preview_digest": digest, "confirm": True, "request_key": key})
        self.assertEqual(r.status_code, 202, r.text)
        return self.svc._asset_acquirer().wait(self.pid, r.json()["acquisition_id"], timeout=300)

    def test_real_hf_model_import_full_lifecycle(self):
        t0 = time.time()
        pv = self._preview("model", REAL_MODEL)
        self.assertEqual(pv["state"], "REMOTE_METADATA_ONLY")
        self.assertIs(pv["usable"], False)
        self.assertIs(pv["download_authorized"], False)
        self.assertTrue(pv["remote"]["reachable"])
        self.assertTrue(pv["acquisition"]["available"])
        self.assertFalse((self.root / "remote-cache").exists() and any((self.root / "remote-cache").iterdir()),
                         "a preview must not download")
        rec = self._acquire("model", pv["preview_digest"], "real-model-1")
        self.assertEqual(rec["state"], "LOCALIZED", rec)
        self.assertTrue(rec["integrity"]["verified"], rec["integrity"])
        self.assertTrue(rec["result_usable"], rec)
        # Any LFS weight file must have been verified by sha256, small files by git blob id.
        lfs = [f for f in rec["manifest"] if f.get("sha256")]
        self.assertTrue(lfs, "real repos store weights as LFS objects with sha256 digests")
        pv2 = self._preview("model", "https://huggingface.co/" + REAL_MODEL)
        self.assertEqual(pv2["state"], "PREVIEW_READY")
        self.assertEqual(pv2["availability"], "LOCAL_FILES_VERIFIED")
        self.assertEqual(pv2["commit"], pv["commit"])
        by_id = self._preview("model", REAL_MODEL)
        self.assertEqual((by_id["commit"], by_id["manifest_digest"]), (pv2["commit"], pv2["manifest_digest"]))
        rc = self.client.post(self.base + "/imports/commit", json={
            "kind": "model", "preview_digest": pv2["preview_digest"], "request_key": "real-model-commit"})
        self.assertEqual(rc.status_code, 200, rc.text)
        self.assertEqual(rc.json()["state"], "REGISTERED")
        self.assertTrue(rc.json()["bytes_verified"])
        detail = self.client.get(self.base + f"/models/{rc.json()['id']}").json()
        self.assertEqual(detail["card"]["source"]["locator"], REAL_MODEL)
        self.assertEqual(detail["card"]["commit"], pv["commit"])
        _record("real-hf-model-import", {
            "source": REAL_MODEL, "commit": pv["commit"], "file_count": pv["file_count"],
            "total_bytes": pv["total_bytes"], "bytes_transferred": rec["bytes_transferred"],
            "integrity": rec["integrity"], "lfs_files_verified": len(lfs),
            "registered": rc.json()["state"], "architectures": rc.json().get("architectures"),
            "elapsed_s": round(time.time() - t0, 2)})

    def test_real_hf_dataset_import_full_lifecycle(self):
        t0 = time.time()
        url = "https://huggingface.co/datasets/" + REAL_DATASET
        pv = self._preview("dataset", url)
        self.assertEqual(pv["state"], "REMOTE_METADATA_ONLY")
        self.assertIs(pv["usable"], False)
        # Dataset preview lists only importable data formats, not README / .gitattributes.
        self.assertTrue(all(f["path"].endswith((".jsonl", ".csv", ".parquet", ".txt")) for f in pv["files"]))
        self.assertTrue(pv["files"])
        by_id = self._preview("dataset", REAL_DATASET)
        self.assertEqual((by_id["commit"], by_id["manifest_digest"]), (pv["commit"], pv["manifest_digest"]))
        rec = self._acquire("dataset", pv["preview_digest"], "real-dataset-1")
        self.assertEqual(rec["state"], "LOCALIZED", rec)
        self.assertTrue(rec["integrity"]["verified"], rec["integrity"])
        pv2 = self._preview("dataset", url)
        self.assertEqual(pv2["state"], "PREVIEW_READY", pv2["errors"])
        self.assertTrue(pv2["usable"])
        self.assertGreater(pv2["row_count"], 0)
        rc = self.client.post(self.base + "/imports/commit", json={
            "kind": "dataset", "preview_digest": pv2["preview_digest"], "request_key": "real-dataset-commit"})
        self.assertEqual(rc.status_code, 200, rc.text)
        self.assertEqual(rc.json()["state"], "REGISTERED")
        file_id = rc.json()["files"][0]["file_id"]
        page = self.client.get(self.base + f"/datasets/{rc.json()['id']}/files/{file_id}?offset=0&limit=2")
        self.assertEqual(page.status_code, 200, page.text)
        self.assertEqual(len(page.json()["items"]), 2)
        _record("real-hf-dataset-import", {
            "source": REAL_DATASET, "commit": pv["commit"], "files": [f["path"] for f in pv["files"]],
            "total_bytes": pv["total_bytes"], "bytes_transferred": rec["bytes_transferred"],
            "integrity": rec["integrity"], "row_count": pv2["row_count"], "formats": pv2["formats"],
            "registered": rc.json()["state"], "elapsed_s": round(time.time() - t0, 2)})

    def test_real_nonexistent_dataset_is_reported_not_found(self):
        # The independent acceptance used this id: the Hub answers 401 for it.
        pv = self._preview("dataset", "https://huggingface.co/datasets/audit/example")
        self.assertIs(pv["usable"], False)
        self.assertFalse(pv["remote"]["reachable"])
        self.assertIn("REMOTE_NOT_FOUND", pv["errors"])
        self.assertEqual(pv["acquisition"]["available"], False)
        r = self.client.post(self.base + "/imports/acquire", json={
            "kind": "dataset", "preview_digest": pv["preview_digest"], "confirm": True, "request_key": "x"})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["code"], "REVISION_UNRESOLVED")


if __name__ == "__main__":
    unittest.main()
