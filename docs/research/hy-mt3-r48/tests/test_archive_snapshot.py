import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))

import common as C  # noqa: E402
import handlers_r48 as H48  # noqa: E402


class _Ctx:
    def __init__(self, root):
        self.root = Path(root)
        self.code_dir = self.root / "code"
        self.code_dir.mkdir()
        (self.code_dir / "node.py").write_text("print('snapshot')\n", encoding="utf-8")
        self.task = "R48C14"
        self.attempt = 2


class TestArchiveSnapshots(unittest.TestCase):
    def test_active_progress_is_hashed_and_zipped_from_same_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "receipts").mkdir()
            (root / "state.json").write_text('{"status":"RUNNING"}\n', encoding="utf-8")
            progress = root / "progress.jsonl"
            progress.write_text('{"event":"START"}\n', encoding="utf-8")
            ctx = _Ctx(root)
            original_write = zipfile.ZipFile.write
            appended = []

            def append_during_live_write(zf, filename, arcname=None, *args, **kwargs):
                if arcname == "progress.jsonl" and not appended:
                    # The old implementation hashed the live file, then archived the
                    # appended bytes. A snapshot must remain independent of this write.
                    with progress.open("a", encoding="utf-8") as f:
                        f.write('{"event":"DURING_ARCHIVE"}\n')
                    appended.append(arcname)
                return original_write(zf, filename, arcname, *args, **kwargs)

            with mock.patch.object(zipfile.ZipFile, "write", append_during_live_write):
                result = H48.make_stage_archive(ctx, "R48", "R48_6", [])
            self.assertEqual(appended, ["progress.jsonl"])
            self.assertTrue(result["verified"], result)
            with zipfile.ZipFile(result["zip"]) as zf:
                archived = zf.read("progress.jsonl")
                manifest = json.loads(zf.read("manifest.json"))
                item = next(x for x in manifest["files"] if x["path"] == "progress.jsonl")
                self.assertEqual(C.sha256_bytes(archived), item["sha256"])
                self.assertNotEqual(archived, progress.read_bytes())
                self.assertIn(b"DURING_ARCHIVE", progress.read_bytes())
                self.assertNotIn(b"DURING_ARCHIVE", archived)
            sidecar = C.read_json(str(result["zip"]) + ".verification.json")
            self.assertTrue(sidecar["verified"])
            self.assertEqual(sidecar["snapshot"], "immutable_per_file_v1")

    def test_old_archive_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "state.json").write_text("{}\n", encoding="utf-8")
            ctx = _Ctx(root)
            first = H48.make_stage_archive(ctx, "R48", "R48_0", [])
            first_bytes = Path(first["zip"]).read_bytes()
            second = H48.make_stage_archive(ctx, "R48", "R48_0", [])
            self.assertNotEqual(first["zip"], second["zip"])
            self.assertEqual(Path(first["zip"]).read_bytes(), first_bytes)
            self.assertTrue(second["verified"])

    def test_corrupt_archive_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.zip"
            with zipfile.ZipFile(path, "w") as zf:
                zf.writestr("manifest.json", json.dumps({"files": [
                    {"path": "a.txt", "size": 4, "sha256": C.sha256_bytes(b"good")}
                ]}))
                zf.writestr("SHA256SUMS", f"{C.sha256_bytes(b'good')}  a.txt\n")
                zf.writestr("a.txt", "evil")
            result = H48.verify_stage_archive(path)
            self.assertFalse(result["verified"])
            self.assertEqual(result["bad"], ["a.txt"])
        self.assertEqual(H48.archive_final_status([{"verified": True}]), "DONE")
        self.assertEqual(H48.archive_final_status([{"verified": True}, {"verified": False}]), "FAILED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
