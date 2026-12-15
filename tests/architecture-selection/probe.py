"""Read-only L2 research probe; no network, model loading, or data admission."""
import hashlib
import json
from pathlib import Path
import tempfile
import unicodedata
import unittest

from huggingface_hub import scan_cache_dir

ROLES = {"FIT", "DEV_SELECTION", "INDEPENDENT_EVAL", "RETENTION"}


def catalog(cache):
    info = scan_cache_dir(cache)
    rows = []
    for repo in sorted(info.repos, key=lambda r: r.repo_id):
        if repo.repo_type != "model":
            continue
        for rev in sorted(repo.revisions, key=lambda r: r.commit_hash):
            files = {f.file_name: f for f in rev.files}
            cfg = files.get("config.json")
            # This is metadata only, not a capability or artifact receipt.
            c = json.loads(cfg.file_path.read_text()) if cfg and cfg.size_on_disk <= 262144 else {}
            rows.append({"repo": repo.repo_id, "revision": rev.commit_hash,
                         "model_type": c.get("model_type"), "architectures": c.get("architectures", []),
                         "snapshot_bytes": rev.size_on_disk,
                         "has_weight_files": any(n.endswith(".safetensors") for n in files),
                         "release_date": None, "capability": "UNKNOWN",
                         "availability": "LOCAL_UNVERIFIED"})
    return rows, len(info.warnings)


def normalized_hash(text):
    # Conservative NFC + whitespace only: no case folding or punctuation removal.
    return hashlib.sha256(" ".join(unicodedata.normalize("NFC", text).split()).encode()).hexdigest()


def role_audit(rows):
    groups = {}
    sides = {}
    counts = {r: 0 for r in sorted(ROLES)}
    for row in rows:
        role, group = row["role"], row["group"]
        if role not in ROLES or not group:
            raise ValueError("invalid role or group")
        if group in groups and groups[group] != role:
            raise ValueError("scenario family crosses roles")
        groups[group] = role
        for text in (row["source"], row["target"]):
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty side")
            h = normalized_hash(text)
            if h in sides and sides[h] != role:
                raise ValueError("cross-role exact or reverse text overlap")
            sides[h] = role
        if role != "FIT" and row.get("origin") == "selected_teacher":
            raise ValueError("teacher output is not independent reference")
        counts[role] += 1
    return counts


class Probe(unittest.TestCase):
    def test_native_hf_cache_scan(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "models--example--fixture"
            rev = "a" * 40
            p = base / "snapshots" / rev
            p.mkdir(parents=True)
            (base / "refs").mkdir()
            (base / "refs" / "main").write_text(rev)
            (base / "blobs").mkdir()
            b = base / "blobs" / "config"
            b.write_text('{"model_type":"toy","architectures":["ToyModel"]}')
            (p / "config.json").symlink_to(b)
            rows, warnings = catalog(d)
            self.assertEqual(warnings, 0)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["revision"], rev)
            self.assertEqual(rows[0]["model_type"], "toy")
            self.assertFalse(rows[0]["has_weight_files"])
            self.assertEqual(rows[0]["capability"], "UNKNOWN")
            self.assertIsNone(rows[0]["release_date"])

    def test_group_and_reverse_isolation(self):
        fit = {"role":"FIT", "group":"g1", "source":"你好", "target":"မင်္ဂလာပါ", "origin":"selected_teacher"}
        dev = {"role":"DEV_SELECTION", "group":"g2", "source":"再见", "target":"သွားတော့မယ်", "origin":"independent"}
        self.assertEqual(role_audit([fit, dev])["FIT"], 1)
        with self.assertRaisesRegex(ValueError, "family"):
            role_audit([fit, dict(dev, group="g1")])
        with self.assertRaisesRegex(ValueError, "overlap"):
            role_audit([fit, dict(dev, source=fit["target"], target=fit["source"])])
        with self.assertRaisesRegex(ValueError, "independent"):
            role_audit([fit, dict(dev, origin="selected_teacher")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
