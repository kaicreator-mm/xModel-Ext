from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from xmodel_ext.contracts import ContractError
from xmodel_ext.data.translation_corpus import (
    legacy_typed_candidate, main, project_candidates, read_snapshot,
)


def expression(eid, text, *, origin="imported", parents=(), speakers=()):
    return {"id": eid, "text": text, "sha256": sha256(text.encode()).hexdigest(),
            "origin": origin, "producer": "synthetic test fixture",
            "parents": list(parents), "speakers": list(speakers)}


def unit(sid="s1", family="f1", split="train"):
    return {
        "schema_version": "1.0.0", "semantic_id": sid, "family_id": family,
        "domain": "business", "kind": "text", "split": split, "state": "candidate",
        "synthetic": True, "training_admitted": False, "external_accepted": False,
        "admission_status": "PENDING_VERIFICATION",
        "sources": [{"dataset": "fixture", "version": "1", "record_id": sid,
                     "path": "fixture.jsonl", "file_sha256": "a" * 64, "row": 1,
                     "direction": "zh-my", "original_split": split,
                     "original_family": family, "original_status": "candidate"}],
        "expressions": {
            "zh": [expression("z", "七天内付款。" + sid)],
            "en": [expression("e", "Pay within seven days. " + sid, origin="generated", parents=["z"])],
            "my": [expression("m", "ငွေပေးပါ။ " + sid)],
        },
        "alignments": [
            {"src": "z", "tgt": "m", "status": "checked", "evidence": "fixture review"},
            {"src": "m", "tgt": "z", "status": "pending", "evidence": "not reviewed"},
            {"src": "e", "tgt": "m", "status": "checked", "evidence": "fixture review"},
        ],
        "constraints": {"deadline": "7 days"}, "flags": [],
    }


def raw(*units):
    return "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in units).encode()


def project(snapshot, src="zh", tgt="my"):
    return project_candidates(snapshot, family_namespace="mt", source_language=src, target_language=tgt)


class TranslationCorpusTests(unittest.TestCase):
    def test_projection_is_directional_and_candidate_only(self):
        snapshot = read_snapshot(raw(unit(), unit("s2", "f2", "dev")))
        result = project(snapshot)
        self.assertEqual(len(result.rows), 1)
        self.assertEqual(result.rows[0]["direction"], "zh-my")
        self.assertFalse(result.manifest["training_authorized"])
        self.assertEqual(project(snapshot, "my", "zh").rows, [])
        self.assertEqual(len(project(snapshot, "en", "my").rows), 1)
        self.assertEqual(project(snapshot, "my", "en").rows, [])
        self.assertEqual(result.manifest, project(snapshot).manifest)

    def test_new_language_can_be_added_without_changing_existing_edges(self):
        item = unit()
        item["expressions"]["vi"] = [expression("v", "Thanh toán trong bảy ngày.", origin="generated", parents=["e"])]
        item["alignments"].append({"src": "z", "tgt": "v", "status": "checked", "evidence": "fixture"})
        snapshot = read_snapshot(raw(item))
        self.assertEqual(len(project(snapshot, "zh", "vi").rows), 1)
        self.assertEqual(len(project(snapshot).rows), 1)
        with self.assertRaises(ContractError):
            legacy_typed_candidate(project(snapshot, "zh", "vi"), project="p", namespace="engineering_fixture")

    def test_hash_and_parent_checks(self):
        item = unit()
        item["expressions"]["zh"][0]["text"] += "!"
        with self.assertRaisesRegex(ContractError, "hash"):
            read_snapshot(raw(item))
        item = unit()
        item["expressions"]["en"][0]["parents"] = ["missing"]
        with self.assertRaisesRegex(ContractError, "unknown expression parent"):
            read_snapshot(raw(item))
        item = unit()
        item["expressions"]["zh"][0]["parents"] = ["e"]
        with self.assertRaisesRegex(ContractError, "cyclic"):
            read_snapshot(raw(item))

    def test_no_implicit_reverse_or_transitive_alignment(self):
        snapshot = read_snapshot(raw(unit()))
        self.assertEqual(project(snapshot, "my", "en").rows, [])
        self.assertEqual(project(snapshot, "my", "zh").rows, [])

    def test_rejects_duplicate_ids_and_cross_split_families(self):
        with self.assertRaisesRegex(ContractError, "duplicate semantic"):
            read_snapshot(raw(unit(), unit()))
        with self.assertRaisesRegex(ContractError, "family crosses"):
            read_snapshot(raw(unit(), unit("s2", "f1", "test")))

    def test_normalized_text_cannot_cross_splits(self):
        first, second = unit(), unit("s2", "f2", "test")
        second["expressions"]["zh"][0] = expression("z", "  七天内付款。s1 ")
        with self.assertRaisesRegex(ContractError, "normalized text"):
            read_snapshot(raw(first, second))

    def test_unresolved_or_quarantined_never_projected(self):
        item = unit()
        item["state"], item["flags"] = "review", ["meaning_conflict"]
        self.assertEqual(project(read_snapshot(raw(item))).rows, [])
        item["state"] = "candidate"
        with self.assertRaisesRegex(ContractError, "unresolved candidate"):
            read_snapshot(raw(item))
        item = unit()
        item["alignments"][1]["status"] = "disputed"
        with self.assertRaisesRegex(ContractError, "disputed candidate"):
            read_snapshot(raw(item))

    def test_input_cannot_claim_admission(self):
        item = unit()
        item["training_admitted"] = True
        with self.assertRaisesRegex(ContractError, "admission"):
            read_snapshot(raw(item))

    def test_jsonl_format_and_duplicate_keys(self):
        for value in (b"{}\r\n", b"{}","\ufeff{}\n".encode(), b"\n", b'{"a":1,"a":2}\n'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                read_snapshot(value)

    def test_legacy_candidate_keeps_family_across_versions(self):
        first = project(read_snapshot(raw(unit())))
        updated = unit()
        updated["constraints"]["domain_note"] = "updated metadata"
        second = project(read_snapshot(raw(updated)))
        a = legacy_typed_candidate(first, project="p", namespace="engineering_fixture")
        b = legacy_typed_candidate(second, project="p", namespace="engineering_fixture")
        self.assertNotEqual(a.source_digest, b.source_digest)
        self.assertEqual(a.rows[0]["ancestor_families"], b.rows[0]["ancestor_families"])
        self.assertEqual(a.rows[0]["source"], first.rows[0]["source"])
        self.assertFalse(first.manifest["training_authorized"])

    def test_dialogue_preserves_speakers_and_rejects_flat_legacy_import(self):
        item = unit()
        item["kind"] = "dialogue"
        for variants in item["expressions"].values():
            old = variants[0]
            variants[0] = expression(old["id"], old["text"] + "\nSecond turn", speakers=["A", "B"])
        projection = project(read_snapshot(raw(item)))
        self.assertEqual(projection.manifest["mapping"][0]["source_speakers"], ["A", "B"])
        with self.assertRaisesRegex(ContractError, "role-aware"):
            legacy_typed_candidate(projection, project="p", namespace="engineering_fixture")
        item["expressions"]["zh"][0]["speakers"] = ["A"]
        with self.assertRaisesRegex(ContractError, "turns mismatch"):
            read_snapshot(raw(item))
        item["expressions"]["zh"][0]["speakers"] = ["B", "A"]
        with self.assertRaisesRegex(ContractError, "roles mismatch"):
            read_snapshot(raw(item))

    def test_invalid_edge_and_missing_evidence(self):
        item = unit()
        item["alignments"][0]["tgt"] = "missing"
        with self.assertRaisesRegex(ContractError, "endpoints"):
            read_snapshot(raw(item))
        item = unit()
        item["alignments"][0]["evidence"] = ""
        with self.assertRaisesRegex(ContractError, "evidence"):
            read_snapshot(raw(item))

    def test_cli_writes_new_candidate_directory_without_overwrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "units.jsonl", root / "candidate"
            source.write_bytes(raw(unit()))
            with redirect_stdout(StringIO()):
                main(["validate", str(source)])
                main(["project", str(source), "--family-namespace", "mt",
                      "--source", "zh", "--target", "my", "--out", str(output)])
            manifest = json.loads((output / "projection.json").read_text())
            self.assertFalse(manifest["training_authorized"])
            self.assertEqual(len((output / "candidates.jsonl").read_text().splitlines()), 1)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["project", str(source), "--family-namespace", "mt",
                      "--source", "zh", "--target", "my", "--out", str(output)])


if __name__ == "__main__":
    unittest.main()
