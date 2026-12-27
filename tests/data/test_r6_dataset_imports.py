"""R6 03A dataset import and bounded file preview: SourceSpec -> DatasetRevision + FileRefs.

Offline CPU only: no network, no downloads, no GPU, no training admission.
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from xmodel_ext.contracts import ContractError
from xmodel_ext.contracts.studio import RevisionRef
from xmodel_ext.data.intake import parse_import_data
from xmodel_ext.data.registry import (
    DatasetImportConflict,
    DatasetImportError,
    DatasetImportPreview,
    DatasetImportRegistry,
    DatasetRegistry,
    DatasetRevision,
    FileRef,
    commit_dataset_import,
    preview_dataset_file,
    preview_dataset_import,
)
from xmodel_ext.data.sources import SourceSpec, normalize_source

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40


def link_hf_dataset_cache(cache_root, data_dir, dataset_id="org/data", commit=SHA_A, ref="main"):
    repo = Path(cache_root) / ("datasets--" + dataset_id.replace("/", "--"))
    blobs = repo / "blobs"
    snap = repo / "snapshots" / commit
    (repo / "refs").mkdir(parents=True, exist_ok=True)
    blobs.mkdir(parents=True, exist_ok=True)
    snap.mkdir(parents=True, exist_ok=True)
    (repo / "refs" / ref).write_text(commit, encoding="utf-8")
    import hashlib
    for f in sorted(Path(data_dir).rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(data_dir)
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        blob = blobs / sha
        if not blob.exists():
            blob.write_bytes(f.read_bytes())
        target = snap / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(os.path.relpath(blob, target.parent))
    return repo, snap


class R6DatasetImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.state_root = self.base / "state"
        self.cache = self.base / "hf-cache"
        self.cache.mkdir()
        self.src = self.base / "sources"
        self.src.mkdir()
        self.reg = DatasetImportRegistry(
            self.state_root, approved_roots=[self.base], cache_roots=[self.cache])

    def write_jsonl(self, path, rows, raw_lines=None):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if raw_lines is not None:
            p.write_bytes(b"".join(raw_lines))
        else:
            p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return p

    def sample_rows(self, n=3):
        return [
            {
                "id": f"r{i}",
                "source": f"你好{i}",
                "target": f"မင်္ဂလာပါ{i}",
                "direction": "zh-my",
                "role": "FIT",
                "origin": "fixture",
                "generation_model": "teacher-7b-v1",
                "prompt_template": "Translate zh to my",
                "prompt_version": "pv-3",
            }
            for i in range(n)
        ]

    # ------------------------------------------------------------------
    # 1. SourceSpec reuse and format parsing with line numbers
    # ------------------------------------------------------------------
    def test_sourcespec_normalization_reused_without_breaking_02a(self):
        spec = normalize_source("org/data")
        self.assertEqual(spec, SourceSpec("huggingface", "org/data", None))
        local_file = self.src / "local.jsonl"
        self.write_jsonl(local_file, self.sample_rows(2))
        p = self.reg.preview(str(local_file), project_id="p1")
        self.assertEqual(p["source"]["kind"], "local")
        self.assertEqual(p["source"]["locator"], str(local_file.resolve()))
        gh = self.reg.preview("https://github.com/owner/corpus", project_id="p1")
        self.assertEqual(gh["source"]["kind"], "github")
        self.assertEqual(gh["source"]["locator"], "owner/corpus")
        # P1-01 delta: /datasets/ URLs are the canonical dataset URL form. They carry the
        # same identity as the bare ID, and the model contract rejects them as a type mismatch.
        ds_url = normalize_source("https://huggingface.co/datasets/org/data", asset_type="dataset")
        self.assertEqual(ds_url, SourceSpec("huggingface", "org/data", None))
        self.assertEqual(ds_url, normalize_source("org/data", asset_type="dataset"))
        with self.assertRaises(ValueError):
            normalize_source("https://huggingface.co/datasets/org/data", asset_type="model")
        # A bare model URL is not a dataset source.
        with self.assertRaises(ValueError):
            normalize_source("https://huggingface.co/org/data", asset_type="dataset")
        url_preview = self.reg.preview("https://huggingface.co/datasets/org/remote-ds", project_id="p1")
        id_preview = self.reg.preview("org/remote-ds", project_id="p1")
        self.assertEqual(url_preview["source"], id_preview["source"])
        self.assertEqual(url_preview["commit"], id_preview["commit"])
        self.assertEqual(url_preview["manifest_digest"], id_preview["manifest_digest"])

    def test_parse_import_data_jsonl_csv_txt_parquet(self):
        # JSONL: bad JSON on physical line 3, non-object on line 5, RETENTION role on line 7.
        jpath = self.src / "mixed.jsonl"
        lines = [
            (json.dumps(self.sample_rows(1)[0]) + "\n").encode("utf-8"),
            b"\n",
            b'{"broken": \n',
            (json.dumps(self.sample_rows(1)[0]) + "\n").encode("utf-8"),
            b"[1, 2, 3]\n",
            (json.dumps(self.sample_rows(1)[0]) + "\n").encode("utf-8"),
            json.dumps({**self.sample_rows(1)[0], "id": "holdout", "role": "RETENTION"}).encode("utf-8") + b"\n",
        ]
        self.write_jsonl(jpath, None, raw_lines=lines)
        j = parse_import_data(jpath)
        self.assertEqual(j["format"], "jsonl")
        self.assertEqual(j["valid_row_count"], 3)
        self.assertEqual(j["bad_row_count"], 3)
        self.assertEqual(j["skipped_blank_lines"], 1)
        self.assertEqual([x["line_number"] for x in j["bad_rows"]], [3, 5, 7])
        self.assertTrue(j["role_violation"])
        self.assertEqual(len(j["items"]), 6)  # 3 valid + 3 bad rows, blank skipped

        # CSV: row 4 has wrong column count; header is physical line 1.
        cpath = self.src / "table.csv"
        cpath.write_text("src,dst,tag\na,b,x\nc,d,y\nonly-one-col,z\nf,g,x\n", encoding="utf-8")
        c = parse_import_data(cpath)
        self.assertEqual(c["format"], "csv")
        self.assertEqual(c["valid_row_count"], 3)
        self.assertEqual(c["bad_row_count"], 1)
        self.assertEqual(c["bad_rows"][0]["line_number"], 4)

        # TXT: text records by line number, invalid UTF-8 quarantined on line 3.
        tpath = self.src / "corpus.txt"
        tpath.write_bytes("第一句\n\n第二句\n".encode("utf-8") + b"\xff\xfe broken\nlast\n")
        t = parse_import_data(tpath)
        self.assertEqual(t["format"], "txt")
        self.assertEqual(t["valid_row_count"], 3)
        self.assertEqual(t["bad_row_count"], 1)
        self.assertEqual(t["bad_rows"][0]["line_number"], 4)
        valid_texts = [x["record"]["text"] for x in t["items"] if x["valid"]]
        self.assertEqual(valid_texts, ["第一句", "第二句", "last"])

        # Parquet: pyarrow table, NaN float quarantined (L2 forbids non-finite values).
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow not installed")
        ppath = self.src / "table.parquet"
        pq.write_table(pa.table({"text": ["ok-a", "ok-b", "nan-row"], "score": [1.0, 2.0, float("nan")]}), ppath)
        q = parse_import_data(ppath)
        self.assertEqual(q["format"], "parquet")
        self.assertEqual(q["rows"], 3)
        self.assertEqual(q["valid_row_count"], 2)
        self.assertEqual(q["bad_row_count"], 1)
        self.assertEqual(q["bad_rows"][0]["line_number"], 3)

    # ------------------------------------------------------------------
    # 2. SourceSpec -> DatasetRevision + FileRefs with detail metadata
    # ------------------------------------------------------------------
    def test_jsonl_commit_revision_filerefs_and_detail_metadata(self):
        rows = self.sample_rows(4)
        rows.append({**rows[0], "id": "r4", "generation_model": "teacher-14b", "prompt_template": "Translate v2"})
        d = self.src / "meta-dataset"
        self.write_jsonl(d / "data.jsonl", rows)
        (d / "README.md").write_text(
            "---\nlicense: cc-by-4.0\n---\n# 双语语料\n用于领域特化的候选数据集。\n", encoding="utf-8")

        p1 = self.reg.preview(str(d), project_id="proj", description="领域翻译数据", prompt="Translate domain sentences")
        p2 = self.reg.preview(str(d), project_id="proj", description="领域翻译数据", prompt="Translate domain sentences")
        self.assertIsInstance(p1, DatasetImportPreview)
        self.assertEqual(p1["preview_digest"], p2["preview_digest"])
        self.assertTrue(p1["usable"], p1["errors"])
        self.assertEqual(p1["rows"], 5)
        self.assertEqual(p1["valid_rows"], 5)
        self.assertEqual(p1["license"], "cc-by-4.0")
        self.assertFalse(p1["training_authorized"])
        self.assertFalse(p1["download_authorized"])
        self.assertEqual(p1["acquisition_policy"], "NEVER")

        rev = self.reg.commit(p1, project_id="proj", request_key="req-meta-1")
        self.assertIsInstance(rev, DatasetRevision)
        self.assertIsInstance(rev.ref, RevisionRef)
        self.assertEqual(rev.ref.kind, "dataset")
        self.assertEqual(rev.ref.project_id, "proj")
        self.assertEqual(rev.ref.revision, 1)
        self.assertEqual(rev.ref.digest, rev["digest"])
        self.assertEqual(rev.digest, rev.ref.digest)
        self.assertEqual(rev["description"], "领域翻译数据")
        self.assertEqual(rev["prompt"], "Translate domain sentences")
        self.assertFalse(rev["training_authorized"])
        self.assertTrue(rev["trainable"])
        self.assertEqual(rev["data_admission"], "UNKNOWN")

        self.assertEqual(len(rev.file_refs), 1)
        fr = rev.file_refs[0]
        self.assertIsInstance(fr, FileRef)
        self.assertEqual(fr.project_id, "proj")
        self.assertEqual(fr.dataset_id, rev.ref.id)
        self.assertEqual(fr.revision, 1)
        self.assertEqual(fr.digest, fr.to_dict()["digest"])
        self.assertEqual(fr.format, "jsonl")
        self.assertEqual(fr.bytes, (d / "data.jsonl").stat().st_size)
        fdict = fr.to_dict()
        for key in ("project_id", "kind", "id", "revision", "digest"):
            self.assertIn(key, fdict)
        # DB stores only logical file refs, never server blob paths.
        self.assertNotIn(str(self.state_root), json.dumps(rev.to_dict(), ensure_ascii=False))

        detail = self.reg.get_dataset_detail("proj", rev.ref.id)
        self.assertEqual(detail["revision"], 1)
        self.assertTrue(any(f["name"] == "generation_model" for f in detail["fields"]))
        self.assertIn("distribution", detail)
        self.assertEqual(detail["distribution"]["directions"], {"zh-my": 5})
        self.assertEqual(detail["generation_models"],
                         {"teacher-7b-v1": 4, "teacher-14b": 1})
        self.assertIn("Translate v2", detail["prompts"])
        self.assertIn("Translate zh to my", detail["prompts"])
        self.assertEqual(detail["license"], "cc-by-4.0")
        self.assertEqual(len(detail["versions"]), 1)
        self.assertEqual(detail["usage_history"], [])
        self.assertIsInstance(detail["repair_history"], list)

    def test_publish_rename_retries_transient_windows_lock_only(self):
        # Soak finding (10D reruns, same class as the 02A model publish): Windows can deny
        # the staging -> published directory rename for a moment (WinError 5). Only
        # PermissionError is retried; a persistent denial fails closed with the key unused.
        from unittest import mock
        d = self.src / "lock-dataset"
        self.write_jsonl(d / "data.jsonl", self.sample_rows(3))
        real_rename = os.rename
        calls = []

        def flaky_rename(src, dst):
            calls.append(os.path.basename(str(src)))
            if len(calls) <= 2:
                raise PermissionError(13, "Access is denied (simulated WinError 5)")
            return real_rename(src, dst)

        p = self.reg.preview(str(d), project_id="proj")
        with mock.patch("xmodel_ext.data.typed_registry.os.rename", side_effect=flaky_rename), \
                mock.patch("xmodel_ext.data.typed_registry.time.sleep") as sleep:
            rev = self.reg.commit(p, project_id="proj", request_key="lock-1")
        self.assertEqual(rev.ref.revision, 1)
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(list((self.state_root / "staging").glob(".staging-*")), [])

        self.write_jsonl(self.src / "lock-dataset-2" / "data.jsonl", self.sample_rows(2))
        p2 = self.reg.preview(str(self.src / "lock-dataset-2"), project_id="proj")
        with mock.patch("xmodel_ext.data.typed_registry.os.rename", side_effect=PermissionError(13, "denied")), \
                mock.patch("xmodel_ext.data.typed_registry.time.sleep") as sleep:
            with self.assertRaises(PermissionError):
                self.reg.commit(p2, project_id="proj", request_key="lock-2")
        self.assertEqual(sleep.call_count, 5)
        self.assertEqual(list((self.state_root / "staging").glob(".staging-*")), [])
        self.assertEqual(self.reg.commit(p2, project_id="proj", request_key="lock-2").ref.revision, 1)

    def test_commit_requires_clean_external_admission_and_blocks_bad_data(self):
        p_file = self.src / "bad.jsonl"
        raw = (
            (json.dumps(self.sample_rows(1)[0]) + "\n").encode("utf-8")
            + b'{"not valid json"\n'
            + (json.dumps(self.sample_rows(1)[0]) + "\n").encode("utf-8")
            + (json.dumps({**self.sample_rows(1)[0], "role": "RETENTION", "id": "ret-1"}) + "\n").encode("utf-8")
        )
        p_file.write_bytes(raw)
        sha = __import__("hashlib").sha256(raw).hexdigest()

        pv = self.reg.preview(p_file, project_id="proj")
        self.assertTrue(pv["usable"], pv["errors"])
        self.assertFalse(pv["trainable"])
        self.assertEqual(pv["bad_row_count"], 2)
        self.assertIn("BAD_ROWS_PRESENT", pv["training_blockers"])
        rev = self.reg.commit(pv, project_id="proj")
        self.assertFalse(rev["training_authorized"])
        self.assertFalse(rev["trainable"])
        self.assertFalse(rev["training_eligible"])
        self.assertEqual(rev["data_admission"], "BLOCKED")
        self.assertIn("BAD_ROWS_PRESENT", rev["training_blockers"])

        # Original raw bytes are preserved verbatim; bad line numbers survive commit.
        fr = rev.file_refs[0]
        blob_candidates = list((self.state_root / "blobs").glob(sha + ".*"))
        self.assertTrue(blob_candidates, "original raw blob must be stored")
        self.assertEqual(blob_candidates[0].read_bytes(), raw)
        page = self.reg.preview_file("proj", rev.ref.id, fr.file_id, revision=1, offset=0, limit=10)
        self.assertEqual(page["total_rows"], 4)
        bad_items = [x for x in page["items"] if not x["valid"]]
        self.assertEqual([x["line_number"] for x in bad_items], [2, 4])
        self.assertTrue(all(x["error"] and x["raw"] is not None for x in bad_items))
        with self.assertRaises(ValueError):
            self.reg.require_training_eligible("proj", rev.ref.id)
        # Imported raw candidates never land in legacy FIT or typed admitted tables.
        with self.assertRaises(KeyError):
            self.reg.get("proj", rev["digest"])
        with self.assertRaises(KeyError):
            self.reg.load_typed("proj", rev["digest"])

        # Clean candidate still has training_authorized=False (no self-admission), but passes quality gate.
        clean = self.src / "clean.jsonl"
        self.write_jsonl(clean, self.sample_rows(2))
        crev = self.reg.commit(self.reg.preview(clean, project_id="proj"), project_id="proj")
        self.assertFalse(crev["training_authorized"])
        self.assertTrue(crev["trainable"])
        self.assertEqual(crev["training_blockers"], [])
        gate = self.reg.require_training_eligible("proj", crev.ref.id)
        self.assertFalse(gate["training_authorized"])

    # ------------------------------------------------------------------
    # 3. Multi-shard completeness and selection
    # ------------------------------------------------------------------
    def test_multishard_complete_missing_and_selection(self):
        d = self.src / "shards-full"
        self.write_jsonl(d / "train-00000-of-00002.jsonl", self.sample_rows(3)[:2])
        self.write_jsonl(d / "train-00001-of-00002.jsonl", self.sample_rows(3)[2:])
        (d / "LICENSE.txt").write_text("Apache-2.0", encoding="utf-8")

        p = self.reg.preview(d, project_id="proj")
        self.assertTrue(p["usable"], p["errors"])
        self.assertEqual(p["shard_count"], 2)
        self.assertEqual(p["formats"], ["jsonl"])
        self.assertEqual([f["path"] for f in p["files"]],
                         ["train-00000-of-00002.jsonl", "train-00001-of-00002.jsonl"])
        self.assertEqual(p["missing_shards"], [])
        rev = self.reg.commit(p, project_id="proj")
        self.assertEqual(len(rev.file_refs), 2)
        self.assertEqual(rev["rows"], 3)

        # Selection dropping shard 2 is incomplete and refused on commit.
        p_sel = self.reg.preview(d, project_id="proj",
                                 selection={"files": ["train-00000-of-00002.jsonl"]})
        self.assertFalse(p_sel["usable"])
        self.assertIn("train-00001-of-00002.jsonl", p_sel["missing_shards"])
        with self.assertRaises(ValueError):
            self.reg.commit(p_sel, project_id="proj")

        # Missing shard on disk is also refused.
        d_missing = self.src / "shards-missing"
        self.write_jsonl(d_missing / "part-00001-of-00003.jsonl", self.sample_rows(1))
        self.write_jsonl(d_missing / "part-00003-of-00003.jsonl", self.sample_rows(1))
        pm = self.reg.preview(d_missing, project_id="proj")
        self.assertFalse(pm["usable"])
        self.assertEqual(pm["missing_shards"], ["part-00002-of-00003.jsonl"])
        with self.assertRaises(DatasetImportError):
            self.reg.commit(pm, project_id="proj")

    # ------------------------------------------------------------------
    # 4. Bounded file preview by file_id + revision + offset + limit
    # ------------------------------------------------------------------
    def test_file_preview_pagination_revision_pinning_and_bounds(self):
        d1 = self.src / "pag"
        self.write_jsonl(d1 / "a.jsonl", self.sample_rows(10))
        (d1 / "b.txt").write_text("t0\nt1\nt2\n", encoding="utf-8")
        r1 = self.reg.commit(self.reg.preview(d1, project_id="proj"), project_id="proj")
        fa = next(f for f in r1.file_refs if f.name == "a.jsonl")

        page1 = self.reg.preview_file("proj", r1.ref.id, fa.file_id, revision=1, offset=0, limit=4)
        self.assertEqual(page1["returned"], 4)
        self.assertEqual(page1["total_rows"], 10)
        self.assertEqual(page1["next"], 4)
        self.assertEqual(page1["next_offset"], 4)
        self.assertTrue(page1["has_more"])
        self.assertEqual(page1["preview_type"], "jsonl")
        self.assertEqual([x["record"]["id"] for x in page1["items"]], ["r0", "r1", "r2", "r3"])
        self.assertFalse(page1["training_authorized"])

        page2 = self.reg.preview_file("proj", r1.ref.id, fa.file_id, revision=1, offset=page1["next"], limit=4)
        self.assertEqual([x["record"]["id"] for x in page2["items"]], ["r4", "r5", "r6", "r7"])
        page3 = self.reg.preview_file("proj", r1.ref.id, fa.file_id, revision=1, offset=8, limit=4)
        self.assertEqual([x["record"]["id"] for x in page3["items"]], ["r8", "r9"])
        self.assertIsNone(page3["next"])
        self.assertFalse(page3["has_more"])
        tail = self.reg.preview_file("proj", r1.ref.id, fa.file_id, revision=1, offset=999, limit=4)
        self.assertEqual(tail["items"], [])
        self.assertIsNone(tail["next"])

        # TXT file preview carries text and line numbers.
        ft = next(f for f in r1.file_refs if f.name == "b.txt")
        tp = self.reg.preview_file("proj", r1.ref.id, ft.file_id, offset=1, limit=1)
        self.assertEqual(tp["format"], "txt")
        self.assertEqual(tp["items"][0]["record"]["text"], "t1")
        self.assertEqual(tp["items"][0]["line_number"], 2)

        # Revision 2 replaces b.txt with c.csv; rev1's b.txt file_id is not valid on rev2.
        (d1 / "b.txt").unlink()
        (d1 / "c.csv").write_text("x\n1\n", encoding="utf-8")
        r2 = self.reg.commit(self.reg.preview(d1, project_id="proj"), project_id="proj",
                             expected_revision=1)
        self.assertEqual(r2.ref.revision, 2)
        self.assertEqual(self.reg.get_dataset("proj", r1.ref.id).ref.revision, 2)
        self.assertEqual(self.reg.get_dataset("proj", r1.ref.id, revision=1).ref.digest, r1.ref.digest)
        fb_old = next(f for f in r1.file_refs if f.name == "b.txt")
        with self.assertRaises(KeyError):
            self.reg.preview_file("proj", r1.ref.id, fb_old.file_id, revision=2)
        # Unchanged a.jsonl keeps working on both pinned revisions.
        self.assertEqual(len(self.reg.preview_file("proj", r1.ref.id, fa.file_id, revision=1)["items"]), 10)

        # Invalid bounds.
        for bad_kw in ({"limit": 0}, {"limit": 101}, {"limit": True}, {"limit": "5"},
                       {"offset": -1}, {"offset": True}, {"offset": 1.5}):
            with self.subTest(bad_kw=bad_kw):
                with self.assertRaises(ValueError):
                    self.reg.preview_file("proj", r1.ref.id, fa.file_id, **bad_kw)

        # Never accepts arbitrary filesystem paths, and rejects traversal/foreign refs.
        with self.assertRaises(TypeError):
            self.reg.preview_file("proj", r1.ref.id, fa.file_id, path=str(self.src))
        with self.assertRaises((KeyError, ValueError)):
            self.reg.preview_file("proj", r1.ref.id, "../../etc/passwd", revision=1)
        with self.assertRaises(KeyError):
            self.reg.preview_file("proj", r1.ref.id, "f" + "0" * 24, revision=1)
        with self.assertRaises(KeyError):
            self.reg.preview_file("proj", r1.ref.id, fa.file_id, revision=99)

        # Another dataset's file_id cannot be read through this dataset id.
        other = self.src / "other.jsonl"
        self.write_jsonl(other, self.sample_rows(1))
        ro = self.reg.commit(self.reg.preview(other, project_id="proj"), project_id="proj")
        fo = ro.file_refs[0]
        if fo.file_id != fa.file_id:
            with self.assertRaises(KeyError):
                self.reg.preview_file("proj", r1.ref.id, fo.file_id, revision=2)

    # ------------------------------------------------------------------
    # 5. Project boundary isolation
    # ------------------------------------------------------------------
    def test_cross_project_isolation_and_explicit_reimport(self):
        f = self.src / "iso.jsonl"
        self.write_jsonl(f, self.sample_rows(2))
        pv = self.reg.preview(f, project_id="proj-a")
        rev = self.reg.commit(pv, project_id="proj-a")
        fid = rev.file_refs[0].file_id

        with self.assertRaises(KeyError):
            self.reg.get_dataset("proj-b", rev.ref.id)
        with self.assertRaises(KeyError):
            self.reg.get_dataset_detail("proj-b", rev.ref.id)
        with self.assertRaises(KeyError):
            self.reg.preview_file("proj-b", rev.ref.id, fid)
        with self.assertRaises(KeyError):
            self.reg.record_dataset_usage("proj-b", rev.ref.id, run_id="run-x")
        self.assertEqual(self.reg.list_datasets("proj-b")["items"], [])
        self.assertEqual(self.reg.dataset_revisions("proj-b", rev.ref.id), [])

        # Foreign project's preview cannot be committed under another project_id.
        with self.assertRaises(ValueError):
            self.reg.commit(pv, project_id="proj-b")
        with self.assertRaises(ValueError):
            self.reg.commit(preview_digest=pv.preview_digest, project_id="proj-b")

        # Explicit re-import in proj-b creates a new project-scoped reference.
        pv_b = self.reg.preview(f, project_id="proj-b")
        rev_b = self.reg.commit(pv_b, project_id="proj-b")
        self.assertEqual(rev_b.ref.project_id, "proj-b")
        self.assertIsNotNone(self.reg.get_dataset("proj-b", rev_b.ref.id))
        self.assertEqual(len(self.reg.list_datasets("proj-a")["items"]), 1)
        self.assertEqual(len(self.reg.list_datasets("proj-b")["items"]), 1)

    # ------------------------------------------------------------------
    # 6. CAS, idempotency, immutability, drift and transaction rollback
    # ------------------------------------------------------------------
    def test_cas_idempotency_immutable_rows_and_content_dedup(self):
        f = self.src / "cas.jsonl"
        self.write_jsonl(f, self.sample_rows(2))
        p1 = self.reg.preview(f, project_id="proj")
        r1 = self.reg.commit(preview_digest=p1.preview_digest, project_id="proj",
                             request_key="rk-1", expected_revision=0)
        r1_replay = self.reg.commit(p1, project_id="proj", request_key="rk-1", expected_revision=0)
        self.assertEqual(r1_replay.ref.digest, r1.ref.digest)
        self.assertEqual(r1_replay.ref.revision, 1)
        # Identical content with another request_key dedups to same revision.
        r1_dup = self.reg.commit(p1, project_id="proj", request_key="rk-2")
        self.assertEqual(r1_dup.ref.revision, 1)
        self.assertEqual(len(self.reg.dataset_revisions("proj", r1.ref.id)), 1)

        # Stale expected_revision fails.
        self.write_jsonl(f, self.sample_rows(3))
        p2 = self.reg.preview(f, project_id="proj")
        with self.assertRaises(DatasetImportConflict):
            self.reg.commit(p2, project_id="proj", expected_revision=0)
        r2 = self.reg.commit(p2, project_id="proj", expected_revision=1)
        self.assertEqual(r2.ref.revision, 2)
        self.assertEqual(r2["base_revision"], 1)
        self.assertEqual(r2["previous_digest"], r1.ref.digest)

        # Same request_key with different preview content conflicts.
        with self.assertRaises(DatasetImportConflict):
            self.reg.commit(p2, project_id="proj", request_key="rk-1")

        # Immutable SQL rows.
        with closing(sqlite3.connect(self.reg.db_path)) as raw:
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute("UPDATE dataset_revisions SET digest='0' WHERE project_id='proj'")
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute("DELETE FROM dataset_revisions WHERE project_id='proj'")

        # Cursor list ordered by created_at DESC, id DESC and cursor has both fields.
        f_other = self.src / "cas-other.jsonl"
        self.write_jsonl(f_other, self.sample_rows(4))
        self.reg.commit(self.reg.preview(f_other, project_id="proj"), project_id="proj")
        lst1 = self.reg.list_datasets("proj", limit=1)
        self.assertEqual(len(lst1["items"]), 1)
        self.assertIsNotNone(lst1["next"])
        lst2 = self.reg.list_datasets("proj", limit=10, cursor=lst1["next"])
        self.assertEqual(len(lst2["items"]), 1)
        self.assertIsNone(lst2["next"])

    def test_byte_drift_and_db_failure_rollback(self):
        f = self.src / "drift.jsonl"
        self.write_jsonl(f, self.sample_rows(2))
        pv = self.reg.preview(f, project_id="proj")
        self.write_jsonl(f, self.sample_rows(5))
        with self.assertRaises(DatasetImportConflict):
            self.reg.commit(pv, project_id="proj", request_key="rk-drift")
        self.assertEqual(self.reg.list_datasets("proj")["items"], [])
        with self.assertRaises(ValueError):
            self.reg.commit(pv, project_id="proj", expected_revision=5)

        # Fresh preview after change succeeds, tampered preview dict fails digest check.
        pv2 = self.reg.preview(f, project_id="proj")
        tampered = pv2.to_dict()
        tampered["license"] = "forged"
        with self.assertRaises(ValueError):
            self.reg.commit(tampered, project_id="proj")

        # Injected DB failure rolls back pointer, revision row, request_key and staging dirs.
        with closing(sqlite3.connect(self.reg.db_path)) as db:
            db.execute("CREATE TRIGGER fail_ds_insert BEFORE INSERT ON dataset_revisions "
                       "BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
            db.commit()
        with self.assertRaises(sqlite3.DatabaseError):
            self.reg.commit(pv2, project_id="proj", request_key="rk-tx")
        self.assertEqual(self.reg.list_datasets("proj")["items"], [])
        leftovers = list((self.state_root / "staging").glob(".staging-*"))
        self.assertEqual(leftovers, [])
        with closing(sqlite3.connect(self.reg.db_path)) as db:
            db.execute("DROP TRIGGER fail_ds_insert")
            db.commit()
        ok = self.reg.commit(pv2, project_id="proj", request_key="rk-tx")
        self.assertEqual(ok.ref.revision, 1)

    # ------------------------------------------------------------------
    # 7. Usage history, repair history, list filter and local approved roots
    # ------------------------------------------------------------------
    def test_usage_and_repair_history_and_cursor_listing(self):
        d = self.src / "hist"
        self.write_jsonl(d / "one.jsonl", self.sample_rows(2))
        self.write_jsonl(d / "two.jsonl", self.sample_rows(2))
        r = self.reg.commit(self.reg.preview(d, project_id="proj"), project_id="proj")

        u1 = self.reg.record_dataset_usage("proj", r.ref.id, kind="PLAN_BOUND", plan_id="plan-1", note="bind fit")
        u2 = self.reg.record_dataset_usage("proj", r.ref.id, kind="TRAIN_RUN", run_id="run-9", revision=r.ref.revision)
        detail = self.reg.get_dataset_detail("proj", r.ref.id)
        self.assertEqual(len(detail["usage_history"]), 2)
        self.assertEqual({u["usage_id"] for u in detail["usage_history"]}, {u1["usage_id"], u2["usage_id"]})
        # Immutable revision digest is unchanged by usage history appends.
        self.assertEqual(self.reg.get_dataset("proj", r.ref.id).ref.digest, r.ref.digest)

        rep = self.reg.record_dataset_repair("proj", r.ref.id, note="drop malformed lines", revision=1)
        detail2 = self.reg.get_dataset_detail("proj", r.ref.id)
        self.assertEqual(detail2["repair_history"][0]["repair_id"], rep["repair_id"])

        # Filter + cursor pagination over two datasets.
        r2 = self.reg.commit(self.reg.preview(d / "two.jsonl", project_id="proj"), project_id="proj")
        all_items = self.reg.list_datasets("proj", limit=50)["items"]
        self.assertEqual(len(all_items), 2)
        self.assertTrue(all(x["project_id"] == "proj" for x in all_items))
        filtered = self.reg.list_datasets("proj", filter="two.jsonl")
        self.assertTrue(all("two.jsonl" in json.dumps(x["source"]) or "two.jsonl" in x["name"] for x in filtered["items"]))

        # Approved root boundary fails closed on local files outside approved roots.
        outside_root = self.base / "approved-only"
        outside_root.mkdir()
        guarded = DatasetImportRegistry(self.base / "guarded-state", approved_roots=[outside_root])
        with self.assertRaises(ContractError):
            guarded.preview(str(d), project_id="proj")

    # ------------------------------------------------------------------
    # 8. HF dataset cache, remote metadata only, GitHub checkout (all offline)
    # ------------------------------------------------------------------
    def test_hf_cache_commit_ref_move_and_exact_pin(self):
        d = self.src / "hf-local"
        self.write_jsonl(d / "data" / "train.jsonl", self.sample_rows(3))
        repo, snap_a = link_hf_dataset_cache(self.cache, d, dataset_id="org/corpus", commit=SHA_A, ref="main")

        p_id = self.reg.preview("org/corpus", revision="main", project_id="proj")
        self.assertTrue(p_id["usable"], p_id["errors"])
        self.assertEqual(p_id["commit"], SHA_A)
        self.assertEqual(p_id["source"]["kind"], "huggingface")

        p_pin = self.reg.preview("org/corpus", revision=SHA_A, project_id="proj")
        # Create commit B and move refs/main to B.
        d_b = self.src / "hf-local-b"
        self.write_jsonl(d_b / "data" / "train.jsonl", self.sample_rows(6))
        link_hf_dataset_cache(self.cache, d_b, dataset_id="org/corpus", commit=SHA_B, ref="main")
        (repo / "refs" / "main").write_text(SHA_B, encoding="utf-8")

        with self.assertRaises(DatasetImportConflict):
            self.reg.commit(p_id, project_id="proj", request_key="hf-moved")
        rev_pin = self.reg.commit(p_pin, project_id="proj", request_key="hf-pinned")
        self.assertEqual(rev_pin["commit"], SHA_A)
        self.assertEqual(rev_pin["source"]["kind"], "huggingface")
        self.assertEqual(rev_pin["rows"], 3)

    def test_remote_metadata_only_and_github_paths_offline(self):
        calls = []

        def fake_provider(dataset_id, revision=None, files_metadata=True):
            calls.append((dataset_id, revision, files_metadata))
            return SimpleNamespace(
                sha=SHA_C,
                card_data={"license": "mit"},
                tags=["license:mit"],
                siblings=[
                    SimpleNamespace(rfilename="README.md", size=100),
                    SimpleNamespace(rfilename="data/train-00000-of-00001.parquet", size=4096),
                ],
                gated=False,
                private=False,
            )

        p = self.reg.preview("org/remote-ds", project_id="proj", provider=fake_provider)
        self.assertEqual(p["commit"], SHA_C)
        self.assertEqual(p["license"], "mit")
        self.assertEqual(p["state"], "REMOTE_METADATA_ONLY")
        self.assertFalse(p["usable"])
        self.assertFalse(p["download_authorized"])
        self.assertTrue(p["total_bytes"] >= 4096)
        with self.assertRaises(ValueError):
            self.reg.commit(p, project_id="proj")
        self.assertFalse((self.cache / "datasets--org--remote-ds").exists())

        # GitHub bare repo URL has no local data bytes -> not usable, never downloads.
        gh = self.reg.preview("https://github.com/owner/dataset-repo", project_id="proj", revision=SHA_A)
        self.assertEqual(gh["source"]["kind"], "github")
        self.assertFalse(gh["usable"])
        with self.assertRaises(ValueError):
            self.reg.commit(gh, project_id="proj")

        # GitHub local checkout (e.g. staged clone under approved storage) is scannable.
        checkout = self.src / "gh-checkout"
        self.write_jsonl(checkout / "data" / "part1.jsonl", self.sample_rows(2))
        (checkout / "train.py").write_text("print('code is ignored')\n", encoding="utf-8")
        gp = self.reg.preview("owner/dataset-repo", kind="github", revision=SHA_A,
                              path=str(checkout), project_id="proj")
        self.assertTrue(gp["usable"], gp["errors"])
        self.assertEqual(gp["source"]["kind"], "github")
        self.assertEqual(gp["commit"], SHA_A)
        self.assertEqual([f["path"] for f in gp["files"]], ["data/part1.jsonl"])
        grev = self.reg.commit(gp, project_id="proj")
        self.assertEqual(grev["source"]["locator"], "owner/dataset-repo")
        self.assertEqual(grev["rows"], 2)

    # ------------------------------------------------------------------
    # 9. Module-level functions, DatasetRegistry coexistence, usage deep links
    # ------------------------------------------------------------------
    def test_module_level_functions_and_legacy_registry_coexistence(self):
        mroot = self.base / "module-registry"
        f = self.src / "mod.jsonl"
        self.write_jsonl(f, self.sample_rows(3))
        p = preview_dataset_import(str(f), project_id="mp", kind="local",
                                   registry_root=mroot, approved_roots=[self.base])
        rev = commit_dataset_import(preview_digest=p["preview_digest"], project_id="mp",
                                    request_key="mreq", registry_root=mroot,
                                    approved_roots=[self.base])
        self.assertIsInstance(rev, DatasetRevision)
        self.assertEqual(rev["preview_digest"], p["preview_digest"])
        fid = rev.file_refs[0].file_id
        page = preview_dataset_file("mp", rev.ref.id, fid, revision=1, offset=1, limit=1,
                                    registry_root=mroot)
        self.assertEqual(page["items"][0]["record"]["id"], "r1")

        # Same underlying DatasetRegistry supports both legacy FIT versions and R6 revisions.
        reg = DatasetRegistry(self.base / "shared.sqlite3", self.base / "shared-assets",
                              approved_roots=[self.base])
        legacy_row = dict(id="x", group="x", role="FIT", origin="fixture", direction="zh-my",
                          source="你好", target="မင်္ဂလာပါ")
        lv = reg.register("lp", [legacy_row], name="legacy", schema="translation",
                          source={"kind": "LOCAL_FILE", "source_sha256": "fixture"})
        lpv = reg.preview(f, project_id="lp")
        lrev = reg.commit(lpv, project_id="lp", dataset_id="shared-ds")
        self.assertEqual(reg.get("lp", lv["version_id"])["summary"]["rows"], 1)
        self.assertEqual(len(reg.list("lp")["versions"]), 1)
        self.assertEqual(len(reg.list_datasets("lp")["items"]), 1)
        self.assertEqual(reg.preview_file("lp", "shared-ds", lrev.file_refs[0].file_id, limit=1)["returned"], 1)
    # ------------------------------------------------------------------
    # 10. Extra hardening: CSV shards, NaN/dup keys, tampered sidecar, Path input
    # ------------------------------------------------------------------
    def test_csv_shard_bad_rows_and_tampered_sidecar_detected(self):
        d = self.src / "csv-shards"
        (d / "sub").mkdir(parents=True)
        (d / "sub" / "a.csv").write_text("zh,my\n好,ဟော်\n坏行\n好2,ဟော်2\n", encoding="utf-8")
        (d / "b.csv").write_text("zh,my\n一,၁\n二,၂\n", encoding="utf-8")
        pv = self.reg.preview(d, project_id="proj", mapping={"source": "zh", "target": "my"})
        self.assertTrue(pv["usable"], pv["errors"])
        self.assertFalse(pv["trainable"])
        rev = self.reg.commit(pv, project_id="proj", mapping={"source": "zh", "target": "my"})
        self.assertEqual(rev["shard_count"], 2)
        self.assertEqual(rev["mapping"], {"source": "zh", "target": "my"})
        self.assertEqual(rev["rows"], 5)
        self.assertEqual(rev["bad_row_count"], 1)
        fa = next(f for f in rev.file_refs if f.name == "sub/a.csv")
        page = self.reg.preview_file("proj", rev.ref.id, fa.file_id, offset=0, limit=10)
        bad = [x for x in page["items"] if not x["valid"]]
        self.assertEqual(len(bad), 1)
        self.assertEqual(bad[0]["line_number"], 3)

        # Sidecar tampering is caught by digest verification before returning rows.
        sidecar = self.state_root / "blobs" / (page["file"]["index_sha256"] + ".rows.jsonl")
        sidecar.write_bytes(sidecar.read_bytes() + b'{"forged":1}\n')
        with self.assertRaises(ValueError):
            self.reg.preview_file("proj", rev.ref.id, fa.file_id, offset=0, limit=10)

    def test_jsonl_nan_and_duplicate_keys_quarantined(self):
        f = self.src / "nan-dup.jsonl"
        raw = (b'{"text":"ok","v":1}\n'
               b'{"text":"nan","v":NaN}\n'
               b'{"text":"a","text":"b"}\n'
               b'{"text":"inf","v":Infinity}\n')
        f.write_bytes(raw)
        parsed = parse_import_data(f)
        self.assertEqual(parsed["valid_row_count"], 1)
        self.assertEqual(parsed["bad_row_count"], 3)
        self.assertEqual([b["line_number"] for b in parsed["bad_rows"]], [2, 3, 4])
        rev = self.reg.commit(self.reg.preview(f, project_id="proj"), project_id="proj")
        self.assertFalse(rev["trainable"])
        with self.assertRaises(ValueError):
            self.reg.require_training_eligible("proj", rev.ref.id)

    def test_pathlike_file_url_and_dataset_id_override(self):
        f = self.src / "path-input.jsonl"
        self.write_jsonl(f, self.sample_rows(2))
        p_path = self.reg.preview(f, project_id="proj")
        self.assertTrue(p_path["usable"])
        p_url = self.reg.preview(f.as_uri(), project_id="proj")
        self.assertEqual(p_url["source"]["kind"], "local")
        self.assertEqual(p_url["source"]["locator"], str(f.resolve()))
        rev = self.reg.commit(p_path, project_id="proj", dataset_id="Custom-Ds_1")
        self.assertEqual(rev.ref.id, "Custom-Ds_1")
        with self.assertRaises(ValueError):
            self.reg.commit(p_path, project_id="proj", dataset_id="../bad-id")

    def test_preview_revision_binding_and_embedded_ref_consistency(self):
        f = self.src / "multi-ver.jsonl"
        self.write_jsonl(f, self.sample_rows(2))
        r1 = self.reg.commit(self.reg.preview(f, project_id="proj"), project_id="proj")
        self.write_jsonl(f, self.sample_rows(5))
        r2 = self.reg.commit(self.reg.preview(f, project_id="proj"), project_id="proj")
        self.assertEqual((r1.ref.revision, r2.ref.revision), (1, 2))
        detail1 = self.reg.get_dataset_detail("proj", r1.ref.id, revision=1)
        self.assertEqual(detail1["revision"], 1)
        self.assertEqual(detail1["current_revision"], 2)
        self.assertEqual(detail1["version_count"], 2)
        self.assertEqual([v["revision"] for v in detail1["versions"]], [2, 1])
        d = r1.to_dict()
        self.assertEqual(d["ref"]["digest"], r1.ref.digest)
        self.assertEqual(d["kind"], "dataset")


if __name__ == "__main__":
    unittest.main()
