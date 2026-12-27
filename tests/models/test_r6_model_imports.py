"""R6 02A model import: SourceSpec -> Preview -> ModelRevision / clue.

Offline only: no network, no downloads, no model loading, no GPU, no training.
"""
import json
import os
import sqlite3
import struct
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from xmodel_ext.contracts import ContractError  # noqa: F401 - ContractError is ValueError base
from xmodel_ext.data.sources import SourceSpec, normalize_source
from xmodel_ext.models.registry import (
    ModelImportConflict,
    ModelImportError,
    ModelImportRegistry,
    ModelRevision,
    commit_import,
    preview_import,
    scan_model_sources,
)


SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40


def write_safetensors(path, tensors=None):
    tensors = tensors or [("model.embed_tokens.weight", [4, 4])]
    header = {}
    offset = 0
    for name, shape in tensors:
        count = 1
        for dim in shape:
            count *= dim
        nbytes = count * 2
        header[name] = {"dtype": "F16", "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)
    return path


def write_config(path, extra=None):
    cfg = {"model_type": "llama", "architectures": ["LlamaForCausalLM"],
           "num_hidden_layers": 2, "hidden_size": 4}
    cfg.update(extra or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg), encoding="utf-8")


def make_sharded_model(path, count=2, present=None):
    path.mkdir(parents=True, exist_ok=True)
    write_config(path / "config.json")
    names = [f"model-{i:05d}-of-{count:05d}.safetensors" for i in range(1, count + 1)]
    mapping = {}
    for idx, name in enumerate(names):
        tname = f"model.layers.{idx}.weight"
        mapping[tname] = name
        if present is None or name in present:
            write_safetensors(path / name, [(tname, [2, 2])])
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 16}, "weight_map": mapping}), encoding="utf-8")
    (path / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    return path


def link_shards_into_cache(cache_root, model_dir, model_id="org/model", commit=SHA_A, ref="main"):
    repo = Path(cache_root) / ("models--" + model_id.replace("/", "--"))
    blobs = repo / "blobs"
    snap = repo / "snapshots" / commit
    (repo / "refs").mkdir(parents=True, exist_ok=True)
    blobs.mkdir(parents=True, exist_ok=True)
    snap.mkdir(parents=True, exist_ok=True)
    (repo / "refs" / ref).write_text(commit, encoding="utf-8")
    import hashlib
    for f in sorted(Path(model_dir).iterdir()):
        if not f.is_file():
            continue
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        blob = blobs / sha
        if not blob.exists():
            blob.write_bytes(f.read_bytes())
        target = snap / f.name
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(os.path.relpath(blob, snap))
    return repo, snap


class R6ModelImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.state_root = self.base / "registry-state"
        self.cache = self.base / "hf-cache"
        self.cache.mkdir()
        self.store = ModelImportRegistry(
            self.state_root, approved_roots=[self.base], cache_roots=[self.cache])

    def make_local_model(self, name="local-model", license_name="apache-2.0"):
        d = self.base / name
        d.mkdir(parents=True, exist_ok=True)
        write_config(d / "config.json")
        write_safetensors(d / "model.safetensors")
        (d / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
        if license_name:
            (d / "README.md").write_text(
                f"---\nlicense: {license_name}\n---\n# Fixture model\n", encoding="utf-8")
        return d

    # ------------------------------------------------------------------
    # 1. HF ID / URL normalization and SourceSpec contract
    # ------------------------------------------------------------------
    def test_hf_id_and_url_normalization(self):
        expected = SourceSpec(kind="huggingface", locator="org/model", revision=None)
        for raw in (
            "org/model",
            "https://huggingface.co/org/model",
            "https://huggingface.co/org/model/",
            "http://huggingface.co/org/model?download=true#readme",
            "https://www.huggingface.co/org/model",
        ):
            with self.subTest(raw=raw):
                spec = normalize_source(raw)
                self.assertEqual(spec, expected)
                self.assertEqual(spec.to_dict(), {"kind": "huggingface", "locator": "org/model", "revision": None})
                self.assertEqual(SourceSpec.from_dict(spec.to_dict()), expected)

        pinned = "1" * 40
        for raw in (
            f"https://huggingface.co/org/model/tree/{pinned}",
            f"https://huggingface.co/org/model/resolve/{pinned}/config.json",
        ):
            spec = normalize_source(raw)
            self.assertEqual(spec.kind, "huggingface")
            self.assertEqual(spec.locator, "org/model")
            self.assertEqual(spec.revision, pinned)

        tree = normalize_source("https://huggingface.co/org/model/tree/main")
        self.assertEqual(tree.revision, "main")
        self.assertEqual(normalize_source(tree, revision="main"), tree)
        self.assertEqual(normalize_source("org/model.git"), SourceSpec("huggingface", "org/model", None))
        gh = normalize_source("https://github.com/owner/repo.git")
        self.assertEqual(gh.kind, "github")
        self.assertEqual(gh.locator, "owner/repo")
        self.assertEqual(normalize_source(f"https://github.com/owner/repo/tree/{SHA_A}").revision, SHA_A)
        self.assertEqual(normalize_source("https://github.com/owner/repo").kind, "github")

        bad_inputs = [
            {"source": "https://evil.example.com/org/model"},
            {"source": "https://user:secret-token@huggingface.co/org/model"},
            # P1-01 delta: a /datasets/ URL declares a dataset; the model import rejects it as a type mismatch.
            {"source": "https://huggingface.co/datasets/org/data"},
            {"source": "https://huggingface.co/spaces/org/demo"},
            {"source": "https://huggingface.co/org/model/tree/main/..%2Fescape"},
            {"source": "org/../model"},
            {"source": "../model"},
            {"source": "a/b/c"},
            {"source": "org/model", "revision": "bad rev"},
        ]
        for item in bad_inputs:
            with self.subTest(item=item):
                with self.assertRaises(ValueError):
                    normalize_source(item["source"], revision=item.get("revision"), asset_type="model")
        with self.assertRaises(ValueError):
            normalize_source(f"https://huggingface.co/org/model/tree/{SHA_A}", revision=SHA_B)

    def test_hf_url_asset_type_and_subdirectory(self):
        # P1-01 delta: HF URLs are parsed per asset type and carry an optional subdirectory.
        ds_url = normalize_source("https://huggingface.co/datasets/org/data", asset_type="dataset")
        self.assertEqual(ds_url, SourceSpec("huggingface", "org/data", None))
        self.assertEqual(ds_url, normalize_source("org/data", asset_type="dataset"))
        self.assertEqual(
            normalize_source("https://huggingface.co/org/model", asset_type="model"),
            SourceSpec("huggingface", "org/model", None))
        # Single-segment repository IDs are valid in URL form too.
        self.assertEqual(normalize_source("https://huggingface.co/gpt2", asset_type="model").locator, "gpt2")
        # /tree/<rev>/<dir> narrows the source to a directory; the revision is kept.
        tree = normalize_source("https://huggingface.co/org/model/tree/main/ckpt-1", asset_type="model")
        self.assertEqual(tree, SourceSpec("huggingface", "org/model", "main", "ckpt-1"))
        self.assertEqual(
            tree.to_dict(),
            {"kind": "huggingface", "locator": "org/model", "revision": "main", "subdir": "ckpt-1"})
        # /resolve and /blob address one file; the importable unit is the parent folder.
        self.assertIsNone(
            normalize_source(f"https://huggingface.co/org/model/resolve/{SHA_A}/config.json", asset_type="model").subdir)
        self.assertEqual(
            normalize_source(f"https://huggingface.co/org/model/resolve/{SHA_A}/sub/w.safetensors", asset_type="model"),
            SourceSpec("huggingface", "org/model", SHA_A, "sub"))
        # Omitting subdir keeps every pre-existing source digest byte-identical.
        self.assertNotIn("subdir", normalize_source("org/model").to_dict())
        self.assertIn("subdir", tree.to_dict())
        # A conflicting explicit subdirectory is refused.
        with self.assertRaises(ValueError):
            normalize_source({"url": "https://huggingface.co/org/model/tree/main/a", "subdir": "b"}, asset_type="model")

    # ------------------------------------------------------------------
    # 2. GitHub code repositories: clue only, never usable weights
    # ------------------------------------------------------------------
    def test_github_repository_registers_clue_only(self):
        preview = self.store.preview("https://github.com/owner/code-repo", project_id="proj")
        self.assertEqual(preview["source"]["kind"], "github")
        self.assertEqual(preview["source"]["locator"], "owner/code-repo")
        self.assertTrue(preview["clue_only"])
        self.assertFalse(preview["usable"])
        self.assertFalse(preview["runnable"])
        self.assertEqual(preview["acquisition_policy"], "NEVER")

        clue = self.store.commit(preview_digest=preview["preview_digest"],
                                 project_id="proj", request_key="gh-1")
        self.assertNotIsInstance(clue, ModelRevision)
        self.assertTrue(clue["clue_only"])
        self.assertFalse(clue["usable"])
        self.assertFalse(clue["runnable"])
        self.assertEqual(clue["source"]["locator"], "owner/code-repo")
        self.assertEqual(len(self.store.list_clues("proj")), 1)
        self.assertEqual(self.store.list_models("proj"), [])
        # Reopening the same database retains clues and never exposes them as models.
        reopened = ModelImportRegistry(self.state_root, approved_roots=[self.base],
                                       cache_roots=[self.cache])
        self.assertEqual(len(reopened.list_clues("proj")), 1)
        self.assertEqual(reopened.list_models("proj"), [])
        # Re-cloning/importing the same repository clue does not duplicate clues.
        clue2 = reopened.commit(preview_digest=preview["preview_digest"],
                                project_id="proj", request_key="gh-2")
        self.assertEqual(clue2["clue_id"], clue["clue_id"])
        self.assertEqual(len(reopened.list_clues("proj")), 1)

        # Local GitHub checkout with code but no weights also stays a clue.
        checkout = self.base / "gh-checkout"
        checkout.mkdir()
        (checkout / "train.py").write_text("print('hello')\n", encoding="utf-8")
        (checkout / "README.md").write_text("# code only\n", encoding="utf-8")
        p_local = self.store.preview(
            {"kind": "github", "locator": "owner/code-repo", "revision": SHA_A},
            path=str(checkout), project_id="proj")
        self.assertFalse(p_local["usable"])
        self.assertTrue(p_local["clue_only"])
        self.assertEqual(p_local["commit"], SHA_A)
        c_local = self.store.commit(p_local, project_id="proj")
        self.assertEqual(c_local["kind"], "model_clue")
        self.assertEqual(self.store.list_models("proj"), [])
        with self.assertRaises(KeyError):
            self.store.get_model("proj", c_local["clue_id"])

    # ------------------------------------------------------------------
    # 3. No weights / missing shards / selection completeness fail closed
    # ------------------------------------------------------------------
    def test_no_weights_and_zero_byte_weights_rejected(self):
        empty = self.base / "weights-missing"
        empty.mkdir()
        write_config(empty / "config.json")
        (empty / "README.md").write_text("code/config only", encoding="utf-8")
        p = preview_import(str(empty), project_id="proj", kind="local")
        self.assertFalse(p["usable"])
        self.assertIn("NO_WEIGHTS", p["errors"])
        with self.assertRaises(ModelImportError):
            self.store.commit(p, project_id="proj")
        self.assertEqual(self.store.list_models("proj"), [])

        zero = self.base / "zero-weight"
        zero.mkdir()
        write_config(zero / "config.json")
        (zero / "model.safetensors").write_bytes(b"")
        pz = self.store.preview(str(zero), project_id="proj")
        self.assertFalse(pz["usable"])
        with self.assertRaises(ValueError):
            self.store.commit(pz, project_id="proj")
        self.assertEqual(self.store.list_models("proj"), [])

    def test_missing_shards_and_incomplete_selection_rejected(self):
        partial = make_sharded_model(self.base / "partial-shards", count=2, present={"model-00001-of-00002.safetensors"})
        p = self.store.preview(str(partial), project_id="proj")
        self.assertFalse(p["usable"])
        self.assertIn("model-00002-of-00002.safetensors", p["missing_shards"])
        with self.assertRaises(ModelImportError):
            self.store.commit(p, project_id="proj")

        # Sharded naming without index still detects missing shards 2 and 3.
        no_idx = self.base / "pattern-shards"
        no_idx.mkdir()
        write_config(no_idx / "config.json")
        write_safetensors(no_idx / "model-00001-of-00003.safetensors")
        p_pat = self.store.preview(str(no_idx), project_id="proj")
        self.assertFalse(p_pat["usable"])
        self.assertEqual(p_pat["missing_shards"], [
            "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"])

        # Complete shards become usable, but a selection dropping shard 2 is not usable.
        full = make_sharded_model(self.base / "full-shards", count=2)
        p_full = self.store.preview(str(full), project_id="proj")
        self.assertTrue(p_full["usable"], p_full["errors"])
        self.assertEqual(p_full["missing_shards"], [])
        self.assertEqual(p_full["shard_count"], 2)
        p_sel = self.store.preview(
            str(full), project_id="proj",
            selection={"files": ["config.json", "model-00001-of-00002.safetensors"]})
        self.assertFalse(p_sel["usable"])
        self.assertIn("model-00002-of-00002.safetensors", p_sel["missing_shards"])
        with self.assertRaises(ModelImportError):
            self.store.commit(p_sel, project_id="proj")
        p_sel_all = self.store.preview(
            str(full), project_id="proj",
            selection={"files": ["config.json", "model-00001-of-00002.safetensors",
                                 "model-00002-of-00002.safetensors"]})
        self.assertTrue(p_sel_all["usable"], p_sel_all["errors"])
        rev = self.store.commit(p_sel_all, project_id="proj")
        self.assertIsInstance(rev, ModelRevision)
        self.assertEqual([f["path"] for f in rev["files"]],
                         ["config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])

    # ------------------------------------------------------------------
    # 4. Local registration locks fields, immutable rows, conditional pointer
    # ------------------------------------------------------------------
    def test_local_import_locks_license_sizes_shards_and_revision_digest(self):
        model_dir = self.make_local_model("locked-local")
        p1 = self.store.preview(str(model_dir), project_id="proj")
        p2 = self.store.preview(str(model_dir), project_id="proj")
        self.assertEqual(p1["preview_digest"], p2["preview_digest"])
        self.assertEqual(p1.to_dict(), p2.to_dict())
        self.assertTrue(p1["usable"])
        self.assertEqual(p1["license"], "apache-2.0")
        self.assertTrue(all(len(f["sha256"]) == 64 for f in p1["files"]))
        self.assertEqual(p1["total_bytes"], sum(f["bytes"] for f in p1["files"]))
        self.assertEqual(p1["weight_bytes"], sum(f["bytes"] for f in p1["files"] if f["role"] == "weights"))

        rev1 = self.store.commit(
            preview_digest=p1["preview_digest"], project_id="proj",
            request_key="req-local-1", selection=None)
        self.assertIsInstance(rev1, ModelRevision)
        self.assertEqual(rev1.ref.kind, "model")
        self.assertEqual(rev1.ref.revision, 1)
        self.assertEqual(rev1.ref.project_id, "proj")
        self.assertEqual(rev1.ref.digest, rev1["digest"])
        self.assertEqual(rev1["preview_digest"], p1["preview_digest"])
        self.assertEqual(rev1["license"], "apache-2.0")
        self.assertEqual(rev1["total_bytes"], p1["total_bytes"])
        self.assertFalse(rev1["runnable"])
        self.assertFalse(rev1["training_authorized"])
        # Cross-project and unknown reads are isolated.
        with self.assertRaises(KeyError):
            self.store.get_model("other-proj", rev1.ref.id)
        self.assertEqual(self.store.list_models("other-proj"), [])

        # Cross-project commit of a foreign-project preview is rejected.
        with self.assertRaises(ValueError):
            self.store.commit(p1, project_id="other-proj")

        # Raw SQL mutation/deletion of immutable revision rows is blocked.
        with closing(sqlite3.connect(self.store.db_path)) as raw:
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute("UPDATE model_revisions SET digest='0' WHERE project_id='proj'")
            with self.assertRaises(sqlite3.IntegrityError):
                raw.execute("DELETE FROM model_revisions WHERE project_id='proj'")

        # Byte drift invalidates commit of old preview (re-preview required).
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama", "changed": True}),
                                               encoding="utf-8")
        with self.assertRaises(ModelImportConflict):
            self.store.commit(p1, project_id="proj", request_key="req-stale-1")
        p_changed = self.store.preview(str(model_dir), project_id="proj")
        self.assertNotEqual(p_changed["preview_digest"], p1["preview_digest"])
        with self.assertRaises(ValueError):
            self.store.commit(p_changed, project_id="proj", expected_revision=5)
        rev2 = self.store.commit(p_changed, project_id="proj", expected_revision=1,
                                 request_key="req-local-2")
        self.assertEqual(rev2.ref.revision, 2)
        self.assertNotEqual(rev2.ref.digest, rev1.ref.digest)
        self.assertEqual(self.store.get_model("proj", rev1.ref.id).ref.revision, 2)
        self.assertEqual(self.store.get_model("proj", rev1.ref.id, revision=1).ref.digest, rev1.ref.digest)
        self.assertEqual(len(self.store.model_revisions("proj", rev1.ref.id)), 2)
        self.assertFalse(self.store.verify_model("proj", rev1.ref.id, revision=1)["ok"])
        self.assertTrue(self.store.verify_model("proj", rev1.ref.id, revision=2)["ok"])

    # ------------------------------------------------------------------
    # 5. HF cache scan, commit locking, ref move vs exact pin, remote metadata
    # ------------------------------------------------------------------
    def test_hf_cache_scan_commit_binding_and_ref_move(self):
        mdir = self.make_local_model("cache-src", license_name="mit")
        repo, snap_a = link_shards_into_cache(self.cache, mdir, commit=SHA_A, ref="main")

        p_id = self.store.preview("org/model", revision="main", project_id="proj")
        p_url = self.store.preview("https://huggingface.co/org/model/tree/main", project_id="proj")
        self.assertTrue(p_id["usable"], p_id["errors"])
        self.assertEqual(p_id["commit"], SHA_A)
        self.assertEqual(p_id["revision"], SHA_A)
        self.assertEqual(p_id["source"]["locator"], "org/model")
        self.assertEqual(p_id["preview_digest"], p_url["preview_digest"])

        # Duplicate candidates across cache roots are deduplicated by exact identity.
        cache2 = self.base / "remote-cache-mount"
        _, snap_b = link_shards_into_cache(cache2, mdir, commit=SHA_A, ref="main")
        scan = scan_model_sources(cache_roots=[self.cache, cache2])
        self.assertEqual(scan["acquisition_policy"], "NEVER")
        org_models = [c for c in scan["candidates"]
                      if c["source"]["kind"] == "huggingface" and c["source"]["locator"] == "org/model"
                      and c["commit"] == SHA_A]
        self.assertEqual(len(org_models), 1)
        self.assertGreaterEqual(len(scan["duplicates"]), 1)

        # Exact commit pin survives refs/main moving.
        p_pin = self.store.preview(f"https://huggingface.co/org/model/tree/{SHA_A}", project_id="proj")
        # Create snapshot B in same cache and move refs/main to B.
        mdir_b = self.make_local_model("cache-src-b", license_name="mit")
        (mdir_b / "config.json").write_text(json.dumps({"model_type": "gpt2"}), encoding="utf-8")
        link_shards_into_cache(self.cache, mdir_b, commit=SHA_B, ref="main")
        (repo / "refs" / "main").write_text(SHA_B, encoding="utf-8")

        with self.assertRaises(ModelImportConflict):
            self.store.commit(p_id, project_id="proj", request_key="moved-ref")
        rev_pin = self.store.commit(p_pin, project_id="proj", request_key="pinned-commit")
        self.assertEqual(rev_pin["commit"], SHA_A)

        p_new = self.store.preview("org/model", revision="main", project_id="proj")
        self.assertEqual(p_new["commit"], SHA_B)
        self.assertNotEqual(p_new["preview_digest"], p_id["preview_digest"])
        rev_b = self.store.commit(p_new, project_id="proj")
        self.assertEqual(rev_b["commit"], SHA_B)

    def test_remote_metadata_only_locks_commit_license_and_never_downloads(self):
        calls = []

        def fake_provider(model_id, revision=None, files_metadata=True):
            calls.append((model_id, revision, files_metadata))
            return SimpleNamespace(
                sha=SHA_C,
                card_data=SimpleNamespace(license="apache-2.0"),
                siblings=[
                    SimpleNamespace(rfilename="config.json", size=64),
                    SimpleNamespace(rfilename="model-00001-of-00002.safetensors", size=100,
                                    lfs={"oid": "d" * 64, "size": 100}),
                    SimpleNamespace(rfilename="model-00002-of-00002.safetensors", size=200,
                                    lfs={"oid": "e" * 64, "size": 200}),
                ],
                tags=["license:apache-2.0"],
            )

        p = self.store.preview("org/remote-only", project_id="proj", provider=fake_provider)
        self.assertEqual(p["commit"], SHA_C)
        self.assertEqual(p["license"], "apache-2.0")
        self.assertEqual(p["total_bytes"], 364)
        self.assertFalse(p["usable"])
        self.assertFalse(p["runnable"])
        self.assertFalse(p["download_authorized"])
        self.assertEqual(p["state"], "REMOTE_METADATA_ONLY")
        self.assertEqual(p["missing_shards"], [])
        self.assertTrue(calls and all(len(c) == 3 for c in calls))
        with self.assertRaises(ValueError):
            self.store.commit(p, project_id="proj")
        # Nothing was downloaded into the cache root.
        self.assertFalse((self.cache / "models--org--remote-only").exists())

        # Remote metadata cross-checks local cache completeness and shard digests.
        partial_dir = self.base / "remote-cached-partial"
        partial_dir.mkdir()
        write_config(partial_dir / "config.json")
        write_safetensors(partial_dir / "model-00001-of-00002.safetensors")
        link_shards_into_cache(self.cache, partial_dir, model_id="org/remote-checked",
                               commit=SHA_A, ref="main")

        def partial_provider(model_id, revision=None, files_metadata=True):
            return SimpleNamespace(
                sha=SHA_A,
                card_data={"license": "mit"},
                tags=[],
                siblings=[
                    SimpleNamespace(rfilename="model-00001-of-00002.safetensors", size=5000,
                                    lfs={"oid": "0" * 64}),
                    SimpleNamespace(rfilename="model-00002-of-00002.safetensors", size=5000,
                                    lfs={"oid": "1" * 64}),
                ],
            )

        p_partial = self.store.preview("org/remote-checked", project_id="proj", provider=partial_provider)
        self.assertFalse(p_partial["usable"])
        self.assertIn("model-00002-of-00002.safetensors", p_partial["missing_shards"])

    # ------------------------------------------------------------------
    # 6. Interrupted transfer (missing blobs, .incomplete, truncation) & recovery
    # ------------------------------------------------------------------
    def test_interrupted_transfer_and_recovery(self):
        staging = self.base / "upload-staging"
        make_sharded_model(staging, count=2, present={"model-00001-of-00002.safetensors"})
        # Simulate interrupted upload: partial shard file still named .incomplete.
        (staging / "model-00002-of-00002.safetensors.incomplete").write_bytes(b"partial-bytes")
        p1 = self.store.preview(staging, project_id="proj")
        self.assertFalse(p1["usable"])
        with self.assertRaises(ValueError):
            self.store.commit(p1, project_id="proj")

        # Finish transfer by producing shard 2; stale preview cannot be committed.
        write_safetensors(staging / "model-00002-of-00002.safetensors", [("model.layers.1.weight", [2, 2])])
        (staging / "model-00002-of-00002.safetensors.incomplete").unlink()
        with self.assertRaises(ModelImportConflict):
            self.store.commit(p1, project_id="proj", request_key="resume-1")
        self.assertEqual(self.store.list_models("proj"), [])

        p2 = self.store.preview(staging, project_id="proj")
        self.assertTrue(p2["usable"], p2["errors"])
        self.assertNotEqual(p2["preview_digest"], p1["preview_digest"])
        rev = self.store.commit(p2, project_id="proj", request_key="resume-2")
        self.assertIsInstance(rev, ModelRevision)
        self.assertTrue(self.store.verify_model("proj", rev.ref.id)["ok"])

        # HF cache interrupted blob download: snapshot link points to missing blob,
        # only blobs/<sha>.incomplete exists.
        blobs = self.cache / "models--org--interrupted" / "blobs"
        snap = self.cache / "models--org--interrupted" / "snapshots" / SHA_A
        (self.cache / "models--org--interrupted" / "refs").mkdir(parents=True, exist_ok=True)
        blobs.mkdir(parents=True, exist_ok=True)
        snap.mkdir(parents=True, exist_ok=True)
        (self.cache / "models--org--interrupted" / "refs" / "main").write_text(SHA_A, encoding="utf-8")
        cfg_blob = blobs / "cfg-blob"
        cfg_blob.write_bytes(b'{"model_type":"llama","architectures":["LlamaForCausalLM"]}')
        (snap / "config.json").symlink_to(os.path.relpath(cfg_blob, snap))
        weight_blob = blobs / "weight-blob"
        incomplete_blob = blobs / "weight-blob.incomplete"
        partial_w = write_safetensors(self.base / "full-w.safetensors")
        incomplete_blob.write_bytes(partial_w.read_bytes()[:20])
        (snap / "model.safetensors").symlink_to(os.path.relpath(weight_blob, snap))

        pi = self.store.preview("org/interrupted", project_id="proj", cache_roots=[self.cache])
        self.assertFalse(pi["usable"])
        self.assertTrue(pi["missing_shards"] or pi["missing_files"] or pi["errors"])
        with self.assertRaises(ValueError):
            self.store.commit(pi, project_id="proj")

        # Finish the download (full bytes land in .incomplete) and atomically rename blob into place.
        incomplete_blob.write_bytes(partial_w.read_bytes())
        os.replace(incomplete_blob, weight_blob)
        with self.assertRaises(ModelImportConflict):
            self.store.commit(pi, project_id="proj")
        pi2 = self.store.preview("org/interrupted", project_id="proj", cache_roots=[self.cache])
        self.assertTrue(pi2["usable"], pi2["errors"])
        rev_i = self.store.commit(pi2, project_id="proj")
        self.assertEqual(rev_i["commit"], SHA_A)

        # Truncated safetensors header/payload is treated as incomplete/corrupt and rejected.
        trunc_dir = self.base / "truncated-model"
        trunc_dir.mkdir()
        write_config(trunc_dir / "config.json")
        good_w = write_safetensors(trunc_dir / "model.safetensors")
        raw = good_w.read_bytes()
        good_w.write_bytes(raw[:-4])
        pt = self.store.preview(str(trunc_dir), project_id="proj")
        self.assertFalse(pt["usable"])
        with self.assertRaises(ValueError):
            self.store.commit(pt, project_id="proj")

    # ------------------------------------------------------------------
    # 7. Idempotency (request_key, remote duplicates), conflicts and rollback
    # ------------------------------------------------------------------
    def test_request_key_idempotency_duplicate_remote_and_conflicts(self):
        model_dir = self.make_local_model("idem-model")
        p = self.store.preview(str(model_dir), project_id="proj")

        r1 = self.store.commit(p, project_id="proj", request_key="same-key")
        r2 = self.store.commit(preview_digest=p["preview_digest"],
                               project_id="proj", request_key="same-key")
        self.assertEqual(r1.ref.digest, r2.ref.digest)
        self.assertEqual(r1.ref.revision, r2.ref.revision)
        self.assertEqual(len(self.store.model_revisions("proj", r1.ref.id)), 1)

        # Same request_key with different preview content is a conflict.
        other_dir = self.make_local_model("idem-other")
        (other_dir / "config.json").write_text('{"model_type":"other"}', encoding="utf-8")
        p_other = self.store.preview(str(other_dir), project_id="proj")
        with self.assertRaises(ModelImportConflict):
            self.store.commit(p_other, project_id="proj", request_key="same-key")

        # Different request_key but identical model content dedups to existing revision.
        r3 = self.store.commit(p, project_id="proj", request_key="different-key")
        self.assertEqual(r3.ref.revision, 1)
        self.assertEqual(len(self.store.model_revisions("proj", r1.ref.id)), 1)

        # Different selection cannot be smuggled past an existing preview_digest.
        with self.assertRaises(ValueError):
            self.store.commit(p, project_id="proj", selection={"files": ["config.json"]},
                              request_key="sel-sneak")

    def test_staging_transaction_failure_rolls_back_everything(self):
        model_dir = self.make_local_model("tx-model")
        p = self.store.preview(str(model_dir), project_id="proj")
        with closing(sqlite3.connect(self.store.db_path)) as db:
            db.execute(
                "CREATE TRIGGER reject_model_insert BEFORE INSERT ON model_revisions "
                "BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
            db.commit()
        with self.assertRaises(sqlite3.DatabaseError):
            self.store.commit(p, project_id="proj", request_key="tx-fail")
        self.assertEqual(self.store.list_models("proj"), [])
        self.assertEqual(self.store.model_revisions("proj", "any"), [])
        staging_root = self.state_root / "staging"
        leftovers = list(staging_root.glob(".staging-*")) if staging_root.exists() else []
        self.assertEqual(leftovers, [])
        # request_key of a rolled-back transaction was not consumed.
        with closing(sqlite3.connect(self.store.db_path)) as db:
            db.execute("DROP TRIGGER reject_model_insert")
            db.commit()
        rev = self.store.commit(p, project_id="proj", request_key="tx-fail")
        self.assertEqual(rev.ref.revision, 1)

    def test_publish_rename_retries_transient_windows_lock_only(self):
        # Soak finding (10D reruns): Windows can deny the staging -> published directory
        # rename for a moment (WinError 5, AV/indexer handle). Only PermissionError is
        # retried; a persistent denial still fails closed and leaves the key unused.
        from unittest import mock
        real_rename = os.rename
        calls = []

        def flaky_rename(src, dst):
            calls.append(os.path.basename(str(src)))
            if len(calls) <= 2:
                raise PermissionError(13, "Access is denied (simulated WinError 5)")
            return real_rename(src, dst)

        model_dir = self.make_local_model("lock-model")
        p = self.store.preview(str(model_dir), project_id="proj")
        with mock.patch("xmodel_ext.models.registry.os.rename", side_effect=flaky_rename), \
                mock.patch("xmodel_ext.models.registry.time.sleep") as sleep:
            rev = self.store.commit(p, project_id="proj", request_key="lock-1")
        self.assertEqual(rev.ref.revision, 1)
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(len(self.store.model_revisions("proj", rev.ref.id)), 1)
        self.assertEqual(list((self.state_root / "staging").glob(".staging-*")), [])

        p2 = self.store.preview(str(self.make_local_model("lock-model-b")), project_id="proj")
        with mock.patch("xmodel_ext.models.registry.os.rename", side_effect=PermissionError(13, "denied")), \
                mock.patch("xmodel_ext.models.registry.time.sleep") as sleep:
            with self.assertRaises(PermissionError):
                self.store.commit(p2, project_id="proj", request_key="lock-2")
        self.assertEqual(sleep.call_count, 5)
        self.assertEqual(list((self.state_root / "staging").glob(".staging-*")), [])
        # Other errors are never retried and the transaction still rolls back.
        p3 = self.store.preview(str(self.make_local_model("lock-model-c")), project_id="proj")
        with mock.patch("xmodel_ext.models.registry.os.rename", side_effect=OSError(28, "No space left")) as ren, \
                mock.patch("xmodel_ext.models.registry.time.sleep") as sleep:
            with self.assertRaises(OSError):
                self.store.commit(p3, project_id="proj", request_key="lock-3")
        self.assertEqual(ren.call_count, 1)
        self.assertEqual(sleep.call_count, 0)
        # Neither failed request_key was consumed: both commits succeed once the lock is gone.
        self.assertEqual(self.store.commit(p2, project_id="proj", request_key="lock-2").ref.revision, 1)
        self.assertEqual(self.store.commit(p3, project_id="proj", request_key="lock-3").ref.revision, 1)

    def test_module_level_functions_with_registry_root(self):
        model_dir = self.make_local_model("module-level")
        root = self.base / "module-registry"
        p = preview_import(str(model_dir), project_id="mp", kind="local",
                           registry_root=root, approved_roots=[self.base])
        rev = commit_import(preview_digest=p["preview_digest"], project_id="mp",
                            request_key="mreq", registry_root=root, approved_roots=[self.base])
        self.assertIsInstance(rev, ModelRevision)
        self.assertEqual(rev["preview_digest"], p["preview_digest"])
        # Tampered preview dict is rejected before touching the store.
        tampered = p.to_dict()
        tampered["license"] = "forged-license"
        with self.assertRaises(ValueError):
            commit_import(tampered, project_id="mp", registry_root=root, approved_roots=[self.base])

    def test_license_lock_approved_roots_gguf_adapter_and_local_scan(self):
        # License override is locked by preview_digest and must match at commit.
        mdir = self.make_local_model("license-locked", license_name=None)
        p = self.store.preview(str(mdir), project_id="proj", license="mit")
        self.assertEqual(p["license"], "mit")
        with self.assertRaises(ValueError):
            self.store.commit(p, project_id="proj", license="apache-2.0")
        self.assertEqual(dict(p)["license"], "mit")
        rev = self.store.commit(p, project_id="proj", kind="model", license="mit")
        self.assertEqual(rev["license"], "mit")

        # Approved root boundary fails closed for local paths outside approved roots.
        outside = self.make_local_model("outside-approved-root")
        other_root = self.base / "only-this-approved"
        other_root.mkdir()
        guarded = ModelImportRegistry(self.base / "guarded-state", approved_roots=[other_root])
        with self.assertRaises(ContractError):
            guarded.preview(str(outside), project_id="proj")

        # GGUF weights without config.json are complete weights for registration (still not runnable).
        gguf_dir = self.base / "gguf-only"
        gguf_dir.mkdir()
        (gguf_dir / "model.gguf").write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 2, 0) + b"\0" * 16)
        pg = self.store.preview(str(gguf_dir), project_id="proj")
        self.assertTrue(pg["usable"], pg["errors"])
        self.assertEqual(pg["formats"], ["gguf"])
        self.assertEqual(pg["artifact_kind"], "BASE_WEIGHTS")

        # Adapter directory is classified as ADAPTER.
        adir = self.base / "adapter-only"
        adir.mkdir()
        (adir / "adapter_config.json").write_text('{"r":8,"lora_alpha":16}', encoding="utf-8")
        write_safetensors(adir / "adapter_model.safetensors")
        pa = self.store.preview(str(adir), project_id="proj")
        self.assertTrue(pa["usable"], pa["errors"])
        self.assertEqual(pa["artifact_kind"], "ADAPTER")

        # Scan local_roots including an HF cache passed as a local root.
        link_shards_into_cache(self.cache, self.make_local_model("scan-m"), commit=SHA_B, ref="main")
        local_parent = self.base / "local-parent"
        local_parent.mkdir()
        m_sub = self.make_local_model("sub-local")
        (local_parent / "m1").mkdir()
        for f in m_sub.iterdir():
            (local_parent / "m1" / f.name).write_bytes(f.read_bytes())
        scan = scan_model_sources(local_roots=[local_parent, self.cache])
        kinds = {(c["source"]["kind"], c["source"]["locator"]) for c in scan["candidates"]}
        self.assertIn(("local", str((local_parent / "m1").resolve())), kinds)
        self.assertIn(("huggingface", "org/model"), kinds)
        self.assertTrue(all(c["acquisition_policy"] == "NEVER" for c in scan["candidates"]))


if __name__ == "__main__":
    unittest.main()
