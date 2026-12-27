"""R6 delta P1-01: per-asset-type source parsing and confirmed remote asset acquisition.

Offline: a fake metadata provider and a fake fetcher stand in for Hugging Face / GitHub, so
every lifecycle state, refusal and recovery path is exercised deterministically. The real
network round trips live in tests/data/test_r6_asset_acquisition_real.py.
"""
import hashlib
import json
import struct
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.data.acquisition import AssetAcquirer, AssetSources
from xmodel_ext.data.hub import RemoteSourceError, git_blob_sha1_file, hf_cache_folder, sha256_file
from xmodel_ext.workflow.service import ApplicationService

COMMIT = "5f91d94bd9cd7190a9f3216ff93cd1dd95f2c7be"
COMMIT_B = "b" * 40


def _safetensors(tensors=None):
    tensors = tensors or [("model.embed_tokens.weight", [4, 4])]
    header, offset = {}, 0
    for name, shape in tensors:
        count = 1
        for dim in shape:
            count *= dim
        nbytes = count * 2
        header[name] = {"dtype": "F16", "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + b"\0" * offset


CONFIG = json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"],
                     "num_hidden_layers": 2, "hidden_size": 4}).encode()
WEIGHTS = _safetensors()
TOK = b'{"model_max_length": 32}'
DATA_ROWS = b"\n".join(json.dumps({"id": str(i), "source": f"s{i}", "target": f"t{i}", "direction": "zh-my",
                                           "role": "FIT"}).encode() for i in range(6)) + b"\n"


def _sibling(name, data, *, lfs):
    if lfs:
        return SimpleNamespace(rfilename=name, size=len(data), blob_id=None,
                               lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest(), size=len(data), oid=None))
    return SimpleNamespace(rfilename=name, size=len(data), blob_id=git_blob_sha1_bytes(data), lfs=None)


def git_blob_sha1_bytes(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


MODEL_FILES = {"config.json": (CONFIG, False), "model.safetensors": (WEIGHTS, True), "tokenizer_config.json": (TOK, False)}
DATASET_FILES = {"data/train.jsonl": (DATA_ROWS, True), "README.md": (b"# ds\n", False)}
ALL_FILES = {**MODEL_FILES, **DATASET_FILES}


def hf_provider(model=True, *, commit=COMMIT, restricted=False, fail=None):
    files = MODEL_FILES if model else DATASET_FILES
    def provider(locator, revision=None, files_metadata=True):
        if fail is not None:
            raise fail
        return SimpleNamespace(sha=commit, gated=False, private=restricted, tags=[], card_data={},
                               siblings=[_sibling(n, d, lfs=l) for n, (d, l) in sorted(files.items())])
    return provider


class FakeHfFetcher:
    """Writes the expected bytes into the Hub cache layout; faults are scripted per test."""

    kind = "huggingface"

    def __init__(self, files):
        self.files = files
        self.calls = 0
        self.fail_on = None          # path -> exception to raise before writing it
        self.truncate = set()        # paths written truncated
        self.corrupt = set()         # non-LFS paths rewritten with same-size garbage
        self.seen_progress = []

    def __call__(self, *, asset_type, locator, commit, cache_root, paths=None, expected=None, progress=None):
        self.calls += 1
        snap = Path(cache_root) / hf_cache_folder(asset_type, locator) / "snapshots" / commit
        transferred = 0
        for i, rel in enumerate(paths or []):
            if self.fail_on and rel in self.fail_on and self.fail_on[rel] > 0:
                self.fail_on[rel] -= 1
                (snap / rel).parent.mkdir(parents=True, exist_ok=True)
                (snap / (rel + ".incomplete")).write_bytes(self.files[rel][0][:7])   # interrupted body
                raise RemoteSourceError("TRANSFER_FAILED", "download interrupted: ConnectionResetError")
            data = self.files[rel][0]
            if rel in self.truncate:
                data = data[:-3]
            elif rel in self.corrupt:
                original = self.files[rel][0]
                data = bytes((b ^ 0x5A) for b in original)
            target = snap / rel
            hit = target.exists()
            target.parent.mkdir(parents=True, exist_ok=True)
            blob = target.parent.parent.parent / "blobs" / hashlib.sha256(data).hexdigest()
            blob.parent.mkdir(parents=True, exist_ok=True)
            blob.write_bytes(data)
            if target.exists():
                target.unlink()
            try:
                target.symlink_to(blob)
            except OSError:
                target.write_bytes(data)
            if not hit:
                transferred += len(data)
            if progress is not None:
                progress(i + 1, transferred)
                self.seen_progress.append((i + 1, transferred))
        return {"snapshot_path": str(snap.resolve()), "bytes_transferred": transferred,
                "tree_bytes": transferred, "files_downloaded": len(paths or [])}


def github_provider(*, commit=COMMIT, release=None, files=None):
    files = files if files is not None else {"README.md": (b"# code only\n", False)}
    def provider(locator, revision=None, files_metadata=False):
        if release is not None:
            return SimpleNamespace(sha=commit, private=False, card_data={"license": "apache-2.0"}, tags=[],
                                   siblings=[], release=release, truncated=False)
        return SimpleNamespace(sha=commit, private=False, card_data={"license": "apache-2.0"}, tags=[],
                               siblings=[_sibling(n, d, lfs=l) for n, (d, l) in sorted(files.items())],
                               release=None, truncated=False)
    return provider


class FakeGithubFetcher:
    kind = "github"

    def __init__(self, files, *, fail_once=False):
        self.files = files
        self.fail_once = fail_once
        self.calls = 0

    def __call__(self, *, locator, commit, cache_root, paths=None, release=None, expected=None):
        from xmodel_ext.data.hub import github_cache_folder
        self.calls += 1
        if self.fail_once:
            self.fail_once = False
            raise RemoteSourceError("TRANSFER_FAILED", "download interrupted: ConnectionResetError")
        target = Path(cache_root) / github_cache_folder(locator) / ("releases" if release else "snapshots") / commit
        total = 0
        for name in ([a["name"] for a in release["assets"]] if release else (paths or [])):
            data = self.files[name][0]
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_bytes(data)
            total += len(data)
        return {"snapshot_path": str(target.resolve()), "bytes_transferred": total, "tree_bytes": total,
                "files": []}


class AcquisitionHarness:
    def __init__(self, root, *, model_fetcher=None, dataset_fetcher=None, github_fetcher=None,
                 model_provider=None, dataset_provider=None, github_prov=None, max_bytes=None, offline=False):
        self.root = Path(root)
        sources = AssetSources(offline=True) if offline else AssetSources(
            **({"max_acquire_bytes": max_bytes} if max_bytes else {}))
        self.svc = ApplicationService(str(self.root), approved_roots=[str(self.root)], asset_sources=sources)
        self.client = TestClient(create_app(self.svc, allowed_hosts=("testserver",)))
        self.pid = self.client.post("/api/v1/projects", json={"name": "P", "domain": "translation"}).json()["id"]
        self.base = f"/api/v1/projects/{self.pid}"
        # Swap network pieces for fakes before any preview (offline mode keeps the stock wiring).
        mreg = self.svc._model_import_registry()
        dreg = self.svc._dataset_registry(self.pid)
        if not offline:
            mreg.provider = model_provider if model_provider is not None else hf_provider(True)
            mreg.github_provider = github_prov
            dreg.provider = dataset_provider if dataset_provider is not None else hf_provider(False)
            dreg.github_provider = github_prov
        self.svc.__dict__["_r6_asset_acquirer"] = AssetAcquirer(
            self.root / "asset-acquisition", cache_root=self.svc.remote_cache_root, sources=sources,
            hf_fetcher=model_fetcher or FakeHfFetcher(ALL_FILES), github_fetcher=github_fetcher)

    def preview(self, kind, source, **extra):
        r = self.client.post(self.base + "/imports/preview", json={"kind": kind, "source": source, **extra})
        return r

    def acquire(self, kind, preview_digest, request_key, confirm=True):
        return self.client.post(self.base + "/imports/acquire", json={
            "kind": kind, "preview_digest": preview_digest, "confirm": confirm, "request_key": request_key})

    def wait(self, acquisition_id, *, project=None):
        acq = self.svc._asset_acquirer()
        return acq.wait(project or self.pid, acquisition_id, timeout=20)

    def cache_files(self):
        return sorted(p.relative_to(self.svc.remote_cache_root).as_posix()
                      for p in self.svc.remote_cache_root.rglob("*") if p.is_file()) if self.svc.remote_cache_root.exists() else []


class R6AssetAcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r6-acq-")
        self.addCleanup(self.tmp.cleanup)
        self.h = AcquisitionHarness(self.tmp.name)

    # ---- 1. source parsing per asset type ------------------------------------
    def test_dataset_url_and_id_resolve_same_revision_and_manifest(self):
        by_url = self.h.preview("dataset", "https://huggingface.co/datasets/org/data").json()
        by_id = self.h.preview("dataset", "org/data").json()
        self.assertEqual(by_url["commit"], COMMIT)
        self.assertEqual(by_id["commit"], COMMIT)
        self.assertEqual(by_url["manifest_digest"], by_id["manifest_digest"])
        self.assertEqual(by_url["source"], {"kind": "huggingface", "locator": "org/data", "revision": None})
        self.assertEqual(by_url["state"], "REMOTE_METADATA_ONLY")
        self.assertEqual(self.h.cache_files(), [], "preview must not download")

    def test_asset_type_mismatch_is_refused_for_both_directions(self):
        ds_url_into_model = self.h.preview("model", "https://huggingface.co/datasets/org/data")
        self.assertEqual(ds_url_into_model.status_code, 400)
        self.assertIn("expected HF model repository URL, got a dataset URL", ds_url_into_model.json()["detail"])
        model_url_into_dataset = self.h.preview("dataset", "https://huggingface.co/org/data")
        self.assertEqual(model_url_into_dataset.status_code, 400)
        self.assertIn("expected HF dataset repository URL, got a model URL", model_url_into_dataset.json()["detail"])
        spaces = self.h.preview("model", "https://huggingface.co/spaces/org/demo")
        self.assertEqual(spaces.status_code, 400)

    def test_preview_surfaces_remote_not_found_and_restricted(self):
        h = AcquisitionHarness(self.tmp.name, dataset_provider=hf_provider(False, fail=RemoteSourceError(
            "REMOTE_NOT_FOUND", "no such dataset", 404)))
        r = h.preview("dataset", "audit/example").json()
        self.assertEqual(r["state"], "REMOTE_METADATA_ONLY")
        self.assertIs(r["usable"], False)
        self.assertEqual(r["errors"], ["DATA_FILES_NOT_LOCAL", "REMOTE_NOT_FOUND"])
        self.assertEqual(r["remote"]["reachable"], False)
        self.assertEqual(r["remote"]["http_status"], 404)
        self.assertEqual(r["acquisition"]["available"], False)
        self.assertEqual(r["acquisition"]["reason"], "REVISION_UNRESOLVED")
        restricted = AcquisitionHarness(self.tmp.name, model_provider=hf_provider(True, restricted=True))
        rr = restricted.preview("model", "org/gated").json()
        self.assertIn("GATED_OR_RESTRICTED_ACCESS", rr["warnings"])
        self.assertTrue(rr["remote"]["restricted"])

    # ---- 2. confirmation, revision and budget gates -----------------------------
    def test_acquire_requires_explicit_confirmation(self):
        pv = self.h.preview("model", "org/m").json()
        r = self.h.acquire("model", pv["preview_digest"], "k1", confirm=False)
        self.assertEqual(r.status_code, 400)
        self.assertIn("explicit confirmation required", r.json()["detail"])
        self.assertEqual(self.h.cache_files(), [])
        self.assertTrue(pv["acquisition"]["available"])
        self.assertTrue(pv["acquisition"]["within_budget"])

    def test_acquire_refused_when_revision_unresolved_or_budget_exceeded(self):
        h = AcquisitionHarness(self.tmp.name, model_provider=hf_provider(True, fail=RemoteSourceError(
            "REMOTE_UNAVAILABLE", "down", None)))
        pv = h.preview("model", "org/m").json()
        r = h.acquire("model", pv["preview_digest"], "k1")
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["code"], "REVISION_UNRESOLVED")
        small = AcquisitionHarness(self.tmp.name, max_bytes=10)
        pv2 = small.preview("model", "org/m").json()
        self.assertFalse(pv2["acquisition"]["within_budget"])
        r2 = small.acquire("model", pv2["preview_digest"], "k2")
        self.assertEqual(r2.status_code, 409)
        self.assertEqual(r2.json()["code"], "BUDGET_EXCEEDED")
        self.assertEqual(small.cache_files(), [])

    def test_offline_asset_sources_disable_everything(self):
        h = AcquisitionHarness(self.tmp.name, offline=True)
        pv = h.preview("model", "org/m").json()
        self.assertEqual(pv["remote"]["reason"], "METADATA_PROVIDER_NOT_CONFIGURED")
        self.assertIsNone(pv["commit"])
        r = h.acquire("model", pv["preview_digest"], "k1")
        self.assertEqual(r.status_code, 400)
        self.assertIn("disabled by server configuration", r.json()["detail"])

    # ---- 3. the real lifecycle --------------------------------------------------
    def test_model_lifecycle_metadata_to_registered_with_integrity(self):
        pv = self.h.preview("model", "org/m").json()
        self.assertEqual(pv["state"], "REMOTE_METADATA_ONLY")
        self.assertIs(pv["usable"], False)
        self.assertIs(pv["download_authorized"], False)
        self.assertEqual(pv["acquisition_policy"], "NEVER")
        self.assertEqual(sorted(f["path"] for f in pv["files"]), sorted(MODEL_FILES))
        self.assertEqual(pv["total_bytes"], sum(len(d) for d, _ in MODEL_FILES.values()))
        r = self.h.acquire("model", pv["preview_digest"], "acq-1")
        self.assertEqual(r.status_code, 202, r.text)
        self.assertEqual(r.json()["state"], "ACQUIRING")
        rec = self.h.wait(r.json()["acquisition_id"])
        self.assertEqual(rec["state"], "LOCALIZED", rec)
        self.assertTrue(rec["integrity"]["verified"])
        self.assertEqual(rec["integrity"]["checked_files"], 3)
        self.assertTrue(rec["result_usable"])
        self.assertEqual(rec["result_state"], "PREVIEW_READY")
        self.assertEqual(rec["bytes_transferred"], pv["total_bytes"])
        self.assertEqual(rec["local_state"], "LOCAL_PRESENT")
        # Re-preview is served from the application cache and verified against the pinned manifest.
        pv2 = self.h.preview("model", "https://huggingface.co/org/m").json()
        self.assertEqual(pv2["state"], "PREVIEW_READY")
        self.assertEqual(pv2["source_kind"], "HF_CACHE")
        self.assertTrue(pv2["usable"])
        self.assertEqual(pv2["errors"], [])
        self.assertEqual(pv2["acquisition"]["available"], False)
        self.assertEqual(pv2["acquisition"]["reason"], "ALREADY_LOCAL")
        # Register and read back.
        rc = self.h.client.post(self.h.base + "/imports/commit", json={
            "kind": "model", "preview_digest": pv2["preview_digest"], "request_key": "c1"})
        self.assertEqual(rc.status_code, 200, rc.text)
        body = rc.json()
        self.assertEqual(body["state"], "REGISTERED")
        self.assertTrue(body["usable"])
        self.assertEqual(body["commit"], COMMIT)
        self.assertEqual(body["source"]["locator"], "org/m")
        detail = self.h.client.get(self.h.base + f"/models/{body['id']}")
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertEqual(detail.json()["card"]["commit"], COMMIT)
        self.assertEqual(detail.json()["card"]["source"]["locator"], "org/m")
        self.assertEqual(detail.json()["card"]["availability"], "LOCAL_BYTES_VERIFIED")
        revisions = self.h.svc.model_revisions(self.h.pid)
        self.assertEqual(len(revisions), 1)
        self.assertTrue(revisions[0]["usable"])
        self.assertEqual(revisions[0]["source"]["locator"], "org/m")
        # Nothing outside the application cache was written by the download.
        self.assertTrue(all(p.startswith(("models--org--m/", "blobs/")) for p in self.h.cache_files()))

    def test_dataset_lifecycle_and_file_page_readback(self):
        pv = self.h.preview("dataset", "https://huggingface.co/datasets/org/d").json()
        self.assertEqual(pv["state"], "REMOTE_METADATA_ONLY")
        # Only importable data formats are listed for a dataset.
        self.assertEqual([f["path"] for f in pv["files"]], ["data/train.jsonl"])
        r = self.h.acquire("dataset", pv["preview_digest"], "acq-d1")
        rec = self.h.wait(r.json()["acquisition_id"])
        self.assertEqual(rec["state"], "LOCALIZED", rec)
        self.assertTrue(rec["integrity"]["verified"])
        pv2 = self.h.preview("dataset", "org/d").json()
        self.assertEqual(pv2["state"], "PREVIEW_READY", pv2["errors"])
        self.assertTrue(pv2["usable"])
        self.assertEqual(pv2["row_count"], 6)
        rc = self.h.client.post(self.h.base + "/imports/commit", json={
            "kind": "dataset", "preview_digest": pv2["preview_digest"], "request_key": "d1"})
        self.assertEqual(rc.status_code, 200, rc.text)
        self.assertEqual(rc.json()["state"], "REGISTERED")
        did = rc.json()["id"]
        file_id = rc.json()["files"][0]["file_id"]
        self.assertEqual(rc.json()["files"][0]["path"], "data/train.jsonl")
        detail = self.h.client.get(self.h.base + f"/datasets/{did}").json()
        self.assertEqual(detail["id"], did)
        page = self.h.client.get(self.h.base + f"/datasets/{did}/files/{file_id}?offset=0&limit=6")
        self.assertEqual(page.status_code, 200, page.text)
        self.assertEqual(len(page.json()["items"]), 6)
        self.assertEqual(page.json()["items"][0]["line_number"], 1)

    # ---- 4. cache reuse, failure and recovery -------------------------------------
    def test_cache_reuse_transfers_nothing_twice(self):
        pv = self.h.preview("model", "org/m").json()
        rec = self.h.wait(self.h.acquire("model", pv["preview_digest"], "a1").json()["acquisition_id"])
        self.assertEqual(rec["bytes_transferred"], pv["total_bytes"])
        # Same request key replays the same record; a different key is a fresh request that
        # finds the bytes already local.
        replay = self.h.acquire("model", pv["preview_digest"], "a1").json()
        self.assertEqual(replay["acquisition_id"], rec["acquisition_id"])
        conflict = self.h.acquire("model", self.h.preview("model", "org/m@" + COMMIT_B).json()["preview_digest"], "a1")
        self.assertEqual(conflict.status_code, 409)
        # Delete one cached weight and acquire again: a repair that transfers only that file.
        snap = Path(rec["snapshot_path"])
        (snap / "model.safetensors").unlink()
        pv3 = self.h.preview("model", "org/m").json()
        self.assertEqual(pv3["state"], "PREVIEW_BLOCKED")
        self.assertEqual(pv3["weight_files"], [])
        self.assertIs(pv3["usable"], False)
        self.assertTrue(pv3["acquisition"]["available"])
        self.assertTrue(pv3["acquisition"]["repair"])
        rec3 = self.h.wait(self.h.acquire("model", pv3["preview_digest"], "a3").json()["acquisition_id"])
        self.assertEqual(rec3["state"], "LOCALIZED", rec3)
        self.assertEqual(rec3["bytes_transferred"], len(WEIGHTS))
        self.assertTrue(self.h.preview("model", "org/m").json()["usable"])

    def test_transfer_failure_then_recovery(self):
        fetcher = FakeHfFetcher(MODEL_FILES)
        fetcher.fail_on = {"model.safetensors": 1}
        h = AcquisitionHarness(self.tmp.name, model_fetcher=fetcher)
        pv = h.preview("model", "org/m").json()
        rec = h.wait(h.acquire("model", pv["preview_digest"], "f1").json()["acquisition_id"])
        self.assertEqual(rec["state"], "FAILED")
        self.assertEqual(rec["error"]["code"], "TRANSFER_FAILED")
        self.assertIn("ConnectionResetError", rec["error"]["message"])
        # The partial body never becomes a usable preview.
        blocked = h.preview("model", "org/m").json()
        self.assertIs(blocked["usable"], False)
        # Recovery: the next acquisition completes; the interrupted file is re-fetched.
        rec2 = h.wait(h.acquire("model", blocked["preview_digest"], "f2").json()["acquisition_id"])
        self.assertEqual(rec2["state"], "LOCALIZED", rec2)
        self.assertTrue(rec2["result_usable"])
        self.assertEqual(fetcher.calls, 2)

    def test_truncated_small_file_is_verify_failed_and_never_usable(self):
        fetcher = FakeHfFetcher(MODEL_FILES)
        fetcher.truncate.add("config.json")
        h = AcquisitionHarness(self.tmp.name, model_fetcher=fetcher)
        pv = h.preview("model", "org/m").json()
        rec = h.wait(h.acquire("model", pv["preview_digest"], "t1").json()["acquisition_id"])
        self.assertEqual(rec["state"], "VERIFY_FAILED")
        self.assertEqual(rec["error"]["code"], "INTEGRITY_MISMATCH")
        self.assertEqual(rec["integrity"]["problems"][0]["path"], "config.json")
        self.assertEqual(rec["integrity"]["problems"][0]["reason"], "SIZE_MISMATCH")
        self.assertIsNone(rec["result_usable"])
        # A registry preview of the same bytes is blocked by the same manifest check.
        blocked = h.preview("model", "org/m").json()
        self.assertEqual(blocked["state"], "PREVIEW_BLOCKED")
        self.assertIn("REMOTE_SIZE_MISMATCH", blocked["errors"])
        rc = h.client.post(h.base + "/imports/commit", json={
            "kind": "model", "preview_digest": blocked["preview_digest"], "request_key": "c"})
        self.assertNotEqual(rc.status_code, 200)

    def test_same_size_corruption_of_small_non_lfs_file_detected_by_blob_id(self):
        fetcher = FakeHfFetcher(MODEL_FILES)
        fetcher.corrupt.add("tokenizer_config.json")
        h = AcquisitionHarness(self.tmp.name, model_fetcher=fetcher)
        pv = h.preview("model", "org/m").json()
        rec = h.wait(h.acquire("model", pv["preview_digest"], "x1").json()["acquisition_id"])
        self.assertEqual(rec["state"], "VERIFY_FAILED")
        reasons = {p["path"]: p["reason"] for p in rec["integrity"]["problems"]}
        self.assertEqual(reasons.get("tokenizer_config.json"), "BLOB_ID_MISMATCH")

    def test_integrity_does_not_depend_on_remote_reachability(self):
        pv = self.h.preview("model", "org/m").json()
        rec = self.h.wait(self.h.acquire("model", pv["preview_digest"], "i1").json()["acquisition_id"])
        self.assertEqual(rec["state"], "LOCALIZED")
        # Remote goes away: the pinned manifest beside the cache still verifies the bytes.
        self.h.svc._model_import_registry().provider = hf_provider(True, fail=RemoteSourceError("REMOTE_UNAVAILABLE", "down", None))
        ok = self.h.preview("model", "org/m").json()
        self.assertEqual(ok["state"], "PREVIEW_READY", ok["errors"])
        self.assertTrue(ok["usable"])
        # Corrupt a cached weight: still caught with the remote down.
        snap = Path(rec["snapshot_path"])
        target = (snap / "model.safetensors").resolve()
        data = bytearray(target.read_bytes())
        data[-1] ^= 0xFF
        target.write_bytes(bytes(data))
        bad = self.h.preview("model", "org/m").json()
        self.assertEqual(bad["state"], "PREVIEW_BLOCKED")
        self.assertIn("REMOTE_DIGEST_MISMATCH", bad["errors"])
        self.assertIs(bad["usable"], False)

    def test_local_deletion_changes_state_everywhere(self):
        pv = self.h.preview("model", "org/m").json()
        aid = self.h.acquire("model", pv["preview_digest"], "d1").json()["acquisition_id"]
        rec = self.h.wait(aid)
        self.assertEqual(rec["state"], "LOCALIZED")
        snap = Path(rec["snapshot_path"])
        for p in sorted(snap.rglob("*"), reverse=True):
            if p.is_file() or p.is_symlink():
                p.unlink()
        for p in sorted(snap.rglob("*"), reverse=True):
            if p.is_dir():
                p.rmdir()
        snap.rmdir()
        gone = self.h.client.get(self.h.base + f"/imports/acquisitions/{aid}").json()
        self.assertEqual(gone["local_state"], "LOCAL_MISSING")
        pv2 = self.h.preview("model", "org/m").json()
        self.assertEqual(pv2["state"], "REMOTE_METADATA_ONLY")
        self.assertIs(pv2["usable"], False)

    def test_acquisition_records_survive_restart_and_are_project_scoped(self):
        pv = self.h.preview("model", "org/m").json()
        aid = self.h.acquire("model", pv["preview_digest"], "r1").json()["acquisition_id"]
        self.h.wait(aid)
        # A fresh service on the same state root (what a page refresh + restart sees).
        reopened = ApplicationService(str(self.h.root), approved_roots=[str(self.h.root)])
        c2 = TestClient(create_app(reopened, allowed_hosts=("testserver",)))
        items = c2.get(self.h.base + "/imports/acquisitions").json()["items"]
        self.assertEqual([i["acquisition_id"] for i in items], [aid])
        self.assertEqual(items[0]["state"], "LOCALIZED")
        self.assertEqual(items[0]["local_state"], "LOCAL_PRESENT")
        other = c2.post("/api/v1/projects", json={"name": "Q", "domain": "other"}).json()["id"]
        self.assertEqual(c2.get(f"/api/v1/projects/{other}/imports/acquisitions").json()["items"], [])
        self.assertEqual(c2.get(f"/api/v1/projects/{other}/imports/acquisitions/{aid}").status_code, 404)

    # ---- 5. GitHub -----------------------------------------------------------------
    def test_github_repo_without_weights_lists_missing_and_next_actions(self):
        h = AcquisitionHarness(self.tmp.name, github_prov=github_provider())
        pv = h.preview("model", "https://github.com/owner/code").json()
        self.assertEqual(pv["state"], "CODE_CLUE_ONLY")
        self.assertIs(pv["clue_only"], True)
        self.assertIs(pv["usable"], False)
        self.assertEqual(pv["commit"], COMMIT)
        self.assertEqual(pv["missing"], ["model_weights", "model_config", "tokenizer_files"])
        self.assertTrue(any("Release" in a for a in pv["next_actions"]))
        self.assertTrue(any("本地路径" in a for a in pv["next_actions"]))
        self.assertEqual(pv["acquisition"]["available"], False)

    def test_github_release_acquire_makes_model_usable(self):
        weights = MODEL_FILES
        release = {"tag": "v1", "name": "v1", "draft": False, "prerelease": False,
                   "assets": [{"name": n, "size": len(d), "url": f"https://github.com/owner/m/releases/download/v1/{n}",
                               "digest": ("sha256:" + hashlib.sha256(d).hexdigest()) if l else None}
                              for n, (d, l) in sorted(weights.items())]}
        h = AcquisitionHarness(self.tmp.name, github_prov=github_provider(release=release),
                               github_fetcher=FakeGithubFetcher(weights))
        pv = h.preview("model", "https://github.com/owner/m/releases/tag/v1").json()
        self.assertEqual(pv["source"]["revision"], "v1")
        self.assertEqual(pv["state"], "REMOTE_METADATA_ONLY")
        self.assertTrue(pv["acquisition"]["available"])
        rec = h.wait(h.acquire("model", pv["preview_digest"], "g1").json()["acquisition_id"])
        self.assertEqual(rec["state"], "LOCALIZED", rec)
        self.assertTrue(rec["result_usable"])
        pv2 = h.preview("model", "https://github.com/owner/m/releases/tag/v1").json()
        self.assertEqual(pv2["state"], "PREVIEW_READY")
        self.assertEqual(pv2["source_kind"], "GITHUB_RELEASE_CACHE")
        rc = h.client.post(h.base + "/imports/commit", json={
            "kind": "model", "preview_digest": pv2["preview_digest"], "request_key": "gc"})
        self.assertEqual(rc.status_code, 200, rc.text)
        self.assertEqual(rc.json()["state"], "REGISTERED")

    def test_github_repository_files_acquire_as_dataset(self):
        files = {"corpus/train.jsonl": (DATA_ROWS, False)}
        h = AcquisitionHarness(self.tmp.name, github_prov=github_provider(files=files),
                               github_fetcher=FakeGithubFetcher(files))
        pv = h.preview("dataset", "https://github.com/owner/corpus").json()
        self.assertEqual(pv["state"], "REMOTE_METADATA_ONLY")
        self.assertEqual([f["path"] for f in pv["files"]], ["corpus/train.jsonl"])
        rec = h.wait(h.acquire("dataset", pv["preview_digest"], "gd").json()["acquisition_id"])
        self.assertEqual(rec["state"], "LOCALIZED", rec)
        self.assertTrue(rec["integrity"]["verified"])
        pv2 = h.preview("dataset", {"kind": "github", "locator": "owner/corpus"}).json()
        self.assertEqual(pv2["state"], "PREVIEW_READY", pv2["errors"])
        self.assertEqual(pv2["source_kind"], "GITHUB_CACHE")

    def test_github_checkout_path_stays_a_clue(self):
        # 02A contract retained: an explicit checkout path is never registered as weights.
        h = self.h
        d = self.h.root / "checkout"
        (d / "sub").mkdir(parents=True)
        (d / "sub" / "config.json").write_bytes(CONFIG)
        (d / "sub" / "model.safetensors").write_bytes(WEIGHTS)
        pv = h.preview("model", {"kind": "github", "locator": "owner/m", "path": str(d / "sub")}).json()
        self.assertEqual(pv["state"], "CODE_CLUE_ONLY")
        self.assertIs(pv["usable"], False)
        self.assertIs(pv["clue_only"], True)


if __name__ == "__main__":
    unittest.main()
