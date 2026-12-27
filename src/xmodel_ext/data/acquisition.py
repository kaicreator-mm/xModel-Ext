"""User-confirmed acquisition of remote assets into the application-owned cache.

Lifecycle (``state`` on every record)::

    ACQUIRING -> LOCALIZED            bytes present and integrity verified
              -> VERIFY_FAILED        bytes present but do not match the pinned manifest
              -> FAILED               transfer error / budget exceeded / remote unavailable

``LOCALIZED`` only means the bytes are local and intact. Whether the asset is *usable* is
decided by the owning registry through a fresh preview (``result_usable``), so a GitHub
repository that holds no weights is LOCALIZED and still not usable, with the missing
pieces listed. Previews never come through here: a preview is read-only metadata, this
module only runs after ``confirm=True`` on a persisted metadata preview.

Every acquisition pins an immutable 40-hex revision, is bounded by a server-owned byte
budget, verifies every fetched file against the remote manifest (size, LFS sha256, git
blob id) and persists that manifest next to the cache so later previews can verify the
bytes even when the remote is unreachable.
"""
import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from ..contracts import digest, require
from .hub import (GithubFetcher, HfSnapshotFetcher, RemoteSourceError, _tree_bytes, git_blob_sha1_file,
                  hf_cache_folder, github_cache_folder, safe_repo_rel, sha256_file)

ACQUISITION_SCHEMA = "xmodel.r6.asset-acquisition.v1"
ACQUISITION_STATES = ("ACQUIRING", "LOCALIZED", "VERIFY_FAILED", "FAILED")
DEFAULT_MAX_ACQUIRE_BYTES = 2 * 1024 ** 3
MAX_ACQUIRE_FILES = 5000
_HEX40 = re.compile(r"[0-9a-f]{40}\Z")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS asset_acquisitions(
  project_id TEXT NOT NULL, acquisition_id TEXT NOT NULL, kind TEXT NOT NULL,
  preview_digest TEXT NOT NULL, request_key TEXT NOT NULL, payload_digest TEXT NOT NULL,
  state TEXT NOT NULL, commit_sha TEXT, record_json TEXT NOT NULL,
  created_at REAL NOT NULL, updated_at REAL NOT NULL,
  PRIMARY KEY(project_id, acquisition_id));
CREATE UNIQUE INDEX IF NOT EXISTS asset_acquisitions_request
  ON asset_acquisitions(project_id, request_key);
CREATE INDEX IF NOT EXISTS asset_acquisitions_preview
  ON asset_acquisitions(project_id, preview_digest);
CREATE TABLE IF NOT EXISTS asset_acquisition_requests(
  project_id TEXT NOT NULL, request_key TEXT NOT NULL, payload_digest TEXT NOT NULL,
  acquisition_id TEXT NOT NULL, PRIMARY KEY(project_id, request_key));
"""


class AcquisitionBlocked(ValueError):
    """Acquisition refused before any transfer (confirmation, budget, unresolved revision)."""

    def __init__(self, code, message):
        self.code = str(code)
        super().__init__(message)


class AcquisitionConflict(ValueError):
    """Idempotency conflict: the same request_key was used for a different acquisition."""


class AssetSources:
    """Server-owned switches for remote asset handling. Never populated from HTTP bodies.

    ``offline`` disables metadata and acquisition entirely (used by offline test harnesses).
    """

    def __init__(self, *, hf_metadata=True, github_metadata=True, acquire=True,
                 max_acquire_bytes=DEFAULT_MAX_ACQUIRE_BYTES, offline=False):
        if offline:
            hf_metadata = github_metadata = acquire = False
        for name, value in (("hf_metadata", hf_metadata), ("github_metadata", github_metadata), ("acquire", acquire)):
            require(type(value) is bool, name + " must be bool")
        require(type(max_acquire_bytes) is int and max_acquire_bytes > 0, "max_acquire_bytes must be a positive integer")
        self.hf_metadata = hf_metadata
        self.github_metadata = github_metadata
        self.acquire = acquire
        self.max_acquire_bytes = max_acquire_bytes
        self.offline = bool(offline)

    @classmethod
    def from_value(cls, value=None):
        if value is None:
            return cls()
        if isinstance(value, AssetSources):
            return value
        require(isinstance(value, dict), "asset_sources must be an AssetSources or a mapping")
        offline = value.get("offline")
        if offline is None and isinstance(value.get("mode"), str):
            offline = value["mode"].strip().lower() == "offline"
        return cls(hf_metadata=value.get("hf_metadata", True), github_metadata=value.get("github_metadata", True),
                   acquire=value.get("acquire", True), max_acquire_bytes=value.get("max_acquire_bytes",
                                                                                  DEFAULT_MAX_ACQUIRE_BYTES),
                   offline=bool(offline))

    def to_dict(self):
        return {"hf_metadata": self.hf_metadata, "github_metadata": self.github_metadata, "acquire": self.acquire,
                "max_acquire_bytes": self.max_acquire_bytes, "offline": self.offline}


def verify_snapshot(snapshot_dir, expected_files, *, link_root=None):
    """Compare local bytes with the pinned remote manifest. Returns a verification report.

    ``link_root`` is the directory Hub-style symlinks may point into (the repository
    folder that owns ``blobs/``); it defaults to the snapshot directory itself.
    """
    problems = []
    checked = 0
    snapshot_dir = Path(snapshot_dir)
    link_root = Path(link_root or snapshot_dir).resolve()
    for entry in expected_files or []:
        rel = entry.get("path")
        if not safe_repo_rel(rel):
            continue
        checked += 1
        path = snapshot_dir / rel
        try:
            is_link = path.is_symlink()
            target = path.resolve(strict=True)
        except OSError:
            problems.append({"path": rel, "reason": "MISSING"})
            continue
        if not target.is_file():
            problems.append({"path": rel, "reason": "NOT_A_FILE"})
            continue
        size = target.stat().st_size
        want_bytes = entry.get("bytes")
        if type(want_bytes) is int and want_bytes >= 0 and size != want_bytes:
            problems.append({"path": rel, "reason": "SIZE_MISMATCH", "expected": want_bytes, "actual": size})
            continue
        want_sha = entry.get("sha256")
        if isinstance(want_sha, str) and len(want_sha) == 64:
            # LFS object: the sha256 of the content is authoritative. (The git blob id of an
            # LFS entry describes the pointer file, never the content, so it is not checked.)
            actual = sha256_file(target)
            if actual.lower() != want_sha.lower():
                problems.append({"path": rel, "reason": "SHA256_MISMATCH", "expected": want_sha, "actual": actual})
                continue
        else:
            want_blob = entry.get("blob_sha1")
            if isinstance(want_blob, str) and len(want_blob) == 40:
                actual = git_blob_sha1_file(target)
                if actual.lower() != want_blob.lower():
                    problems.append({"path": rel, "reason": "BLOB_ID_MISMATCH", "expected": want_blob, "actual": actual})
        if is_link and not target.is_relative_to(link_root):
            problems.append({"path": rel, "reason": "LINK_ESCAPES_SNAPSHOT"})
    return {"verified": not problems, "checked_files": checked, "problems": problems}


class AssetAcquirer:
    """Durable acquisition records plus the background worker that performs the transfer."""

    def __init__(self, root, *, cache_root, sources=None, hf_fetcher=None, github_fetcher=None):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "acquisitions.sqlite3"
        self.cache_root = Path(cache_root).expanduser().resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.sources = sources if sources is not None else AssetSources()
        self._hf_fetcher = hf_fetcher
        self._github_fetcher = github_fetcher
        self._lock = threading.RLock()
        self._workers = {}
        with self._connect() as db:
            db.executescript(_SCHEMA)

    # -- construction helpers ---------------------------------------------------
    @classmethod
    def for_service(cls, root, cache_root, *, sources=None, hf_fetcher=None, github_fetcher=None):
        return cls(root, cache_root=cache_root, sources=sources, hf_fetcher=hf_fetcher, github_fetcher=github_fetcher)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # -- public API -------------------------------------------------------------
    def acquire(self, *, project_id, kind, preview, confirm, request_key, re_preview):
        """Start (or replay) the acquisition of a persisted metadata preview.

        ``preview`` is the registry preview object/dict (record + ``context``) already
        loaded and project-checked by the caller. ``re_preview()`` re-runs the registry
        preview after the bytes are local and returns the new preview dict.
        """
        require(self.sources.acquire, "asset acquisition is disabled by server configuration")
        require(confirm is True, "explicit confirmation required before acquiring a remote asset")
        require(isinstance(request_key, str) and 0 < len(request_key.strip()) <= 200, "request_key required")
        require(kind in ("model", "dataset"), "kind must be model or dataset")
        rec = preview if isinstance(preview, dict) else dict(preview.to_dict() if hasattr(preview, "to_dict") else preview)
        ctx = (preview.context if hasattr(preview, "context") else None) or {}
        source = dict(rec.get("source") or {})
        require(source.get("kind") in ("huggingface", "github"), "only remote Hugging Face or GitHub sources can be acquired")
        require(rec.get("project_id") == project_id, "preview belongs to a different project")
        if rec.get("usable") is True and rec.get("state") == "PREVIEW_READY":
            raise AcquisitionBlocked("ALREADY_LOCAL", "asset bytes are already local; register the preview directly")
        commit = rec.get("commit")
        if not (isinstance(commit, str) and _HEX40.fullmatch(commit)):
            raise AcquisitionBlocked("REVISION_UNRESOLVED",
                                     "remote metadata did not resolve an exact revision; re-run the preview when the source is reachable")
        expected = [e for e in (ctx.get("expected_remote_files") or []) if safe_repo_rel(e.get("path"))]
        listed = [f for f in (rec.get("files") or []) if safe_repo_rel(f.get("path"))
                  and not str(f.get("path", "")).endswith((".incomplete", ".partial"))]
        # What to fetch comes from the pinned remote manifest. Local leftovers of an
        # interrupted transfer (.incomplete) are never mistaken for remote paths.
        paths = sorted({e["path"] for e in expected}) or sorted({f["path"] for f in listed})
        if len(paths) > MAX_ACQUIRE_FILES:
            raise AcquisitionBlocked("TOO_MANY_FILES", "source lists more than " + str(MAX_ACQUIRE_FILES) + " files; narrow the selection")
        expected_by_path = {e["path"]: e for e in expected}
        manifest = [{**{k: v for k, v in expected_by_path.get(p, {}).items() if k != "role"}, "path": p} for p in paths]
        total = rec.get("total_bytes")
        if type(total) is not int or total < 0:
            total = sum(f.get("bytes") or 0 for f in rec.get("files") or [])
        if total > self.sources.max_acquire_bytes:
            raise AcquisitionBlocked(
                "BUDGET_EXCEEDED",
                "source is " + str(total) + " bytes; the server acquisition budget is " + str(self.sources.max_acquire_bytes)
                + " bytes. Raise max_acquire_bytes in server configuration to acquire it.")
        payload = {"scope": ACQUISITION_SCHEMA, "project_id": project_id, "kind": kind, "preview_digest": rec["preview_digest"],
                   "source": source, "commit": commit, "paths": paths, "total_bytes": total,
                   "release": (rec.get("remote") or {}).get("release")}
        payload_digest = digest(payload)
        with self._lock:
            with self._connect() as db:
                row = db.execute("SELECT acquisition_id, payload_digest FROM asset_acquisition_requests"
                                 " WHERE project_id=? AND request_key=?", (project_id, request_key)).fetchone()
                if row is not None:
                    if row["payload_digest"] != payload_digest:
                        raise AcquisitionConflict("request_key already used for a different acquisition")
                    return self._record(project_id, row["acquisition_id"])
                active = db.execute("SELECT acquisition_id, record_json FROM asset_acquisitions WHERE project_id=? AND commit_sha=?"
                                    " AND state='ACQUIRING' ORDER BY created_at DESC", (project_id, commit)).fetchall()
                for cand in active:
                    other = json.loads(cand["record_json"])
                    if other.get("source") == source and other.get("kind") == kind:
                        db.execute("INSERT OR IGNORE INTO asset_acquisition_requests(project_id,request_key,payload_digest,acquisition_id)"
                                   " VALUES(?,?,?,?)", (project_id, request_key, payload_digest, cand["acquisition_id"]))
                        return self._record(project_id, cand["acquisition_id"])
                acquisition_id = uuid.uuid4().hex
                now = time.time()
                record = {
                    "schema": ACQUISITION_SCHEMA, "acquisition_id": acquisition_id, "project_id": project_id, "kind": kind,
                    "preview_digest": rec["preview_digest"], "request_key": request_key, "payload_digest": payload_digest,
                    "source": source, "commit": commit, "paths": paths, "file_count": len(paths), "total_bytes": total,
                    "state": "ACQUIRING", "progress": {"files_done": 0, "bytes_transferred": 0},
                    "manifest": manifest, "remote": rec.get("remote") or {},
                    "error": None, "integrity": None, "result_preview_digest": None, "result_state": None,
                    "result_usable": None, "result_blockers": None, "snapshot_path": None, "cache_hit": False,
                    "created_at": now, "updated_at": now, "training_authorized": False, "runnable": False,
                }
                db.execute("INSERT INTO asset_acquisitions(project_id,acquisition_id,kind,preview_digest,request_key,payload_digest,"
                           "state,commit_sha,record_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                           (project_id, acquisition_id, kind, rec["preview_digest"], request_key, payload_digest,
                            "ACQUIRING", commit, _json(record), now, now))
                db.execute("INSERT INTO asset_acquisition_requests(project_id,request_key,payload_digest,acquisition_id) VALUES(?,?,?,?)",
                           (project_id, request_key, payload_digest, acquisition_id))
            thread = threading.Thread(target=self._worker, args=(project_id, acquisition_id, record, kind, re_preview),
                                      name="asset-acquire-" + acquisition_id[:8], daemon=True)
            self._workers[acquisition_id] = thread
            thread.start()
            return self._record(project_id, acquisition_id)

    def get(self, project_id, acquisition_id):
        return self._record(project_id, acquisition_id)

    def list(self, project_id, *, limit=50):
        require(project_id is None or isinstance(project_id, str), "project_id must be a string or None")
        with self._connect() as db:
            if project_id is None:
                rows = db.execute("SELECT record_json FROM asset_acquisitions ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            else:
                rows = db.execute("SELECT record_json FROM asset_acquisitions WHERE project_id=? ORDER BY created_at DESC LIMIT ?",
                                  (project_id, limit)).fetchall()
        return [self._with_local_state(json.loads(r["record_json"])) for r in rows]

    def wait(self, project_id, acquisition_id, *, timeout=120.0, interval=0.05):
        """Block until the acquisition leaves ACQUIRING (tests and synchronous callers)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            rec = self._record(project_id, acquisition_id)
            if rec["state"] != "ACQUIRING":
                return rec
            time.sleep(interval)
        raise TimeoutError("acquisition still running after " + str(timeout) + "s")

    # -- internals ------------------------------------------------------------------
    def _record(self, project_id, acquisition_id):
        with self._connect() as db:
            row = db.execute("SELECT record_json FROM asset_acquisitions WHERE project_id=? AND acquisition_id=?",
                             (project_id, acquisition_id)).fetchone()
        if row is None:
            raise KeyError("acquisition not found")
        return self._with_local_state(json.loads(row["record_json"]))

    def _with_local_state(self, rec):
        snap = rec.get("snapshot_path")
        if snap is None:
            rec["local_state"] = None
            return rec
        folder = Path(snap)
        present = folder.is_dir() and any(folder.iterdir()) if folder.is_dir() else False
        if rec.get("state") in ("LOCALIZED", "VERIFY_FAILED") or rec.get("integrity"):
            if not present:
                rec["local_state"] = "LOCAL_MISSING"
            else:
                missing = [p for p in rec.get("paths") or [] if not (folder / p).exists()]
                rec["local_state"] = "LOCAL_PARTIAL" if missing else "LOCAL_PRESENT"
                if missing:
                    rec["missing_paths"] = missing[:50]
        else:
            rec["local_state"] = "LOCAL_PRESENT" if present else None
        return rec

    def _update(self, project_id, acquisition_id, **fields):
        with self._lock:
            with self._connect() as db:
                row = db.execute("SELECT record_json FROM asset_acquisitions WHERE project_id=? AND acquisition_id=?",
                                 (project_id, acquisition_id)).fetchone()
                if row is None:
                    return
                rec = json.loads(row["record_json"])
                rec.update(fields)
                rec["updated_at"] = time.time()
                db.execute("UPDATE asset_acquisitions SET state=?, record_json=?, updated_at=? WHERE project_id=? AND acquisition_id=?",
                           (rec["state"], _json(rec), rec["updated_at"], project_id, acquisition_id))

    def _worker(self, project_id, acquisition_id, rec, kind, re_preview):
        # ``rec`` is the persisted acquisition record (source, commit, paths, manifest, remote).
        source = dict(rec.get("source") or {})
        commit = rec["commit"]
        try:
            remote = rec.get("remote") or {}
            release = remote.get("release")
            progress = {}

            def report(done, transferred):
                progress.update({"files_done": done, "bytes_transferred": transferred})
                self._update(project_id, acquisition_id, progress=dict(progress))

            if source["kind"] == "huggingface":
                fetcher = self._hf_fetcher
                if fetcher is None:
                    fetcher = HfSnapshotFetcher(max_bytes=self.sources.max_acquire_bytes)
                result = fetcher(asset_type=kind, locator=source["locator"], commit=commit, cache_root=self.cache_root,
                                 paths=rec["paths"], expected=rec["manifest"], progress=report)
                folder = self.cache_root / hf_cache_folder(kind, source["locator"])
            else:
                fetcher = self._github_fetcher
                if fetcher is None:
                    fetcher = GithubFetcher(max_bytes=self.sources.max_acquire_bytes)
                result = fetcher(locator=source["locator"], commit=commit, cache_root=self.cache_root,
                                 paths=None if release else rec["paths"], release=release, expected=rec["manifest"])
                folder = self.cache_root / github_cache_folder(source["locator"])
            expected = rec["manifest"]
            snapshot = Path(result["snapshot_path"]).resolve()
            # Leftovers of an interrupted earlier transfer never become part of the asset.
            for rel in rec["paths"]:
                for stale in (snapshot / (rel + ".incomplete"), snapshot / (rel + ".partial")):
                    try:
                        stale.unlink()
                    except OSError:
                        pass
            # Persist the pinned manifest beside the cache so later previews can verify
            # these bytes without the remote being reachable.
            marker_dir = folder / "xmodel-expected"
            marker_dir.mkdir(parents=True, exist_ok=True)
            _atomic_json(marker_dir / (commit + (".release" if release else "") + ".json"),
                         {"schema": ACQUISITION_SCHEMA, "commit": commit, "kind": kind, "source": source,
                          "files": expected, "acquisition_id": acquisition_id})
            integrity = verify_snapshot(snapshot, expected, link_root=self.cache_root)
            if not integrity["verified"] and source["kind"] == "huggingface":
                # One repair pass: re-fetch exactly the mismatching files, then verify again.
                bad = [p["path"] for p in integrity["problems"]]
                self._update(project_id, acquisition_id, progress={"files_done": len(rec["paths"]) - len(bad),
                                                                   "bytes_transferred": result["bytes_transferred"], "repairing": bad})
                repaired = self._repair_hf(kind, source["locator"], commit, bad)
                integrity = verify_snapshot(snapshot, expected, link_root=self.cache_root)
                integrity["repaired_files"] = repaired
            self._update(project_id, acquisition_id, progress={"files_done": len(rec["paths"]),
                                                               "bytes_transferred": result["bytes_transferred"]})
            if not integrity["verified"]:
                self._update(project_id, acquisition_id, state="VERIFY_FAILED", integrity=integrity,
                             snapshot_path=str(snapshot), error={"code": "INTEGRITY_MISMATCH",
                                                                 "message": "fetched bytes do not match the pinned remote manifest"})
                return
            base = {"state": "LOCALIZED", "integrity": integrity, "snapshot_path": str(snapshot),
                    "bytes_transferred": result["bytes_transferred"]}
            try:
                new_preview = re_preview()
            except Exception as exc:  # the bytes are local; the registry verdict is separate
                self._update(project_id, acquisition_id, **base, result_state="PREVIEW_ERROR",
                             result_blockers=[type(exc).__name__ + ": " + str(exc)[:200]])
                return
            self._update(project_id, acquisition_id, **base,
                         result_preview_digest=new_preview.get("preview_digest"),
                         result_state=new_preview.get("state"), result_usable=new_preview.get("usable"),
                         result_blockers=list(new_preview.get("errors") or []))
        except RemoteSourceError as exc:
            self._update(project_id, acquisition_id, state="FAILED",
                         error={"code": exc.code, "message": str(exc)[:300], "http_status": exc.http_status})
        except Exception as exc:
            self._update(project_id, acquisition_id, state="FAILED",
                         error={"code": "TRANSFER_FAILED", "message": (type(exc).__name__ + ": " + str(exc))[:300]})
        finally:
            self._workers.pop(acquisition_id, None)

    def _repair_hf(self, kind, locator, commit, paths):
        from huggingface_hub import hf_hub_download
        repaired = []
        for rel in paths:
            if not safe_repo_rel(rel):
                continue
            try:
                hf_hub_download(locator, rel, repo_type=kind, revision=commit, cache_dir=str(self.cache_root),
                                force_download=True, etag_timeout=15)
                repaired.append(rel)
            except Exception:
                continue
        return repaired


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _atomic_json(path, obj):
    partial = path.with_name(path.name + ".partial")
    partial.write_text(_json(obj), encoding="utf-8")
    partial.replace(path)


def acquisition_states():
    return ACQUISITION_STATES
