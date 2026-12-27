"""Local/cached model registry and R6 02A model import.

Metadata is not weight qualification. Import pipeline (SourceSpec -> Preview ->
ModelRevision, or clue-only for GitHub code repos) hashes and verifies local or
already-cached files, binds preview_digest to the locked commit and manifest,
validates in isolated staging and only then records immutable project revisions.
It never downloads weights, executes remote code or trains.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import struct
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime, timezone
from typing import Callable

from ...contracts import ContractError, canonical, digest, loads, require, read_json
from ...contracts.studio import RevisionRef
from ...data.sources import SourceSpec, normalize_source
from .._legacy_metadata import inspect_local

MAX_HEADER = 16 * 1024 * 1024
MAX_ENTRIES = 300
MODEL_SUFFIXES = {".safetensors", ".gguf", ".bin"}
REVISION = re.compile(r"[0-9a-f]{40}\Z")


def _inside(path: Path, root: Path) -> Path:
    resolved = path.resolve(strict=True)
    require(resolved.is_relative_to(root), "asset escapes selected root")
    return resolved


def _read_exact(stream, n):
    data = stream.read(n)
    require(len(data) == n, "truncated metadata")
    return data


def _safetensors(path: Path):
    with path.open("rb") as stream:
        n = struct.unpack("<Q", _read_exact(stream, 8))[0]
        require(0 < n <= MAX_HEADER and n <= path.stat().st_size - 8, "invalid safetensors header size")
        header = json.loads(_read_exact(stream, n))
    require(isinstance(header, dict), "invalid safetensors header")
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    require(all(isinstance(v, dict) and isinstance(v.get("dtype"), str) and
                isinstance(v.get("shape"), list) and isinstance(v.get("data_offsets"), list)
                for v in tensors.values()), "invalid tensor metadata")
    return {"format": "safetensors", "tensor_count": len(tensors),
            "dtypes": sorted({v["dtype"] for v in tensors.values()}),
            "header_bytes": n, "header_digest": digest(header),
            "scope": "HEADER_ONLY"}


def _gguf(path: Path):
    # Bounded version/count preflight; full native tensor/architecture probe belongs to M02.
    with path.open("rb") as stream:
        magic, version, tensors, kv = struct.unpack("<4sIQQ", _read_exact(stream, 24))
    require(magic == b"GGUF" and version in (2, 3), "unsupported GGUF header")
    require(tensors <= 10_000_000 and kv <= 1_000_000, "invalid GGUF counts")
    return {"format": "gguf", "version": version, "tensor_count": tensors,
            "metadata_count": kv, "scope": "HEADER_ONLY"}


def _candidate(path: Path):
    return (path / "config.json").is_file() or any(
        p.suffix in MODEL_SUFFIXES and p.is_file() for p in path.iterdir())


def _inspect(path: Path, root: Path, revision=None, model_id=None):
    path = _inside(path, root)
    require(path.is_dir(), "model directory required")
    entries = sorted(path.iterdir())
    require(len(entries) <= 4096, "model directory entry limit")
    # Validate targets before the legacy reader follows any supported config/shard link.
    for p in entries:
        if p.name in {"config.json", "model.safetensors.index.json"} or p.suffix in MODEL_SUFFIXES:
            target = _inside(p, root)
            require(target.is_file(), "model asset is not a regular file")
            if p.suffix == ".json":
                require(target.stat().st_size <= MAX_HEADER, "config/index too large")
    legacy = inspect_local(path)
    config = read_json(path / "config.json") if (path / "config.json").is_file() else {}
    headers, issues = [], []
    for p in entries:
        if p.suffix not in MODEL_SUFFIXES:
            continue
        try:
            if p.suffix == ".safetensors":
                meta = _safetensors(p)
            elif p.suffix == ".gguf":
                meta = _gguf(p)
            else:
                meta = {"format": "bin", "scope": "SIZE_ONLY"}
            headers.append(dict(meta, name=p.name, bytes=p.stat().st_size))
        except (OSError, ValueError, struct.error, UnicodeError) as e:
            issues.append({"name": p.name, "reason": str(e)})
    identity = {"model_id": model_id or path.name, "revision": revision,
                "metadata_digest": legacy["metadata_digest"], "config_digest": digest(config), "headers": headers}
    source = "HF_CACHE" if revision is not None else "LOCAL"
    dates = {"release_date": None, "release_date_source": None,
             "revision_published_at": None, "hub_created_at": None, "hub_updated_at": None}
    return dict(legacy, model_id=identity["model_id"], revision=revision,
                registry_digest=digest(identity), config_digest=identity["config_digest"], headers=headers, inspection_issues=issues,
                source=source, availability="LOCAL_UNVERIFIED", dates=dates,
                retrieved_at=datetime.now(timezone.utc).isoformat(),
                identity_kind="METADATA_ONLY", identity_verified=False,
                runnable=False, acquisition_policy="NEVER",
                capability="INCOMPATIBLE_METADATA" if issues else legacy["capability"])


def register_local(path: str | Path):
    """Explicit local directory, with no download and no weight content hash."""
    root = Path(path).expanduser().resolve(strict=True)
    return _inspect(root, root)


def discover_local(root: str | Path):
    """Inspect selected directory and immediate children; return errors per candidate."""
    root = Path(root).expanduser().resolve(strict=True)
    require(root.is_dir(), "scan root must be directory")
    entries = sorted(p for p in root.iterdir() if not p.name.startswith("."))
    require(len(entries) <= MAX_ENTRIES, "scan limit exceeded")
    records, errors = [], []
    for p in [root] + [p for p in entries if p.is_dir() and not p.is_symlink()]:
        try:
            if _candidate(p):
                records.append(_inspect(p, root))
        except (OSError, ValueError) as e:
            errors.append({"path": str(p), "reason": str(e)})
    return {"records": records, "errors": errors, "acquisition_policy": "NEVER"}


def discover_hf_cache(root: str | Path):
    """Inspect existing HF cache snapshots, allowing blob links only inside that cache."""
    root = Path(root).expanduser().resolve(strict=True)
    require(root.is_dir(), "cache root must be directory")
    repos = sorted(p for p in root.glob("models--*") if p.is_dir() and not p.is_symlink())
    require(len(repos) <= MAX_ENTRIES, "cache repository limit")
    records, errors = [], []
    for repo in repos:
        snapshots = repo / "snapshots"
        if not snapshots.is_dir() or snapshots.is_symlink():
            continue
        paths = sorted(snapshots.iterdir())
        require(len(paths) <= MAX_ENTRIES, "snapshot limit")
        model_id = repo.name.removeprefix("models--").replace("--", "/")
        for path in paths:
            if not REVISION.fullmatch(path.name) or path.is_symlink() or not path.is_dir():
                continue
            try:
                if _candidate(path):
                    records.append(_inspect(path, repo.resolve(), path.name, model_id))
            except (OSError, ValueError) as e:
                errors.append({"path": str(path), "reason": str(e)})
    return {"records": records, "errors": errors, "acquisition_policy": "NEVER"}


def hub_metadata(model_id: str, *, revision: str | None = None,
                 provider: Callable | None = None):
    """Explicit metadata lookup only; no snapshot_download, tokenizer or weight calls."""
    require(isinstance(model_id, str) and re.fullmatch(r"[\w.-]+/[\w.-]+", model_id)
            is not None, "expected namespace/model")
    if provider is None:
        try:
            from huggingface_hub import HfApi
        except ImportError:
            return {"model_id": model_id, "state": "UNAVAILABLE", "reason": "huggingface_hub not installed",
                    "runnable": False, "acquisition_policy": "NEVER"}
        provider = HfApi().model_info
    try:
        info = provider(model_id, revision=revision, files_metadata=False)
    except Exception as exc:
        # A failed metadata lookup is a structured unavailable result, not a download fallback.
        return {"model_id": model_id, "source": "HF_METADATA", "state": "UNAVAILABLE",
                "reason": type(exc).__name__, "identity_verified": False,
                "runnable": False, "acquisition_policy": "NEVER"}

    def date_field(name):
        value = getattr(info, name, None)
        return value.isoformat() if isinstance(value, datetime) else value if isinstance(value, str) else None

    card = getattr(info, "card_data", None)
    license_name = getattr(card, "license", None) if card is not None else None
    fields = {"model_id": model_id, "revision": getattr(info, "sha", None),
              "pipeline_tag": getattr(info, "pipeline_tag", None),
              "library_name": getattr(info, "library_name", None),
              "source": "HF_METADATA", "availability": "REMOTE_METADATA_ONLY",
              "license": license_name if isinstance(license_name, str) else None,
              "dates": {"release_date": None, "release_date_source": None,
                        "revision_published_at": None, "hub_created_at": date_field("created_at"),
                        "hub_updated_at": date_field("last_modified")}}
    return dict(fields, registry_digest=digest(fields), state="METADATA_ONLY",
                retrieved_at=datetime.now(timezone.utc).isoformat(),
                identity_verified=False, runnable=False, acquisition_policy="NEVER")


# ---------------------------------------------------------------------------
# R6 02A model import: SourceSpec -> Preview -> ModelRevision (or code clue).
# ---------------------------------------------------------------------------

MODEL_IMPORT_VERSION = "model-import-v1"
PREVIEW_SCHEMA = "xmodel-ext-model-preview-v1"
REVISION_SCHEMA = "xmodel-ext-model-revision-v1"
CLUE_SCHEMA = "xmodel-ext-model-clue-v1"
ARTIFACT_KINDS = frozenset({"BASE_WEIGHTS", "ADAPTER", "MERGED", "QUANTIZED", "PRUNED", "CHECKPOINT"})
MODEL_ENTITY_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
HEX40 = re.compile(r"[0-9a-fA-F]{40}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_PREVIEW_NON_DIGEST_KEYS = frozenset({"preview_digest", "path"})


class ModelImportError(ContractError):
    """Import refused as a usable model (no weights, missing shards, broken transfer...)."""

    def __init__(self, message, *, reasons=None):
        super().__init__(message)
        self.reasons = list(reasons or [])


class ModelImportConflict(ContractError):
    """Stale preview_digest, moved commit/ref, selection drift or request_key conflict."""


def _json_copy(value):
    return loads(canonical(value).decode())


def _field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _clean_license_value(value):
    if isinstance(value, str):
        v = value.strip()
        return v or None
    if isinstance(value, list):
        vals = sorted({x.strip() for x in value if isinstance(x, str) and x.strip()})
        if not vals:
            return None
        return vals[0] if len(vals) == 1 else " OR ".join(vals)
    return None


def _canonical_selection(selection):
    if selection is None:
        return {}
    require(type(selection) is dict and set(selection) <= {"files"}, "unsupported selection fields")
    out = {}
    if "files" in selection:
        raw = selection["files"]
        require(type(raw) is list and all(isinstance(x, str) for x in raw),
                "selection.files must be a list of strings")
        cleaned = set()
        for item in raw:
            require(bool(item) and "\\" not in item and not item.startswith("/")
                    and all(p not in ("", ".", "..") for p in item.split("/")),
                    "unsafe selection file path")
            cleaned.add(item)
        out["files"] = sorted(cleaned)
    return out


def _check_project_id(project_id):
    require(isinstance(project_id, str) and 0 < len(project_id.strip()) <= 128
            and project_id == project_id.strip() and "/" not in project_id
            and "\\" not in project_id and project_id not in (".", ".."), "invalid project_id")
    return project_id


def _model_uid(hint, spec):
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", hint or "").strip("-_")
    if not slug:
        slug = "model"
    if not slug[0].isalpha():
        slug = "m-" + slug
    suffix = digest({"kind": spec.kind, "locator": spec.locator})[:12]
    return f"{slug[:50]}-{suffix}"


def _hf_repo_folder(locator):
    return "models--" + locator.replace("/", "--")


def _role_for_name(rel):
    from ..inspector import _import_file_role
    return _import_file_role(rel)


def _safe_repo_rel(name):
    return (isinstance(name, str) and bool(name) and "\\" not in name and not name.startswith("/")
            and all(p not in ("", ".", "..") for p in name.split("/")))


def _parse_siblings(info):
    raw = _field(info, "siblings")
    files = []
    if isinstance(raw, list):
        for s in raw[:20000]:
            name = _field(s, "rfilename") or _field(s, "filename") or _field(s, "path")
            if not _safe_repo_rel(name):
                continue
            lfs = _field(s, "lfs")
            size = _field(s, "size")
            if type(size) is not int or size < 0:
                size = _field(lfs, "size")
            if type(size) is not int or size < 0:
                size = None
            # Hub JSON names the LFS digest "oid"; the huggingface_hub BlobLfsInfo object
            # names it "sha256". Read both or real weight files silently lose verification.
            oid = _field(lfs, "oid") or _field(lfs, "sha256")
            sha = oid.lower() if isinstance(oid, str) and HEX64.fullmatch(oid.lower()) else None
            # Non-LFS files carry a git blob id; it is what verifies a small broken transfer.
            blob = _field(s, "blob_id") or _field(s, "blobId")
            blob = blob.lower() if isinstance(blob, str) and HEX40.fullmatch(blob.lower()) else None
            files.append({"path": name, "bytes": size, "sha256": sha, "blob_sha1": blob,
                          "role": _role_for_name(name)})
        files.sort(key=lambda x: x["path"])
    return files


def _remote_status(meta, provider="huggingface"):
    """Provider outcome for the preview body: what was asked, what answered, what it means."""
    if meta is None:
        return {"provider": None, "reachable": None, "http_status": None, "restricted": None,
                "error": "PROVIDER_NOT_CONFIGURED", "reason": "METADATA_PROVIDER_NOT_CONFIGURED"}
    error = meta.get("error")
    return {"provider": provider, "reachable": error is None, "http_status": meta.get("http_status"),
            "restricted": bool(meta.get("restricted")), "error": error,
            "reason": meta.get("reason") or (None if error is None else "REMOTE_METADATA_UNAVAILABLE")}


_REMOTE_ERROR_CODES = {404: "REMOTE_NOT_FOUND", 401: "REMOTE_NOT_FOUND_OR_PRIVATE", 403: "REMOTE_RESTRICTED"}


def _remote_error_code(meta):
    if meta is None or meta.get("error") is None:
        return None
    reason = meta.get("reason")
    if reason in ("REMOTE_NOT_FOUND", "REMOTE_RESTRICTED"):
        return reason
    status = meta.get("http_status")
    return _REMOTE_ERROR_CODES.get(status, "REMOTE_UNAVAILABLE")


def _query_github_meta(provider, locator, revision):
    """GitHub repository/release metadata for a model preview (read-only, bounded)."""
    from ...data.hub import query_github_meta
    meta = query_github_meta(provider, locator, revision)
    if meta is None:
        return None
    for f in meta["files"]:
        f["role"] = _role_for_name(f["path"])
    return meta


def _github_next_actions(spec):
    base = "https://github.com/" + spec.locator
    return [
        "如果权重发布在 GitHub Release，请打开 " + base + "/releases 页面，把 Release 地址（" + base
        + "/releases/tag/<标签>）作为来源重新预览，确认后获取其附件。",
        "如果仓库目录里已有权重文件，用本地路径导入该目录（登记为本地模型）。",
        "否则请到 Hugging Face 找到对应模型仓库，用 HF ID 或链接导入。",
        "可以把当前仓库登记为代码线索，仅保留来源引用，不作为可训练模型。",
    ]


def _github_missing(weight_files, files):
    """What a GitHub source lacks to be a usable model, so the preview can say it plainly."""
    names = {f["path"].rsplit("/", 1)[-1].lower() for f in files}
    missing = []
    if not weight_files:
        missing.append("model_weights")
    if not any(n in ("config.json", "configuration.json") for n in names):
        missing.append("model_config")
    if not any(n.startswith(("tokenizer", "vocab", "merges", "spiece")) for n in names):
        missing.append("tokenizer_files")
    return missing


def _acquisition_options(state, usable, commit, files, total_bytes, budget, expected_files=None):
    from ...data.hub import acquisition_options
    return acquisition_options(state, usable, commit, files, total_bytes, budget, expected_files)


def _query_hf_metadata(provider, model_id, revision):
    """Explicit metadata callable only; returns metadata dict or unavailable info."""
    if provider is None or not callable(provider):
        return None
    try:
        try:
            info = provider(model_id, revision=revision, files_metadata=True)
        except TypeError:
            info = provider(model_id, revision=revision)
    except Exception as exc:
        from ...data.hub import RemoteSourceError
        if isinstance(exc, RemoteSourceError):
            return {"error": exc.code, "commit": None, "license": None, "files": [], "restricted": False,
                    "http_status": exc.http_status, "reason": exc.code}
        return {"error": type(exc).__name__, "commit": None, "license": None, "files": [], "restricted": False,
                "http_status": getattr(exc, "status_code", None), "reason": None}
    sha = _field(info, "sha")
    commit = sha.lower() if isinstance(sha, str) and HEX40.fullmatch(sha) else None
    card = _field(info, "card_data") or _field(info, "cardData")
    lic = _clean_license_value(_field(card, "license") if card is not None else None)
    tags = _field(info, "tags")
    if lic is None and isinstance(tags, list):
        tag_lics = [t[8:] for t in tags if isinstance(t, str) and t.startswith("license:")]
        lic = _clean_license_value(tag_lics)
    files = _parse_siblings(info)
    access_restricted = bool(_field(info, "gated")) or bool(_field(info, "private"))
    return {"commit": commit, "license": lic, "files": files, "restricted": access_restricted,
            "error": None}


def _read_cache_ref(repo_root, ref_name):
    if not ref_name or not isinstance(ref_name, str):
        return None
    refs_root = (repo_root / "refs").resolve()
    try:
        p = (repo_root / "refs" / ref_name).resolve(strict=True)
    except OSError:
        return None
    if not p.is_relative_to(refs_root) or not p.is_file():
        return None
    try:
        value = p.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value.lower() if HEX40.fullmatch(value) else None


def _cache_snapshot_dirs(repo_root, commit=None):
    snaps_root = repo_root / "snapshots"
    if not snaps_root.is_dir() or snaps_root.is_symlink():
        return []
    out = []
    for p in sorted(snaps_root.iterdir()):
        if REVISION.fullmatch(p.name) and not p.is_symlink() and p.is_dir():
            if commit is None or p.name.lower() == commit.lower():
                out.append(p)
    return out


def _hf_snapshot_layout(local_dir):
    if local_dir.parent.name == "snapshots" and REVISION.fullmatch(local_dir.name):
        repo = local_dir.parent.parent
        if repo.name.startswith("models--") and not local_dir.is_symlink():
            return repo.resolve(), local_dir.name.lower()
    return None, None


@dataclass(frozen=True, slots=True)
class ModelImportPreview:
    """Immutable preview snapshot; preview_digest covers every field except volatile mount path."""
    snapshot: dict
    context: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self):
        require(type(self.snapshot) is dict and isinstance(self.snapshot.get("preview_digest"), str),
                "invalid model preview")
        body = {k: v for k, v in self.snapshot.items() if k not in _PREVIEW_NON_DIGEST_KEYS}
        require(digest(body) == self.snapshot["preview_digest"], "model preview digest mismatch")

    @property
    def preview_digest(self):
        return self.snapshot["preview_digest"]

    def to_dict(self):
        return _json_copy(self.snapshot)

    def __getitem__(self, key):
        return self.snapshot[key]

    def get(self, key, default=None):
        return self.snapshot.get(key, default)

    @classmethod
    def from_dict(cls, value, context=None):
        require(type(value) is dict, "preview dict required")
        return cls(_json_copy(value), dict(context or {}))

    def __contains__(self, key):
        return key in self.snapshot

    def keys(self):
        return self.snapshot.keys()

    def items(self):
        return self.snapshot.items()

    def values(self):
        return self.snapshot.values()


@dataclass(frozen=True, slots=True)
class ModelRevision:
    """Immutable project-scoped model revision; never grants runtime or training admission."""
    ref: RevisionRef
    snapshot: dict

    def __post_init__(self):
        require(isinstance(self.ref, RevisionRef) and self.ref.kind == "model", "model revision ref required")
        s = self.snapshot
        require(type(s) is dict and s.get("project_id") == self.ref.project_id
                and s.get("kind") == "model" and s.get("id") == self.ref.id
                and s.get("revision") == self.ref.revision and s.get("digest") == self.ref.digest,
                "model revision ref mismatch")
        body = {k: v for k, v in s.items() if k != "digest"}
        require(digest(body) == self.ref.digest, "model revision digest mismatch")

    @property
    def digest(self):
        return self.ref.digest

    def to_dict(self):
        return _json_copy(self.snapshot)

    def __getitem__(self, key):
        return self.snapshot[key]

    def get(self, key, default=None):
        return self.snapshot.get(key, default)

    def __contains__(self, key):
        return key in self.snapshot

    def keys(self):
        return self.snapshot.keys()

    def items(self):
        return self.snapshot.items()

    def values(self):
        return self.snapshot.values()


@dataclass(frozen=True, slots=True)
class ModelClue:
    """Source clue (e.g. GitHub code repository); never a usable model weight revision."""
    snapshot: dict

    def __post_init__(self):
        require(type(self.snapshot) is dict and isinstance(self.snapshot.get("clue_id"), str),
                "invalid model clue")
        body = {k: v for k, v in self.snapshot.items() if k != "clue_id"}
        require(digest(body) == self.snapshot["clue_id"], "model clue digest mismatch")

    def to_dict(self):
        return _json_copy(self.snapshot)

    def __getitem__(self, key):
        return self.snapshot[key]

    def get(self, key, default=None):
        return self.snapshot.get(key, default)

    def keys(self):
        return self.snapshot.keys()

    def items(self):
        return self.snapshot.items()

    def values(self):
        return self.snapshot.values()


def _revision_from_record(record):
    body = {k: v for k, v in record.items() if k != "digest"}
    ref = RevisionRef(record["project_id"], record["kind"], record["id"],
                      record["revision"], record["digest"])
    require(digest(body) == record["digest"], "stored model revision digest mismatch")
    return ModelRevision(ref, record)


_IMPORT_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_previews (
 project_id TEXT NOT NULL, preview_digest TEXT NOT NULL,
 record_json TEXT NOT NULL, context_json TEXT NOT NULL,
 PRIMARY KEY(project_id, preview_digest)
);
CREATE TABLE IF NOT EXISTS model_revisions (
 project_id TEXT NOT NULL, id TEXT NOT NULL, revision INTEGER NOT NULL,
 model_id TEXT NOT NULL, commit_sha TEXT, content_key TEXT NOT NULL,
 digest TEXT NOT NULL, record_json TEXT NOT NULL, created_at TEXT NOT NULL,
 PRIMARY KEY(project_id, id, revision), UNIQUE(project_id, id, digest),
 CHECK(revision>=1)
);
CREATE INDEX IF NOT EXISTS model_revision_order ON model_revisions(project_id, id, revision DESC);
CREATE INDEX IF NOT EXISTS model_content_identity ON model_revisions(project_id, id, content_key);
CREATE TABLE IF NOT EXISTS model_current (
 project_id TEXT NOT NULL, id TEXT NOT NULL, revision INTEGER NOT NULL,
 PRIMARY KEY(project_id, id),
 FOREIGN KEY(project_id, id, revision) REFERENCES model_revisions(project_id, id, revision)
);
CREATE TABLE IF NOT EXISTS model_clues (
 project_id TEXT NOT NULL, clue_id TEXT NOT NULL, repo TEXT NOT NULL, commit_sha TEXT,
 digest TEXT NOT NULL, record_json TEXT NOT NULL,
 PRIMARY KEY(project_id, clue_id)
);
CREATE TABLE IF NOT EXISTS model_requests (
 project_id TEXT NOT NULL, request_key TEXT NOT NULL, payload_digest TEXT NOT NULL,
 result_kind TEXT NOT NULL, record_json TEXT NOT NULL,
 PRIMARY KEY(project_id, request_key)
);
CREATE TRIGGER IF NOT EXISTS model_revisions_no_update BEFORE UPDATE ON model_revisions
BEGIN SELECT RAISE(ABORT,'model revisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS model_revisions_no_delete BEFORE DELETE ON model_revisions
BEGIN SELECT RAISE(ABORT,'model revisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS model_clues_no_update BEFORE UPDATE ON model_clues
BEGIN SELECT RAISE(ABORT,'model clues are immutable'); END;
CREATE TRIGGER IF NOT EXISTS model_clues_no_delete BEFORE DELETE ON model_clues
BEGIN SELECT RAISE(ABORT,'model clues are immutable'); END;
"""


def _empty_inspection_report(artifact_kind="BASE_WEIGHTS", license_name=None, errors=(), warnings=()):
    return {"files": [], "file_count": 0, "total_bytes": 0, "weight_files": [], "weight_bytes": 0,
            "formats": [], "shards": [], "shard_count": 0, "expected_shard_count": 0,
            "missing_shards": [], "missing_files": [], "index_status": "NOT_PRESENT",
            "has_config": False, "config_digest": None, "model_type": None, "architectures": [],
            "artifact_kind": artifact_kind, "license": license_name,
            "license_source": "CALLER_DECLARED" if license_name else None,
            "license_info": {"value": license_name,
                             "source": "CALLER_DECLARED" if license_name else None, "files": []},
            "header_summary": None, "errors": sorted(set(errors)), "warnings": sorted(set(warnings)),
            "selection": {}, "usable": False,
            "manifest_digest": digest({"files": [], "license": license_name, "artifact_kind": artifact_kind})}


class ModelImportRegistry:
    """Project-scoped append-only model revision and clue registry.

    Weights remain in approved local/cache storage; SQLite stores only logical
    file references, sizes, sha256 digests, roles and source provenance. Revision
    publication writes a private .staging-* dir, re-verifies source bytes/commit
    and atomically publishes its receipt alongside the DB transaction.
    """

    def __init__(self, root, *, approved_roots=(), cache_roots=(), remote_cache_roots=(), provider=None,
                 github_provider=None, max_acquire_bytes=None):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "model-imports.sqlite3"
        self.approved_roots = self._resolve_roots(approved_roots, must_exist=True)
        self.cache_roots = self._resolve_roots(cache_roots, must_exist=False)
        self.remote_cache_roots = self._resolve_roots(remote_cache_roots, must_exist=False)
        self.provider = provider
        self.github_provider = github_provider
        # Server-owned byte budget shown on previews; the acquisition itself re-checks it.
        from ...data.acquisition import DEFAULT_MAX_ACQUIRE_BYTES
        self.max_acquire_bytes = max_acquire_bytes if type(max_acquire_bytes) is int and max_acquire_bytes > 0 \
            else DEFAULT_MAX_ACQUIRE_BYTES
        self.staging_root = self.root / "staging"
        self.published_root = self.root / "revisions"
        with self._connect() as db:
            db.executescript(_IMPORT_SCHEMA)

    @staticmethod
    def _resolve_roots(roots, *, must_exist):
        out = []
        for r in roots or ():
            p = Path(r).expanduser().resolve(strict=must_exist)
            out.append(p)
        return tuple(out)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:
                yield conn
        finally:
            conn.close()

    def _check_approved(self, resolved_dir, approved_roots=None):
        approved = self.approved_roots if approved_roots is None else tuple(
            Path(p).expanduser().resolve() for p in approved_roots)
        if not approved:
            return
        allowed = tuple(approved) + self.cache_roots + self.remote_cache_roots
        require(any(resolved_dir.is_relative_to(a) for a in allowed),
                "model source path outside approved roots")

    def _cache_search_plan(self, cache_roots=None, remote_cache_roots=None):
        cr = self.cache_roots if cache_roots is None else self._resolve_roots(cache_roots, must_exist=False)
        rr = (self.remote_cache_roots if remote_cache_roots is None
              else self._resolve_roots(remote_cache_roots, must_exist=False))
        return [(p, "HF_CACHE") for p in cr] + [(p, "REMOTE_CACHE") for p in rr]

    def preview(self, source=None, project_id="default", *, kind="model", revision=None,
                selection=None, license=None, cache_roots=None, remote_cache_roots=None,
                approved_roots=None, provider=None, path=None, staging_dir=None,
                artifact_kind=None, persist=True):
        _check_project_id(project_id)
        require(license is None or isinstance(license, str), "license must be string or None")
        if artifact_kind is not None:
            require(artifact_kind in ARTIFACT_KINDS, "unsupported artifact_kind")
        if kind in (None, "model"):
            source_kind_hint = None
        elif kind in ("huggingface", "hf", "github", "local"):
            source_kind_hint = kind
        else:
            require(False, "unsupported import entity kind: " + str(kind))
        override_path = staging_dir if staging_dir is not None else path
        if isinstance(source, dict) and override_path is None and source.get("kind") != "local":
            if isinstance(source.get("path"), str):
                override_path = source["path"]
        spec = normalize_source(source, kind=source_kind_hint, revision=revision, asset_type="model")
        sel_norm = _canonical_selection(selection)
        prov = provider if provider is not None else self.provider

        if spec.kind == "github":
            result = self._preview_github(spec, project_id, override_path, selection, license,
                                        artifact_kind, approved_roots, cache_roots, remote_cache_roots,
                                        self.github_provider, persist)
        elif spec.kind == "huggingface":
            result = self._preview_hf(spec, project_id, override_path, selection, license,
                                    artifact_kind, approved_roots, prov, cache_roots,
                                    remote_cache_roots, persist)
        else:
            result = self._preview_local(spec, project_id, override_path, staging_dir is not None,
                                       selection, license, artifact_kind, approved_roots, persist)
        allowed = (self.approved_roots if approved_roots is None else tuple(
            Path(p).expanduser().resolve() for p in approved_roots))
        result.context["approved_roots"] = [str(p) for p in allowed]
        if persist:
            self._save_preview(result)
        return result

    def _preview_github(self, spec, project_id, override_path, selection, license,
                        artifact_kind, approved_roots, cache_roots, remote_cache_roots, provider, persist):
        from ...data.hub import github_cache_folder, load_expected_manifest
        from ..inspector import inspect_model_import
        # 1) Explicit server-approved checkout: still a code clue only (02A contract).
        if override_path is not None:
            local_dir = Path(override_path).expanduser().resolve(strict=True)
            require(local_dir.is_dir(), "GitHub checkout path must be a directory")
            self._check_approved(local_dir, approved_roots)
            rep = self._inspect_local_dir(local_dir, local_dir, license, None, selection, artifact_kind)
            warnings = sorted(set(rep["warnings"]) | {"CODE_REPOSITORY_CLUE_ONLY"})
            rep = dict(rep, warnings=warnings, usable=False)
            commit_sha = spec.revision.lower() if spec.revision and HEX40.fullmatch(spec.revision) else None
            ctx = {"resolved_path": str(local_dir), "scanned": True, "cache_repo_root": None,
                   "moving_ref": False, "ref_name": None, "license_arg": license,
                   "license_source_arg": "CALLER_DECLARED" if license else None,
                   "expected_remote_files": None, "extra_warnings": ["CODE_REPOSITORY_CLUE_ONLY"],
                   "remote": None}
            return self._make_preview(
                spec, project_id, rep, source_kind_label="GITHUB", commit_sha=commit_sha,
                revision_locked=commit_sha, clue_only=True, usable=False, state="CODE_CLUE_ONLY",
                availability="CODE_REPOSITORY_CLUE", context=ctx, persist=persist)

        meta = _query_github_meta(provider, spec.locator, spec.revision)
        is_release = bool(meta and meta.get("release"))
        commit_sha = (meta.get("commit") if meta else None) or (
            spec.revision.lower() if spec.revision and HEX40.fullmatch(spec.revision) else None)
        remote_files = meta["files"] if meta else None
        lic_arg = license if license is not None else (meta.get("license") if meta else None)
        lic_src_arg = "CALLER_DECLARED" if license is not None else (
            "REPO_LICENSE" if meta and meta.get("license") is not None else None)
        search_caches = [p for p, _label in self._cache_search_plan(cache_roots, remote_cache_roots)]
        folder = github_cache_folder(spec.locator)

        # 2) Files acquired earlier for this exact commit: a normal local scan, so a
        #    repository that does carry weights becomes a registrable model.
        if commit_sha is not None:
            for cr in search_caches:
                if remote_files is None:
                    remote_files = load_expected_manifest(cr, folder, commit_sha, release=is_release)
                snap = cr / folder / ("releases" if is_release else "snapshots") / commit_sha
                if snap.is_dir() and not snap.is_symlink():
                    self._check_approved(snap, approved_roots)
                    rep = inspect_model_import(
                        snap, allowed_root=snap, license_name=lic_arg, license_source=lic_src_arg,
                        selection=selection, expected_remote_files=remote_files, artifact_kind=artifact_kind)
                    ctx = {"resolved_path": str(snap), "scanned": True, "cache_repo_root": str(snap),
                           "moving_ref": False, "ref_name": None, "license_arg": lic_arg,
                           "license_source_arg": lic_src_arg, "expected_remote_files": remote_files,
                           "extra_warnings": [], "remote": _remote_status(meta, "github")}
                    usable = rep["usable"]
                    return self._make_preview(
                        spec, project_id, rep, source_kind_label="GITHUB_RELEASE_CACHE" if is_release else "GITHUB_CACHE",
                        commit_sha=commit_sha, revision_locked=commit_sha, clue_only=False, usable=usable,
                        state="PREVIEW_READY" if usable else "PREVIEW_BLOCKED",
                        availability="LOCAL_FILES_VERIFIED" if usable else "INCOMPLETE_OR_UNUSABLE",
                        context=ctx, persist=persist)

        # 3) Remote metadata (or nothing): clue-only until the user acquires the files.
        remote_status = _remote_status(meta, "github")
        remote_error = _remote_error_code(meta)
        if remote_files:
            files = _json_copy(remote_files)
            weight_files = [f["path"] for f in files if f["role"] == "weights"]
            total = sum(f["bytes"] or 0 for f in files)
            lic = _clean_license_value(lic_arg)
            lic_info = {"value": lic, "source": lic_src_arg if lic else None, "files": []}
            missing = _github_missing(weight_files, files)
            next_actions = _github_next_actions(spec)
            has_weights = bool(weight_files)
            warnings = sorted((set() if lic else {"LICENSE_UNDECLARED"})
                              | (set() if has_weights else {"CODE_REPOSITORY_CLUE_ONLY"})
                              | ({"GATED_OR_RESTRICTED_ACCESS"} if meta and meta.get("restricted") else set()))
            rep = {"files": files, "total_bytes": total, "weight_files": weight_files,
                   "weight_bytes": sum(f["bytes"] or 0 for f in files if f["role"] == "weights"),
                   "formats": sorted({p.rsplit(".", 1)[-1].lower() for p in weight_files}),
                   "shards": weight_files, "shard_count": len(weight_files),
                   "expected_shard_count": len(weight_files), "missing_shards": [],
                   "missing_files": [], "index_status": "NOT_PRESENT", "config_digest": None,
                   "model_type": None, "architectures": [], "artifact_kind": artifact_kind or "BASE_WEIGHTS",
                   "license": lic, "license_source": lic_src_arg if lic else None, "license_info": lic_info,
                   "header_summary": None, "errors": ["WEIGHTS_NOT_LOCAL"] + ([] if has_weights else ["NO_WEIGHTS"]),
                   "warnings": warnings, "selection": _canonical_selection(selection), "usable": False,
                   "missing": missing, "next_actions": next_actions,
                   "manifest_digest": digest({"scope": "REMOTE_METADATA", "commit": commit_sha,
                                              "files": files, "license": lic, "release": is_release})}
            state = "REMOTE_METADATA_ONLY" if has_weights else "CODE_CLUE_ONLY"
            ctx = {"resolved_path": None, "scanned": False, "cache_repo_root": None, "moving_ref": False,
                   "ref_name": None, "license_arg": lic_arg, "license_source_arg": lic_src_arg,
                   "expected_remote_files": remote_files, "extra_warnings": [],
                   "remote": {**remote_status, "release": (meta or {}).get("release"),
                              "truncated": bool((meta or {}).get("truncated"))}}
            return self._make_preview(
                spec, project_id, rep, source_kind_label="GITHUB_RELEASE_METADATA" if is_release else "GITHUB_METADATA",
                commit_sha=commit_sha, revision_locked=commit_sha, clue_only=not has_weights, usable=False,
                state=state, availability="REMOTE_METADATA_ONLY" if has_weights else "CODE_REPOSITORY_CLUE",
                context=ctx, persist=persist)

        lic = _clean_license_value(lic_arg)
        warnings = sorted({"CODE_REPOSITORY_CLUE_ONLY"} | (set() if lic else {"LICENSE_UNDECLARED"}))
        errors = ["NO_WEIGHTS", "WEIGHTS_NOT_LOCAL"] + ([remote_error] if remote_error else [])
        rep = _empty_inspection_report(artifact_kind or "BASE_WEIGHTS", lic, errors=errors, warnings=warnings)
        rep["selection"] = _canonical_selection(selection)
        rep["missing"] = ["model_weights", "model_config"]
        rep["next_actions"] = _github_next_actions(spec)
        rep["manifest_digest"] = digest({"scope": "CACHE_MISS", "commit": commit_sha,
                                         "source": spec.to_dict(), "license": lic})
        ctx = {"resolved_path": None, "scanned": False, "cache_repo_root": None, "moving_ref": False,
               "ref_name": None, "license_arg": lic_arg, "license_source_arg": lic_src_arg,
               "expected_remote_files": None, "extra_warnings": ["CODE_REPOSITORY_CLUE_ONLY"],
               "remote": remote_status}
        return self._make_preview(
            spec, project_id, rep, source_kind_label="GITHUB_METADATA" if meta else "GITHUB",
            commit_sha=commit_sha, revision_locked=commit_sha, clue_only=True, usable=False,
            state="CODE_CLUE_ONLY", availability="CODE_REPOSITORY_CLUE", context=ctx, persist=persist)

    def _inspect_local_dir(self, local_dir, allowed_root, license_arg, license_src_arg, selection, artifact_kind):
        from ..inspector import inspect_model_import
        return inspect_model_import(local_dir, allowed_root=allowed_root, license_name=license_arg,
                                    license_source=license_src_arg, selection=selection,
                                    artifact_kind=artifact_kind)

    def _preview_hf(self, spec, project_id, override_path, selection, license,
                    artifact_kind, approved_roots, provider, cache_roots, remote_cache_roots, persist):
        if override_path is not None:
            local_dir = Path(override_path).expanduser().resolve(strict=True)
            require(local_dir.is_dir(), "HF scan path must be a directory")
            self._check_approved(local_dir, approved_roots)
            repo_root, snapshot_commit = _hf_snapshot_layout(local_dir)
            requested_commit = spec.revision.lower() if spec.revision and HEX40.fullmatch(spec.revision) else None
            if requested_commit and snapshot_commit and requested_commit != snapshot_commit:
                raise ModelImportConflict("HF scan path commit differs from requested revision")
            target_commit = requested_commit or snapshot_commit
            from ..inspector import inspect_model_import
            rep = inspect_model_import(
                local_dir, allowed_root=repo_root or local_dir, license_name=license,
                license_source="CALLER_DECLARED" if license else None, selection=selection,
                artifact_kind=artifact_kind)
            if target_commit is None:
                rep = dict(rep, errors=sorted(set(rep["errors"]) | {"EXACT_REVISION_REQUIRED"}), usable=False)
            ctx = {"resolved_path": str(local_dir), "scanned": True,
                   "cache_repo_root": str(repo_root) if repo_root is not None else None,
                   "moving_ref": False, "ref_name": None, "license_arg": license,
                   "license_source_arg": "CALLER_DECLARED" if license else None,
                   "expected_remote_files": None, "extra_warnings": []}
            usable = rep["usable"]
            return self._make_preview(
                spec, project_id, rep, source_kind_label="HF_CACHE" if repo_root else "HF_LOCAL_SCAN",
                commit_sha=target_commit, revision_locked=target_commit, clue_only=False, usable=usable,
                state="PREVIEW_READY" if usable else "PREVIEW_BLOCKED",
                availability="LOCAL_FILES_VERIFIED" if usable else "INCOMPLETE_OR_UNUSABLE",
                context=ctx, persist=persist)
        search_caches = self._cache_search_plan(cache_roots, remote_cache_roots)
        meta = _query_hf_metadata(provider, spec.locator, spec.revision) if provider is not None else None
        meta_commit = meta["commit"] if meta else None
        meta_license = meta["license"] if meta else None
        remote_files = meta["files"] if meta and meta["files"] else None
        extra_warnings = set()
        if meta and meta.get("error"):
            extra_warnings.add("REMOTE_METADATA_UNAVAILABLE")
        if meta and meta.get("restricted"):
            extra_warnings.add("GATED_OR_RESTRICTED_ACCESS")

        req_rev = spec.revision
        target_commit = None
        moving_ref = False
        ref_name = None
        if req_rev and HEX40.fullmatch(req_rev):
            target_commit = req_rev.lower()
        elif meta_commit is not None:
            target_commit = meta_commit
            moving_ref = True
            ref_name = req_rev or "main"
        else:
            ref_name = req_rev or "main"
            for cr, _label in search_caches:
                rc = _read_cache_ref(cr / _hf_repo_folder(spec.locator), ref_name)
                if rc is not None:
                    target_commit = rc
                    moving_ref = True
                    break
            if target_commit is None and req_rev is None:
                all_shas = set()
                for cr, _label in search_caches:
                    repo_dir = cr / _hf_repo_folder(spec.locator)
                    for snap in _cache_snapshot_dirs(repo_dir):
                        all_shas.add(snap.name.lower())
                if len(all_shas) == 1:
                    target_commit = next(iter(all_shas))
                    moving_ref = False
                    ref_name = None
                elif len(all_shas) > 1:
                    require(False, "multiple cached commits found; specify exact revision")

        locations = []
        if target_commit is not None:
            folder = _hf_repo_folder(spec.locator)
            for cr, label in search_caches:
                repo_dir = cr / folder
                snap = repo_dir / "snapshots" / target_commit
                if snap.is_dir() and not snap.is_symlink() and REVISION.fullmatch(target_commit):
                    locations.append((repo_dir.resolve(), snap.resolve(), label, cr.resolve()))

        lic_arg = license if license is not None else meta_license
        lic_src_arg = ("CALLER_DECLARED" if license is not None else
                       "HF_CARD" if meta_license is not None else None)
        if remote_files is None and target_commit is not None:
            # The remote is unreachable but an earlier acquisition pinned the manifest next
            # to the cache: keep verifying the bytes against it, so integrity never depends
            # on the network being up at preview time.
            from ...data.hub import load_expected_manifest
            for cr, _label in search_caches:
                remote_files = load_expected_manifest(cr, folder, target_commit)
                if remote_files:
                    break

        if locations:
            repo_root, snap_path, origin_label, cache_root = locations[0]
            scan_root = snap_path
            if spec.subdir:
                scan_root = (snap_path / spec.subdir).resolve()
                require(scan_root.is_dir() and scan_root.is_relative_to(snap_path),
                        "source subdirectory not found in the cached revision")
            self._check_approved(snap_path, approved_roots)
            from ..inspector import inspect_model_import
            rep = inspect_model_import(
                scan_root, allowed_root=repo_root, license_name=lic_arg,
                license_source=lic_src_arg, selection=selection,
                expected_remote_files=remote_files, artifact_kind=artifact_kind,
                remote_subdir=spec.subdir, extra_link_roots=[cache_root / "blobs"])
            ctx = {"resolved_path": str(scan_root), "scanned": True,
                   "cache_repo_root": str(repo_root), "cache_root": str(cache_root), "moving_ref": moving_ref,
                   "ref_name": ref_name,
                   "ref_file_sha": (_read_cache_ref(repo_root, ref_name)
                                    if (moving_ref and ref_name) else None), "license_arg": lic_arg,
                   "license_source_arg": lic_src_arg, "expected_remote_files": remote_files,
                   "extra_warnings": sorted(extra_warnings),
                   "alt_locations": [str(loc[1]) for loc in locations[1:]],
                   "remote": _remote_status(meta)}
            usable = rep["usable"]
            return self._make_preview(
                spec, project_id, rep, source_kind_label=origin_label, commit_sha=target_commit,
                revision_locked=target_commit, clue_only=False, usable=usable,
                state="PREVIEW_READY" if usable else "PREVIEW_BLOCKED",
                availability="LOCAL_FILES_VERIFIED" if usable else "INCOMPLETE_OR_UNUSABLE",
                context=ctx, persist=persist, extra_warnings=extra_warnings)

        # Not present in existing local/remote cache: metadata-only preview, never download.
        commit_sha = target_commit
        remote_error = _remote_error_code(meta)
        if remote_files is not None:
            files = _json_copy(remote_files)
            weight_files = [f["path"] for f in files if f["role"] == "weights"]
            # Remote metadata has not been scanned locally; do not mislabel every
            # sharded weight as missing. Only a local scan can establish absence.
            missing_shards = []
            lic = _clean_license_value(lic_arg)
            lic_info = {"value": lic, "source": lic_src_arg if lic else None, "files": []}
            warnings = sorted((set() if lic else {"LICENSE_UNDECLARED"})
                              | {"REMOTE_WEIGHTS_NOT_CACHED"} | extra_warnings)
            errors = sorted({"WEIGHTS_NOT_LOCAL"} | ({"NO_WEIGHTS"} if not weight_files else set())
                            | ({remote_error} if remote_error else set()))
            rep = {"files": files, "total_bytes": sum(f["bytes"] or 0 for f in files),
                   "weight_files": weight_files,
                   "weight_bytes": sum(f["bytes"] or 0 for f in files if f["role"] == "weights"),
                   "formats": sorted({p.rsplit(".", 1)[-1].lower() for p in weight_files}),
                   "shards": weight_files, "shard_count": len(weight_files),
                   "expected_shard_count": len(weight_files), "missing_shards": missing_shards,
                   "missing_files": [], "index_status": "NOT_PRESENT", "config_digest": None,
                   "model_type": None, "architectures": [],
                   "artifact_kind": artifact_kind or "BASE_WEIGHTS", "license": lic,
                   "license_source": lic_src_arg if lic else None, "license_info": lic_info,
                   "header_summary": None, "errors": errors, "warnings": warnings,
                   "selection": _canonical_selection(selection),
                   "usable": False,
                   "manifest_digest": digest({"scope": "REMOTE_METADATA", "commit": commit_sha,
                                              "files": files, "license": lic})}
        else:
            lic = _clean_license_value(license)
            warnings = sorted({"NOT_FOUND_IN_EXISTING_CACHE"} | (set() if lic else {"LICENSE_UNDECLARED"})
                              | extra_warnings)
            errors = ["NO_WEIGHTS", "WEIGHTS_NOT_LOCAL"] + ([remote_error] if remote_error else [])
            rep = _empty_inspection_report(artifact_kind or "BASE_WEIGHTS", lic,
                                           errors=errors, warnings=warnings)
            rep["selection"] = _canonical_selection(selection)
            rep["manifest_digest"] = digest({"scope": "CACHE_MISS", "commit": commit_sha,
                                             "source": spec.to_dict(), "license": lic})
        ctx = {"resolved_path": None, "scanned": False, "cache_repo_root": None,
               "moving_ref": moving_ref, "ref_name": ref_name, "license_arg": lic_arg,
               "license_source_arg": lic_src_arg, "expected_remote_files": remote_files,
               "extra_warnings": sorted(extra_warnings), "remote": _remote_status(meta)}
        return self._make_preview(
            spec, project_id, rep, source_kind_label="HF_METADATA" if remote_files is not None else "HF_CACHE_MISS",
            commit_sha=commit_sha, revision_locked=commit_sha, clue_only=False, usable=False,
            state="REMOTE_METADATA_ONLY", availability="REMOTE_METADATA_ONLY",
            context=ctx, persist=persist, extra_warnings=())

    def _preview_local(self, spec, project_id, override_path, from_staging, selection,
                       license, artifact_kind, approved_roots, persist):
        raw_dir = override_path if override_path is not None else spec.locator
        try:
            local_dir = Path(raw_dir).expanduser().resolve(strict=True)
        except OSError as exc:
            raise ModelImportError("local model directory not found: " + str(exc)[:120]) from exc
        require(local_dir.is_dir(), "local model directory required")
        self._check_approved(local_dir, approved_roots)
        repo_root, snap_sha = _hf_snapshot_layout(local_dir)
        if repo_root is not None:
            allowed_root = repo_root
            source_kind_label = "HF_CACHE"
            commit_sha = snap_sha
            license_src_arg = "CALLER_DECLARED" if license else None
        else:
            allowed_root = local_dir
            source_kind_label = "STAGING" if from_staging else "LOCAL"
            commit_sha = spec.revision.lower() if spec.revision and HEX40.fullmatch(spec.revision) else None
            license_src_arg = "CALLER_DECLARED" if license else None
        rep = self._inspect_local_dir(local_dir, allowed_root, license, license_src_arg,
                                      selection, artifact_kind)
        ctx = {"resolved_path": str(local_dir), "scanned": True,
               "cache_repo_root": str(repo_root) if repo_root is not None else None,
               "moving_ref": False, "ref_name": None, "license_arg": license,
               "license_source_arg": license_src_arg, "expected_remote_files": None,
               "extra_warnings": []}
        usable = rep["usable"]
        return self._make_preview(
            spec, project_id, rep, source_kind_label=source_kind_label, commit_sha=commit_sha,
            revision_locked=commit_sha, clue_only=False, usable=usable,
            state="PREVIEW_READY" if usable else "PREVIEW_BLOCKED",
            availability="LOCAL_FILES_VERIFIED" if usable else "INCOMPLETE_OR_UNUSABLE",
            context=ctx, persist=persist)

    def _make_preview(self, spec, project_id, rep, *, source_kind_label, commit_sha,
                      revision_locked, clue_only, usable, state, availability, context,
                      persist, extra_warnings=()):
        warnings = sorted(set(rep["warnings"]) | set(extra_warnings))
        total_bytes = rep["total_bytes"]
        body = {
            "schema": PREVIEW_SCHEMA, "version": MODEL_IMPORT_VERSION,
            "project_id": project_id, "kind": "model",
            "source": spec.to_dict(), "source_kind": source_kind_label,
            "commit": commit_sha, "revision": revision_locked,
            "source_revision": commit_sha, "requested_revision": spec.revision,
            "license": rep["license"], "license_source": rep["license_source"],
            "license_info": rep["license_info"],
            "files": rep["files"], "file_count": len(rep["files"]),
            "total_bytes": total_bytes, "weight_bytes": rep["weight_bytes"],
            "weight_files": rep["weight_files"], "formats": rep["formats"],
            "shards": rep["shards"], "shard_count": rep["shard_count"],
            "expected_shard_count": rep["expected_shard_count"],
            "missing_shards": rep["missing_shards"], "missing_files": rep["missing_files"],
            "index_status": rep["index_status"], "config_digest": rep["config_digest"],
            "model_type": rep["model_type"], "architectures": rep["architectures"],
            "header_summary": rep["header_summary"],
            "artifact_kind": rep["artifact_kind"],
            "selection": rep.get("selection") or {},
            "manifest_digest": rep["manifest_digest"],
            "clue_only": bool(clue_only), "usable": bool(usable),
            "state": state, "availability": availability,
            "errors": list(rep["errors"]), "warnings": warnings,
            # What the remote answered (or why it could not), and whether the user may
            # explicitly acquire this asset. Neither field changes the contract below:
            # a preview never downloads and never grants runnable/training authority.
            "remote": context.get("remote"),
            "acquisition": _acquisition_options(state, usable, commit_sha, rep["files"], total_bytes,
                                                self.max_acquire_bytes, context.get("expected_remote_files")),
            "missing": list(rep.get("missing") or []),
            "next_actions": list(rep.get("next_actions") or []),
            "runnable": False, "training_authorized": False,
            "download_authorized": False, "acquisition_policy": "NEVER",
        }
        snapshot = {**body, "path": context.get("resolved_path"), "preview_digest": digest(body)}
        pv = ModelImportPreview(snapshot, dict(context))
        return pv

    def _save_preview(self, pv):
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO model_previews(project_id,preview_digest,record_json,context_json) VALUES(?,?,?,?)",
                (pv["project_id"], pv.preview_digest, canonical(pv.to_dict()).decode(),
                 canonical(pv.context).decode()))

    # ------------------------------------------------------------------
    # Commit: staging verification then atomic append-only registration.
    # ------------------------------------------------------------------

    def _load_preview(self, preview, preview_digest, project_id):
        ctx = {}
        if isinstance(preview, ModelImportPreview):
            pv = preview
            if preview_digest is not None:
                require(preview_digest == pv.preview_digest, "preview_digest mismatch with preview")
        elif isinstance(preview, dict):
            # Re-wrapping verifies digest(preview minus non-digest keys) == preview_digest.
            ctx = {}
            pv = ModelImportPreview(_json_copy(preview), ctx)
            if preview_digest is not None:
                require(preview_digest == pv.preview_digest, "preview_digest mismatch with preview")
        elif isinstance(preview, str) and preview_digest is None:
            preview_digest = preview
            pv = None
        else:
            pv = None

        if pv is None:
            require(isinstance(preview_digest, str) and HEX64.fullmatch(preview_digest) is not None,
                    "64-hex preview_digest required")
            with self._connect() as db:
                rows = db.execute(
                    "SELECT project_id,record_json,context_json FROM model_previews WHERE preview_digest=?",
                    (preview_digest,)).fetchall()
            require(len(rows) == 1, "unknown preview_digest; preview first")
            db_pid, rec_raw, ctx_raw = rows[0]
            pv = ModelImportPreview(loads(rec_raw), loads(ctx_raw))
            if project_id is not None:
                require(pv["project_id"] == project_id, "preview belongs to a different project")
        else:
            pid = project_id if project_id is not None else pv["project_id"]
            _check_project_id(pid)
            require(pid == pv["project_id"], "preview belongs to a different project")
            # Enrich context from stored preview record when caller passed only snapshot dict.
            if not pv.context and HEX64.fullmatch(pv.preview_digest):
                with self._connect() as db:
                    row = db.execute(
                        "SELECT context_json FROM model_previews WHERE project_id=? AND preview_digest=?",
                        (pid, pv.preview_digest)).fetchone()
                if row is not None:
                    ctx = loads(row[0])
                    pv = ModelImportPreview(pv.snapshot, ctx)
            if not pv.context:
                # Stateless fallback context from public snapshot fields.
                pv = ModelImportPreview(pv.snapshot, {
                    "resolved_path": pv.get("path"), "scanned": pv.get("path") is not None,
                    "cache_repo_root": None, "moving_ref": False, "ref_name": None,
                    "license_arg": None, "license_source_arg": pv.get("license_source"),
                    "expected_remote_files": None, "extra_warnings": []})
        return pv

    def _rebuild_result(self, result_kind, record):
        if result_kind == "MODEL_CLUE":
            return ModelClue(record)
        return _revision_from_record(record)

    def _request_payload_digest(self, pv, selection, expected_revision, model_id, entity_id):
        return digest({"preview_digest": pv.preview_digest, "selection": pv["selection"],
                       "requested_selection": _canonical_selection(selection),
                       "expected_revision": expected_revision,
                       "model_id": model_id, "id": entity_id})

    def _live_reinspect(self, pv):
        ctx = pv.context
        resolved = ctx.get("resolved_path") or pv.get("path")
        if not ctx.get("scanned"):
            raise ModelImportError(
                "model weights are not present in local storage or existing cache; "
                "automatic download is disabled", reasons=pv["errors"])
        if not resolved or not Path(resolved).is_dir():
            raise ModelImportConflict("model source directory is missing since preview; re-preview required")
        local_dir = Path(resolved).resolve()
        self._check_approved(local_dir, ctx.get("approved_roots"))
        allowed_root = ctx.get("cache_repo_root") or str(local_dir)
        from ..inspector import inspect_model_import
        cache_root = ctx.get("cache_root")
        live = inspect_model_import(
            local_dir, allowed_root=allowed_root, license_name=ctx.get("license_arg"),
            license_source=ctx.get("license_source_arg"), selection=pv["selection"] or None,
            expected_remote_files=ctx.get("expected_remote_files"),
            artifact_kind=pv["artifact_kind"],
            remote_subdir=(pv.get("source") or {}).get("subdir"),
            extra_link_roots=[Path(cache_root) / "blobs"] if cache_root else ())
        return live, local_dir

    def commit(self, preview=None, project_id=None, *, preview_digest=None, kind="model", selection=None,
               request_key=None, expected_revision=None, model_id=None, id=None,
               artifact_kind=None, license=None, provider=None, staging_dir=None):
        require(kind in (None, "model"), "unsupported import entity kind")
        if request_key is not None:
            require(isinstance(request_key, str) and request_key == request_key.strip()
                    and 0 < len(request_key) <= 200, "invalid request_key")
        if expected_revision is not None:
            require(type(expected_revision) is int and expected_revision >= 0,
                    "invalid expected_revision")
        if id is not None:
            require(isinstance(id, str) and MODEL_ENTITY_ID.fullmatch(id) is not None,
                    "invalid explicit model revision id")
        pv = self._load_preview(preview, preview_digest, project_id)
        pid = pv["project_id"]

        payload_digest = self._request_payload_digest(
            pv, selection, expected_revision, model_id, id)
        if request_key is not None:
            replay = self._lookup_request(pid, request_key, payload_digest)
            if replay is not None:
                return replay

        # Selection / artifact_kind drift against the locked preview is never silent.
        if selection is not None and _canonical_selection(selection) != pv["selection"]:
            raise ModelImportConflict("selection differs from preview; re-preview required")
        if artifact_kind is not None and artifact_kind != pv["artifact_kind"]:
            raise ModelImportConflict("artifact_kind differs from preview; re-preview required")
        if license is not None and license != pv["license"]:
            raise ModelImportConflict("license differs from preview; re-preview required")

        if pv["clue_only"]:
            return self._commit_clue(pv, pid, request_key, payload_digest)

        live, local_dir = self._live_reinspect(pv)
        # Change detection precedes usability so stale previews always require re-preview.
        if (live["manifest_digest"] != pv["manifest_digest"]
                or live["files"] != pv["files"]
                or live["license"] != pv["license"]
                or live["license_source"] != pv["license_source"]
                or live["usable"] != pv["usable"]):
            raise ModelImportConflict("model files, shards or license changed since preview; re-preview required")

        self._verify_commit_binding(pv, local_dir, provider)

        if not pv["usable"] or not live["usable"]:
            raise ModelImportError("model preview is not usable for registration",
                                   reasons=sorted(set(live["errors"] + pv["errors"])))
        return self._publish_model_revision(
            pv, local_dir, pid, request_key, payload_digest, expected_revision,
            model_id, id)

    def _lookup_request(self, pid, request_key, payload_digest):
        with self._connect() as db:
            row = db.execute(
                "SELECT payload_digest,result_kind,record_json FROM model_requests WHERE project_id=? AND request_key=?",
                (pid, request_key)).fetchone()
        if row is None:
            return None
        if row[0] != payload_digest:
            raise ModelImportConflict("request_key already used with different payload")
        return self._rebuild_result(row[1], loads(row[2]))

    def _verify_commit_binding(self, pv, local_dir, provider):
        ctx = pv.context
        commit_sha = pv["commit"]
        cache_repo = ctx.get("cache_repo_root")
        if cache_repo and commit_sha and local_dir.parent.name == "snapshots":
            if local_dir.name.lower() != commit_sha:
                raise ModelImportConflict("resolved cache snapshot commit changed; re-preview required")
        if cache_repo and ctx.get("moving_ref") and ctx.get("ref_name"):
            if ctx.get("ref_file_sha") is not None:
                cur_ref = _read_cache_ref(Path(cache_repo), ctx["ref_name"])
                if cur_ref != ctx["ref_file_sha"]:
                    raise ModelImportConflict(
                        f"source revision ref {ctx['ref_name']!r} moved or removed since preview; re-preview required")
        if provider is not None and ctx.get("moving_ref") and pv["source"]["kind"] == "huggingface":
            m = _query_hf_metadata(provider, pv["source"]["locator"], pv["requested_revision"])
            if m and m.get("commit") and m["commit"] != commit_sha:
                raise ModelImportConflict("remote commit moved since preview; re-preview required")

    def _commit_clue(self, pv, pid, request_key, payload_digest):
        files = pv["files"]
        if pv.context.get("scanned") and pv.context.get("resolved_path"):
            live, _ = self._live_reinspect(pv)
            if live["manifest_digest"] != pv["manifest_digest"]:
                raise ModelImportConflict("repository checkout changed since preview; re-preview required")
            files = live["files"]
        clue_body = {
            "schema": CLUE_SCHEMA, "record_type": "MODEL_CLUE", "kind": "model_clue",
            "project_id": pid, "source": pv["source"], "commit": pv["commit"],
            "source_revision": pv["source_revision"], "requested_revision": pv["requested_revision"],
            "license": pv["license"], "files": files, "file_count": len(files),
            "total_bytes": sum(f["bytes"] for f in files), "preview_digest": pv.preview_digest,
            "model_revision_ref": None, "ref": None,
            "reason": "CODE_REPOSITORY_CLUE_ONLY", "clue_only": True, "usable": False,
            "runnable": False, "training_authorized": False, "download_authorized": False,
            "acquisition_policy": "NEVER",
        }
        clue_id = digest(clue_body)
        clue = ModelClue({**clue_body, "clue_id": clue_id})
        record_json = canonical(clue.to_dict()).decode()
        with self._connect() as db:
            if request_key is not None:
                row = db.execute(
                    "SELECT payload_digest,result_kind,record_json FROM model_requests WHERE project_id=? AND request_key=?",
                    (pid, request_key)).fetchone()
                if row is not None:
                    if row[0] != payload_digest:
                        raise ModelImportConflict("request_key already used with different payload")
                    return self._rebuild_result(row[1], loads(row[2]))
            db.execute(
                "INSERT OR IGNORE INTO model_clues(project_id,clue_id,repo,commit_sha,digest,record_json) VALUES(?,?,?,?,?,?)",
                (pid, clue_id, pv["source"]["locator"], pv["commit"], clue_id, record_json))
            existing = db.execute(
                "SELECT record_json FROM model_clues WHERE project_id=? AND clue_id=?",
                (pid, clue_id)).fetchone()
            stored_json = existing[0]
            if request_key is not None:
                db.execute(
                    "INSERT INTO model_requests(project_id,request_key,payload_digest,result_kind,record_json) VALUES(?,?,?,?,?)",
                    (pid, request_key, payload_digest, "MODEL_CLUE", stored_json))
        return ModelClue(loads(stored_json))

    def _publish_model_revision(self, pv, local_dir, pid, request_key, payload_digest,
                                expected_revision, model_id, entity_id):
        spec = SourceSpec.from_dict(pv["source"])
        source_model_id = model_id if model_id is not None else (
            spec.locator if spec.kind != "local" else Path(spec.locator).name)
        require(isinstance(source_model_id, str) and 0 < len(source_model_id) <= 256,
                "invalid model_id")
        uid = entity_id if entity_id is not None else _model_uid(source_model_id, spec)
        content_key = digest({"source_kind": spec.kind, "source_locator": spec.locator,
                              "commit": pv["commit"], "manifest_digest": pv["manifest_digest"],
                              "artifact_kind": pv["artifact_kind"]})

        self.staging_root.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=".staging-" + uid[:20] + "-", dir=str(self.staging_root)))
        published_dir = None
        committed = False
        try:
            with self._connect() as db:
                if request_key is not None:
                    row = db.execute(
                        "SELECT payload_digest,result_kind,record_json FROM model_requests WHERE project_id=? AND request_key=?",
                        (pid, request_key)).fetchone()
                    if row is not None:
                        if row[0] != payload_digest:
                            raise ModelImportConflict("request_key already used with different payload")
                        replay_record = loads(row[2])
                        if row[1] == "MODEL_REVISION":
                            return _revision_from_record(replay_record)
                        return ModelClue(replay_record)

                # Exact artifact identity dedup: same content does not create duplicate rows.
                dup = db.execute(
                    "SELECT revision,record_json FROM model_revisions WHERE project_id=? AND id=? AND content_key=? ORDER BY revision DESC LIMIT 1",
                    (pid, uid, content_key)).fetchone()
                if dup is not None:
                    record = loads(dup[1])
                    result = _revision_from_record(record)
                    if request_key is not None:
                        db.execute(
                            "INSERT INTO model_requests(project_id,request_key,payload_digest,result_kind,record_json) VALUES(?,?,?,?,?)",
                            (pid, request_key, payload_digest, "MODEL_REVISION", canonical(result.to_dict()).decode()))
                    return result

                cur = db.execute(
                    "SELECT revision FROM model_current WHERE project_id=? AND id=?",
                    (pid, uid)).fetchone()
                current = cur[0] if cur is not None else 0
                # expected_revision is an optional CAS guard: when omitted (L2 imports/commit
                # body has only preview_digest/selection/request_key), append next version.
                if expected_revision is not None and current != expected_revision:
                    raise ModelImportConflict("model current revision does not match expected_revision")
                next_rev = current + 1

                rev_body = {
                    "schema": REVISION_SCHEMA, "record_type": "MODEL_REVISION",
                    "project_id": pid, "kind": "model", "id": uid, "revision": next_rev,
                    "model_id": source_model_id, "source": pv["source"],
                    "source_kind": pv["source_kind"], "commit": pv["commit"],
                    "source_revision": pv["source_revision"],
                    "requested_revision": pv["requested_revision"],
                    "preview_digest": pv.preview_digest,
                    "manifest_digest": pv["manifest_digest"],
                    "license": pv["license"], "license_source": pv["license_source"],
                    "license_info": pv["license_info"],
                    "files": pv["files"], "file_count": pv["file_count"],
                    "total_bytes": pv["total_bytes"], "weight_bytes": pv["weight_bytes"],
                    "weight_files": pv["weight_files"], "formats": pv["formats"],
                    "shards": pv["shards"], "shard_count": pv["shard_count"],
                    "expected_shard_count": pv["expected_shard_count"],
                    "missing_shards": [], "config_digest": pv["config_digest"],
                    "model_type": pv["model_type"], "architectures": pv["architectures"],
                    "header_summary": pv["header_summary"], "artifact_kind": pv["artifact_kind"],
                    "selection": pv["selection"], "path": str(local_dir),
                    "availability": "LOCAL_BYTES_VERIFIED", "bytes_verified": True,
                    "state": "REGISTERED", "usable": True, "runnable": False,
                    "training_authorized": False, "download_authorized": False,
                    "acquisition_policy": "NEVER",
                }
                rev_digest = digest(rev_body)
                record = {**rev_body, "digest": rev_digest}
                obj = ModelRevision(RevisionRef(pid, "model", uid, next_rev, rev_digest), record)

                # Write isolated staging receipt then atomically rename on same filesystem.
                (stage_dir / "revision.json").write_bytes(canonical(obj.to_dict()))
                pub_root = self.published_root / pid
                pub_root.mkdir(parents=True, exist_ok=True)
                published_dir = pub_root / f"{uid}-r{next_rev}-{uuid.uuid4().hex[:12]}"
                # Windows AV/indexer handles can briefly lock the freshly written tree
                # (WinError 5): retry the atomic publish rename with bounded backoff, as the
                # checkpoint and 08B candidate publishes do. Other errors never retry.
                for attempt in range(6):
                    try:
                        os.rename(str(stage_dir), str(published_dir))
                        break
                    except PermissionError:
                        if attempt == 5 or not stage_dir.exists():
                            raise
                        time.sleep(0.05 * (attempt + 1))

                created_at = datetime.now(timezone.utc).isoformat()
                db.execute(
                    "INSERT INTO model_revisions(project_id,id,revision,model_id,commit_sha,content_key,digest,record_json,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                    (pid, uid, next_rev, source_model_id, pv["commit"], content_key, rev_digest,
                     canonical(obj.to_dict()).decode(), created_at))
                if current == 0:
                    db.execute("INSERT INTO model_current(project_id,id,revision) VALUES(?,?,?)",
                               (pid, uid, next_rev))
                else:
                    changed = db.execute(
                        "UPDATE model_current SET revision=? WHERE project_id=? AND id=? AND revision=?",
                        (next_rev, pid, uid, current)).rowcount
                    if changed != 1:
                        raise ModelImportConflict("concurrent model current pointer update")
                if request_key is not None:
                    db.execute(
                        "INSERT INTO model_requests(project_id,request_key,payload_digest,result_kind,record_json) VALUES(?,?,?,?,?)",
                        (pid, request_key, payload_digest, "MODEL_REVISION", canonical(obj.to_dict()).decode()))
            committed = True
            return obj
        finally:
            if not committed:
                if stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)
                if published_dir is not None and published_dir.exists():
                    shutil.rmtree(published_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Reads and byte verification (always project-scoped).
    # ------------------------------------------------------------------

    def get_model(self, project_id, model_id, revision=None):
        _check_project_id(project_id)
        require(isinstance(model_id, str) and bool(model_id), "model id required")
        if revision is not None:
            require(type(revision) is int and revision >= 1, "invalid model revision")
        with self._connect() as db:
            row = None
            for col in ("id", "model_id"):
                sql = f"SELECT record_json FROM model_revisions WHERE project_id=? AND {col}=?"
                params = [project_id, model_id]
                if revision is not None:
                    sql += " AND revision=?"
                    params.append(revision)
                sql += " ORDER BY revision DESC LIMIT 1"
                row = db.execute(sql, params).fetchone()
                if row is not None:
                    break
        if row is None:
            raise KeyError("unknown model revision")
        return _revision_from_record(loads(row[0]))

    def list_models(self, project_id):
        """Current revision per model id (never includes code clues)."""
        _check_project_id(project_id)
        with self._connect() as db:
            rows = db.execute(
                "SELECT r.record_json FROM model_revisions r JOIN model_current c "
                "ON r.project_id=c.project_id AND r.id=c.id AND r.revision=c.revision "
                "WHERE r.project_id=? ORDER BY r.created_at DESC, r.id DESC",
                (project_id,)).fetchall()
        return [_revision_from_record(loads(r[0])) for r in rows]

    def model_revisions(self, project_id, model_id):
        _check_project_id(project_id)
        with self._connect() as db:
            rows = db.execute(
                "SELECT record_json FROM model_revisions WHERE project_id=? AND id=? ORDER BY revision DESC",
                (project_id, model_id)).fetchall()
            if not rows:
                rows = db.execute(
                    "SELECT record_json FROM model_revisions WHERE project_id=? AND model_id=? ORDER BY revision DESC, rowid DESC",
                    (project_id, model_id)).fetchall()
        return [_revision_from_record(loads(r[0])) for r in rows]

    def list_clues(self, project_id):
        _check_project_id(project_id)
        with self._connect() as db:
            rows = db.execute(
                "SELECT record_json FROM model_clues WHERE project_id=? ORDER BY rowid ASC",
                (project_id,)).fetchall()
        return [ModelClue(loads(r[0])) for r in rows]

    def verify_model(self, project_id, model_id, revision=None):
        """Re-hash stored logical file references; never raises on byte drift, never grants runnable."""
        rev = self.get_model(project_id, model_id, revision=revision)
        root = Path(rev["path"])
        expected = {f["path"]: f for f in rev["files"]}
        issues = []
        if not root.is_dir():
            issues.append("MODEL_ROOT_MISSING")
        else:
            for name, meta in sorted(expected.items()):
                p = root / name
                try:
                    if not p.is_file():
                        issues.append("MISSING_FILE:" + name)
                        continue
                    size = p.stat().st_size
                    sha = _sha256_path(p)
                    if size != meta["bytes"] or sha != meta["sha256"]:
                        issues.append("CHANGED_FILE:" + name)
                except OSError:
                    issues.append("UNREADABLE_FILE:" + name)
            if rev["missing_shards"]:
                issues.append("MISSING_SHARDS")
        ok = not issues
        return {"ok": ok, "state": "LOCAL_BYTES_VERIFIED" if ok else "MISSING_OR_CHANGED",
                "issues": issues, "model": rev.to_dict(), "runnable": False,
                "training_authorized": False, "acquisition_policy": "NEVER"}

    # Method aliases matching module-level names.
    def preview_import(self, *args, **kwargs):
        return self.preview(*args, **kwargs)

    def commit_import(self, *args, **kwargs):
        return self.commit(*args, **kwargs)

    def scan(self, **kwargs):
        kwargs.setdefault("project_id", "default")
        return scan_model_sources(
            approved_roots=self.approved_roots or None,
            provider=kwargs.pop("provider", None) or self.provider,
            registry=self, **kwargs)


def _sha256_path(path):
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


_DEFAULT_PROCESS_ROOT = None


def _default_registry_root():
    global _DEFAULT_PROCESS_ROOT
    if _DEFAULT_PROCESS_ROOT is None:
        _DEFAULT_PROCESS_ROOT = Path(tempfile.mkdtemp(prefix="xmodel-ext-model-import-"))
    return _DEFAULT_PROCESS_ROOT


def _coerce_registry(registry=None, registry_root=None, *, approved_roots=None,
                     cache_roots=None, remote_cache_roots=None, provider=None):
    if registry is not None:
        require(isinstance(registry, ModelImportRegistry), "ModelImportRegistry instance required")
        return registry
    if registry_root is None:
        registry_root = _default_registry_root()
    return ModelImportRegistry(
        registry_root, approved_roots=approved_roots or (),
        cache_roots=cache_roots or (), remote_cache_roots=remote_cache_roots or (),
        provider=provider)


def preview_import(source=None, *, project_id="default", kind="model", revision=None,
                   selection=None, license=None, cache_roots=None, remote_cache_roots=None,
                   approved_roots=None, provider=None, path=None, staging_dir=None,
                   artifact_kind=None, registry=None, registry_root=None, persist=True):
    """Module-level SourceSpec -> ModelImportPreview (imports/preview backend)."""
    reg = _coerce_registry(registry, registry_root, approved_roots=approved_roots,
                           cache_roots=cache_roots, remote_cache_roots=remote_cache_roots,
                           provider=provider)
    return reg.preview(source, project_id=project_id, kind=kind, revision=revision,
                       selection=selection, license=license, cache_roots=cache_roots,
                       remote_cache_roots=remote_cache_roots, approved_roots=approved_roots,
                       provider=provider, path=path, staging_dir=staging_dir,
                       artifact_kind=artifact_kind, persist=persist)


def commit_import(preview=None, project_id=None, *, preview_digest=None, kind="model", selection=None,
                  request_key=None, expected_revision=None, model_id=None, id=None,
                  artifact_kind=None, license=None, provider=None, staging_dir=None,
                  approved_roots=None, registry=None, registry_root=None):
    """Module-level Preview -> ModelRevision (or ModelClue for GitHub) commit."""
    reg = _coerce_registry(registry, registry_root, approved_roots=approved_roots,
                           provider=provider)
    return reg.commit(preview, project_id=project_id, preview_digest=preview_digest, kind=kind,
                      selection=selection, request_key=request_key,
                      expected_revision=expected_revision, model_id=model_id, id=id,
                      artifact_kind=artifact_kind, license=license, provider=provider,
                      staging_dir=staging_dir)


def scan_model_sources(*, local_roots=(), cache_roots=(), remote_cache_roots=(),
                      model_ids=(), provider=None, project_id="default",
                      approved_roots=None, registry=None):
    """Scan local directories plus existing local/remote HF caches without network or downloads.

    Deduplicates candidates by exact (model_id, commit, manifest) identity, keeping
    cross-cache duplicate observations in duplicates[].
    """
    require(isinstance(project_id, str) and bool(project_id), "project_id required")
    if registry is not None:
        reg = registry
    else:
        reg = ModelImportRegistry(
            _default_registry_root(), approved_roots=approved_roots or (),
            cache_roots=cache_roots, remote_cache_roots=remote_cache_roots, provider=provider)
    candidates = []
    by_key = {}
    duplicates = []
    errors = []
    seen_local = set()

    def record_candidate(pv):
        spec = pv["source"]
        if spec["kind"] == "huggingface" and pv["commit"] is not None:
            key = ("hf", spec["locator"], pv["commit"])
        else:
            key = (spec["kind"], spec["locator"], pv["manifest_digest"])
        if key in by_key:
            existing = by_key[key]
            duplicates.append({"model_id": spec["locator"], "commit": pv["commit"],
                               "path": pv.get("path"), "existing_path": existing.get("path"),
                               "identical": existing["manifest_digest"] == pv["manifest_digest"],
                               "manifest_digest": pv["manifest_digest"]})
            return
        by_key[key] = pv
        candidates.append(pv)

    scanned_cache_roots = set()

    def _scan_one_cache_root(root_p, reg_obj, pid):
        root_p = Path(root_p)
        key_root = str(root_p)
        if key_root in scanned_cache_roots:
            return
        scanned_cache_roots.add(key_root)
        repos = sorted(p for p in root_p.glob("models--*") if p.is_dir() and not p.is_symlink())
        require(len(repos) <= MAX_ENTRIES, "cache repository limit")
        for repo in repos:
            model_id = repo.name[len("models--"):].replace("--", "/")
            for snap in _cache_snapshot_dirs(repo):
                try:
                    pv = reg_obj.preview(model_id, project_id=pid, revision=snap.name,
                                         cache_roots=[root_p], provider=None, persist=False)
                    record_candidate(pv)
                except (ValueError, OSError) as exc:
                    errors.append({"path": str(snap), "reason": str(exc)[:200]})

    for cr in list(cache_roots or ()) + list(remote_cache_roots or ()):
        root_p = Path(cr).expanduser().resolve(strict=True)
        require(root_p.is_dir(), "cache root must be a directory")
        _scan_one_cache_root(root_p, reg, project_id)

    for lr in local_roots or ():
        lr_p = Path(lr).expanduser().resolve(strict=True)
        require(lr_p.is_dir(), "local scan root must be a directory")
        if lr_p.name.startswith("models--"):
            _scan_one_cache_root(lr_p.parent, reg, project_id)
            continue
        if any(p.is_dir() and p.name.startswith("models--") for p in lr_p.iterdir()):
            _scan_one_cache_root(lr_p, reg, project_id)
            continue
        entries = sorted(p for p in lr_p.iterdir() if not p.name.startswith("."))
        require(len(entries) <= MAX_ENTRIES, "local scan limit exceeded")
        dirs = [lr_p] + [p for p in entries if p.is_dir() and not p.is_symlink()]
        for d in dirs:
            rp = d.resolve()
            if rp in seen_local:
                continue
            if not _candidate(d):
                continue
            seen_local.add(rp)
            try:
                pv = reg.preview(str(rp), kind="local", project_id=project_id, persist=False)
                record_candidate(pv)
            except (ValueError, OSError) as exc:
                errors.append({"path": str(d), "reason": str(exc)[:200]})

    for mid in model_ids or ():
        try:
            pv = reg.preview(mid, project_id=project_id, provider=provider, persist=False)
            record_candidate(pv)
        except (ValueError, OSError) as exc:
            errors.append({"source": mid, "reason": str(exc)[:200]})

    records = [pv.to_dict() for pv in candidates]
    return {"scope": "MODEL_SOURCE_SCAN", "returned": len(records), "candidates": records,
            "records": records, "duplicates": duplicates, "errors": errors,
            "acquisition_policy": "NEVER", "download_authorized": False}


preview_model_import = preview_import
commit_model_import = commit_import
scan_import_sources = scan_model_sources
scan_model_caches = scan_model_sources
ModelRevisionRegistry = ModelImportRegistry
