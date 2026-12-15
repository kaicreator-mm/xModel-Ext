"""Read-only local/cached model registry. Metadata is not weight qualification."""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from datetime import datetime, timezone
from typing import Callable

from ...contracts import digest, require, read_json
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
