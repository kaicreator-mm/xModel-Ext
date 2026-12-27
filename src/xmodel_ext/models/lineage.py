"""R6 02B model detail and lineage (modelRef -> Card + Lineage + section read models).

Scope and hard rules:
- Offline, header/metadata only: never downloads, executes remote code, loads tensor
  values into torch, or allocates CPU/GPU devices. ``native_load`` is always ``NOT_RUN``,
  ``runnable`` and ``training_authorized`` are always ``False``.
- ``unique_parameters`` / ``active_parameters`` are never inferred from config formulas.
  Per-layer and total element counts are stored tensor elements (not deduplicated
  parameter counts) and are ``None`` at total level unless all expected weight headers
  and shard assignments are verified.
- Unknown structure is reported as ``UNAVAILABLE`` / ``UNKNOWN`` with reasons, never
  zero-filled or guessed.
- Parent resolution is project-scoped and fail-closed:
  * Explicit parent claims (``parent_ref`` arg, ``edges``, record ``parent_ref`` /
    AR01 ``parent_id``) never silently fall back to another candidate or auto-match.
  * ``edges`` child selectors match entity ``id`` / ``asset_id`` (never ambiguous model_id).
  * Declared ``base_model_name_or_path`` auto-match only accepts exact identity matches
    inside the same project; ambiguous or missing matches stay unresolved placeholders.
  * Wrong-base candidates (declared base mismatch, pinned revision/digest mismatch,
    cross-project, code clue, self, incompatible kind, config hidden/layer mismatch for
    quantization, LoRA attention input mismatch) go to ``rejected_edges`` and are NEVER
    added to ``nodes`` / ``edges`` as a bound parent. ``edges`` always forms a DAG.
- Unconnected actions / links default to ``enabled=False`` with a non-empty human
  ``reason`` and machine ``reasons`` codes. ``href`` values are internal ``#/`` routes or
  ``/api/`` controlled server routes only, never raw filesystem paths.

Coordinator integration:
- ``build_model_detail(model_ref, registry=..., artifact_registry=..., ...)`` is a pure
  builder over ``ModelImportRegistry`` / AR01 ``ArtifactRegistry`` / explicit record
  dicts, returning JSON-serializable ``{card, lineage, layers, files, training, data,
  evaluation, versions, trial, export, links, ...}`` with deterministic content digests
  (no wall-clock fields are generated).

Coordinator wiring (no exception glue needed):
- `ModelNotFoundError` subclasses `KeyError` (existing FastAPI handler -> 404), and
  `ModelLineageError` subclasses `ContractError`/`ValueError` (existing handler -> 400).
- Example service method for `GET /models/{model_id}`:
      from ..models.lineage import build_model_detail
      ref = {"project_id": project_id, "kind": "model", "id": model_id, "revision": revision}
      return build_model_detail(ref, registry=self._model_import_registry())
  (optional `digest` query param can be included in `ref["digest"]` for pinned integrity).
"""
from __future__ import annotations

import math
import os
import re
import struct
from pathlib import Path
from urllib.parse import quote, urlencode

from ..contracts import ContractError, digest, read_json
from ..contracts.studio import RevisionRef
from .inspector import (
    EXPERT,
    MAX_HEADER,
    _category,
    _import_file_role,
    _read_all_headers,
)
from .registry import ARTIFACT_KINDS, MAX_HEADER as REG_MAX_HEADER, ModelClue, ModelRevision

LINEAGE_VERSION = "model-lineage-v1"
CARD_SCHEMA = "xmodel-ext-model-card-v1"
LINEAGE_SCHEMA = "xmodel-ext-model-lineage-v1"
DETAIL_SCHEMA = "xmodel-ext-model-detail-v1"
LIST_SCHEMA = "xmodel-ext-model-list-v1"
SUMMARY_SCHEMA = "xmodel-ext-model-summary-v1"
COMPARISON_SCHEMA = "xmodel-ext-model-structure-comparison-v1"

FLOAT_DTYPES = frozenset({"F64", "F32", "F16", "BF16"})
LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|block|blk)\.(\d+)(?:\.|$)")
GGUF_QUANT_RE = re.compile(r"^(?:IQ|TQ|Q)[0-9]")
HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
HF_REPO_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z")
SAFE_REL_PART = re.compile(r"\A[^/\\\x00]{1,512}\Z")
LORA_LINEAR_SUFFIXES = frozenset({
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    "c_attn", "c_proj", "query", "key", "value", "out_proj", "fc1", "fc2", "w1", "w2", "w3",
})
MAX_LINEAGE_DEPTH = 32
MAX_LORA_TARGET_LIST = 128

AR01_TO_CATEGORY = {
    "BASE_MODEL": "BASE_WEIGHTS",
    "FULL_MODEL": "BASE_WEIGHTS",
    "PEFT_ADAPTER": "ADAPTER",
    "PRUNED_MODEL": "PRUNED",
    "XMODEL_INT8": "QUANTIZED",
}
AR01_BODY_KEYS = (
    "project", "kind", "path", "artifact_digest", "file_bytes", "files", "parent_id",
    "recipe_digest", "dataset_digest", "evaluation_digest",
)
LINK_STATUSES = frozenset({"READY", "VERIFIED", "BLOCKED", "UNAVAILABLE", "NOT_CONNECTED"})
LINK_KINDS = frozenset({"NAVIGATION", "ACTION"})


class ModelLineageError(ContractError):
    """Invalid model reference, tampered record or cross-project root request (ValueError -> 400)."""


class ModelNotFoundError(KeyError):
    """Requested root model/revision not found in the requested project (KeyError -> 404)."""


def _err(message):
    raise ModelLineageError(message)


def _is_hex64(value):
    return isinstance(value, str) and HEX64_RE.fullmatch(value.lower()) is not None


def _hex64_or_none(value):
    return value.lower() if _is_hex64(value) else None


def _pos_int(value):
    return value if type(value) is int and not isinstance(value, bool) and value > 0 else None


def _int_or_none(value):
    return value if type(value) is int and not isinstance(value, bool) else None


def _float_or_int(value):
    if type(value) is int and not isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return None


def _str_or_none(value, limit=512):
    if isinstance(value, str) and 0 < len(value.strip()) <= limit and value == value.strip():
        return value
    return None


def _check_pid(value):
    if not (isinstance(value, str) and 0 < len(value.strip()) <= 128 and value == value.strip()
            and "/" not in value and "\\" not in value and value not in (".", "..")):
        _err("invalid project_id in model reference")
    return value


def _safe_rel(name):
    if not isinstance(name, str) or not name or "\\" in name or name.startswith("/"):
        return False
    parts = name.split("/")
    return all(p not in ("", ".", "..") and len(p) <= 512 and "\x00" not in p for p in parts)


def _json_safe(value, depth=0):
    """Bound arbitrary caller metadata into finite canonical-JSON-safe values."""
    if depth > 8:
        return None
    if value is None or type(value) is bool or type(value) is int:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:4096]
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, depth + 1) for v in list(value)[:1024]]
    if isinstance(value, dict):
        out = {}
        for k, v in list(value.items())[:1024]:
            if isinstance(k, str):
                out[k[:256]] = _json_safe(v, depth + 1)
        return out
    return None


def _sha256_path(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Links and internal deep-link routes (compatible with route.ts parseStudioRoute).
# ---------------------------------------------------------------------------

def _safe_internal_href(href):
    if not isinstance(href, str) or not href or len(href) > 2048:
        return False
    if any(ord(ch) < 32 for ch in href) or " " in href:
        return False
    if href.startswith("#/"):
        return not href.startswith("#//")
    if href.startswith("/api/"):
        return not href.startswith("//")
    return False


def _route_href(project_id, page, obj_id=None, query=None):
    base = f"#/projects/{quote(str(project_id), safe='')}/{quote(str(page), safe='')}"
    if obj_id is not None:
        base += f"/{quote(str(obj_id), safe='')}"
    if query:
        params = [(k, str(v)) for k, v in query if v is not None]
        if params:
            base += "?" + urlencode(params)
    return base


def model_detail_href(ref, *, return_to=None):
    ref_dict = normalize_model_ref(ref)
    query = []
    if ref_dict["kind"] != "model":
        query.append(("kind", ref_dict["kind"]))
    if ref_dict["revision"] is not None:
        query.append(("revision", ref_dict["revision"]))
    if ref_dict["digest"] is not None:
        query.append(("digest", ref_dict["digest"]))
    if return_to and _safe_internal_href(return_to):
        query.append(("returnTo", return_to))
    return _route_href(ref_dict["project_id"], "models", ref_dict["id"], query)


def _link(link_id, kind, status, enabled, *, href=None, reason=None, reasons=(), require_href=False):
    codes = list(dict.fromkeys(str(c) for c in reasons if c))
    st = status if status in LINK_STATUSES else "UNAVAILABLE"
    knd = kind if kind in LINK_KINDS else "ACTION"
    en = bool(enabled)
    clean_href = href if _safe_internal_href(href) else None
    if href is not None and clean_href is None:
        en = False
        st = "BLOCKED"
        if "UNSAFE_HREF_REJECTED" not in codes:
            codes.append("UNSAFE_HREF_REJECTED")
        reason = reason or "链接地址不是受控内部路由或服务端 API 路径，已拒绝"
    if require_href and clean_href is None:
        en = False
        if st in ("READY", "VERIFIED"):
            st = "UNAVAILABLE"
        if "HREF_UNAVAILABLE" not in codes:
            codes.append("HREF_UNAVAILABLE")
        reason = reason or "目标链接地址尚未生成或不可用"
    if not en and st in ("READY", "VERIFIED"):
        st = "UNAVAILABLE"
    if en and st in ("BLOCKED", "UNAVAILABLE", "NOT_CONNECTED"):
        st = "READY"
    msg = reason if isinstance(reason, str) and reason.strip() else None
    if not en and msg is None:
        msg = "、".join(codes) if codes else "操作未接通或前置条件不满足"
    return {"id": str(link_id), "kind": knd, "status": st, "enabled": en,
            "href": clean_href if en else None,
            "reason": msg, "reasons": codes}


# ---------------------------------------------------------------------------
# Reference normalization and record coercion.
# ---------------------------------------------------------------------------

def normalize_model_ref(value, *, default_project_id="default"):
    """Normalize RevisionRef / ModelRevision / str / dict into canonical ref dict.

    Canonical keys: project_id, kind ('model'|'artifact'), id, revision (int|None),
    digest (64-hex record digest|None), asset_id (AR01 asset id|None).
    """
    if isinstance(value, ModelRevision):
        s = value.to_dict()
        return {"project_id": s["project_id"], "kind": "model", "id": s["id"],
                "revision": s["revision"], "digest": s["digest"]}
    if isinstance(value, RevisionRef):
        if value.kind != "model":
            _err("RevisionRef kind must be 'model' for model references")
        return {"project_id": value.project_id, "kind": "model", "id": value.id,
                "revision": value.revision, "digest": value.digest}
    if isinstance(value, str):
        if not value.strip():
            _err("model ref string must be non-empty")
        return {"project_id": _check_pid(default_project_id), "kind": "model", "id": value.strip(),
                "revision": None, "digest": None}
    if not isinstance(value, dict):
        _err("model ref must be a dict, RevisionRef, ModelRevision or string")
    pid = value.get("project_id", value.get("project", default_project_id))
    if pid is None:
        pid = default_project_id
    _check_pid(pid)
    kind = value.get("kind", "artifact" if value.get("asset_id") else "model")
    if kind == "model_clue":
        kind = "model"
    if kind not in ("model", "artifact"):
        _err("unsupported model ref kind: " + str(kind))
    asset_id = value.get("asset_id")
    if asset_id is not None and not _is_hex64(asset_id):
        _err("asset_id must be 64-hex when provided")
    if asset_id is not None:
        asset_id = asset_id.lower()
    rid = value.get("id")
    if rid is None or (isinstance(rid, str) and not rid.strip()):
        rid = asset_id if asset_id is not None else value.get("model_id")
    if not isinstance(rid, str) or not rid.strip() or rid != rid.strip() or len(rid) > 512 or "\x00" in rid:
        _err("model ref id required (non-empty trimmed string)")
    rev = value.get("revision")
    if rev is not None:
        if type(rev) is not int or isinstance(rev, bool) or rev < 1:
            _err("model ref revision must be an integer >= 1 or null")
    dg = value.get("digest")
    if dg is not None:
        if not _is_hex64(dg):
            _err("model ref digest must be 64-hex or null")
        dg = dg.lower()
    out = {"project_id": pid, "kind": kind, "id": rid, "revision": rev, "digest": dg}
    if asset_id is not None:
        out["asset_id"] = asset_id
    return out


def _normalize_category(raw_kind, record_type):
    if record_type == "MODEL_CLUE":
        return None
    if raw_kind in ARTIFACT_KINDS:
        return raw_kind
    if raw_kind in AR01_TO_CATEGORY:
        return AR01_TO_CATEGORY[raw_kind]
    return None


class _Entry:
    """Normalized read-only view over ModelRevision, AR01 artifact or ModelClue records."""

    def __init__(self, raw, record_type, source_registry):
        self.raw = raw
        self.record_type = record_type
        self.source_registry = source_registry
        self.is_clue = record_type == "MODEL_CLUE"
        self.is_artifact = record_type == "ARTIFACT"
        if record_type == "MODEL_REVISION":
            self.project_id = _check_pid(raw["project_id"])
            self.id = raw["id"]
            self.revision = raw["revision"]
            self.record_digest = raw["digest"]
            self.asset_id = None
            self.model_id = _str_or_none(raw.get("model_id"), 512) or self.id
            self.raw_kind = raw.get("artifact_kind") if isinstance(raw.get("artifact_kind"), str) else None
            self.path = raw.get("path") if isinstance(raw.get("path"), str) else None
            self.parent_id = None
            self.recipe_digest = None
            self.dataset_digest = None
            self.evaluation_digest = None
            self.artifact_digest = None
            self.header_summary = raw.get("header_summary") if isinstance(raw.get("header_summary"), dict) else None
            self.bytes_verified = raw.get("bytes_verified") is True
            self.availability = _str_or_none(raw.get("availability"))
            self.state = _str_or_none(raw.get("state"))
            self.usable = raw.get("usable") if type(raw.get("usable")) is bool else None
            self.license = raw.get("license") if isinstance(raw.get("license"), str) else None
            self.license_source = raw.get("license_source") if isinstance(raw.get("license_source"), str) else None
            self.license_info = raw.get("license_info") if isinstance(raw.get("license_info"), dict) else {}
            self.commit = _str_or_none(raw.get("commit"))
            self.source_revision = _str_or_none(raw.get("source_revision")) or _str_or_none(raw.get("source_revision"))
            self.requested_revision = _str_or_none(raw.get("requested_revision"))
            self.source = raw.get("source") if isinstance(raw.get("source"), dict) else None
            self.source_kind = _str_or_none(raw.get("source_kind"))
            self.manifest_digest = _hex64_or_none(raw.get("manifest_digest"))
            self.config_digest = _hex64_or_none(raw.get("config_digest"))
            self.preview_digest = _hex64_or_none(raw.get("preview_digest"))
            self.model_type = _str_or_none(raw.get("model_type"), 128)
            self.architectures = [x for x in raw.get("architectures", []) if isinstance(x, str)][:32] if isinstance(raw.get("architectures"), list) else []
            self.formats = [x for x in raw.get("formats", []) if isinstance(x, str)] if isinstance(raw.get("formats"), list) else []
            self.expected_shard_count = _int_or_none(raw.get("expected_shard_count"))
            self.index_status = _str_or_none(raw.get("index_status")) or "NOT_PRESENT"
            self.missing_shards = [x for x in raw.get("missing_shards", []) if isinstance(x, str)] if isinstance(raw.get("missing_shards"), list) else []
            self.created_at = raw.get("created_at") if isinstance(raw.get("created_at"), str) else None
        elif record_type == "ARTIFACT":
            self.project_id = _check_pid(raw["project"])
            self.id = raw["asset_id"]
            self.revision = None
            self.asset_id = raw["asset_id"]
            self.record_digest = raw["asset_id"]
            self.model_id = _str_or_none(raw.get("model_id"), 512) or (Path(raw["path"]).name if raw.get("path") else self.id[:12])
            self.raw_kind = raw["kind"]
            self.path = raw["path"]
            self.parent_id = raw.get("parent_id")
            self.recipe_digest = _hex64_or_none(raw.get("recipe_digest"))
            self.dataset_digest = _hex64_or_none(raw.get("dataset_digest"))
            self.evaluation_digest = _hex64_or_none(raw.get("evaluation_digest"))
            self.artifact_digest = raw.get("artifact_digest")
            self.header_summary = None
            self.bytes_verified = False
            self.availability = _str_or_none(raw.get("availability")) or "NOT_RECHECKED"
            self.state = self.availability
            self.usable = None
            self.license = None
            self.license_source = None
            self.license_info = {}
            self.commit = None
            self.source_revision = None
            self.requested_revision = None
            self.source = {"kind": "local", "locator": self.path, "revision": None}
            self.source_kind = "LOCAL_ARTIFACT"
            self.manifest_digest = None
            self.config_digest = None
            self.preview_digest = None
            self.model_type = None
            self.architectures = []
            self.formats = sorted({p["path"].rsplit(".", 1)[-1].lower() for p in raw["files"]
                                   if isinstance(p, dict) and isinstance(p.get("path"), str) and "." in p["path"]})
            self.expected_shard_count = None
            self.index_status = "NOT_PRESENT"
            self.missing_shards = []
            self.created_at = None
        else:  # MODEL_CLUE
            self.project_id = _check_pid(raw["project_id"])
            self.id = raw["clue_id"]
            self.revision = None
            self.record_digest = raw["clue_id"]
            self.asset_id = None
            src = raw.get("source") if isinstance(raw.get("source"), dict) else {}
            self.model_id = _str_or_none(raw.get("model_id"), 512) or _str_or_none(src.get("locator"), 512) or self.id[:12]
            self.raw_kind = "MODEL_CLUE"
            self.path = raw.get("path") if isinstance(raw.get("path"), str) else None
            self.parent_id = None
            self.recipe_digest = None
            self.dataset_digest = None
            self.evaluation_digest = None
            self.artifact_digest = None
            self.header_summary = None
            self.bytes_verified = False
            self.availability = "CODE_REPOSITORY_CLUE"
            self.state = _str_or_none(raw.get("state")) or "CODE_REPOSITORY_CLUE"
            self.usable = False
            self.license = raw.get("license") if isinstance(raw.get("license"), str) else None
            self.license_source = None
            self.license_info = {}
            self.commit = _str_or_none(raw.get("commit"))
            self.source_revision = _str_or_none(raw.get("source_revision"))
            self.requested_revision = _str_or_none(raw.get("requested_revision"))
            self.source = src or None
            self.source_kind = _str_or_none(raw.get("source_kind"))
            self.manifest_digest = None
            self.config_digest = None
            self.preview_digest = _hex64_or_none(raw.get("preview_digest"))
            self.model_type = None
            self.architectures = []
            self.formats = []
            self.expected_shard_count = 0
            self.index_status = "NOT_PRESENT"
            self.missing_shards = []
            self.created_at = None

        self.category = _normalize_category(self.raw_kind, record_type)
        files = raw.get("files") if isinstance(raw.get("files"), list) else []
        self.files = []
        for f in files:
            if not isinstance(f, dict) or not isinstance(f.get("path"), str):
                continue
            rel = f["path"]
            nbytes = _int_or_none(f.get("bytes"))
            sha = f.get("sha256") if _is_hex64(f.get("sha256")) else None
            role = f.get("role") if isinstance(f.get("role"), str) else (
                "weights" if _is_weights_name(rel) else _import_file_role(rel))
            self.files.append({"path": rel, "bytes": nbytes if nbytes is not None and nbytes >= 0 else 0,
                              "sha256": sha, "role": role})
        self.files.sort(key=lambda x: x["path"])
        manifest_wf = raw.get("weight_files")
        if isinstance(manifest_wf, list) and all(isinstance(x, str) for x in manifest_wf):
            self.weight_files = sorted(set(manifest_wf))
        else:
            self.weight_files = sorted({f["path"] for f in self.files if f["role"] == "weights"})
        if record_type == "ARTIFACT":
            self.formats = sorted({w.rsplit(".", 1)[1].lower() for w in self.weight_files if "." in w})
        if self.expected_shard_count is None:
            self.expected_shard_count = len(self.weight_files)
        self.file_map = {f["path"]: f for f in self.files}
        self.ref = {
            "project_id": self.project_id,
            "kind": "artifact" if self.is_artifact else "model",
            "id": self.id,
            "revision": self.revision,
            "digest": self.record_digest,
        }
        if self.asset_id is not None:
            self.ref["asset_id"] = self.asset_id
        self.node_key = self._make_node_key(self.ref)

    @staticmethod
    def _make_node_key(ref):
        if ref.get("asset_id") or ref.get("kind") == "artifact":
            return f"asset:{ref['project_id']}:{ref['asset_id'] or ref['id']}"
        if ref.get("revision") is not None:
            return f"model:{ref['project_id']}:{ref['id']}@r{ref['revision']}"
        return f"model:{ref['project_id']}:{ref['id']}:{ref['digest']}"


def _is_weights_name(rel):
    low = rel.lower()
    return not low.endswith(".index.json") and low.endswith((".safetensors", ".gguf", ".bin"))


def _coerce_record(raw):
    if isinstance(raw, _Entry):
        return raw
    if isinstance(raw, ModelRevision):
        raw = raw.to_dict()
    elif isinstance(raw, ModelClue):
        raw = raw.to_dict()
    if not isinstance(raw, dict):
        _err("model record must be a dict, ModelRevision or ModelClue")
    if raw.get("record_type") == "MODEL_CLUE" or (isinstance(raw.get("clue_id"), str) and raw.get("kind") == "model_clue"):
        cid = raw.get("clue_id")
        if not _is_hex64(cid):
            _err("invalid model clue id")
        body = {k: v for k, v in raw.items() if k != "clue_id"}
        if digest(body) != cid.lower():
            _err("model clue digest mismatch")
        return _Entry(raw, "MODEL_CLUE", "MODEL_IMPORT")
    if isinstance(raw.get("asset_id"), str) and isinstance(raw.get("artifact_digest"), str) and raw.get("kind") in AR01_TO_CATEGORY:
        aid = raw["asset_id"]
        if not _is_hex64(aid):
            _err("invalid AR01 asset_id")
        if any(k not in raw for k in AR01_BODY_KEYS):
            _err("incomplete AR01 artifact record")
        body = {k: raw[k] for k in AR01_BODY_KEYS}
        if digest(body) != aid.lower():
            _err("AR01 artifact record digest mismatch")
        if raw.get("parent_id") is not None and not _is_hex64(raw.get("parent_id")):
            _err("invalid AR01 parent_id")
        return _Entry(raw, "ARTIFACT", "ARTIFACT")
    if raw.get("kind") == "model" and type(raw.get("revision")) is int and isinstance(raw.get("id"), str) and isinstance(raw.get("digest"), str):
        if not _is_hex64(raw["digest"]):
            _err("invalid model revision digest")
        body = {k: v for k, v in raw.items() if k != "digest"}
        if digest(body) != raw["digest"]:
            _err("model revision digest mismatch")
        if _pos_int(raw["revision"]) is None or raw["project_id"] != raw.get("project_id"):
            _err("invalid model revision number")
        _check_pid(raw["project_id"])
        return _Entry(raw, "MODEL_REVISION", "MODEL_IMPORT")
    _err("unrecognized model record shape (expected ModelRevision, AR01 record or ModelClue)")


# ---------------------------------------------------------------------------
# Candidate pool (project-scoped; cross-project records never enter parent pool).
# ---------------------------------------------------------------------------

class _Pool:
    def __init__(self, project_id, *, registry=None, artifact_registry=None, records=None):
        self.project_id = _check_pid(project_id)
        self.registry = registry
        self.artifact_registry = artifact_registry
        self.entries = {}          # node_key -> _Entry (same project weight/revision entries)
        self.clues = {}            # node_key -> _Entry (same project clues)
        self.config_cache = {}     # node_key -> dict config.json ({} if absent)
        self.adapter_cfg_cache = {}
        self.tensors_cache = {}    # node_key -> (tensors dict|None, meta dict)
        self.from_list_models = set()
        if records is not None:
            for rec in records:
                e = _coerce_record(rec)
                if e.project_id == self.project_id:
                    self._add(e)
        if registry is not None:
            try:
                currents = registry.list_models(self.project_id)
            except Exception as exc:
                raise ModelLineageError("failed to list project models: " + str(exc)[:160]) from exc
            for m in currents:
                e = _coerce_record(m)
                if e.project_id == self.project_id:
                    self._add(e)
                    self.from_list_models.add(e.node_key)
            if hasattr(registry, "list_clues"):
                try:
                    clues = registry.list_clues(self.project_id)
                except Exception:
                    clues = []
                for c in clues:
                    ce = _coerce_record(c)
                    if ce.project_id == self.project_id and ce.is_clue:
                        self.clues[ce.node_key] = ce
        if artifact_registry is not None:
            try:
                cat = artifact_registry.catalog(self.project_id)
            except Exception as exc:
                raise ModelLineageError("failed to read artifact catalog: " + str(exc)[:160]) from exc
            for rec in cat.get("records", []) if isinstance(cat, dict) else []:
                e = _coerce_record(rec)
                if e.project_id == self.project_id and not e.is_clue:
                    self.entries.setdefault(e.node_key, e)

    def _add(self, entry):
        if entry.is_clue:
            self.clues.setdefault(entry.node_key, entry)
        else:
            self.entries.setdefault(entry.node_key, entry)

    def add_loaded(self, entry):
        self._add(entry)
        return entry

    def all_weight_entries(self):
        return sorted(self.entries.values(), key=lambda e: (e.id, -(e.revision or 0), e.node_key))

    def local_json(self, entry, rel, limit=MAX_HEADER):
        if not _safe_rel(rel):
            return None
        if entry.file_map and rel not in entry.file_map and entry.files:
            return None
        if not entry.path:
            return None
        p = Path(entry.path) / rel
        try:
            if not p.is_file() or p.stat().st_size > limit:
                return None
            val = read_json(p, limit=limit)
        except (OSError, ValueError, TypeError, UnicodeError):
            return None
        return val if isinstance(val, dict) else None

    def config(self, entry):
        if entry.node_key not in self.config_cache:
            cfg = self.local_json(entry, "config.json", REG_MAX_HEADER)
            self.config_cache[entry.node_key] = cfg or {}
        return self.config_cache[entry.node_key]

    def adapter_config(self, entry):
        if entry.node_key not in self.adapter_cfg_cache:
            ac = self.local_json(entry, "adapter_config.json", REG_MAX_HEADER)
            self.adapter_cfg_cache[entry.node_key] = ac or {}
        return self.adapter_cfg_cache[entry.node_key]

    def header_tensors(self, entry):
        """Cached header tensor map (no weights loaded): {name: {shape, dtype, elements, bytes, shard, format}}."""
        if entry.node_key in self.tensors_cache:
            return self.tensors_cache[entry.node_key]
        tensors = {}
        root = Path(entry.path) if entry.path else None
        root_ok = bool(root and root.is_dir())
        st_files = [w for w in entry.weight_files if w.lower().endswith(".safetensors") and _safe_rel(w)]
        gguf_files = [w for w in entry.weight_files if w.lower().endswith(".gguf") and _safe_rel(w)]
        other_files = [w for w in entry.weight_files if not (w.lower().endswith(".safetensors") or w.lower().endswith(".gguf"))]
        missing_files = []
        failed_files = []
        if root_ok:
            for w in entry.weight_files:
                if _safe_rel(w) and not (root / w).is_file():
                    missing_files.append(w)
        read_files = [w for w in st_files if w not in missing_files]
        for wf in read_files:
            if root is None:
                failed_files.append(wf)
                continue
            per, err = _read_all_headers(root, [wf])
            if per is None:
                failed_files.append(wf)
                continue
            for name, meta in per.items():
                if name in tensors:
                    failed_files.append(wf)
                    continue
                tensors[name] = {
                    **meta, "name": name, "shard": wf, "format": "safetensors",
                    "is_routed_expert": _is_routed_expert(name),
                    "is_shared_expert": _is_shared_expert(name),
                }
        gguf_meta = {}
        gguf_failed = []
        for gf in gguf_files:
            if gf in missing_files or root is None:
                continue
            gt, gm, gerr = _read_gguf_header_tensors(root / gf)
            if gt is None:
                gguf_failed.append(gf)
                continue
            for name, meta in gt.items():
                if name in tensors:
                    gguf_failed.append(gf)
                    break
                tensors[name] = {**meta, "shard": gf, "format": "gguf"}
            else:
                for k, v in gm.items():
                    gguf_meta.setdefault(k, v)
        res = {
            "tensors": tensors,
            "missing_files": sorted(set(missing_files)),
            "failed_files": sorted(set(failed_files + gguf_failed)),
            "other_files": sorted(other_files),
            "gguf_meta": gguf_meta,
            "root_ok": root_ok,
            "st_files": st_files, "gguf_files": gguf_files,
        }
        self.tensors_cache[entry.node_key] = res
        return res


def _gguf_scalar(field):
    try:
        val = field.contents()
    except Exception:
        return None
    if isinstance(val, (str, bytes)):
        return val.decode("utf-8", errors="replace") if isinstance(val, bytes) else val
    try:
        import numpy as np
        if isinstance(val, np.ndarray):
            if val.size != 1:
                return None
            val = val.reshape(-1)[0]
        if isinstance(val, (np.integer, int)) and not isinstance(val, bool):
            return int(val)
        if isinstance(val, (np.floating, float)):
            f = float(val)
            return f if math.isfinite(f) else None
    except Exception:
        return None
    return None


def _read_gguf_header_tensors(path):
    """Read GGUF metadata + tensor shape/type headers via memmap; close mapping on Windows.

    Returns ({name: {shape, dtype, elements, bytes}}, scalar_meta, None) or (None, {}, err).
    """
    try:
        size = Path(path).stat().st_size
        with Path(path).open("rb") as stream:
            raw = stream.read(24)
        if size < 24 or len(raw) != 24:
            return None, {}, "truncated GGUF header"
        magic, version, tcnt, kvcnt = struct.unpack("<4sIQQ", raw)
        if magic != b"GGUF" or version not in (2, 3) or tcnt > 2_000_000 or kvcnt > 100_000:
            return None, {}, "unsupported or unsafe GGUF header counts"
    except Exception as exc:
        return None, {}, str(exc)[:160]
    reader = None
    try:
        from gguf import GGUFReader, GGMLQuantizationType
        from gguf.constants import GGML_QUANT_SIZES
        reader = GGUFReader(str(path), mode="r")
        meta = {}
        wanted = ("general.architecture", "general.name", "general.file_type", "general.quantization_version")
        for key, field in reader.fields.items():
            if not (key in wanted or (key.count(".") == 1 and key.split(".", 1)[1] in (
                    "block_count", "embedding_length", "feed_forward_length", "context_length",
                    "expert_count", "expert_used_count", "attention.head_count", "attention.head_count_kv"))):
                continue
            # Match suffix keys carefully (attention.head_count has two dots after arch).
            if key not in wanted and not re.fullmatch(
                    r"[^.]+\.(?:block_count|embedding_length|feed_forward_length|context_length|expert_count|expert_used_count|attention\.head_count|attention\.head_count_kv)",
                    key):
                continue
            val = _gguf_scalar(field)
            if val is not None:
                meta[key] = val
        tensors = {}
        for t in reader.tensors:
            name = str(t.name)
            shape = [int(x) for x in t.shape]
            dt = GGMLQuantizationType(int(t.tensor_type)).name
            elements = int(t.n_elements) if hasattr(t, "n_elements") else math.prod(shape)
            block_size, type_size = GGML_QUANT_SIZES[GGMLQuantizationType(int(t.tensor_type))]
            nbytes = (elements // block_size) * type_size if block_size else elements * type_size
            if name in tensors:
                raise ValueError("duplicate tensor name in GGUF")
            tensors[name] = {"shape": shape, "dtype": dt, "elements": int(elements), "bytes": int(nbytes),
                             "name": name, "is_routed_expert": _is_routed_expert(name),
                             "is_shared_expert": _is_shared_expert(name)}
        return tensors, meta, None
    except Exception as exc:
        return None, {}, (type(exc).__name__ + ": " + str(exc))[:200]
    finally:
        if reader is not None:
            mm = getattr(getattr(reader, "data", None), "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Structural / quantization / MoE / adapter computation.
# ---------------------------------------------------------------------------

def _cfg_first(cfg, *names):
    for k in names:
        v = cfg.get(k)
        if type(v) is int and not isinstance(v, bool) and v > 0:
            return v
    return None


def _dtype_breakdown(rows):
    buckets = {}
    for r in rows:
        b = buckets.setdefault(r["dtype"], {"dtype": r["dtype"], "tensor_count": 0,
                                            "stored_elements": 0, "bytes": 0})
        b["tensor_count"] += 1
        b["stored_elements"] += r["elements"]
        b["bytes"] += r["bytes"]
    return [buckets[k] for k in sorted(buckets)]


def _precision_label(dtypes):
    return dtypes[0] if len(dtypes) == 1 else ("MIXED" if dtypes else "UNKNOWN")


def _is_routed_expert(name):
    return EXPERT.search(name) is not None


def _is_shared_expert(name):
    parts = name.lower().split(".")
    return ("shared_experts" in parts or "shared_expert" in parts) and not _is_routed_expert(name)


def _build_layers_and_structure(entry, pool):
    cfg_raw = pool.config(entry)
    cfg = cfg_raw.get("text_config") if isinstance(cfg_raw.get("text_config"), dict) else cfg_raw
    qcfg = cfg.get("quantization_config") if isinstance(cfg.get("quantization_config"), dict) else (
        cfg_raw.get("quantization_config") if isinstance(cfg_raw.get("quantization_config"), dict) else None)

    if entry.is_clue:
        empty_q = _quantization_block(entry, {}, qcfg, False, [], None, raw_config=cfg_raw)
        return {
            "config": _config_summary(cfg, {}, entry.model_type, entry.architectures),
            "layers": {"state": "CLUE_ONLY", "basis": "NONE", "items": [], "non_layer": [],
                       "layer_count": 0, "indexed_stored_elements": 0, "non_layer_stored_elements": 0,
                       "observed_stored_elements": 0, "complete": False, "index_verified": None,
                       "dtypes": [], "missing_weight_files": [], "unlocated_tensor_count": None,
                       "reasons": ["CODE_REPOSITORY_CLUE_NO_MODEL_WEIGHTS"]},
            "structure": {"family": "DENSE_OR_UNSPECIFIED", "structure_known": False,
                          "scope": "CLUE_ONLY", "state": "CLUE_ONLY", "stored_elements": None,
                          "unique_parameters": None, "active_parameters": None,
                          "parameter_basis": "UNAVAILABLE", "payload_bytes": None, "disk_bytes": 0,
                          "tensor_count": None, "dtypes": [], "non_float_storage": None,
                          "quantized_or_non_float": None, "formats": [], "header_ok": False,
                          "header_error": None, "estimated_weight_bytes": {}, "native_load": "NOT_RUN",
                          "runnable": False, "training_authorized": False, "issues": ["CODE_REPOSITORY_CLUE_ONLY"]},
            "quantization": empty_q, "moe": _empty_moe(),
            "layer_expert_counts": [], "header_complete": False, "tensors_info": {},
        }

    h = pool.header_tensors(entry)
    tensors = h["tensors"]
    gguf_meta = h["gguf_meta"]
    formats = list(entry.formats) or sorted({w.rsplit(".", 1)[1].lower() for w in entry.weight_files if "." in w})

    # Shard index verification (weight_map names and exact shard assignment).
    weight_map = None
    index_error = None
    for f in entry.files:
        if f["role"] == "index" or f["path"] == "model.safetensors.index.json":
            idx = pool.local_json(entry, f["path"], REG_MAX_HEADER)
            if idx is None or not isinstance(idx.get("weight_map"), dict):
                index_error = "SHARD_INDEX_UNREADABLE_OR_INVALID"
            else:
                weight_map = idx["weight_map"]
            break

    index_verified = None
    index_ok = True
    unlocated = None
    if index_error is not None:
        index_verified = False
        index_ok = False
    elif weight_map is not None:
        index_verified = True
        index_names = set(weight_map.keys())
        found_names = set(tensors.keys())
        unlocated = len(index_names - found_names)
        wrong_assignment = any(
            name in found_names and isinstance(weight_map.get(name), str) and weight_map[name] != tensors[name]["shard"]
            for name in index_names & found_names)
        if index_names != found_names or wrong_assignment:
            index_ok = False

    expected_wf_count = len(entry.weight_files)
    has_any_tensors = bool(tensors)
    headers_complete = bool(
        has_any_tensors and expected_wf_count > 0
        and not h["missing_files"] and not h["failed_files"] and not h["other_files"]
        and index_ok and not index_error
        and (not h["st_files"] or len([n for n, t in tensors.items() if t["format"] == "safetensors"]) > 0)
    )
    if headers_complete and not (h["st_files"] or h["gguf_files"]):
        headers_complete = False

    # Config summary (config.json first, GGUF KV metadata fallback for absent keys).
    arch_from_gguf = gguf_meta.get("general.architecture")
    model_type_cfg = cfg.get("model_type") if isinstance(cfg.get("model_type"), str) else raw_model_type(entry)
    if model_type_cfg is None and isinstance(arch_from_gguf, str):
        model_type_cfg = arch_from_gguf
    architectures = entry.architectures or ([x for x in cfg.get("architectures", []) if isinstance(x, str)]
                                            if isinstance(cfg.get("architectures"), list) else [])
    cfg_summary = _config_summary(cfg, gguf_meta, model_type_cfg, architectures)

    # Per-tensor grouping into layers and non-layer module groups.
    layer_buckets = {}
    nonlayer_buckets = {}
    expert_indices_global = set()
    layer_expert_sets = {}
    packed_gguf_observed = False
    for name, t in tensors.items():
        m = LAYER_RE.search(name)
        is_named_expert = _is_routed_expert(name)
        if is_named_expert:
            ex_id = int(EXPERT.search(name).group(1))
            expert_indices_global.add(ex_id)
        elif t["format"] == "gguf" and any(k in name for k in ("_exps", "_exp.")):
            packed_gguf_observed = True
        if m is not None:
            idx = int(m.group(1))
            module = name[:m.end(1)]
            key = (idx, module)
            b = layer_buckets.setdefault(key, {"index": idx, "module": module, "rows": [], "shards": set(),
                                               "experts": set(), "packed": False})
            b["rows"].append(t)
            b["shards"].add(t["shard"])
            if is_named_expert:
                b["experts"].add(int(EXPERT.search(name).group(1)))
            elif t["format"] == "gguf" and any(k in name for k in ("_exps", "_exp.")):
                b["packed"] = True
        else:
            module = name.rsplit(".", 1)[0] if "." in name else name
            nb = nonlayer_buckets.setdefault(module, {"module": module, "category": _category(name),
                                                      "rows": [], "shards": set()})
            nb["rows"].append(t)
            nb["shards"].add(t["shard"])

    layer_rows = []
    for key in sorted(layer_buckets.keys()):
        b = layer_buckets[key]
        rows = b["rows"]
        total_el = sum(r["elements"] for r in rows)
        total_bytes = sum(r["bytes"] for r in rows)
        dtypes = sorted({r["dtype"] for r in rows})
        cats = {k: 0 for k in ("attention", "ffn", "experts", "embedding", "output", "normalization", "other")}
        for r in rows:
            cat = _category(r["name"])
            cats[cat] = cats.get(cat, 0) + r["elements"]
        ex_el = sum(r["elements"] for r in rows if r.get("is_routed_expert"))
        sh_el = sum(r["elements"] for r in rows if r.get("is_shared_expert"))
        missing_cnt = 0
        if weight_map is not None:
            prefix = b["module"] + "."
            missing_cnt = sum(1 for wn in weight_map if wn.startswith(prefix) and wn not in tensors)
        layer_complete = headers_complete and missing_cnt == 0
        if b["packed"]:
            ex_obs = "PACKED_GGUF"
            ex_cnt = 0
        elif b["experts"]:
            ex_obs = "NAMED_TENSORS"
            ex_cnt = len(b["experts"])
        else:
            ex_obs = "NONE"
            ex_cnt = 0
        layer_rows.append({
            "index": b["index"], "module": b["module"], "tensor_count": len(rows),
            "stored_elements": total_el, "payload_bytes": total_bytes,
            "parameter_basis": "STORED_TENSOR_ELEMENTS_NOT_DEDUPED", "unique_parameters": None,
            "dtypes": dtypes, "precision": _precision_label(dtypes),
            "dtype_breakdown": _dtype_breakdown(rows),
            "categories": cats,
            "expert_elements": ex_el, "shared_expert_elements": sh_el,
            "non_expert_elements": total_el - ex_el - sh_el,
            "observed_expert_count": ex_cnt, "expert_observation": ex_obs,
            "shards": sorted(b["shards"]), "missing_tensor_count": missing_cnt,
            "complete": layer_complete,
        })

    nonlayer_rows = []
    for module in sorted(nonlayer_buckets.keys()):
        b = nonlayer_buckets[module]
        rows = b["rows"]
        dtypes = sorted({r["dtype"] for r in rows})
        nonlayer_rows.append({
            "module": module, "category": b["category"], "tensor_count": len(rows),
            "stored_elements": sum(r["elements"] for r in rows),
            "payload_bytes": sum(r["bytes"] for r in rows),
            "dtypes": dtypes, "precision": _precision_label(dtypes),
            "dtype_breakdown": _dtype_breakdown(rows), "shards": sorted(b["shards"]),
        })

    indexed_el = sum(r["stored_elements"] for r in layer_rows)
    nonlayer_el = sum(r["stored_elements"] for r in nonlayer_rows)
    observed_el = indexed_el + nonlayer_el
    observed_payload = sum(r["payload_bytes"] for r in layer_rows) + sum(r["payload_bytes"] for r in nonlayer_rows)
    dtypes_all = sorted({r["dtype"] for r in tensors.values()}) if tensors else (
        sorted(hs_dtypes(entry)) if entry.header_summary else [])

    layer_reasons = []
    if h["missing_files"]:
        layer_reasons.append("WEIGHT_FILES_MISSING_ON_DISK")
    if h["failed_files"]:
        layer_reasons.append("WEIGHT_HEADERS_UNREADABLE")
    if h["other_files"]:
        layer_reasons.append("NON_SAFETENSORS_NON_GGUF_WEIGHTS_NOT_PARSED")
    if index_error:
        layer_reasons.append(index_error)
    elif weight_map is not None and not index_ok:
        layer_reasons.append("SHARD_INDEX_TENSOR_OR_ASSIGNMENT_MISMATCH")
    if not expected_wf_count:
        layer_reasons.append("NO_WEIGHT_FILES_RECORDED")
    if not has_any_tensors and not layer_reasons:
        layer_reasons.append("NO_TENSOR_HEADERS_OBSERVED")

    layers_state = "OBSERVED" if headers_complete else ("PARTIAL" if has_any_tensors else "UNAVAILABLE")
    basis = "SAFETENSORS_HEADERS" if h["st_files"] else ("GGUF_TENSOR_HEADERS" if h["gguf_files"] else "NONE")
    layers_block = {
        "state": layers_state, "basis": basis, "items": layer_rows, "non_layer": nonlayer_rows,
        "layer_count": len(layer_rows), "indexed_stored_elements": indexed_el,
        "non_layer_stored_elements": nonlayer_el, "observed_stored_elements": observed_el,
        "complete": headers_complete, "index_verified": index_verified,
        "dtypes": dtypes_all, "missing_weight_files": h["missing_files"],
        "unlocated_tensor_count": unlocated, "reasons": layer_reasons,
    }

    # Structure summary mirrors inspector.py semantics (totals None unless complete).
    arch_name = cfg_summary.get("model_type") if isinstance(cfg_summary.get("model_type"), str) else gguf_meta.get("general.architecture")
    gguf_prefix = (arch_name + ".") if isinstance(arch_name, str) and arch_name else None
    gkey = lambda suffix: (gguf_meta.get(gguf_prefix + suffix) if gguf_prefix else None)
    expert_cfg = _cfg_first(cfg, "num_local_experts", "num_experts", "n_routed_experts") or _pos_int(gkey("expert_count"))
    top_k_cfg = _cfg_first(cfg, "num_experts_per_tok", "num_experts_per_token", "moe_top_k") or _pos_int(gkey("expert_used_count"))
    shared_cfg = _cfg_first(cfg, "n_shared_experts", "num_shared_experts")
    observed_moe = bool(expert_indices_global) or any(r["expert_elements"] > 0 for r in layer_rows) or packed_gguf_observed
    is_moe = bool(expert_cfg or observed_moe)
    structure_issues = list(layer_reasons)
    if entry.is_clue:
        structure_issues.append("CODE_REPOSITORY_CLUE_ONLY")
    st_state = "NO_WEIGHTS" if not expected_wf_count else ("COMPLETE_METADATA" if headers_complete else "PARTIAL_METADATA")
    structure_block = {
        "family": "MOE" if is_moe else "DENSE_OR_UNSPECIFIED",
        "structure_known": headers_complete,
        "scope": "HEADER_METADATA_ONLY",
        "state": st_state,
        "stored_elements": observed_el if headers_complete else None,
        "unique_parameters": None,
        "active_parameters": None,
        "parameter_basis": "STORED_TENSOR_ELEMENTS_NOT_DEDUPED" if headers_complete else "UNAVAILABLE",
        "payload_bytes": observed_payload if headers_complete else None,
        "disk_bytes": sum(entry.file_map[w]["bytes"] for w in entry.weight_files if w in entry.file_map),
        "tensor_count": len(tensors) if has_any_tensors else (_int_or_none((entry.header_summary or {}).get("tensor_count"))),
        "dtypes": dtypes_all,
        "non_float_storage": (any(dt not in FLOAT_DTYPES for dt in dtypes_all) if (has_any_tensors or qcfg) else None),
        "quantized_or_non_float": None,  # filled after quantization block
        "formats": sorted(set(formats)),
        "header_ok": headers_complete,
        "header_error": None,
        "estimated_weight_bytes": {},
        "native_load": "NOT_RUN",
        "runnable": False,
        "training_authorized": False,
        "issues": sorted(set(structure_issues)),
    }

    quant_block = _quantization_block(entry, tensors, qcfg, has_any_tensors, dtypes_all, pool, raw_config=cfg_raw)
    structure_block["quantized_or_non_float"] = (
        bool(quant_block["quantized"] or structure_block["non_float_storage"])
        if (quant_block["quantized"] is not None or structure_block["non_float_storage"] is not None) else None)

    moe_issues = []
    layer_expert_counts = [r["observed_expert_count"] for r in layer_rows if r["expert_observation"] == "NAMED_TENSORS"]
    if layer_rows and layer_expert_counts and expert_cfg is not None:
        if any(c != expert_cfg for c in layer_expert_counts):
            moe_issues.append("EXPERT_COUNT_MISMATCH")
    expert_consistency = "UNKNOWN"
    if moe_issues:
        expert_consistency = "MISMATCH"
    elif layer_expert_counts and expert_cfg is not None:
        expert_consistency = "MATCH"
    elif is_moe and not h["missing_files"] and has_any_tensors and not layer_expert_counts and packed_gguf_observed:
        expert_consistency = "UNKNOWN"

    moe_block = {
        "is_moe": is_moe,
        "configured_experts": expert_cfg,
        "experts_per_token": top_k_cfg,
        "configured_shared_experts": shared_cfg,
        "observed_expert_indices": sorted(expert_indices_global) if not h["missing_files"] and tensors else sorted(expert_indices_global),
        "observed_expert_count": len(expert_indices_global) if expert_indices_global else (0 if (has_any_tensors and not packed_gguf_observed) else None),
        "min_layer_experts": min(layer_expert_counts) if layer_expert_counts else None,
        "max_layer_experts": max(layer_expert_counts) if layer_expert_counts else None,
        "expert_observation": "NAMED_TENSORS" if expert_indices_global else ("PACKED_TENSORS" if packed_gguf_observed else "NONE"),
        "expert_consistency": expert_consistency,
        "active_parameters": None,
        "active_parameters_basis": "NOT_INFERRED_FROM_HEADERS",
        "issues": moe_issues,
    }
    return {
        "config": cfg_summary, "layers": layers_block, "structure": structure_block,
        "quantization": quant_block, "moe": moe_block,
        "layer_expert_counts": layer_expert_counts, "header_complete": headers_complete,
        "tensors_info": h,
    }


def raw_model_type(entry):
    mt = _str_or_none(entry.raw.get("model_type"), 128) if isinstance(entry.raw, dict) else None
    return mt


def hs_dtypes(entry):
    hs = entry.header_summary or {}
    d = hs.get("dtypes")
    return [x for x in d if isinstance(x, str)] if isinstance(d, list) else []


def _empty_moe():
    return {"is_moe": False, "configured_experts": None, "experts_per_token": None,
            "configured_shared_experts": None, "observed_expert_indices": [], "observed_expert_count": None,
            "min_layer_experts": None, "max_layer_experts": None, "expert_observation": "NONE",
            "expert_consistency": "UNKNOWN", "active_parameters": None,
            "active_parameters_basis": "NOT_INFERRED_FROM_HEADERS", "issues": []}


def _config_summary(cfg, gguf_meta, model_type_fallback=None, architectures_fallback=None):
    gguf_meta = gguf_meta or {}
    arch = gguf_meta.get("general.architecture") if gguf_meta else None
    pref = (arch + ".") if isinstance(arch, str) and arch else None
    g = lambda s: gguf_meta.get(pref + s) if pref else None
    mt = (cfg.get("model_type") if isinstance(cfg.get("model_type"), str) else None) or model_type_fallback or (arch if isinstance(arch, str) else None)
    archs = architectures_fallback if architectures_fallback is not None else (
        [x for x in cfg.get("architectures", []) if isinstance(x, str)] if isinstance(cfg.get("architectures"), list) else [])
    return {
        "basis": "CONFIG_JSON" if cfg else ("GGUF_METADATA" if gguf_meta else "NONE"),
        "model_type": mt,
        "architectures": list(archs or []),
        "layers": _cfg_first(cfg, "num_hidden_layers", "n_layer", "num_layers") or _pos_int(g("block_count")),
        "hidden_size": _cfg_first(cfg, "hidden_size", "n_embd", "d_model") or _pos_int(g("embedding_length")),
        "intermediate_size": _cfg_first(cfg, "intermediate_size", "ffn_dim", "n_inner") or _pos_int(g("feed_forward_length")),
        "attention_heads": _cfg_first(cfg, "num_attention_heads", "n_head") or _pos_int(g("attention.head_count")),
        "kv_heads": _cfg_first(cfg, "num_key_value_heads") or _pos_int(g("attention.head_count_kv")),
        "context": _cfg_first(cfg, "max_position_embeddings", "n_positions", "max_sequence_length") or _pos_int(g("context_length")),
        "vocab_size": _cfg_first(cfg, "vocab_size"),
        "torch_dtype": _str_or_none(cfg.get("torch_dtype"), 64) or _str_or_none(cfg.get("dtype"), 64),
        "tie_word_embeddings": cfg.get("tie_word_embeddings") if type(cfg.get("tie_word_embeddings")) is bool else None,
        "is_encoder_decoder": cfg.get("is_encoder_decoder") if type(cfg.get("is_encoder_decoder")) is bool else None,
    }


def _quantization_block(entry, tensors, qcfg, has_any_tensors, dtypes_all, pool=None, raw_config=None):
    tensors = tensors or {}
    dtypes_all = list(dtypes_all or [])
    raw_config = raw_config or {}
    qjson = None
    if pool is not None and not entry.is_clue:
        qjson = pool.local_json(entry, "quantization.json", 4 * 1024 * 1024)
    declared_cfg = qcfg if isinstance(qcfg, dict) and qcfg else None
    bits = _pos_int(declared_cfg.get("bits")) if declared_cfg else None
    if bits is None and isinstance(qjson, dict):
        bits = _pos_int(qjson.get("bit_width")) or _pos_int(qjson.get("bits"))
    if bits is not None and bits > 64:
        bits = None
    group_size = _pos_int(declared_cfg.get("group_size")) if declared_cfg else None
    quant_method = _str_or_none(declared_cfg.get("quant_method"), 64) if declared_cfg else None
    if quant_method is None and isinstance(qjson, dict):
        quant_method = _str_or_none(qjson.get("method"), 64) or _str_or_none(qjson.get("quant_method"), 64)

    non_float_dtypes = sorted(dt for dt in dtypes_all if dt not in FLOAT_DTYPES) if dtypes_all else []
    non_float_tensors = [t for t in tensors.values() if t["dtype"] in non_float_dtypes] if tensors else []
    gguf_quant_types = sorted(dt for dt in dtypes_all if GGUF_QUANT_RE.match(dt))
    quant_name_parts = {"qweight", "qzeros", "scales", "weight_scale"}
    quant_named_count = sum(1 for n in tensors if any(p in quant_name_parts for p in n.split("."))) if tensors else 0
    scales_present = (any(any(p in {"scales", "qzeros", "weight_scale", "weight_scale_inv"} for p in n.split(".")) for n in tensors)
                      if tensors else None)
    akind_quant = entry.category == "QUANTIZED"

    if entry.is_clue:
        qstate = "UNKNOWN"
        quantized = None
        non_float_storage = None
    else:
        if declared_cfg or qjson or akind_quant or gguf_quant_types or quant_named_count > 0:
            quantized = True
        elif has_any_tensors or raw_config or entry.category is not None:
            quantized = False
        else:
            quantized = None
        non_float_storage = (bool(non_float_dtypes) if has_any_tensors or dtypes_all else (True if declared_cfg else None))
        sources = []
        if declared_cfg:
            sources.append("config.quantization_config")
        if qjson:
            sources.append("quantization.json")
        if akind_quant:
            sources.append("artifact_kind")
        if gguf_quant_types:
            sources.append("gguf.quant_types")
        if quant_named_count:
            sources.append("tensor_names")
        if non_float_dtypes:
            sources.append("header_dtypes")
        qstate = ("DECLARED_AND_OBSERVED" if (declared_cfg or qjson or akind_quant) and (gguf_quant_types or quant_named_count or non_float_dtypes)
                  else "DECLARED" if (declared_cfg or qjson or akind_quant)
                  else "OBSERVED_NON_FLOAT" if (gguf_quant_types or quant_named_count or non_float_dtypes)
                  else "NOT_OBSERVED" if quantized is False else "UNKNOWN")

    notes = []
    if bits is None and quantized:
        notes.append("量化位宽 bits 未在元数据中声明，不根据文件名或张量类型猜测位宽")
    notes.append("精度列表来自权重头部 dtype / GGML 类型；含 scales/qzeros 时层内 precision 标为 MIXED")

    return {
        "quantized": quantized,
        "non_float_storage": non_float_storage,
        "state": qstate,
        "quant_method": quant_method,
        "bits": bits,
        "group_size": group_size,
        "weight_dtypes": list(dtypes_all),
        "non_float_dtypes": non_float_dtypes if (tensors or dtypes_all) else [],
        "non_float_tensor_count": len(non_float_tensors) if tensors else None,
        "non_float_stored_elements": sum(t["elements"] for t in non_float_tensors) if tensors else None,
        "scales_or_qzeros_present": scales_present,
        "declared_config": _json_safe(declared_cfg) if declared_cfg else None,
        "quantization_json": _json_safe(qjson) if isinstance(qjson, dict) else None,
        "sources": sources if not entry.is_clue else [],
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Files and live verification.
# ---------------------------------------------------------------------------

def _build_files_and_verification(entry, pool, verify_bytes, check_files, capabilities, root_ref):
    files_block = {
        "state": "NOT_RECHECKED", "path": entry.path, "path_exists": None,
        "file_count": len(entry.files), "total_bytes": sum(f["bytes"] for f in entry.files),
        "record_total_bytes": _int_or_none(entry.raw.get("total_bytes")) if isinstance(entry.raw, dict) else None,
        "weight_file_count": len(entry.weight_files),
        "weight_bytes": sum(entry.file_map[w]["bytes"] for w in entry.weight_files if w in entry.file_map),
        "weight_files": list(entry.weight_files), "formats": sorted(entry.formats),
        "shards": list(entry.weight_files), "shard_count": len(entry.weight_files),
        "expected_shard_count": entry.expected_shard_count,
        "missing_shards": list(entry.missing_shards), "index_status": entry.index_status,
        "manifest_digest": entry.manifest_digest, "items": [], "reasons": [],
    }
    ver_issues = []
    if entry.is_clue:
        files_block["state"] = "CLUE_ONLY"
        files_block["reasons"] = ["CODE_REPOSITORY_CLUE_FILES"]
        for f in entry.files:
            files_block["items"].append(_file_row(entry, f, None, None, None, False, capabilities, root_ref))
        return files_block, False, {
            "checked": False, "state": "CLUE_ONLY", "issues": ["CODE_REPOSITORY_CLUE_ONLY"], "rechecked": False,
            "bytes_verified": False,
        }

    root = Path(entry.path) if entry.path else None
    root_ok = root.is_dir() if root is not None else None
    files_block["path_exists"] = root_ok
    bad_paths = []
    missing_weight_on_disk = []
    present_weight_paths = set()
    file_rows = []
    for f in entry.files:
        rel = f["path"]
        safe = _safe_rel(rel)
        present = None
        size_match = None
        byte_verified = None
        if root_ok and safe:
            p = root / rel
            try:
                present = p.is_file()
                size_match = (p.stat().st_size == f["bytes"]) if present else False
            except OSError:
                present = False
                size_match = False
            if f["role"] == "weights" and present:
                present_weight_paths.add(rel)
            if not present or not size_match:
                bad_paths.append(rel)
                if f["role"] == "weights":
                    missing_weight_on_disk.append(rel)
            if verify_bytes and present and size_match:
                try:
                    byte_verified = bool(f["sha256"] and _sha256_path(p) == f["sha256"])
                except OSError:
                    byte_verified = False
                if not byte_verified:
                    bad_paths.append(rel)
            elif verify_bytes:
                byte_verified = False
        elif not root_ok and root_ok is not None:
            present = False
            size_match = False
            byte_verified = False if verify_bytes else None
            bad_paths.append(rel)
            if f["role"] == "weights":
                missing_weight_on_disk.append(rel)
        file_rows.append(_file_row(entry, f, present, size_match, byte_verified, verify_bytes, capabilities, root_ref))

    # Shard index expectations from disk if index readable.
    expected_shards_from_index = []
    if root_ok:
        for f in entry.files:
            if f["role"] == "index" and _safe_rel(f["path"]):
                idx = pool.local_json(entry, f["path"], REG_MAX_HEADER)
                wm = idx.get("weight_map") if idx else None
                if isinstance(wm, dict):
                    expected_shards_from_index = sorted(set(v for v in wm.values() if isinstance(v, str)))
                break
    expected_count = len(expected_shards_from_index) if expected_shards_from_index else (entry.expected_shard_count or len(entry.weight_files))
    missing_shards = set(entry.missing_shards) | set(missing_weight_on_disk)
    if expected_shards_from_index and root_ok:
        for s in expected_shards_from_index:
            if s not in present_weight_paths:
                missing_shards.add(s)
    missing_shards_sorted = sorted(missing_shards)

    if not root_ok:
        files_block["state"] = "MODEL_ROOT_MISSING" if root_ok is False else "NOT_RECHECKED"
        live_ok = False if root_ok is False else bool(entry.bytes_verified)
    elif verify_bytes:
        files_block["state"] = "BYTES_VERIFIED" if not bad_paths and not missing_shards_sorted and entry.weight_files else "MISSING_OR_CHANGED"
        live_ok = files_block["state"] == "BYTES_VERIFIED"
    else:
        files_block["state"] = "MISSING_OR_CHANGED" if (bad_paths or missing_shards_sorted) else "PRESENT_SIZE_MATCH"
        live_ok = files_block["state"] == "PRESENT_SIZE_MATCH"

    if entry.usable is False:
        live_ok = False
    if missing_shards_sorted:
        ver_issues.append("MISSING_SHARDS")
    if bad_paths:
        ver_issues.append("MODEL_FILES_MISSING_OR_CHANGED")
    if not root_ok:
        ver_issues.append("MODEL_ROOT_MISSING")
    files_block["file_count"] = len(file_rows)
    files_block["total_bytes"] = sum(r["bytes"] for r in file_rows)
    files_block["weight_bytes"] = sum(r["bytes"] for r in file_rows if r["role"] == "weights")
    files_block["missing_shards"] = missing_shards_sorted
    files_block["expected_shard_count"] = expected_count
    files_block["items"] = file_rows
    files_block["reasons"] = sorted(set(ver_issues))
    bytes_verified_now = bool(verify_bytes and live_ok) or (bool(entry.bytes_verified) and live_ok and not verify_bytes)
    verification = {
        "checked": bool(check_files and root_ok),
        "state": files_block["state"],
        "issues": sorted(set(ver_issues)),
        "rechecked": bool(verify_bytes),
        "bytes_verified": bytes_verified_now,
    }
    return files_block, live_ok, verification


def _file_row(entry, f, present, size_match, byte_verified, do_hash, capabilities, root_ref):
    is_shard = f["role"] == "weights" and LAYER_OR_SHARD_FILE_RE.search(f["path"].rsplit("/", 1)[-1]) is not None
    href = None
    enabled = False
    status = "NOT_CONNECTED"
    reason = "受控文件读取接口未接通（未提供已验证的服务端文件读取路由）"
    codes = ["FILE_READ_NOT_CONNECTED"]
    if capabilities.get("file_read") is True:
        codes = []
        if not _safe_rel(f["path"]):
            status = "BLOCKED"
            reason = "文件相对路径不合法，拒绝生成读取链接"
            codes.append("UNSAFE_FILE_PATH")
        elif present is False:
            status = "BLOCKED"
            reason = "文件在当前磁盘上缺失，无法读取"
            codes.append("FILE_MISSING_ON_DISK")
        else:
            status = "READY"
            enabled = True
            reason = None
            pid_q = quote(entry.project_id, safe="")
            rid_q = quote(root_ref["id"], safe="")
            href = f"/api/v1/projects/{pid_q}/models/{rid_q}/files?path={quote(f['path'], safe='')}"
            if root_ref.get("revision") is not None:
                href += f"&revision={root_ref['revision']}"
    return {
        "path": f["path"], "name": f["path"].rsplit("/", 1)[-1], "role": f["role"],
        "bytes": f["bytes"], "sha256": f["sha256"], "is_shard": is_shard,
        "present_on_disk": present, "size_matches": size_match,
        "byte_verified": byte_verified,
        "link": _link("file", "ACTION", status, enabled, href=href, reason=reason, reasons=codes, require_href=True),
    }


LAYER_OR_SHARD_FILE_RE = re.compile(r"(?:-\d+-of-\d+\.(?:safetensors|gguf|bin)\Z)|(?:^adapter_model\.safetensors\Z)|(?:^model\.safetensors\Z)|(?:^packed\.safetensors\Z)")


# ---------------------------------------------------------------------------
# Parent matching / wrong-base rejection / DAG lineage builder.
# ---------------------------------------------------------------------------

def _norm_path_key(p):
    return os.path.normcase(os.path.normpath(str(p)))


def _declared_base_matches(declared, entry):
    if not isinstance(declared, str) or not declared.strip():
        return False
    raw = declared.strip()
    d = raw.replace("\\", "/").rstrip("/")
    for prefix in ("https://huggingface.co/", "http://huggingface.co/"):
        if d.lower().startswith(prefix):
            d = d[len(prefix):].split("?")[0].split("#")[0].rstrip("/")
            break
    cands = []
    if entry.model_id:
        cands.append(entry.model_id.replace("\\", "/").rstrip("/"))
    if entry.source and isinstance(entry.source.get("locator"), str):
        cands.append(entry.source["locator"].replace("\\", "/").rstrip("/"))
    cands.append(entry.id)
    for c in cands:
        if not c:
            continue
        if d == c:
            return True
        if HF_REPO_RE.fullmatch(d) and HF_REPO_RE.fullmatch(c) and d.lower() == c.lower():
            return True
    if entry.path and _norm_path_key(raw) == _norm_path_key(entry.path):
        return True
    is_path_like = raw.startswith(("/", "\\", "./", "../")) or bool(re.match(r"^[A-Za-z]:[\\/]", raw)) or "\\" in raw
    if is_path_like and entry.path:
        base_name = d.split("/")[-1] if d else ""
        if base_name and base_name == Path(entry.path).name:
            return True
    return False


def _ref_matches_entry(ref_value, entry):
    """Does an edge/ref selector target this exact entry revision (or entity when unpinned)?"""
    try:
        r = normalize_model_ref(ref_value, default_project_id=entry.project_id)
    except ModelLineageError:
        return False
    if r["project_id"] != entry.project_id:
        return False
    if entry.is_artifact:
        id_ok = (r["asset_id"] == entry.asset_id) or (r["id"] == entry.asset_id) or (r["id"] == entry.id)
    else:
        id_ok = r["id"] == entry.id and r["kind"] == "model"
    if not id_ok:
        return False
    if r["revision"] is not None and r["revision"] != entry.revision:
        return False
    if r["digest"] is not None and r["digest"] != entry.record_digest:
        return False
    return True


def _entry_candidate_summary(entry):
    if entry is None:
        return None
    return {"id": entry.id, "model_id": entry.model_id, "artifact_kind": entry.category,
            "revision": entry.revision, "digest": entry.record_digest, "asset_id": entry.asset_id}


class _LineageBuilder:
    def __init__(self, root_entry, pool, *, parent_ref=None, edges=None):
        self.root = root_entry
        self.pool = pool
        self.parent_ref_arg = parent_ref
        self.edges_arg = list(edges) if edges is not None else []
        for e in self.edges_arg:
            if not isinstance(e, dict) or ("parent" not in e and "parent_ref" not in e):
                _err("each lineage edge must be a dict with 'parent' (and 'child')")
            if e.get("parent", e.get("parent_ref")) is None:
                _err("lineage edge parent must be non-null")
        self.nodes = {}             # node_key -> node dict
        self.node_order = []        # deterministic insertion order
        self.edges = []             # accepted edges (RESOLVED or MISSING placeholder); DAG guaranteed
        self.edge_ids = set()
        self.rejected_edges = []
        self.cycles = []
        self.issues = set()
        self.unresolved_candidates = {}  # node_key -> ref dict
        self.depth_exceeded = False
        self._walk_stack = set()
        self._expanded = set()

    def _add_node(self, *, key, ref, resolved, state, label, model_id, artifact_kind, revision, digest_val, declared_base, depth, reasons, cycle=False):
        if key in self.nodes:
            existing = self.nodes[key]
            if depth < existing["depth"]:
                existing["depth"] = depth
            for c in reasons:
                if c not in existing["reasons"]:
                    existing["reasons"].append(c)
            if cycle:
                existing["cycle"] = True
            return existing
        n = {
            "node_id": key, "ref": _json_safe(ref) if ref is not None else None,
            "resolved": bool(resolved), "state": state, "label": str(label),
            "model_id": model_id, "artifact_kind": artifact_kind, "revision": revision,
            "digest": digest_val, "declared_base": declared_base, "depth": depth,
            "reasons": list(dict.fromkeys(reasons)), "cycle": bool(cycle),
        }
        self.nodes[key] = n
        self.node_order.append(key)
        return n

    def _declared_for(self, entry):
        """Returns (declared_base_str|None, source_label|None)."""
        ac = self.pool.adapter_config(entry) if (entry.category == "ADAPTER" or not entry.is_clue) else {}
        if entry.category == "ADAPTER":
            b = _str_or_none(ac.get("base_model_name_or_path"), 512) if ac else None
            if b is None:
                b = _str_or_none(entry.raw.get("base_model_name_or_path"), 512) if isinstance(entry.raw, dict) else None
            return b, ("adapter_config.json" if b is not None and ac.get("base_model_name_or_path") else ("record.base_model_name_or_path" if b is not None else None))
        rec_b = _str_or_none(entry.raw.get("base_model_name_or_path"), 512) if isinstance(entry.raw, dict) else None
        if rec_b:
            return rec_b, "record.base_model_name_or_path"
        cfg = self.pool.config(entry)
        hint = _str_or_none(cfg.get("_name_or_path"), 512)
        # _name_or_path on a base model is its own source name, never a parent.
        if hint and entry.category in ("QUANTIZED", "MERGED", "PRUNED", "CHECKPOINT") and hint != entry.model_id:
            return hint, "config._name_or_path"
        return None, None

    def _parent_claims_for(self, entry):
        """Returns (mode, list_of_candidate_specs, extra_meta_by_index)."""
        is_root = entry.node_key == self.root.node_key
        if is_root and self.parent_ref_arg is not None:
            pr = self.parent_ref_arg if isinstance(self.parent_ref_arg, list) else [self.parent_ref_arg]
            return "EXPLICIT_ARG", pr, [{"basis": "EXPLICIT_ARG"} for _ in pr]
        matched_edges = []
        for e in self.edges_arg:
            child_sel = e.get("child", e.get("child_ref"))
            if child_sel is None:
                if is_root and _ref_matches_entry(entry.ref, entry):
                    child_sel = entry.ref
                else:
                    continue
            if _ref_matches_entry(child_sel, entry):
                matched_edges.append(e)
        if matched_edges:
            specs = []
            metas = []
            for e in matched_edges:
                p = e.get("parent", e.get("parent_ref"))
                if p is None:
                    continue
                specs.append(p)
                metas.append({"transform": _str_or_none(e.get("transform"), 64),
                              "run_id": _str_or_none(e.get("run_id"), 128),
                              "task_id": _str_or_none(e.get("task_id"), 128),
                              "recipe_digest": _hex64_or_none(e.get("recipe_digest")),
                              "basis": "EXPLICIT_EDGE"})
            if specs:
                return "EXPLICIT_EDGES", specs, metas
        rec_pr = entry.raw.get("parent_ref") if isinstance(entry.raw, dict) else None
        if rec_pr is not None:
            specs = rec_pr if isinstance(rec_pr, list) else [rec_pr]
            return "EXPLICIT_REF_FIELD", specs, [{"basis": "EXPLICIT_REF"} for _ in specs]
        if entry.parent_id:
            spec = {"project_id": entry.project_id, "kind": "artifact",
                    "asset_id": entry.parent_id, "id": entry.parent_id}
            return "ARTIFACT_PARENT_ID", [spec], [{"basis": "ARTIFACT_PARENT_ID"}]

        # No explicit claim: auto-match declared base only.
        declared, src_label = self._declared_for(entry)
        requires_parent = entry.category == "ADAPTER"
        if declared is None and requires_parent:
            # Adapter without declared base and without explicit parent ref -> explicit missing placeholder spec.
            return "DECLARED_MISSING", [{"_missing_declared": True, "reason": "ADAPTER_BASE_NOT_DECLARED",
                                         "label": "未声明基模的 Adapter"}], [{"basis": "DECLARED_MISSING"}]
        if declared is not None:
            return "AUTO_DECLARED", [{"_auto_declared": declared}], [{"basis": "DECLARED_BASE_MATCH", "source": src_label}]
        return "NONE", [], []

    def _lookup_candidates_by_identity(self, pref, child_project):
        """Resolve identity within child_project only; never query other projects."""
        pool = self.pool
        entries = [e for e in pool.entries.values() if e.project_id == child_project and not e.is_clue]
        aid = pref.get("asset_id")
        # 1. Explicit asset_id or kind=artifact -> AR01 asset_id exact.
        if aid is not None or pref["kind"] == "artifact":
            target_aid = aid or pref["id"]
            matches = [e for e in entries if e.asset_id == target_aid]
            if matches:
                return matches, "asset_id"
        # 2. Entity id exact (model kind).
        id_matches = [e for e in entries if e.id == pref["id"] and (pref["kind"] == "model" or e.is_artifact)]
        if pref["kind"] == "artifact":
            id_matches = []
        if id_matches:
            return id_matches, "entity_id"
        # 3. AR01 asset_id equal to id string (parent_id passed as bare string).
        ar_matches = [e for e in entries if e.is_artifact and e.asset_id == pref["id"]]
        if ar_matches:
            return ar_matches, "asset_id"
        # 4. Try lazy ModelImportRegistry lookup (project-scoped).
        if self.pool.registry is not None and pref["kind"] == "model" and hasattr(self.pool.registry, "get_model"):
            try:
                got = self.pool.registry.get_model(child_project, pref["id"],
                                                   revision=pref["revision"] if pref["revision"] is not None else None)
                ge = _coerce_record(got)
                if ge.project_id == child_project and not ge.is_clue:
                    if ge.node_key not in pool.entries:
                        pool.add_loaded(ge)
                    return [ge], "registry_get_model"
            except KeyError:
                pass
        # 5. model_id / clue_id match.
        model_id_matches = [e for e in entries if e.model_id == pref["id"]]
        if model_id_matches:
            return model_id_matches, "model_id"
        clue_matches = [c for c in pool.clues.values() if c.id == pref["id"]]
        if clue_matches:
            return clue_matches, "clue_id"
        return [], None

    def _parent_rejections(self, child, cand, declared_base):
        """Hard wrong-base / invalid-parent checks returning [(code, message), ...]."""
        out = []
        if cand.project_id != child.project_id:
            out.append(("CROSS_PROJECT_PARENT", f"父模型属于项目 {cand.project_id}，跨项目引用未显式导入，拒绝作为基模"))
        if cand.is_clue or cand.category is None and cand.is_clue:
            out.append(("PARENT_IS_CODE_CLUE", "父引用指向代码仓线索而非模型权重，拒绝作为基模"))
        if cand.node_key == child.node_key:
            out.append(("SELF_PARENT", "父引用指向当前模型版本自身，拒绝自环基模"))
        if child.category == "ADAPTER" and cand.category == "ADAPTER" and not cand.is_clue:
            out.append(("PARENT_KIND_INCOMPATIBLE", "候选父模型仍是未合并 Adapter，不能作为基座权重直接绑定"))
        if (cand.path and child.path and _norm_path_key(cand.path) == _norm_path_key(child.path)
                and cand.node_key != child.node_key):
            out.append(("PARENT_PATH_IDENTICAL", "候选父模型与当前模型目录完全相同，拒绝绑定"))
        if declared_base and not cand.is_clue and not _declared_base_matches(declared_base, cand):
            out.append(("DECLARED_BASE_MISMATCH",
                        f"声明基模 {declared_base!r} 与候选父模型 {cand.model_id!r} 不一致，拒绝错误基模"))
        # Quantization must preserve hidden_size and layer count.
        if child.category == "QUANTIZED" and not cand.is_clue:
            c_cfg = self.pool.config(child)
            p_cfg = self.pool.config(cand)
            cc = c_cfg.get("text_config") if isinstance(c_cfg.get("text_config"), dict) else c_cfg
            pc = p_cfg.get("text_config") if isinstance(p_cfg.get("text_config"), dict) else p_cfg
            ch, ph = _cfg_first(cc, "hidden_size", "n_embd", "d_model"), _cfg_first(pc, "hidden_size", "n_embd", "d_model")
            cl, pl = _cfg_first(cc, "num_hidden_layers", "n_layer", "num_layers"), _cfg_first(pc, "num_hidden_layers", "n_layer", "num_layers")
            if ch is not None and ph is not None and ch != ph:
                out.append(("CONFIG_HIDDEN_SIZE_MISMATCH",
                            f"量化模型 hidden_size={ch} 与候选父模型 hidden_size={ph} 不一致，拒绝错误基模"))
            if cl is not None and pl is not None and cl != pl:
                out.append(("CONFIG_LAYERS_MISMATCH",
                            f"量化模型层数 {cl} 与候选父模型层数 {pl} 不一致，拒绝错误基模"))
        # Adapter attention LoRA A input dim must match base hidden_size when both known (safetensors headers only).
        if child.category == "ADAPTER" and not cand.is_clue and cand.category != "ADAPTER":
            p_cfg = self.pool.config(cand)
            pc = p_cfg.get("text_config") if isinstance(p_cfg.get("text_config"), dict) else p_cfg
            ph = _cfg_first(pc, "hidden_size", "n_embd", "d_model")
            if ph is not None:
                h = self.pool.header_tensors(child)
                if not h["missing_files"] and not h["failed_files"] and h["tensors"]:
                    bad = False
                    for name, t in h["tensors"].items():
                        if t.get("format") != "safetensors" or len(t.get("shape", [])) != 2:
                            continue
                        parts = name.split(".")
                        if parts[-1] == "weight" and any(p.startswith("lora_A") for p in parts) and any(
                                a in parts for a in ("self_attn", "attention", "attn", "cross_attn")):
                            if t["shape"][1] != ph:
                                bad = True
                                break
                    if bad:
                        out.append(("ADAPTER_HIDDEN_SIZE_MISMATCH",
                                    f"Adapter attention LoRA 输入维度与父模型 hidden_size={ph} 不一致，拒绝错误基模"))
        return out

    def _resolve_one_explicit(self, child, spec, declared_base, meta):
        """Returns list of outcome dicts for one explicit spec."""
        try:
            pref = normalize_model_ref(spec, default_project_id=child.project_id)
        except ModelLineageError as exc:
            return [{"kind": "REJECTED", "candidate_ref": None, "candidate_entry": None,
                     "reasons": ["INVALID_PARENT_REF"], "message": "父模型引用格式不合法，已拒绝: " + str(exc)[:120]}]
        basis = meta.get("basis") or ("EXPLICIT_ARG" if True else "EXPLICIT_REF")
        base_out = {"basis": basis, "transform": meta.get("transform"), "run_id": meta.get("run_id"),
                    "task_id": meta.get("task_id"), "recipe_digest": meta.get("recipe_digest")}
        if pref["project_id"] != child.project_id:
            return [{**base_out, "kind": "REJECTED", "candidate_ref": pref, "candidate_entry": None,
                     "reasons": ["CROSS_PROJECT_PARENT"],
                     "message": f"父引用属于项目 {pref['project_id']}，与当前模型项目 {child.project_id} 不同，拒绝跨项目绑定"}]

        matches, _match_kind = self._lookup_candidates_by_identity(pref, child.project_id)
        non_clue_matches = [m for m in matches if not m.is_clue]
        # Pinned revision handling: fetch exact revision or report revision mismatch.
        if pref["revision"] is not None and pref["kind"] == "model":
            rev_matches = [m for m in non_clue_matches if m.revision == pref["revision"]]
            if not rev_matches and self.pool.registry is not None and hasattr(self.pool.registry, "get_model"):
                # Pool preloads current revisions only; fetch the exact pinned revision on demand
                # so an existing older parent revision is never falsely reported as missing.
                lookup_ids = list(dict.fromkeys([pref["id"]] + [m.id for m in non_clue_matches]))
                for lid in lookup_ids:
                    try:
                        got = self.pool.registry.get_model(child.project_id, lid, revision=pref["revision"])
                    except KeyError:
                        continue
                    ge = _coerce_record(got)
                    if ge.project_id == child.project_id and ge.revision == pref["revision"] and not ge.is_clue:
                        self.pool.add_loaded(ge)
                        rev_matches.append(ge)
                rev_matches = list({m.node_key: m for m in rev_matches}.values())
            if not rev_matches and non_clue_matches:
                existing_revs = sorted({m.revision for m in non_clue_matches if m.revision is not None}, reverse=True)
                return [{**base_out, "kind": "REJECTED",
                         "candidate_ref": {**pref, "revision": existing_revs[0] if existing_revs else None},
                         "candidate_entry": non_clue_matches[0],
                         "reasons": ["PARENT_REVISION_MISMATCH"],
                         "message": f"指定父版本 revision={pref['revision']} 不存在（当前可见版本 {existing_revs}），拒绝替换为其他版本"}]
            if not rev_matches:
                existing = []
                if self.pool.registry is not None and hasattr(self.pool.registry, "model_revisions"):
                    try:
                        existing = [_coerce_record(x) for x in self.pool.registry.model_revisions(child.project_id, pref["id"])]
                    except Exception:
                        existing = []
                if existing:
                    for e in existing:
                        self.pool.add_loaded(e)
                    return [{**base_out, "kind": "REJECTED", "candidate_ref": pref, "candidate_entry": existing[0],
                             "reasons": ["PARENT_REVISION_MISMATCH"],
                             "message": f"指定父版本 revision={pref['revision']} 不存在，拒绝替换为其他版本"}]
                return [{**base_out, "kind": "MISSING", "candidate_ref": pref, "candidate_entry": None,
                         "reasons": ["PARENT_NOT_FOUND"], "declared_base": declared_base,
                         "label": pref["id"], "missing_code": "PARENT_NOT_FOUND"}]
            non_clue_matches = rev_matches

        if non_clue_matches:
            matches = non_clue_matches
        else:
            # Pure clue match?
            clue_matches = [m for m in matches if m.is_clue]
            if clue_matches:
                matches = clue_matches
            else:
                # Fetch model_id fallback through registry already tried in lookup; check revisions for id with different pinned rev.
                return [{**base_out, "kind": "MISSING", "candidate_ref": pref, "candidate_entry": None,
                         "reasons": ["PARENT_NOT_FOUND"], "declared_base": declared_base,
                         "label": pref["id"], "missing_code": "PARENT_NOT_FOUND"}]

        # Deduplicate by node_key.
        uniq = {}
        for m in matches:
            uniq[m.node_key] = m
        matches = list(uniq.values())

        # Choose exact revision or current/latest revision per entity.
        if pref["revision"] is not None:
            chosen_pool = [m for m in matches if m.revision == pref["revision"]]
        else:
            chosen_pool = matches
        # Group by entity identity to detect cross-entity ambiguity.
        groups = {}
        for m in chosen_pool:
            gk = ("asset", m.asset_id) if m.is_artifact else (("clue", m.id) if m.is_clue else ("model", m.id))
            groups.setdefault(gk, []).append(m)
        if len(groups) > 1:
            refs = [sorted(gs, key=lambda x: (-(x.revision or 0), x.node_key))[0].ref for gs in groups.values()]
            return [{**base_out, "kind": "REJECTED", "candidate_ref": pref, "candidate_entry": None,
                     "reasons": ["PARENT_REF_AMBIGUOUS"],
                     "message": "父引用标识匹配到多个不同模型实体，拒绝猜测基模"}]
        # Within one entity group choose current (list_models) preferred, else highest revision, deterministic.
        def rank(m):
            return (1 if m.node_key in self.pool.from_list_models else 0, m.revision or 0, m.record_digest or "")
        cand = sorted(chosen_pool, key=rank, reverse=True)[0]

        reasons = []
        msgs = []
        if pref["digest"] is not None and pref["digest"] != cand.record_digest:
            reasons.append("PARENT_DIGEST_MISMATCH")
            msgs.append("父引用锁定的 digest 与实际父模型版本 digest 不一致，拒绝替换")
        for code, msg in self._parent_rejections(child, cand, declared_base):
            if code not in reasons:
                reasons.append(code)
            if msg not in msgs:
                msgs.append(msg)
        if reasons:
            return [{**base_out, "kind": "REJECTED", "candidate_ref": pref, "candidate_entry": cand,
                     "reasons": reasons, "message": "；".join(msgs)}]
        return [{**base_out, "kind": "RESOLVED", "entry": cand, "reasons": []}]

    def _resolve_auto_declared(self, child, declared, declared_source):
        candidates = []
        for c in self.pool.all_weight_entries():
            if c.node_key == child.node_key:
                continue
            if child.category == "ADAPTER" and c.id == child.id:
                continue
            if not _declared_base_matches(declared, c):
                continue
            candidates.append(c)
        groups = {}
        for c in candidates:
            gk = ("asset", c.asset_id) if c.is_artifact else ("model", c.id)
            groups.setdefault(gk, []).append(c)
        basis = "DECLARED_BASE_MATCH"
        meta = {"transform": None, "run_id": None, "task_id": None, "recipe_digest": None, "basis": basis}
        if not groups:
            return [{"kind": "MISSING", **meta, "candidate_ref": None, "candidate_entry": None,
                     "reasons": ["PARENT_NOT_FOUND_IN_PROJECT"], "declared_base": declared,
                     "label": declared, "missing_code": "PARENT_NOT_FOUND_IN_PROJECT"}]
        if len(groups) > 1:
            refs = []
            for gs in groups.values():
                rep = sorted(gs, key=lambda x: (-(x.revision or 0), x.node_key))[0]
                refs.append(rep.ref)
                self.unresolved_candidates[rep.node_key] = rep.ref
            return [{"kind": "MISSING", **meta, "candidate_ref": None, "candidate_entry": None,
                     "reasons": ["AMBIGUOUS_BASE_CANDIDATES"], "declared_base": declared,
                     "label": declared, "missing_code": "AMBIGUOUS_BASE_CANDIDATES"}]
        gs = next(iter(groups.values()))
        rep = sorted(gs, key=lambda x: (1 if x.node_key in self.pool.from_list_models else 0, x.revision or 0, x.record_digest), reverse=True)[0]
        reasons = []
        msgs = []
        for code, msg in self._parent_rejections(child, rep, declared):
            reasons.append(code)
            msgs.append(msg)
        if reasons:
            return [{"kind": "REJECTED", **meta, "candidate_ref": rep.ref, "candidate_entry": rep,
                     "reasons": reasons, "message": "；".join(msgs)}]
        return [{"kind": "RESOLVED", **meta, "entry": rep, "reasons": []}]

    def _build_for_entry(self, entry, path_keys, depth):
        mode, specs, metas = self._parent_claims_for(entry)
        declared, declared_source = self._declared_for(entry)
        outcomes = []
        if mode == "NONE":
            return {"mode": mode, "outcomes": [], "declared": declared, "declared_source": declared_source}
        if mode == "AUTO_DECLARED":
            declared_val = specs[0]["_auto_declared"]
            outcomes = self._resolve_auto_declared(entry, declared_val, declared_source)
        elif mode == "DECLARED_MISSING":
            outcomes = [{"kind": "MISSING", "candidate_ref": None, "candidate_entry": None,
                         "reasons": ["ADAPTER_BASE_NOT_DECLARED", "MISSING_PARENT"], "declared_base": None,
                         "label": specs[0]["label"], "missing_code": "ADAPTER_BASE_NOT_DECLARED",
                         "basis": "DECLARED_MISSING", "transform": None, "run_id": None, "task_id": None, "recipe_digest": None}]
        else:
            for spec, meta in zip(specs, metas):
                outcomes.extend(self._resolve_one_explicit(entry, spec, declared, meta))
        return {"mode": mode, "outcomes": outcomes, "declared": declared, "declared_source": declared_source}

    def _process_outcomes(self, entry, info, path_keys, depth):
        child_key = entry.node_key
        outcomes = info["outcomes"]
        has_explicit_claim = info["mode"] in ("EXPLICIT_ARG", "EXPLICIT_EDGES", "EXPLICIT_REF_FIELD", "ARTIFACT_PARENT_ID")
        is_root = entry.node_key == self.root.node_key
        any_resolved = False
        for o in outcomes:
            if o["kind"] == "RESOLVED":
                cand = o["entry"]
                cand_key = cand.node_key
                if cand_key in path_keys:
                    # Cycle: keep accepted edges a DAG; report cycle and reject the closing edge.
                    idx = path_keys.index(cand_key)
                    cyc = list(path_keys[idx:]) + [cand_key]
                    if cyc not in self.cycles:
                        self.cycles.append(cyc)
                    for k in cyc:
                        if k in self.nodes:
                            self.nodes[k]["cycle"] = True
                    self.issues.add("LINEAGE_CYCLE")
                    self._append_rejected(entry, o, ["LINEAGE_CYCLE"], "父边会形成血缘环，已拒绝该成环边以保持 DAG")
                    continue
                any_resolved = True
                self._add_node(key=cand_key, ref=cand.ref, resolved=True,
                               state="CLUE" if cand.is_clue else "RESOLVED",
                               label=cand.model_id or cand.id, model_id=cand.model_id,
                               artifact_kind=cand.category, revision=cand.revision,
                               digest_val=cand.record_digest, declared_base=self._declared_for(cand)[0],
                               depth=depth + 1, reasons=[])
                self._append_edge(entry, cand_key, "RESOLVED", True, o, reasons=[])
                if depth + 1 >= MAX_LINEAGE_DEPTH and not cand.is_clue:
                    self.depth_exceeded = True
                    self.issues.add("MAX_LINEAGE_DEPTH_EXCEEDED")
                else:
                    if cand_key not in self._walk_stack:
                        self._expand(cand, path_keys + [cand_key], depth + 1)
            elif o["kind"] == "MISSING":
                codes = list(dict.fromkeys(o["reasons"] + ["MISSING_PARENT"]))
                self.issues.add("MISSING_PARENT")
                for c in o["reasons"]:
                    if c in ("AMBIGUOUS_BASE_CANDIDATES", "PARENT_NOT_FOUND_IN_PROJECT"):
                        self.issues.add(c)
                label = o.get("label") or (o.get("candidate_ref") or {}).get("id") or o.get("declared_base") or "未解析父模型"
                mkey = "missing:" + digest({"child": child_key, "ref": o.get("candidate_ref"),
                                            "declared": o.get("declared_base"), "code": o.get("missing_code"),
                                            "label": label})[:32]
                self._add_node(key=mkey, ref=None, resolved=False, state="MISSING_PARENT",
                               label=label, model_id=None, artifact_kind=None, revision=None,
                               digest_val=None, declared_base=o.get("declared_base") or o.get("declared"),
                               depth=depth + 1, reasons=codes)
                self._append_edge(entry, mkey, "MISSING", False, o, reasons=codes)
            else:  # REJECTED
                self._append_rejected(entry, o, o["reasons"], o.get("message") or "父模型候选被拒绝")

        # Bookkeeping for root summary.
        if is_root:
            self._root_mode = info["mode"]
            self._root_declared = info["declared"]
            self._root_declared_source = info["declared_source"]
            self._root_had_outcomes = bool(outcomes)
            self._root_any_resolved = any_resolved
            self._root_had_explicit_claim = has_explicit_claim

    def _append_edge(self, child_entry, to_key, state, resolved, outcome, reasons):
        child_key = child_entry.node_key
        basis = outcome.get("basis") or ("EXPLICIT_EDGE" if state == "RESOLVED" else "DECLARED_MISSING")
        transform = outcome.get("transform")
        run_id = outcome.get("run_id")
        task_id = outcome.get("task_id")
        recipe_digest = outcome.get("recipe_digest") or (child_entry.recipe_digest if outcome["kind"] == "RESOLVED" else None)
        required = child_entry.category == "ADAPTER" or basis in ("EXPLICIT_ARG", "EXPLICIT_EDGE", "ARTIFACT_PARENT_ID", "EXPLICIT_REF")
        eid = digest({"from": child_key, "to": to_key, "state": state, "transform": transform,
                      "run_id": run_id, "basis": basis})[:32]
        if eid in self.edge_ids:
            return
        self.edge_ids.add(eid)
        self.edges.append({
            "edge_id": eid, "from": child_key, "to": to_key, "state": state, "resolved": bool(resolved),
            "required": bool(required), "basis": basis, "transform": transform,
            "run_id": run_id, "task_id": task_id, "recipe_digest": recipe_digest,
            "reasons": list(dict.fromkeys(reasons)),
        })

    def _append_rejected(self, child_entry, o, reasons, message):
        codes = list(dict.fromkeys(reasons))
        cand_entry = o.get("candidate_entry")
        cand_ref = o.get("candidate_ref") if o.get("candidate_ref") is not None else (cand_entry.ref if cand_entry is not None else None)
        eid = digest({"from": child_entry.node_key, "candidate": cand_ref, "reasons": sorted(codes), "kind": "rejected"})[:32]
        if any(r["edge_id"] == eid for r in self.rejected_edges):
            return
        self.rejected_edges.append({
            "edge_id": eid, "from": child_entry.node_key,
            "candidate_ref": _json_safe(cand_ref) if cand_ref is not None else None,
            "candidate": _entry_candidate_summary(cand_entry), "state": "REJECTED",
            "resolved": False, "reasons": codes, "message": message or "父模型候选被拒绝",
        })
        if any(c in codes for c in ("DECLARED_BASE_MISMATCH", "PARENT_DIGEST_MISMATCH", "PARENT_REVISION_MISMATCH",
                                    "CROSS_PROJECT_PARENT", "PARENT_IS_CODE_CLUE", "SELF_PARENT",
                                    "ADAPTER_HIDDEN_SIZE_MISMATCH", "CONFIG_HIDDEN_SIZE_MISMATCH",
                                    "CONFIG_LAYERS_MISMATCH", "PARENT_KIND_INCOMPATIBLE", "PARENT_REF_AMBIGUOUS",
                                    "PARENT_PATH_IDENTICAL", "INVALID_PARENT_REF")):
            self.issues.add("REJECTED_WRONG_BASE")

    def _expand(self, entry, path_keys, depth):
        self._walk_stack.add(entry.node_key)
        try:
            info = self._build_for_entry(entry, path_keys, depth)
            self._process_outcomes(entry, info, path_keys, depth)
        finally:
            self._walk_stack.discard(entry.node_key)
        self._expanded.add(entry.node_key)

    def build(self):
        root = self.root
        declared_root, _ = self._declared_for(root)
        self._add_node(key=root.node_key, ref=root.ref, resolved=True,
                       state="CLUE" if root.is_clue else "ROOT",
                       label=root.model_id or root.id, model_id=root.model_id,
                       artifact_kind=root.category, revision=root.revision,
                       digest_val=root.record_digest, declared_base=declared_root, depth=0, reasons=[])
        self._expand(root, [root.node_key], 0)

        node_list = [self.nodes[k] for k in self.node_order]
        root_out_edges = [e for e in self.edges if e["from"] == root.node_key]
        root_resolved_edges = [e for e in root_out_edges if e["state"] == "RESOLVED"]
        root_missing_edges = [e for e in root_out_edges if e["state"] == "MISSING"]
        root_rejected = [r for r in self.rejected_edges if r["from"] == root.node_key]

        if root_resolved_edges:
            first_p = self.nodes[root_resolved_edges[0]["to"]]
            immediate = {"state": "RESOLVED", "resolved": True, "ref": first_p["ref"], "reasons": []}
        elif root_rejected and (self._root_had_explicit_claim or self._root_mode in ("AUTO_DECLARED",)):
            codes = sorted({c for r in root_rejected for c in r["reasons"]})
            immediate = {"state": "REJECTED", "resolved": False, "ref": None, "reasons": codes}
        elif root_missing_edges:
            codes = list(dict.fromkeys(c for e in root_missing_edges for c in e["reasons"]))
            immediate = {"state": "MISSING", "resolved": False, "ref": None, "reasons": codes}
        elif root_rejected:
            codes = sorted({c for r in root_rejected for c in r["reasons"]})
            immediate = {"state": "REJECTED", "resolved": False, "ref": None, "reasons": codes}
        else:
            immediate = {"state": "NONE", "resolved": False, "ref": None, "reasons": []}

        # Primary chain (follow first RESOLVED outgoing edge, else MISSING placeholder at end).
        chain = [root.node_key]
        cur = root.node_key
        seen_in_chain = {cur}
        while True:
            out = [e for e in self.edges if e["from"] == cur and e["state"] == "RESOLVED"]
            if out:
                nxt = out[0]["to"]
            else:
                missing = [e for e in self.edges if e["from"] == cur and e["state"] == "MISSING"]
                if missing and missing[0]["to"] not in seen_in_chain:
                    chain.append(missing[0]["to"])
                break
            if nxt in seen_in_chain:
                break
            chain.append(nxt)
            seen_in_chain.add(nxt)
            cur = nxt

        # Furthest resolved non-root node in chain.
        resolved_chain_nodes = [self.nodes[k] for k in chain if self.nodes[k]["resolved"] and k != root.node_key]
        furthest = resolved_chain_nodes[-1] if resolved_chain_nodes else None
        requires_parent = root.category == "ADAPTER"

        if root.is_clue:
            base_state = "NOT_RECORDED"
            base_ref = None
        elif immediate["state"] == "RESOLVED":
            base_state = "RESOLVED"
            base_ref = furthest["ref"] if furthest is not None else immediate["ref"]
        elif requires_parent or immediate["state"] in ("MISSING", "REJECTED") or self._root_had_explicit_claim:
            if immediate["state"] == "REJECTED":
                base_state = "REJECTED_WRONG_BASE"
            else:
                base_state = "MISSING_PARENT"
            base_ref = None
        elif root.category == "BASE_WEIGHTS":
            base_state = "ROOT_BASE"
            base_ref = root.ref
        else:
            base_state = "NOT_RECORDED"
            base_ref = None

        broken_edges = any(e["state"] != "RESOLVED" for e in self.edges)
        complete = (not broken_edges and not self.rejected_edges and not self.cycles
                    and not self.depth_exceeded and not root.is_clue
                    and (not requires_parent or immediate["state"] == "RESOLVED"))
        if not complete:
            if root.is_clue:
                self.issues.add("CODE_REPOSITORY_CLUE_ONLY")
            if not requires_parent and immediate["state"] == "MISSING":
                self.issues.add("MISSING_PARENT")
        issues_sorted = sorted(self.issues | ({"MISSING_PARENT"} if base_state == "MISSING_PARENT" else set())
                               | ({"REJECTED_WRONG_BASE"} if base_state == "REJECTED_WRONG_BASE" else set()))

        base_model_reasons = []
        if base_state == "MISSING_PARENT":
            base_model_reasons = list(immediate["reasons"]) or ["父基模未在项目内解析，未推测或替代基模"]
            if not base_model_reasons:
                base_model_reasons = ["PARENT_BASE_UNRESOLVED"]
        elif base_state == "REJECTED_WRONG_BASE":
            base_model_reasons = list(immediate["reasons"]) or ["父基模候选被拒绝，未绑定替代基模"]
        elif base_state == "NOT_RECORDED" and not root.is_clue:
            base_model_reasons = ["PARENT_PROVENANCE_NOT_RECORDED"]

        base_model = {"state": base_state, "resolved": base_state in ("RESOLVED", "ROOT_BASE"),
                      "ref": _json_safe(base_ref) if base_ref is not None else None,
                      "declared": self._root_declared, "reasons": base_model_reasons}

        lin = {
            "schema": LINEAGE_SCHEMA, "version": LINEAGE_VERSION, "project_id": root.project_id,
            "root_ref": root.ref, "root_node_id": root.node_key,
            "nodes": node_list, "edges": self.edges, "rejected_edges": self.rejected_edges,
            "chain": chain, "root_to_base": list(reversed(chain)),
            "complete": bool(complete), "requires_parent": bool(requires_parent),
            "base_state": base_state, "base_ref": _json_safe(base_ref) if base_ref is not None else None,
            "base_model": base_model, "immediate_parent": immediate,
            "declared_base": self._root_declared, "declared_base_source": self._root_declared_source,
            "cycles": self.cycles, "unresolved_candidates": sorted(self.unresolved_candidates.values(), key=lambda r: (r["id"], r.get("revision") or 0)),
            "issues": issues_sorted, "runnable": False, "training_authorized": False,
        }
        lin["lineage_digest"] = digest(lin)
        return lin


# ---------------------------------------------------------------------------
# Root resolution and section builders (training/data/eval/versions/trial/export).
# ---------------------------------------------------------------------------

def _resolve_root_entry(ref, pool):
    pid = ref["project_id"]
    entries = [e for e in pool.entries.values() if e.project_id == pid]
    aid = ref.get("asset_id")
    if aid is not None or ref["kind"] == "artifact":
        target_aid = aid or ref["id"]
        matches = [e for e in entries if e.asset_id == target_aid]
        if not matches:
            raise ModelNotFoundError(f"artifact {target_aid!r} not found in project {pid}")
    else:
        matches = [e for e in entries if e.id == ref["id"] and not e.is_artifact]
        got = None
        if not matches and pool.registry is not None and hasattr(pool.registry, "get_model"):
            try:
                got = pool.registry.get_model(pid, ref["id"], revision=ref["revision"])
                ge = _coerce_record(got)
                if ge.project_id == pid and not ge.is_clue:
                    pool.add_loaded(ge)
            except KeyError:
                got = None
            entries = [e for e in pool.entries.values() if e.project_id == pid]
            matches = [e for e in entries if e.id == ref["id"] and not e.is_artifact]
            if not matches and ref["kind"] == "model":
                got_e = _coerce_record(got) if got is not None else None
                matches = [e for e in entries if e.model_id == ref["id"]]
                if got_e is not None and any(m.node_key == got_e.node_key for m in matches):
                    matches = [got_e]
        if not matches and _is_hex64(ref["id"]):
            matches = [e for e in entries if e.asset_id == ref["id"].lower()]
        if not matches:
            clue_matches = [c for c in pool.clues.values() if c.id == ref["id"]]
            if clue_matches:
                if ref["digest"] is not None and ref["digest"] != clue_matches[0].record_digest:
                    _err("model clue reference digest mismatch")
                return clue_matches[0]
        if not matches:
            raise ModelNotFoundError(f"model {ref['id']!r} not found in project {pid}")

    if ref["revision"] is not None:
        rev_matches = [m for m in matches if m.revision == ref["revision"]]
        if not rev_matches and pool.registry is not None and ref["kind"] == "model":
            for m in matches[:1]:
                try:
                    got = pool.registry.get_model(pid, m.id, revision=ref["revision"])
                    ge = _coerce_record(got)
                    if ge.revision == ref["revision"]:
                        pool.add_loaded(ge)
                        rev_matches.append(ge)
                except KeyError:
                    pass
        if not rev_matches:
            raise ModelNotFoundError(f"model {ref['id']!r} revision {ref['revision']} not found in project {pid}")
        matches = rev_matches

    if ref["digest"] is not None:
        d_matches = [m for m in matches if m.record_digest == ref["digest"]]
        if not d_matches:
            _err("model reference digest does not match resolved model revision digest")
        matches = d_matches

    def rank(m):
        return (1 if m.node_key in pool.from_list_models else 0, m.revision or 0, m.record_digest or "")

    return sorted(matches, key=rank, reverse=True)[0]


def _is_lora_tensor_name(name):
    parts = name.split(".")
    return parts[-1] == "weight" and any(p.startswith("lora_A") or p.startswith("lora_B") for p in parts)


def _build_adapter_block(entry, pool):
    if entry.is_clue:
        return None
    has_ac_file = "adapter_config.json" in entry.file_map
    ac = pool.adapter_config(entry) if (has_ac_file or entry.category == "ADAPTER") else {}
    if not ac and not has_ac_file and entry.category != "ADAPTER":
        return None
    if entry.category != "ADAPTER" and not ac:
        return None
    tm_raw = ac.get("target_modules")
    target_modules = sorted(set(x for x in tm_raw if isinstance(x, str)))[:MAX_LORA_TARGET_LIST] if isinstance(tm_raw, list) else None
    h = pool.header_tensors(entry)
    lora_rows = [(n, t) for n, t in h["tensors"].items() if _is_lora_tensor_name(n)]
    lora_ok = not h["missing_files"] and not h["failed_files"] and not h["other_files"]
    lora_count = len(lora_rows) if (lora_ok or lora_rows) else None
    lora_el = sum(t["elements"] for _, t in lora_rows) if (lora_ok or lora_rows) else None
    return {
        "present": True,
        "peft_type": _str_or_none(ac.get("peft_type"), 64),
        "rank": _pos_int(ac.get("r")),
        "lora_alpha": _float_or_int(ac.get("lora_alpha")),
        "lora_dropout": _float_or_int(ac.get("lora_dropout")),
        "bias": _str_or_none(ac.get("bias"), 32),
        "task_type": _str_or_none(ac.get("task_type"), 64),
        "target_modules": target_modules,
        "base_model_name_or_path": _str_or_none(ac.get("base_model_name_or_path"), 512),
        "lora_tensor_count": lora_count,
        "lora_trainable_elements": lora_el,
        "parameter_basis": "LORA_ADAPTER_TENSOR_ELEMENTS_NOT_BASE_PARAMS",
    }


def _evidence_list(evidence, key):
    v = evidence.get(key)
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _belongs_to_root(item, entry):
    mr = item.get("model_ref")
    if isinstance(mr, dict):
        try:
            nr = normalize_model_ref(mr, default_project_id=entry.project_id)
        except ModelLineageError:
            return False
        if nr["project_id"] != entry.project_id:
            return False
        id_ok = nr["id"] in (entry.id, entry.model_id, entry.asset_id)
        if not id_ok:
            return False
        if nr["revision"] is not None and entry.revision is not None and nr["revision"] != entry.revision:
            return False
        if nr["digest"] is not None and nr["digest"] != entry.record_digest:
            return False
    if entry.asset_id is not None and item.get("asset_id") is not None:
        if item.get("asset_id") != entry.asset_id and item.get("base_asset_id") != entry.asset_id:
            return False
    return True


def _run_nav_link(run_id, pid, label="运行"):
    if run_id:
        return _link("run", "NAVIGATION", "READY", True, href=_route_href(pid, "plans", run_id),
                     require_href=True)
    return _link("run", "NAVIGATION", "UNAVAILABLE", False,
                 reason=f"{label}记录缺少 run_id，无法生成运行详情深链", reasons=["RUN_REF_MISSING"])


def _archive_receipt_valid(a):
    rd = a.get("archive_receipt_digest")
    if not _is_hex64(rd):
        return False
    try:
        body = {k: v for k, v in a.items() if k != "archive_receipt_digest"}
        return digest(body) == rd.lower()
    except Exception:
        return False


def _producing_source(raw):
    """Caller-declared provenance carried on a candidate-published revision (bounded strings only)."""
    if not isinstance(raw, dict):
        return None
    out = {k: _str_or_none(raw.get(k), 128) for k in ("run_id", "winner", "selection", "task_id") if raw.get(k) is not None}
    return out or None


def _build_training_block(entry, pool, lineage, evidence, pid):
    targs = pool.local_json(entry, "training_args.json", 1024 * 1024)
    hyper = _json_safe(targs) if isinstance(targs, dict) and targs else None

    producing = []
    node_map = {n["node_id"]: n for n in lineage["nodes"]}
    for e in lineage["edges"]:
        if e["from"] != lineage["root_node_id"]:
            continue
        if e["transform"] or e["recipe_digest"] or e["run_id"]:
            to_node = node_map.get(e["to"], {})
            producing.append({
                "transform": e["transform"], "parent_ref": to_node.get("ref") if e["resolved"] else None,
                "run_id": e["run_id"], "task_id": e["task_id"], "recipe_digest": e["recipe_digest"],
            })

    if not producing:
        # R6 delta D04: a revision published by the 08B candidate registry carries its
        # producing transform on the revision record itself (producing_transform with the
        # candidate-lineage run_id). The registry-only detail path (service.model_revision)
        # passes no explicit edges, so surface that recorded fact instead of rendering an
        # empty training provenance; a candidate-published revision must not look untrained.
        pt = entry.raw.get("producing_transform") if isinstance(entry.raw, dict) else None
        if isinstance(pt, dict) and (pt.get("run_id") or pt.get("transform") or pt.get("recipe_digest")):
            ip = lineage.get("immediate_parent") or {}
            producing.append({
                "transform": _str_or_none(pt.get("transform"), 64),
                "parent_ref": ip.get("ref") if ip.get("state") == "RESOLVED" else None,
                "run_id": _str_or_none(pt.get("run_id"), 128),
                "task_id": _str_or_none(pt.get("task_id"), 128),
                "recipe_digest": _hex64_or_none(pt.get("recipe_digest")),
                "source": _producing_source(pt.get("source")),
            })

    raw_items = []
    for x in _evidence_list(evidence, "training"):
        if _belongs_to_root(x, entry):
            raw_items.append((x, "evidence.training"))
    for x in _evidence_list(evidence, "runs"):
        if _belongs_to_root(x, entry):
            raw_items.append((x, "evidence.runs"))
    for a in _evidence_list(evidence, "archives"):
        if _belongs_to_root(a, entry):
            raw_items.append((a, "run_archive"))

    items = []
    seen = set()
    for it, src in raw_items:
        params = None
        for k in ("parameters", "config_parameters"):
            if isinstance(it.get(k), dict):
                params = _json_safe(it[k])
                break
        if params is None and isinstance(it.get("digests"), dict) and isinstance(it["digests"].get("config_parameters"), dict):
            params = _json_safe(it["digests"]["config_parameters"])
        run_id = _str_or_none(it.get("run_id"), 128)
        recipe_digest = _hex64_or_none(it.get("recipe_digest"))
        pdig = digest(params) if isinstance(params, dict) and params else None
        key = (run_id, _str_or_none(it.get("plan_id"), 128), _str_or_none(it.get("stage_id"), 128), recipe_digest, pdig)
        if key in seen and any(key):
            continue
        seen.add(key)
        items.append({
            "run_id": run_id, "plan_id": _str_or_none(it.get("plan_id"), 128),
            "stage_id": _str_or_none(it.get("stage_id"), 128),
            "method": _str_or_none(it.get("method"), 64) or _str_or_none(it.get("transform"), 64),
            "state": _str_or_none(it.get("state"), 64) or _str_or_none(it.get("training_status"), 64),
            "parameters": params, "parameters_digest": pdig,
            "recipe_digest": recipe_digest,
            "dataset_digest": _hex64_or_none(it.get("dataset_digest")),
            "evaluation_digest": _hex64_or_none(it.get("evaluation_digest")),
            "receipt_verified": _archive_receipt_valid(it) if src == "run_archive" else False,
            "source": src, "link": _run_nav_link(run_id, pid, "训练"),
        })

    has_params = bool(hyper) or any(isinstance(i["parameters"], dict) and i["parameters"] for i in items)
    has_links = bool(items) or bool(producing) or bool(entry.recipe_digest)
    state = "RECORDED" if has_params else ("PARTIAL" if has_links else "UNKNOWN")
    reasons = []
    if not has_params:
        reasons.append("TRAINING_PARAMETERS_NOT_RECORDED")
    if state == "UNKNOWN":
        reasons.append("TRAINING_PROVENANCE_NOT_RECORDED")
    methods = sorted({i["method"] for i in items if i["method"]})
    method = methods[0] if len(methods) == 1 else None
    return {
        "state": state, "method": method, "hyperparameters": hyper,
        "hyperparameters_source": "training_args.json" if hyper is not None else None,
        "producing": producing, "items": items,
        "recipe_digest": entry.recipe_digest,
        "reasons": reasons, "runnable": False, "training_authorized": False,
    }


def _build_data_block(entry, evidence, pid):
    raws = []
    for x in _evidence_list(evidence, "datasets"):
        raws.append((x, "evidence.datasets"))
    if entry.dataset_digest:
        raws.append(({"digest": entry.dataset_digest}, "record.dataset_digest"))
    for a in _evidence_list(evidence, "archives"):
        if _belongs_to_root(a, entry) and _hex64_or_none(a.get("dataset_digest")):
            raws.append(({"digest": a.get("dataset_digest")}, "run_archive.dataset_digest"))

    items = []
    seen = set()
    for it, src in raws:
        raw_ref = it.get("ref") if isinstance(it.get("ref"), dict) else it
        iid = _str_or_none(raw_ref.get("id"), 256) or _str_or_none(it.get("id"), 256)
        ipid = raw_ref.get("project_id") if isinstance(raw_ref.get("project_id"), str) and raw_ref.get("project_id") else pid
        rev = _pos_int(raw_ref.get("revision"))
        dg = _hex64_or_none(raw_ref.get("digest")) or _hex64_or_none(it.get("digest"))
        kind = raw_ref.get("kind", it.get("kind", "dataset"))
        role = _str_or_none(it.get("role"), 64)
        key = (ipid, iid, rev, dg, role)
        if key in seen:
            continue
        seen.add(key)
        name = _str_or_none(it.get("name"), 256) or _str_or_none(it.get("dataset_name"), 256)
        direction = _str_or_none(it.get("direction"), 32)
        admission = _str_or_none(it.get("admission"), 32) or "UNKNOWN"

        if iid is None:
            if dg is not None:
                status = "DIGEST_ONLY"
                reasons = ["DATASET_DIGEST_ONLY"]
                ref_d = None
                link = _link("dataset", "NAVIGATION", "UNAVAILABLE", False,
                             reason="仅记录数据集摘要，未解析到具体数据集版本，未生成数据集跳转链接",
                             reasons=reasons)
            else:
                status = "INVALID_REF"
                reasons = ["DATASET_REF_MISSING_ID_AND_DIGEST"]
                ref_d = None
                link = _link("dataset", "NAVIGATION", "UNAVAILABLE", False,
                             reason="数据集引用缺少 id 与摘要，无法定位具体数据集", reasons=reasons)
        elif kind not in (None, "dataset"):
            status = "INVALID_REF"
            reasons = ["UNSUPPORTED_REF_KIND"]
            ref_d = None
            link = _link("dataset", "NAVIGATION", "BLOCKED", False,
                         reason="引用 kind 不是 dataset，拒绝作为数据集链接", reasons=reasons)
        elif ipid != pid:
            status = "CROSS_PROJECT_REJECTED"
            reasons = ["CROSS_PROJECT_DATASET_REF"]
            ref_d = {"project_id": ipid, "kind": "dataset", "id": iid, "revision": rev, "digest": dg}
            link = _link("dataset", "NAVIGATION", "BLOCKED", False,
                         reason=f"跨项目数据集引用（项目 {ipid}）未在本项目显式导入，拒绝跨项目复用或跳转",
                         reasons=reasons)
        else:
            status = "LINKED"
            reasons = []
            ref_d = {"project_id": pid, "kind": "dataset", "id": iid, "revision": rev, "digest": dg}
            q = [("revision", rev)] if rev is not None else None
            link = _link("dataset", "NAVIGATION", "READY", True, href=_route_href(pid, "datasets", iid, q),
                         require_href=True)

        items.append({"id": iid, "project_id": ipid, "revision": rev, "digest": dg,
                      "name": name, "role": role, "direction": direction, "admission": admission,
                      "ref": ref_d, "status": status, "source": src, "reasons": reasons, "link": link})

    linked_count = sum(1 for i in items if i["status"] == "LINKED")
    if not items:
        state = "NONE_RECORDED"
        reasons = ["DATASET_PROVENANCE_NOT_RECORDED"]
    elif linked_count == len(items):
        state = "LINKED"
        reasons = []
    elif linked_count > 0:
        state = "PARTIAL"
        reasons = ["SOME_DATASET_REFS_UNLINKED_OR_REJECTED"]
    else:
        state = "UNLINKED"
        reasons = ["NO_DATASET_DETAIL_LINK_AVAILABLE"]
    return {"state": state, "items": items, "admission": None, "reasons": reasons}


def _build_evaluation_block(entry, evidence, pid):
    raws = []
    for x in _evidence_list(evidence, "evaluations"):
        raws.append((x, "evidence.evaluations"))
    ev_single = evidence.get("evaluation")
    if isinstance(ev_single, list):
        for x in ev_single:
            if isinstance(x, dict):
                raws.append((x, "evidence.evaluation"))
    for a in _evidence_list(evidence, "archives"):
        if _belongs_to_root(a, entry) and (a.get("evaluation_digest") or a.get("evaluation_status")):
            raws.append((a, "run_archive"))
    if entry.evaluation_digest:
        raws.append(({"evaluation_digest": entry.evaluation_digest}, "record.evaluation_digest"))

    items = []
    eval_digests = []
    seen = set()
    for it, src in raws:
        ed = _hex64_or_none(it.get("evaluation_digest"))
        if ed and ed not in eval_digests:
            eval_digests.append(ed)
        eid = _str_or_none(it.get("id"), 128) or _str_or_none(it.get("evaluation_id"), 128) or _str_or_none(it.get("comparison_id"), 128)
        dig = ed or _hex64_or_none(it.get("digest")) or _hex64_or_none(it.get("receipt_digest"))
        es = it.get("evaluation_status")
        if not (isinstance(es, str) and es):
            es = it.get("state") if it.get("state") in ("UNEVALUATED", "PARTIAL", "EVALUATED") else "UNKNOWN"
        qs = _str_or_none(it.get("quality_status"), 64) or "UNEVALUATED"
        run_id = _str_or_none(it.get("run_id"), 128)
        key = (eid, dig, run_id, es, qs)
        if key in seen:
            continue
        seen.add(key)
        reasons = []
        if src in ("record.evaluation_digest", "run_archive") and it.get("quality_status") is None and it.get("metrics") is None and it.get("evaluation_status") is None:
            reasons.append("EVALUATION_DIGEST_ONLY")

        custom_href = it.get("href")
        if custom_href is not None:
            link = _link("evaluation", "NAVIGATION", "READY", True, href=custom_href, require_href=True)
            if not link["enabled"]:
                reasons.append("UNSAFE_HREF_REJECTED")
        elif run_id:
            link = _run_nav_link(run_id, pid, "评测")
        else:
            link = _link("evaluation", "NAVIGATION", "UNAVAILABLE", False,
                         reason="仅记录评测摘要或缺少运行/详情标识，评测详情链接未接通",
                         reasons=["EVALUATION_DETAIL_LINK_UNAVAILABLE"])
            reasons.append("EVALUATION_DETAIL_LINK_UNAVAILABLE")

        receipt_verified = False
        rd = it.get("receipt_digest")
        if _is_hex64(rd):
            try:
                receipt_verified = digest({k: v for k, v in it.items() if k != "receipt_digest"}) == rd.lower()
            except Exception:
                receipt_verified = False

        items.append({
            "id": eid, "digest": dig, "evaluation_digest": ed,
            "evaluation_status": es, "quality_status": qs,
            "training_status": _str_or_none(it.get("training_status"), 64),
            "comparable": it.get("comparable") if type(it.get("comparable")) is bool else None,
            "namespace": _str_or_none(it.get("namespace"), 64),
            "protocol_digest": _hex64_or_none(it.get("protocol_digest")),
            "run_id": run_id,
            "metrics": _json_safe(it["metrics"]) if isinstance(it.get("metrics"), dict) else (
                _json_safe(it["scores"]) if isinstance(it.get("scores"), dict) else None),
            "receipt_verified": receipt_verified, "source": src,
            "reasons": sorted(set(reasons)), "link": link,
        })

    state = "RECORDED" if (items or eval_digests) else "UNEVALUATED"
    reasons = [] if state == "RECORDED" else ["NO_EVALUATION_RECORD"]
    return {"state": state, "evaluation_digests": eval_digests, "items": items,
            "reasons": reasons, "quality_qualified": False}


def _build_versions_block(entry, pool, registry):
    if entry.is_clue:
        return {"state": "UNAVAILABLE", "current_revision": None, "items": [],
                "reasons": ["CODE_CLUE_HAS_NO_MODEL_REVISIONS"]}
    rev_entries = {}
    if entry.record_type == "MODEL_REVISION":
        if registry is not None and hasattr(registry, "model_revisions"):
            try:
                for r in registry.model_revisions(entry.project_id, entry.id):
                    re = _coerce_record(r)
                    if re.project_id == entry.project_id and re.record_type == "MODEL_REVISION":
                        rev_entries[re.node_key] = re
                        pool.add_loaded(re)
            except Exception:
                pass
        for e in pool.entries.values():
            if e.record_type == "MODEL_REVISION" and e.id == entry.id and e.project_id == entry.project_id:
                rev_entries[e.node_key] = e
    else:
        rev_entries[entry.node_key] = entry
    rev_entries[entry.node_key] = entry

    current_revision = None
    for k in pool.from_list_models:
        e = pool.entries.get(k)
        if e is not None and e.id == entry.id and e.record_type == entry.record_type:
            current_revision = e.revision
            break
    sorted_entries = sorted(rev_entries.values(), key=lambda e: (-(e.revision or 0), e.record_digest or "", e.node_key))
    if current_revision is None and sorted_entries and entry.record_type == "MODEL_REVISION":
        current_revision = max((e.revision or 0) for e in sorted_entries) or None

    items = []
    for e in sorted_entries:
        href = model_detail_href(e.ref)
        link = _link("version", "NAVIGATION", "READY", True, href=href, require_href=True)
        if current_revision is not None and e.revision is not None:
            is_current = e.revision == current_revision
        elif e.record_type != "MODEL_REVISION":
            is_current = e.node_key == entry.node_key
        else:
            is_current = False
        items.append({
            "ref": e.ref, "model_id": e.model_id, "artifact_kind": e.category,
            "commit": e.commit, "source_revision": e.source_revision,
            "state": e.state, "is_current": bool(is_current),
            "is_requested": e.node_key == entry.node_key, "created_at": e.created_at,
            "href": href, "link": link,
        })
    state = "RECORDED" if len(items) > 1 else ("SINGLE" if items else "UNAVAILABLE")
    return {"state": state, "current_revision": current_revision, "items": items, "reasons": []}


def _build_trial_block(entry, evidence, lineage, capabilities, live_files_ok):
    raw_all = evidence.get("trials") if isinstance(evidence.get("trials"), list) else []
    raw_all = list(raw_all) + (list(evidence.get("trial_receipts")) if isinstance(evidence.get("trial_receipts"), list) else [])

    valid = []
    rejected = []
    for item in raw_all:
        if not isinstance(item, dict):
            rejected.append({"reasons": ["TRIAL_RECEIPT_INVALID_SHAPE"], "receipt_digest": None, "asset_id": None})
            continue
        probe = item.get("receipt") if isinstance(item.get("receipt"), dict) else item
        envelope = item if (isinstance(item.get("receipt"), dict) or item.get("scope") == "ARTIFACT_NATIVE_RELOAD_MODE") else None
        codes = []
        if not isinstance(probe, dict) or probe.get("scope") != "ARTIFACT_NATIVE_RELOAD":
            codes.append("TRIAL_RECEIPT_SCOPE_INVALID")
        if not isinstance(probe, dict) or probe.get("finite") is not True:
            codes.append("TRIAL_RECEIPT_NON_FINITE")
        if not isinstance(probe, dict) or not isinstance(probe.get("logits_shape"), list) or not probe["logits_shape"] or not all(
                type(x) is int and not isinstance(x, bool) and x > 0 for x in (probe.get("logits_shape") or [])):
            codes.append("TRIAL_RECEIPT_INVALID_LOGITS_SHAPE")
        if not isinstance(probe, dict) or probe.get("selected_model_qualified") is not False:
            codes.append("RECEIPT_CLAIMS_MODEL_QUALIFIED")

        rd = probe.get("receipt_digest") if isinstance(probe, dict) else None
        rd_norm = rd.lower() if _is_hex64(rd) else None
        if rd_norm is None:
            codes.append("TRIAL_RECEIPT_DIGEST_MISSING")
        else:
            try:
                ok_digest = digest({k: v for k, v in probe.items() if k != "receipt_digest"}) == rd_norm
            except Exception:
                ok_digest = False
            if not ok_digest:
                codes.append("TRIAL_RECEIPT_DIGEST_MISMATCH")

        ok_id = False
        if isinstance(probe, dict):
            if entry.is_artifact:
                ok_id = probe.get("asset_id") == entry.asset_id and probe.get("artifact_digest") == entry.artifact_digest
                if envelope is not None:
                    if envelope.get("asset_id") is not None and envelope.get("asset_id") != probe.get("asset_id"):
                        ok_id = False
                    if envelope.get("artifact_digest") is not None and envelope.get("artifact_digest") != probe.get("artifact_digest"):
                        ok_id = False
            else:
                mr = item.get("model_ref") if isinstance(item.get("model_ref"), dict) else None
                if mr is not None:
                    try:
                        nr = normalize_model_ref(mr, default_project_id=entry.project_id)
                        ok_id = (nr["project_id"] == entry.project_id and nr["id"] in (entry.id, entry.model_id)
                                 and (nr["revision"] is None or nr["revision"] == entry.revision)
                                 and (nr["digest"] is None or nr["digest"] == entry.record_digest))
                    except ModelLineageError:
                        ok_id = False
                if not ok_id and _hex64_or_none(item.get("model_digest")) == entry.record_digest:
                    ok_id = True
                if not ok_id and entry.manifest_digest and item.get("artifact_digest") == entry.manifest_digest:
                    ok_id = True
        if not ok_id:
            codes.append("TRIAL_RECEIPT_MODEL_MISMATCH")

        mode = None
        process_isolated = None
        server_pid = None
        child_pid = None
        if envelope is not None:
            mode_raw = envelope.get("mode")
            if mode_raw is not None and mode_raw not in ("new_process", "in_process"):
                codes.append("TRIAL_ENVELOPE_MODE_INVALID")
            elif mode_raw in ("new_process", "in_process"):
                mode = mode_raw
            exit_code = envelope.get("exit_code")
            if exit_code is not None and exit_code != 0:
                codes.append("TRIAL_ENVELOPE_NONZERO_EXIT")
            server_pid = _pos_int(envelope.get("server_pid"))
            child_pid = _pos_int(envelope.get("child_pid"))
            if mode == "new_process":
                process_isolated = (envelope.get("process_isolated") is True and server_pid is not None
                                    and child_pid is not None and child_pid != server_pid)
                if not process_isolated:
                    codes.append("TRIAL_ENVELOPE_PROCESS_ISOLATION_UNVERIFIED")
            elif mode == "in_process":
                process_isolated = False
            else:
                process_isolated = envelope.get("process_isolated") if type(envelope.get("process_isolated")) is bool else None

        codes = sorted(set(codes))
        if codes:
            rejected.append({"reasons": codes, "receipt_digest": rd_norm,
                             "asset_id": probe.get("asset_id") if isinstance(probe.get("asset_id"), str) else None})
        else:
            valid.append({
                "receipt_digest": rd_norm, "scope": "ARTIFACT_NATIVE_RELOAD",
                "format": _str_or_none(probe.get("format"), 64),
                "asset_id": probe.get("asset_id") if isinstance(probe.get("asset_id"), str) else None,
                "artifact_digest": probe.get("artifact_digest") if isinstance(probe.get("artifact_digest"), str) else None,
                "finite": True, "logits_shape": [int(x) for x in probe["logits_shape"]],
                "mode": mode, "process_isolated": process_isolated,
                "server_pid": server_pid, "child_pid": child_pid,
                "selected_model_qualified": False, "receipt": _json_safe(probe),
            })

    state = "VERIFIED_RECEIPT" if valid else ("NOT_APPLICABLE" if entry.is_clue else "NO_VERIFIED_RECEIPT")
    treasons = []
    if valid:
        treasons.append("VERIFIED_TRIAL_RECEIPT_PRESENT")
    if not raw_all:
        treasons.append("NO_TRIAL_RECEIPT_RECORDED")
    if rejected:
        treasons.append("REJECTED_TRIAL_RECEIPTS_PRESENT")

    blockers = []  # (code, human_text)
    if entry.is_clue:
        blockers.append(("TRIAL_CODE_CLUE", "代码仓线索无模型权重，不可进行模型试用"))
    else:
        if not live_files_ok:
            blockers.append(("MODEL_BYTES_MISSING_OR_CHANGED", "模型文件缺失、字节校验未通过或登记状态不可用，不可试用"))
        if entry.usable is False:
            blockers.append(("MODEL_UNUSABLE", "模型登记可用性为 False（如缺分片或权重不全），不可试用"))
        if entry.category == "ADAPTER" and lineage["base_state"] != "RESOLVED":
            blockers.append(("BASE_MODEL_UNRESOLVED", "父基模缺失或基模引用被拒绝，无法拼装 Adapter 基座进行试用；未替代基模"))
    cap_trial = capabilities.get("trial") is True
    t_href = capabilities.get("trial_href") if isinstance(capabilities.get("trial_href"), str) else None
    if cap_trial and not blockers:
        tlink = _link("trial", "ACTION", "VERIFIED" if valid else "READY", True, href=t_href, reason=None, reasons=[])
    else:
        codes = [c for c, _ in blockers] + ([] if cap_trial else ["TRIAL_NOT_CONNECTED"])
        texts = [t for _, t in blockers] + ([] if cap_trial else ["试用/重载接口未接通当前工作台（未提供已验证的服务端重载能力）"])
        st = "NOT_CONNECTED" if not cap_trial else "BLOCKED"
        tlink = _link("trial", "ACTION", st, False, reason="；".join(texts), reasons=codes)

    return {
        "state": state, "link": tlink, "receipts": valid, "rejected_receipts": rejected,
        "runnable": False, "training_authorized": False, "selected_model_qualified": False,
        "reasons": treasons,
    }


def _build_exports_block(entry, evidence, capabilities):
    raws = []
    for x in _evidence_list(evidence, "exports"):
        raws.append((x, "evidence.exports"))
    for a in _evidence_list(evidence, "archives"):
        if _belongs_to_root(a, entry) and (a.get("export_path") or a.get("artifact_status") or a.get("artifact_digest")):
            raws.append((a, "run_archive"))

    items = []
    seen_ids = set()
    cap_export = capabilities.get("export") is True
    for it, src in raws:
        dg = _hex64_or_none(it.get("artifact_digest"))
        eid = (_str_or_none(it.get("export_id"), 128) or _str_or_none(it.get("id"), 128)
               or (f"exp-{it['run_id']}-{it['arm']}" if it.get("run_id") and it.get("arm") else None)
               or ("exp-" + digest({"d": dg, "p": it.get("export_path") or it.get("path"), "s": it.get("artifact_status")})[:16]))
        if eid in seen_ids:
            continue
        seen_ids.add(eid)
        ast = _str_or_none(it.get("artifact_status"), 64) or _str_or_none(it.get("status"), 64) or "UNVERIFIED"
        receipt_verified = _archive_receipt_valid(it) if src == "run_archive" else (it.get("receipt_verified") is True and _is_hex64(it.get("receipt_digest")))
        export_verified = (it.get("export_verified") is True or it.get("verified") is True
                           or (src == "run_archive" and ast == "VERIFIED"))

        codes = []
        texts = []
        cand_href = it.get("download_href") or it.get("href")
        href_ok = True
        if cand_href is not None and not _safe_internal_href(cand_href):
            href_ok = False
            codes.append("UNSAFE_HREF_REJECTED")
            texts.append("导出链接地址不是受控服务端路径，已拒绝")
        if entry.is_clue:
            codes.append("EXPORT_CODE_CLUE")
            texts.append("代码仓线索无模型权重，不可导出")
        if ast in ("MISSING_OR_CHANGED", "NOT_COMMITTED", "NOT_APPLICABLE"):
            codes.append("EXPORT_ARTIFACT_UNAVAILABLE")
            texts.append(f"导出产物状态为 {ast}，不可作为已验证导出下载")
        if not cap_export:
            codes.append("EXPORT_NOT_CONNECTED")
            texts.append("导出/下载接口未接通当前模型详情（未提供已验证的服务端导出路由）")
        if not href_ok and "EXPORT_NOT_CONNECTED" not in codes:
            codes.append("EXPORT_HREF_UNAVAILABLE")
            texts.append("缺少可用的受控导出链接地址")

        codes = list(dict.fromkeys(codes))
        texts = list(dict.fromkeys(texts))
        if codes:
            st = "NOT_CONNECTED" if "EXPORT_NOT_CONNECTED" in codes else "BLOCKED"
            link = _link("download", "ACTION", st, False, href=None, reason="；".join(texts), reasons=codes)
        else:
            clean_href = cand_href if (cand_href is not None and _safe_internal_href(cand_href)) else None
            link = _link("download", "ACTION", "READY", True, href=clean_href, reason=None, reasons=[], require_href=False)

        items.append({
            "export_id": eid, "run_id": _str_or_none(it.get("run_id"), 128),
            "stage_id": _str_or_none(it.get("stage_id"), 64), "arm": _str_or_none(it.get("arm"), 32),
            "path": it.get("export_path") if isinstance(it.get("export_path"), str) else (it.get("path") if isinstance(it.get("path"), str) else None),
            "format": _str_or_none(it.get("format"), 32), "kind": _str_or_none(it.get("kind"), 64),
            "artifact_digest": dg, "artifact_status": ast,
            "export_verified": bool(export_verified), "receipt_verified": bool(receipt_verified),
            "current_bytes_rechecked": False, "source": src,
            "link": link, "reasons": codes,
        })

    available_count = sum(1 for i in items if i["link"]["enabled"])
    if available_count:
        first_link = next((i["link"] for i in items if i["link"]["enabled"]), None)
        slink = _link("export", "ACTION", "READY", True, href=first_link["href"] if first_link else None, reason=None, reasons=[])
        state = "AVAILABLE"
        sreasons = []
    else:
        codes = sorted({c for i in items for c in i["link"]["reasons"]}) or (["NO_EXPORT_ARTIFACT"] if not entry.is_clue else ["EXPORT_CODE_CLUE"])
        texts = []
        for i in items:
            r = i["link"]["reason"]
            if r and r not in texts and len(texts) < 4:
                texts.append(r)
        if not texts:
            texts.append("当前模型无已登记导出产物" if not entry.is_clue else "代码仓线索无模型权重可导出")
        if not cap_export and not any("导出/下载接口未接通" in t for t in texts):
            texts.insert(0, "导出/下载接口未接通当前模型详情")
        st = "NOT_CONNECTED" if not cap_export else ("BLOCKED" if items or entry.is_clue else "UNAVAILABLE")
        slink = _link("export", "ACTION", st, False, href=None, reason="；".join(texts), reasons=codes)
        state = "RECORDED" if items else "NONE_RECORDED"
        sreasons = codes
    return {"state": state, "link": slink, "items": items, "available_count": available_count, "reasons": sreasons}


# ---------------------------------------------------------------------------
# Public builders.
# ---------------------------------------------------------------------------

def _build_detail(model_ref, *, project_id=None, registry=None, artifact_registry=None,
                  records=None, parent_ref=None, edges=None, evidence=None,
                  capabilities=None, verify_bytes=False, check_files=True):
    evidence = evidence if isinstance(evidence, dict) else {}
    capabilities = capabilities if isinstance(capabilities, dict) else {}

    ref_pid_hint = None
    if isinstance(model_ref, dict):
        ref_pid_hint = model_ref.get("project_id", model_ref.get("project"))
    elif isinstance(model_ref, ModelRevision):
        ref_pid_hint = model_ref["project_id"]
    elif isinstance(model_ref, RevisionRef):
        ref_pid_hint = model_ref.project_id
    scope_pid = project_id if project_id is not None else (ref_pid_hint or "default")
    _check_pid(scope_pid)
    ref = normalize_model_ref(model_ref, default_project_id=scope_pid)
    if project_id is not None and ref["project_id"] != project_id:
        _err("cross-project model reference rejected for requested project scope")
    pid = ref["project_id"]

    pool = _Pool(pid, registry=registry, artifact_registry=artifact_registry, records=records)
    root_entry = _resolve_root_entry(ref, pool)
    ref = root_entry.ref

    struct_pack = _build_layers_and_structure(root_entry, pool)
    lineage = _LineageBuilder(root_entry, pool, parent_ref=parent_ref, edges=edges).build()
    files_block, live_files_ok, ver = _build_files_and_verification(
        root_entry, pool, bool(verify_bytes), bool(check_files), capabilities, ref)
    adapter_block = _build_adapter_block(root_entry, pool)

    cfg_summary = struct_pack["config"]
    structure = struct_pack["structure"]
    moe = struct_pack["moe"]
    layers = struct_pack["layers"]
    quant = struct_pack["quantization"]

    bytes_verified = ver["bytes_verified"]
    availability = root_entry.availability
    if files_block["state"] == "MISSING_OR_CHANGED":
        availability = "MISSING_OR_CHANGED"
    elif files_block["state"] == "MODEL_ROOT_MISSING":
        availability = "MODEL_ROOT_MISSING"
    elif ver["rechecked"] and files_block["state"] == "BYTES_VERIFIED":
        availability = "LOCAL_BYTES_VERIFIED"

    card = {
        "schema": CARD_SCHEMA, "version": LINEAGE_VERSION, "project_id": pid,
        "ref": ref, "record_type": root_entry.record_type, "source_registry": root_entry.source_registry,
        "model_id": root_entry.model_id, "name": root_entry.model_id, "entity_id": root_entry.id,
        "artifact_kind": root_entry.category, "artifact_kind_raw": root_entry.raw_kind,
        "category": root_entry.category,
        "model_type": cfg_summary["model_type"] or root_entry.model_type,
        "architectures": cfg_summary["architectures"] or root_entry.architectures,
        "formats": structure["formats"],
        "license": root_entry.license, "license_source": root_entry.license_source,
        "license_info": _json_safe(root_entry.license_info) or {},
        "source": _json_safe(root_entry.source), "source_kind": root_entry.source_kind,
        "commit": root_entry.commit, "source_revision": root_entry.source_revision,
        "state": root_entry.state, "usable": root_entry.usable, "availability": availability,
        "bytes_verified": bytes_verified,
        "verification": {"checked": ver["checked"], "state": ver["state"],
                         "issues": ver["issues"], "rechecked": ver["rechecked"]},
        "identity": {
            "manifest_digest": root_entry.manifest_digest, "config_digest": root_entry.config_digest,
            "preview_digest": root_entry.preview_digest, "record_digest": root_entry.record_digest,
            "artifact_digest": root_entry.artifact_digest, "asset_id": root_entry.asset_id,
        },
        "config": cfg_summary, "structure": structure,
        "quantization": quant, "moe": moe, "adapter": adapter_block,
        "lineage_summary": {
            "complete": lineage["complete"], "base_state": lineage["base_state"],
            "immediate_parent_ref": lineage["immediate_parent"]["ref"],
            "resolved_parent_refs": [n["ref"] for n in lineage["nodes"] if n["resolved"] and n["node_id"] != lineage["root_node_id"]],
            "resolved_node_count": sum(1 for n in lineage["nodes"] if n["resolved"]),
            "missing_parent_count": sum(1 for n in lineage["nodes"] if n["state"] == "MISSING_PARENT"),
            "rejected_parent_count": len(lineage["rejected_edges"]),
        },
        "runnable": False, "training_authorized": False, "native_load": "NOT_RUN",
    }
    card["card_digest"] = digest(card)

    training = _build_training_block(root_entry, pool, lineage, evidence, pid)
    data = _build_data_block(root_entry, evidence, pid)
    evaluation = _build_evaluation_block(root_entry, evidence, pid)
    versions = _build_versions_block(root_entry, pool, registry)
    trial = _build_trial_block(root_entry, evidence, lineage, capabilities, live_files_ok)
    exports = _build_exports_block(root_entry, evidence, capabilities)

    ip = lineage["immediate_parent"]
    if ip["state"] == "RESOLVED" and ip["ref"]:
        parent_link = _link("parent", "NAVIGATION", "READY", True, href=model_detail_href(ip["ref"]), require_href=True)
    else:
        pcode = ip["reasons"] or ["PARENT_NOT_BOUND"]
        ptext = ("无已解析父模型可跳转（" + "、".join(pcode) + "）") if ip["state"] != "NONE" else "当前模型无直接父模型引用，未提供父模型跳转"
        if ip["state"] == "NONE" and not lineage["requires_parent"] and root_entry.category == "BASE_WEIGHTS":
            ptext = "当前模型为基座权重且无父模型引用，无父模型跳转"
        parent_link = _link("parent", "NAVIGATION", "BLOCKED" if ip["state"] == "REJECTED" else "UNAVAILABLE",
                            False, reason=ptext, reasons=pcode)

    cmp_cap = capabilities.get("compare") is True
    if cmp_cap and layers["state"] in ("OBSERVED", "PARTIAL"):
        compare_link = _link("compare", "ACTION", "READY", True, reason=None, reasons=[])
    elif not cmp_cap:
        compare_link = _link("compare", "ACTION", "NOT_CONNECTED", False,
                             reason="结构对照入口未接通当前工作台（未提供对照选择回调）", reasons=["COMPARE_NOT_CONNECTED"])
    else:
        compare_link = _link("compare", "ACTION", "UNAVAILABLE", False,
                             reason="模型张量结构未知或权重头不可用，无法做结构对照", reasons=["STRUCTURE_UNKNOWN_FOR_COMPARE"])

    train_cap = capabilities.get("train") is True
    if train_cap and not root_entry.is_clue and live_files_ok:
        train_link = _link("train", "NAVIGATION", "READY", True,
                           href=_route_href(pid, "templates", root_entry.id), require_href=True)
    else:
        train_link = _link("train", "NAVIGATION", "NOT_CONNECTED", False,
                           reason="训练须从训练模板与预检显式启动；模型详情不直接启动训练（模板跳转未接通）",
                           reasons=["TRAIN_NOT_CONNECTED"])

    issues = sorted(set(lineage["issues"] + structure["issues"] + moe["issues"] + files_block["reasons"]))

    detail = {
        "schema": DETAIL_SCHEMA, "version": LINEAGE_VERSION, "project_id": pid, "ref": ref,
        "card": card, "lineage": lineage, "layers": layers, "files": files_block,
        "training": training, "data": data, "evaluation": evaluation, "versions": versions,
        "trial": trial, "export": exports,
        "links": {"trial": trial["link"], "export": exports["link"], "compare": compare_link,
                  "train": train_link, "parent": parent_link},
        "issues": issues, "native_load": "NOT_RUN", "runnable": False, "training_authorized": False,
    }
    detail["detail_digest"] = digest(detail)
    return detail


def build_model_detail(model_ref, *, project_id=None, registry=None, artifact_registry=None,
                       records=None, parent_ref=None, edges=None, evidence=None,
                       capabilities=None, verify_bytes=False, check_files=True):
    """Build ``modelRef -> {card, lineage, layers, files, training, data, evaluation,
    versions, trial, export, links, ...}``. See module docstring for guarantees."""
    return _build_detail(
        model_ref, project_id=project_id, registry=registry, artifact_registry=artifact_registry,
        records=records, parent_ref=parent_ref, edges=edges, evidence=evidence,
        capabilities=capabilities, verify_bytes=verify_bytes, check_files=check_files)


def build_model_card(model_ref, **kwargs):
    return build_model_detail(model_ref, **kwargs)["card"]


def build_model_lineage(model_ref, **kwargs):
    return build_model_detail(model_ref, **kwargs)["lineage"]


# ---------------------------------------------------------------------------
# Model list summaries (record-metadata only; never opens weight headers).
# ---------------------------------------------------------------------------

def build_model_summary(record, *, is_current=None):
    e = _coerce_record(record)
    hs = e.header_summary or {}
    se = hs.get("stored_elements") if hs.get("ok") is True and _int_or_none(hs.get("stored_elements")) is not None else None
    dtypes = hs_dtypes(e) if hs.get("ok") is True else []
    href = model_detail_href(e.ref)
    link = _link("model", "NAVIGATION", "READY", True, href=href, require_href=True)
    loc = e.source.get("locator") if isinstance(e.source, dict) and isinstance(e.source.get("locator"), str) else None
    total_bytes = _int_or_none(e.raw.get("total_bytes")) if isinstance(e.raw, dict) and _int_or_none(e.raw.get("total_bytes")) is not None else sum(f["bytes"] for f in e.files)
    weight_bytes = _int_or_none(e.raw.get("weight_bytes")) if isinstance(e.raw, dict) and _int_or_none(e.raw.get("weight_bytes")) is not None else sum(f["bytes"] for f in e.files if f["role"] == "weights")
    return {
        "schema": SUMMARY_SCHEMA, "project_id": e.project_id, "ref": e.ref,
        "model_id": e.model_id, "name": e.model_id,
        "artifact_kind": e.category, "artifact_kind_raw": e.raw_kind,
        "model_type": e.model_type, "architectures": list(e.architectures),
        "state": e.state, "usable": e.usable, "availability": e.availability,
        "is_current": bool(is_current) if is_current is not None else None,
        "license": e.license, "commit": e.commit, "source_kind": e.source_kind, "source_locator": loc,
        "file_count": len(e.files), "total_bytes": total_bytes, "weight_bytes": weight_bytes,
        "formats": list(e.formats), "stored_elements": se, "dtypes": dtypes,
        "quantized": (True if e.category == "QUANTIZED" else False) if not e.is_clue else None,
        "quantized_basis": "ARTIFACT_KIND",
        "detail_href": href, "link": link, "runnable": False, "training_authorized": False,
    }


def list_model_summaries(project_id="default", *, registry=None, records=None,
                         query=None, artifact_kind=None, model_type=None):
    _check_pid(project_id)
    ordered = []
    seen = set()
    if registry is not None:
        for m in registry.list_models(project_id):
            e = _coerce_record(m)
            if e.project_id == project_id and not e.is_clue and e.node_key not in seen:
                seen.add(e.node_key)
                ordered.append((e, True))
    if records is not None:
        extra = []
        for r in records:
            e = _coerce_record(r)
            if e.project_id == project_id and not e.is_clue and e.node_key not in seen:
                seen.add(e.node_key)
                extra.append(e)
        extra.sort(key=lambda e: (-(e.revision or 0), e.id, e.node_key))
        for e in extra:
            ordered.append((e, None))

    all_summaries = [build_model_summary(e, is_current=cur) for e, cur in ordered]
    q = query.strip().lower() if isinstance(query, str) and query.strip() else None
    items = []
    for s in all_summaries:
        if artifact_kind is not None and s["artifact_kind"] != artifact_kind:
            continue
        if model_type is not None and s["model_type"] != model_type:
            continue
        if q is not None:
            hay = " ".join(str(x) for x in (s["model_id"], s["ref"]["id"], s.get("source_locator"), s.get("artifact_kind"), s.get("model_type")) if x).lower()
            if q not in hay:
                continue
        items.append(s)
    return {
        "schema": LIST_SCHEMA, "version": LINEAGE_VERSION, "project_id": project_id,
        "items": items, "count": len(items), "total_candidates": len(all_summaries),
        "next": None, "filters": {"query": query, "artifact_kind": artifact_kind, "model_type": model_type},
        "runnable": False, "training_authorized": False,
    }


# ---------------------------------------------------------------------------
# Structure comparison (02B evidence: 结构对照).
# ---------------------------------------------------------------------------

def _pair_layer_rows(l_items, r_items):
    l_by_mod = {}
    r_by_mod = {}
    for r in l_items:
        l_by_mod.setdefault(r["module"], []).append(r)
    for r in r_items:
        r_by_mod.setdefault(r["module"], []).append(r)

    l_used, r_used = set(), set()
    pairs = []
    for mod in sorted(set(l_by_mod) & set(r_by_mod)):
        ls, rs = l_by_mod[mod], r_by_mod[mod]
        if len(ls) == 1 and len(rs) == 1:
            l_used.add(id(ls[0]))
            r_used.add(id(rs[0]))
            pairs.append((ls[0], rs[0], "MODULE"))

    l_rem = [r for r in l_items if id(r) not in l_used]
    r_rem = [r for r in r_items if id(r) not in r_used]
    l_by_idx, r_by_idx = {}, {}
    for r in l_rem:
        l_by_idx.setdefault(r["index"], []).append(r)
    for r in r_rem:
        r_by_idx.setdefault(r["index"], []).append(r)
    for idx in sorted(set(l_by_idx) & set(r_by_idx)):
        ls, rs = l_by_idx[idx], r_by_idx[idx]
        if len(ls) == 1 and len(rs) == 1:
            l_used.add(id(ls[0]))
            r_used.add(id(rs[0]))
            pairs.append((ls[0], rs[0], "LAYER_INDEX"))

    for r in l_items:
        if id(r) not in l_used:
            pairs.append((r, None, None))
    for r in r_items:
        if id(r) not in r_used:
            pairs.append((None, r, None))
    return pairs


def compare_model_details(left, right):
    """Pure structure comparison between two ModelDetail dicts (no weight loading)."""
    if (not isinstance(left, dict) or not isinstance(right, dict)
            or not isinstance(left.get("card"), dict) or not isinstance(right.get("card"), dict)
            or not isinstance(left.get("layers"), dict) or not isinstance(right.get("layers"), dict)):
        _err("compare_model_details expects two build_model_detail results")
    lc, rc = left["card"], right["card"]
    ll, rl = left["layers"], right["layers"]
    comparable = ll["state"] == "OBSERVED" and rl["state"] == "OBSERVED"
    reasons = []
    if ll["state"] != "OBSERVED":
        reasons.append("LEFT_LAYERS_UNAVAILABLE")
    if rl["state"] != "OBSERVED":
        reasons.append("RIGHT_LAYERS_UNAVAILABLE")

    ls = lc["structure"]["stored_elements"]
    rs = rc["structure"]["stored_elements"]
    delta_el = (rs - ls) if (type(ls) is int and type(rs) is int) else None

    cfg_keys = ("model_type", "layers", "hidden_size", "intermediate_size", "attention_heads", "kv_heads", "context")
    cfg_cmp = {}
    for k in cfg_keys:
        lv, rv = lc["config"].get(k), rc["config"].get(k)
        cfg_cmp[k] = {"left": lv, "right": rv, "changed": (lv != rv) if (lv is not None and rv is not None) else None}

    lq, rq = lc["quantization"], rc["quantization"]
    lm, rm = lq.get("bits"), rq.get("bits")
    le, re_ = lc["moe"].get("configured_experts"), rc["moe"].get("configured_experts")
    lk, rk = lc["moe"].get("experts_per_token"), rc["moe"].get("experts_per_token")

    cmp_items = []
    only_l, only_r = [], []
    for lrow, rrow, basis in _pair_layer_rows(ll["items"], rl["items"]):
        if lrow is not None and rrow is not None:
            l_el, r_el = lrow["stored_elements"], rrow["stored_elements"]
            item = {
                "index": lrow["index"], "state": "BOTH", "match_basis": basis,
                "left_module": lrow["module"], "right_module": rrow["module"],
                "left_stored_elements": l_el, "right_stored_elements": r_el,
                "delta_stored_elements": (r_el - l_el) if (type(l_el) is int and type(r_el) is int) else None,
                "left_precision": lrow["precision"], "right_precision": rrow["precision"],
                "dtypes_changed": lrow["dtypes"] != rrow["dtypes"],
                "elements_changed": (l_el != r_el) if (type(l_el) is int and type(r_el) is int) else None,
                "left_expert_count": lrow["observed_expert_count"],
                "right_expert_count": rrow["observed_expert_count"],
            }
        elif lrow is not None:
            only_l.append(lrow["index"])
            item = {
                "index": lrow["index"], "state": "LEFT_ONLY", "match_basis": None,
                "left_module": lrow["module"], "right_module": None,
                "left_stored_elements": lrow["stored_elements"], "right_stored_elements": None,
                "delta_stored_elements": None, "left_precision": lrow["precision"], "right_precision": None,
                "dtypes_changed": None, "elements_changed": None,
                "left_expert_count": lrow["observed_expert_count"], "right_expert_count": None,
            }
        else:
            only_r.append(rrow["index"])
            item = {
                "index": rrow["index"], "state": "RIGHT_ONLY", "match_basis": None,
                "left_module": None, "right_module": rrow["module"],
                "left_stored_elements": None, "right_stored_elements": rrow["stored_elements"],
                "delta_stored_elements": None, "left_precision": None, "right_precision": rrow["precision"],
                "dtypes_changed": None, "elements_changed": None,
                "left_expert_count": None, "right_expert_count": rrow["observed_expert_count"],
            }
        cmp_items.append(item)
    cmp_items.sort(key=lambda x: (x["index"] if x["index"] is not None else -1, x["left_module"] or x["right_module"] or ""))
    only_l.sort()
    only_r.sort()
    common_count = sum(1 for x in cmp_items if x["state"] == "BOTH")
    changed_count = sum(1 for x in cmp_items if x["state"] == "BOTH" and (x["dtypes_changed"] or x["elements_changed"]))

    return {
        "schema": COMPARISON_SCHEMA, "version": LINEAGE_VERSION,
        "left": {"ref": lc["ref"], "model_id": lc["model_id"], "artifact_kind": lc["artifact_kind"]},
        "right": {"ref": rc["ref"], "model_id": rc["model_id"], "artifact_kind": rc["artifact_kind"]},
        "cross_project": lc["project_id"] != rc["project_id"],
        "comparable": comparable, "reasons": reasons,
        "family": {"left": lc["structure"]["family"], "right": rc["structure"]["family"],
                   "same": lc["structure"]["family"] == rc["structure"]["family"]},
        "config": cfg_cmp,
        "quantization": {
            "left_bits": lm, "right_bits": rm,
            "bits_changed": (lm != rm) if (lm is not None and rm is not None) else None,
            "left_method": lq.get("quant_method"), "right_method": rq.get("quant_method"),
            "left_quantized": lq.get("quantized"), "right_quantized": rq.get("quantized"),
        },
        "moe": {
            "left_experts": le, "right_experts": re_,
            "experts_changed": (le != re_) if (le is not None and re_ is not None) else None,
            "left_top_k": lk, "right_top_k": rk,
            "top_k_changed": (lk != rk) if (lk is not None and rk is not None) else None,
        },
        "stored_elements": {"left": ls, "right": rs, "delta": delta_el},
        "layers": {
            "matched_by": "MODULE_OR_UNIQUE_INDEX", "common_count": common_count,
            "only_left": only_l, "only_right": only_r, "changed_count": changed_count,
            "items": cmp_items,
        },
        "parameter_note": "对照基于权重头部存储张量元素与 dtype / GGML 类型，非去重参数量，未加载或比较权重数值；差值为右−左。",
    }
