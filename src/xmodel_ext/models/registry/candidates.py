"""R6 08B candidate registration, merge, quantization and lineage.

Interface:
    candidate + transform -> (ModelRevision, Lineage)

``CandidateModelService.execute`` returns a ``CandidateTransformResult`` which
carries the primary ``ModelRevision`` (``.revision``), the canonical 08B
``Lineage`` dict (``.lineage``), all produced/bound ``ModelRevision`` objects
(``.revisions``), and the sealed transform receipt (``.receipt``). It also
unpacks as ``revision, lineage = result``.

Hard boundaries:
- Local CPU only. Never downloads, never touches GPU, never reads holdout data.
- Base weights are opened read-only; base file hashes are compared before and
  after every attempt and failures preserve the base (``base_replaced=False``).
- Adapter, merged FP16, Q8 and Q4 are staged, reloaded from disk, and measured
  against predeclared thresholds before any ModelRevision row is committed.
  Failure rolls back the whole batch and records an immutable FAILED receipt.
- Q8 is native PyTorch dynamic INT8 Linear (x86/oneDNN family) in the existing
  XModel packed safetensors container (Qwen3 dense scope per ST04.2).
- Q4 is real GGUF Q4_0 block packing (32 weights per 18-byte block) into
  ``model.gguf`` + F32 non-quantized tensors, reloaded from file via GGUFReader,
  packed-byte sha256 verification and ``gguf.dequantize`` -> CPU forward pass.
  Native llama.cpp / Q4 integer kernels are NOT executed (llama-cli/llama_cpp are
  absent here): ``native_q4_kernel_executed=False``, ``llama_cpp_runtime=NOT_RUN``.
- Trial, manual adoption and export are separate explicit operations with
  append-only audit rows. None replaces the base model or grants quality,
  mobile-device or V100 qualification.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable

from ...contracts import ContractError, canonical, digest, loads
from ...contracts.studio import RevisionRef
from ...adapters.training import _files
from ...adapters.quantization.engine import X86_CPU_ENGINES
from ...adapters.quantization.ptq import export_int8_cpu, reload_int8_cpu
from ..inspector import inspect_model_import
from ..lineage import build_model_detail, build_model_lineage
from . import (
    MODEL_ENTITY_ID,
    REVISION_SCHEMA,
    ModelImportRegistry,
    ModelRevision,
    _check_project_id,
    _revision_from_record,
)

CANDIDATE_LINEAGE_SCHEMA = "xmodel-ext-candidate-lineage-v1"
CANDIDATE_DETAIL_SCHEMA = "xmodel-ext-candidate-detail-v1"
CANDIDATE_OVERVIEW_SCHEMA = "xmodel-ext-candidate-overview-v1"
CANDIDATE_RECEIPT_SCHEMA = "xmodel-ext-candidate-transform-receipt-v1"
CANDIDATE_META_SCHEMA = "xmodel-ext-candidate-revision-meta-v1"
Q4_FORMAT = "xmodel-gguf-q4_0-container-v1"

TRANSFORM_KINDS = frozenset({"REGISTER_ADAPTER", "MERGE", "QUANTIZE"})
PRECISIONS = ("FP16", "Q8", "Q4")
DEFAULT_EVAL_PROMPTS = ("hello world", "hello", "world hello")
MAX_LINEAGE_CHAIN = 64

PRODUCING_LABELS = {
    "ADAPTER": "PEFT_ADAPTER_REGISTER",
    "FP16": "MERGE_FP16",
    "Q8": "PTQ_INT8_Q8",
    "Q4": "GGUF_Q4_0",
}
ENTITY_PREFIX = {"ADAPTER": "adp", "FP16": "mg", "Q8": "q8", "Q4": "q4"}
EXPORT_FORMATS = {"ADAPTER": "peft_adapter", "FP16": "safetensors_fp16", "Q8": "packed_int8", "Q4": "gguf_q4_0"}
PRIMARY_WEIGHT_FILE = {
    "ADAPTER": "adapter_model.safetensors",
    "FP16": "model.safetensors",
    "Q8": "packed.safetensors",
    "Q4": "model.gguf",
}

DEFAULT_THRESHOLDS = {
    "merge": {"max_abs_error": 1e-4, "mean_abs_error": 1e-5},
    "FP16": {"vs_fp32_max_abs_error": 0.02, "vs_fp32_mean_abs_error": 0.005, "reload_max_abs_error": 1e-5},
    "Q8": {"max_abs_error": 0.25, "mean_abs_error": 0.05, "min_cosine": 0.98,
           "min_token_agreement": 0.5, "max_nll_increase": 0.15, "reload_max_abs_error": 1e-5},
    "Q4": {"max_abs_error": 0.75, "mean_abs_error": 0.15, "min_cosine": 0.95,
           "min_token_agreement": 0.5, "max_nll_increase": 0.35, "reload_max_abs_error": 1e-5},
}

_FORBIDDEN_CLAIM_KEYS = frozenset({
    "runnable", "quality_qualified", "selected_model_qualified", "mobile_usable",
    "mobile_device_tested", "training_authorized", "adopted", "auto_adopt",
    "adoption_authorized", "deployment_authorized", "holdout", "v100_tested",
    "inference_runtime_qualified", "download_authorized",
})

_CANDIDATE_KEYS = frozenset({
    "project_id", "name", "model_id", "entity_id", "adapter_path", "adapter_ref", "parent_ref",
    "source_ref", "license", "metadata",
})
_TRANSFORM_KEYS = frozenset({
    "kind", "precisions", "precision", "thresholds", "eval_prompts", "max_length",
    "merge_scale_multiplier", "recipe_digest",
})
_BASE_PARENT_KINDS = frozenset({"BASE_WEIGHTS", "MERGED", "PRUNED", "CHECKPOINT"})
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")

_SIDE_SCHEMA = """
CREATE TABLE IF NOT EXISTS candidate_transform_runs (
 run_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, request_key TEXT,
 status TEXT NOT NULL, candidate_digest TEXT NOT NULL, transform_digest TEXT NOT NULL,
 error_code TEXT, record_json TEXT NOT NULL, receipt_digest TEXT NOT NULL, created_at TEXT NOT NULL,
 UNIQUE(project_id, request_key)
);
CREATE INDEX IF NOT EXISTS candidate_transform_runs_project ON candidate_transform_runs(project_id, created_at DESC);
CREATE TABLE IF NOT EXISTS candidate_revision_meta (
 project_id TEXT NOT NULL, entity_id TEXT NOT NULL, revision INTEGER NOT NULL,
 record_json TEXT NOT NULL, meta_digest TEXT NOT NULL, created_at TEXT NOT NULL,
 PRIMARY KEY(project_id, entity_id, revision)
);
CREATE TABLE IF NOT EXISTS candidate_trials (
 trial_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, entity_id TEXT NOT NULL, revision INTEGER NOT NULL,
 record_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS candidate_trials_rev ON candidate_trials(project_id, entity_id, revision);
CREATE TABLE IF NOT EXISTS candidate_exports (
 export_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, entity_id TEXT NOT NULL, revision INTEGER NOT NULL,
 record_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS candidate_exports_rev ON candidate_exports(project_id, entity_id, revision);
CREATE TABLE IF NOT EXISTS candidate_adoption_decisions (
 decision_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, slot TEXT NOT NULL,
 adoption_seq INTEGER NOT NULL, decision TEXT NOT NULL, record_json TEXT NOT NULL,
 decision_digest TEXT NOT NULL, created_at TEXT NOT NULL,
 UNIQUE(project_id, slot, adoption_seq)
);
CREATE TABLE IF NOT EXISTS candidate_adoption_current (
 project_id TEXT NOT NULL, slot TEXT NOT NULL, adoption_seq INTEGER NOT NULL,
 decision_id TEXT NOT NULL, record_json TEXT NOT NULL, updated_at TEXT NOT NULL,
 PRIMARY KEY(project_id, slot)
);
"""


def _install_side_triggers(db) -> None:
    for table in ("candidate_transform_runs", "candidate_revision_meta", "candidate_trials",
                  "candidate_exports", "candidate_adoption_decisions"):
        db.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_no_update BEFORE UPDATE ON {table} "
                   f"BEGIN SELECT RAISE(ABORT,'{table} rows are immutable'); END")
        db.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_no_delete BEFORE DELETE ON {table} "
                   f"BEGIN SELECT RAISE(ABORT,'{table} rows are immutable'); END")


# ---------------------------------------------------------------------------
# Errors and result envelope.
# ---------------------------------------------------------------------------

class CandidateTransformError(ContractError):
    """Typed 08B domain failure with a sealed, verifiable receipt when applicable."""

    default_code = "CANDIDATE_TRANSFORM_FAILED"

    def __init__(self, message, *, code=None, receipt=None, reasons=None, details=None, replayed=False):
        super().__init__(message)
        self.code = code or self.default_code
        self.receipt = receipt
        self.reasons = list(reasons or [])
        self.details = dict(details or {})
        self.replayed = bool(replayed)


class CandidateParentError(CandidateTransformError):
    default_code = "MISSING_PARENT"


class CandidateConflictError(CandidateTransformError):
    default_code = "CANDIDATE_CONFLICT"


class MergeEquivalenceError(CandidateTransformError):
    default_code = "MERGE_NOT_EQUIVALENT"


class QuantizationDegradationError(CandidateTransformError):
    default_code = "QUANTIZATION_DEGRADATION"


class CandidateLineageError(CandidateTransformError):
    default_code = "LINEAGE_INVALID"


def _exc_for_code(code, message, *, receipt=None, reasons=None, details=None, replayed=False):
    if code == "MERGE_NOT_EQUIVALENT":
        cls = MergeEquivalenceError
    elif code == "QUANTIZATION_DEGRADATION":
        cls = QuantizationDegradationError
    elif code in ("DUPLICATE_MODEL_NAME", "ENTITY_NAME_CONFLICT", "REQUEST_KEY_CONFLICT",
                  "REVISION_CONFLICT", "ADOPTION_CONFLICT", "EXPORT_TARGET_CONFLICT",
                  "TRANSFORM_RUN_CONFLICT", "PUBLISH_INTEGRITY_CONFLICT", "REVOKE_TARGET_MISMATCH"):
        cls = CandidateConflictError
    elif code in ("PARENT_NOT_FOUND", "PARENT_REVISION_MISMATCH", "PARENT_DIGEST_MISMATCH",
                  "MISSING_PARENT", "PARENT_BYTES_CHANGED", "CROSS_PROJECT_PARENT",
                  "DECLARED_BASE_MISMATCH", "PARENT_KIND_INCOMPATIBLE", "PARENT_REF_AMBIGUOUS",
                  "ADAPTER_BASE_INCOMPATIBLE"):
        cls = CandidateParentError
    else:
        cls = CandidateTransformError
    return cls(message, code=code, receipt=receipt, reasons=reasons, details=details, replayed=replayed)


@dataclass(frozen=True, slots=True)
class CandidateTransformResult:
    revision: ModelRevision
    lineage: dict
    revisions: tuple[ModelRevision, ...]
    receipt: dict
    replayed: bool = False

    def __iter__(self):
        yield self.revision
        yield self.lineage

    def to_dict(self):
        return {
            "schema": "xmodel-ext-candidate-transform-result-v1",
            "project_id": self.revision["project_id"],
            "revision": self.revision.to_dict(),
            "revisions": [r.to_dict() for r in self.revisions],
            "lineage": self.lineage,
            "receipt": self.receipt,
            "replayed": bool(self.replayed),
        }


# ---------------------------------------------------------------------------
# Small helpers.
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_copy(value):
    return loads(canonical(value))


def _seal(body: dict, key: str = "receipt_digest") -> dict:
    return {**body, key: digest(body)}


def _seal_ok(record: dict, key: str = "receipt_digest") -> bool:
    if not isinstance(record, dict) or not isinstance(record.get(key), str):
        return False
    body = {k: v for k, v in record.items() if k != key}
    try:
        return digest(body) == record[key]
    except Exception:
        return False


def _ref(rev: ModelRevision | dict) -> dict:
    if isinstance(rev, ModelRevision):
        return {"project_id": rev["project_id"], "kind": "model", "id": rev["id"],
                "revision": rev["revision"], "digest": rev["digest"]}
    return {"project_id": rev["project_id"], "kind": "model", "id": rev["id"],
            "revision": rev.get("revision"), "digest": rev.get("digest")}


def _node_key(ref: dict) -> str:
    return f"model:{ref['project_id']}:{ref['id']}@r{ref.get('revision')}"


def _is_hex64(value) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _declared_matches_parent(declared, parent_snapshot: dict) -> bool:
    """Strict local/HF base identity match (no loose basename-only guessing)."""
    if not isinstance(declared, str) or not declared.strip():
        return False
    raw = declared.strip()
    d = raw.replace("\\", "/").rstrip("/")
    for prefix in ("https://huggingface.co/", "http://huggingface.co/"):
        if d.lower().startswith(prefix):
            d = d[len(prefix):].split("?")[0].split("#")[0].rstrip("/")
            break
    cands = []
    for v in (parent_snapshot.get("model_id"), parent_snapshot.get("id"),
              (parent_snapshot.get("source") or {}).get("locator")):
        if isinstance(v, str) and v:
            cands.append(v.replace("\\", "/").rstrip("/"))
    if d in cands:
        return True
    path = parent_snapshot.get("path")
    if isinstance(path, str) and path:
        if os.path.normcase(os.path.normpath(raw)) == os.path.normcase(os.path.normpath(path)):
            return True
    return False


def _boundaries() -> dict:
    import torch
    engine = torch.backends.quantized.engine
    return {
        "device": "cpu",
        "gpu_used": False,
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "holdout_used": False,
        "fit_training_used": False,
        "download_used": False,
        "quality_qualified": False,
        "selected_model_qualified": False,
        "mobile_device_tested": False,
        "mobile_usable": False,
        "v100_tested": False,
        "native_q4_kernel_executed": False,
        "llama_cpp_runtime": "NOT_RUN",
        "inference_runtime_qualified": False,
        "q4_runtime": "GGUF_Q4_0_RELOAD_DEQUANTIZED_TORCH_CPU",
        "q8_runtime": "NATIVE_TORCH_QUANTIZED_DYNAMIC_LINEAR_CPU",
        "quant_backend_engine": engine if engine in X86_CPU_ENGINES else None,
        "supported_engines": list(torch.backends.quantized.supported_engines),
        "scope": "ENGINEERING_CPU_VERIFICATION_NOT_QUALITY_OR_MOBILE_QUALIFICATION",
    }


def _copy_tree_immutable(src: Path, dst: Path) -> bool:
    """Copy src tree to dst atomically without overwriting different bytes.

    Returns True if dst was created now, False if an identical dst already existed.
    """
    src = Path(src)
    src_files = _files(src)
    dst = Path(dst)
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink() and _files(dst) == src_files:
            return False
        raise CandidateConflictError("immutable destination exists with different content: " + dst.name,
                                     code="EXPORT_TARGET_CONFLICT")
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = dst.parent / (".staging-copy-" + uuid.uuid4().hex[:12])
    staging.mkdir(parents=False, exist_ok=False)
    try:
        for entry in src_files:
            rel = PurePosixPath(entry["path"])
            s = src / Path(*rel.parts)
            t = staging / Path(*rel.parts)
            t.parent.mkdir(parents=True, exist_ok=True)
            with s.open("rb") as rf, t.open("xb") as wf:
                shutil.copyfileobj(rf, wf, length=1024 * 1024)
        if _files(staging) != src_files:
            raise CandidateTransformError("staged copy bytes mismatch", code="STAGING_BYTES_MISMATCH")
        renamed = False
        for attempt in range(20):
            try:
                os.rename(str(staging), str(dst))
                renamed = True
                break
            except PermissionError:
                if dst.is_dir():
                    try:
                        if _files(dst) == src_files:
                            return False
                    except Exception:
                        pass
                time.sleep(min(0.02 * (attempt + 1), 0.2))
        if not renamed and not (dst.is_dir() and _files(dst) == src_files):
            raise CandidateTransformError("atomic directory publish failed", code="ATOMIC_RENAME_FAILED")
        return True
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


# ---------------------------------------------------------------------------
# Input normalization and predeclared thresholds.
# ---------------------------------------------------------------------------

def _ref_to_plain(value, label):
    if isinstance(value, ModelRevision):
        return _ref(value)
    if isinstance(value, RevisionRef):
        if value.kind != "model":
            raise CandidateTransformError(label + " RevisionRef kind must be model", code="INVALID_MODEL_REF")
        return {"project_id": value.project_id, "kind": "model", "id": value.id,
                "revision": value.revision, "digest": value.digest}
    if isinstance(value, dict):
        try:
            return _json_copy(value)
        except Exception as exc:
            raise CandidateTransformError(label + " must be JSON-serializable", code="INVALID_MODEL_REF") from exc
    raise CandidateTransformError(label + " must be a model ref dict or ModelRevision", code="INVALID_MODEL_REF")


def _reject_forbidden_and_unknown(obj: dict, allowed: frozenset, label: str):
    keys = set(obj)
    bad_claims = sorted(keys & _FORBIDDEN_CLAIM_KEYS)
    if bad_claims:
        raise CandidateTransformError(
            f"{label} 不允许客户端声明权限/质量/手机可用性字段: {', '.join(bad_claims)}",
            code="FORBIDDEN_CLAIM_FIELD", reasons=bad_claims)
    extra = sorted(keys - allowed)
    if extra:
        raise CandidateTransformError(
            f"{label} 含不支持字段: {', '.join(extra)}",
            code=f"UNSUPPORTED_{label.upper()}_FIELD", reasons=extra)


def _normalize_candidate(candidate) -> dict:
    if not isinstance(candidate, dict):
        raise CandidateTransformError("candidate must be a dict", code="INVALID_CANDIDATE")
    _reject_forbidden_and_unknown(candidate, _CANDIDATE_KEYS, "CANDIDATE")
    name = candidate.get("name", candidate.get("model_id"))
    if candidate.get("name") is not None and candidate.get("model_id") is not None and candidate["name"] != candidate["model_id"]:
        raise CandidateTransformError("name and model_id must agree when both given", code="INVALID_CANDIDATE_NAME")
    if not isinstance(name, str) or not (1 <= len(name) <= 128) or name != name.strip() or name in (".", "..") \
            or any(ord(ch) < 32 for ch in name):
        raise CandidateTransformError("candidate name must be 1..128 trimmed printable chars", code="INVALID_CANDIDATE_NAME")
    entity_id = candidate.get("entity_id")
    if entity_id is not None and (not isinstance(entity_id, str) or not MODEL_ENTITY_ID.fullmatch(entity_id)):
        raise CandidateTransformError("entity_id must match [A-Za-z][A-Za-z0-9_-]{0,63}", code="INVALID_ENTITY_ID")
    adapter_path = candidate.get("adapter_path")
    adapter_ref = candidate.get("adapter_ref")
    if adapter_path is not None and adapter_ref is not None:
        raise CandidateTransformError("specify exactly one of adapter_path or adapter_ref", code="AMBIGUOUS_ADAPTER_SOURCE")
    if adapter_path is not None and (not isinstance(adapter_path, str) or not adapter_path.strip()):
        raise CandidateTransformError("adapter_path must be a non-empty string", code="INVALID_ADAPTER_PATH")
    license_name = candidate.get("license")
    if license_name is not None and (not isinstance(license_name, str) or not license_name.strip() or len(license_name) > 128):
        raise CandidateTransformError("license must be non-empty string <=128 chars", code="INVALID_LICENSE")
    metadata = candidate.get("metadata")
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise CandidateTransformError("metadata must be a dict", code="INVALID_METADATA")
        metadata = _json_copy(metadata)

    out = {"name": name}
    if entity_id is not None:
        out["entity_id"] = entity_id
    if adapter_path is not None:
        out["adapter_path"] = adapter_path
    if adapter_ref is not None:
        out["adapter_ref"] = _ref_to_plain(adapter_ref, "adapter_ref")
    if candidate.get("parent_ref") is not None:
        out["parent_ref"] = _ref_to_plain(candidate["parent_ref"], "parent_ref")
    if candidate.get("source_ref") is not None:
        out["source_ref"] = _ref_to_plain(candidate["source_ref"], "source_ref")
    if license_name is not None:
        out["license"] = license_name
    if metadata is not None:
        out["metadata"] = metadata
    if candidate.get("project_id") is not None:
        cpid = candidate["project_id"]
        try:
            _check_project_id(cpid)
        except Exception as exc:
            raise CandidateTransformError("invalid candidate project_id", code="INVALID_PROJECT_ID") from exc
        out["project_id"] = cpid
    return out


UPPER_BOUND_THRESHOLD_KEYS = frozenset({
    "max_abs_error", "mean_abs_error", "vs_fp32_max_abs_error", "vs_fp32_mean_abs_error",
    "reload_max_abs_error", "max_nll_increase",
})
LOWER_BOUND_THRESHOLD_KEYS = frozenset({"min_cosine", "min_token_agreement"})


def _validate_threshold_policy(policy, label: str) -> dict:
    """Validate a complete threshold policy shape/ranges (no missing keys)."""
    if not isinstance(policy, dict) or set(policy) != set(DEFAULT_THRESHOLDS):
        raise CandidateTransformError(label + " must contain exactly merge, FP16, Q8, Q4 sections",
                                      code="INVALID_THRESHOLD_POLICY")
    out = copy.deepcopy(policy)
    for section, vals in out.items():
        if not isinstance(vals, dict) or set(vals) != set(DEFAULT_THRESHOLDS[section]):
            raise CandidateTransformError(label + " section keys mismatch: " + section, code="INVALID_THRESHOLD_POLICY")
        for k, v in vals.items():
            if isinstance(v, bool) or type(v) not in (int, float) or not math.isfinite(v):
                raise CandidateTransformError(f"{label}.{section}.{k} must be finite number", code="INVALID_THRESHOLD_POLICY")
            v = float(v)
            if k == "min_cosine":
                if not (-1.0 <= v <= 1.0):
                    raise CandidateTransformError(f"{label}.{section}.{k} must be in [-1,1]", code="INVALID_THRESHOLD_POLICY")
            elif k == "min_token_agreement":
                if not (0.0 <= v <= 1.0):
                    raise CandidateTransformError(f"{label}.{section}.{k} must be in [0,1]", code="INVALID_THRESHOLD_POLICY")
            elif v < 0.0:
                raise CandidateTransformError(f"{label}.{section}.{k} must be >= 0", code="INVALID_THRESHOLD_POLICY")
            vals[k] = v
    return out


def _merge_thresholds(override, base_policy=None) -> dict:
    """Apply client threshold overrides on top of server policy (tightening only).

    Upper-bound error tolerances may only decrease (>= 0 and <= server ceiling);
    lower-bound floors (min_cosine / min_token_agreement) may only increase (>= server floor).
    Relaxing to e.g. 1e9 is rejected with THRESHOLD_RELAXATION_FORBIDDEN.
    """
    base = _validate_threshold_policy(base_policy, "base_policy") if base_policy is not None else copy.deepcopy(DEFAULT_THRESHOLDS)
    if override is None:
        override = {}
    if not isinstance(override, dict):
        raise CandidateTransformError("thresholds must be a dict", code="INVALID_THRESHOLDS")
    allowed_sections = set(base)
    extra = set(override) - allowed_sections
    if extra:
        raise CandidateTransformError("unknown threshold sections: " + ", ".join(sorted(extra)), code="INVALID_THRESHOLDS")
    merged = copy.deepcopy(base)
    for section, vals in override.items():
        if not isinstance(vals, dict):
            raise CandidateTransformError("threshold section must be dict: " + section, code="INVALID_THRESHOLDS")
        defaults = merged[section]
        for k, v in vals.items():
            if k not in defaults:
                raise CandidateTransformError(f"unknown threshold {section}.{k}", code="INVALID_THRESHOLDS")
            if isinstance(v, bool) or type(v) not in (int, float) or not math.isfinite(v):
                raise CandidateTransformError(f"threshold {section}.{k} must be finite number", code="INVALID_THRESHOLDS")
            v = float(v)
            bound = float(base[section][k])
            if k in UPPER_BOUND_THRESHOLD_KEYS:
                if not (0.0 <= v <= bound):
                    raise CandidateTransformError(
                        f"threshold {section}.{k}={v} 放宽了服务端上限 {bound}；阈值只允许收紧（0..{bound}）",
                        code="THRESHOLD_RELAXATION_FORBIDDEN", reasons=[f"{section}.{k}"],
                        details={"section": section, "field": k, "requested": v, "server_bound": bound, "allowed_range": [0.0, bound]})
            elif k in LOWER_BOUND_THRESHOLD_KEYS:
                if not (bound <= v <= 1.0):
                    raise CandidateTransformError(
                        f"threshold {section}.{k}={v} 放宽了服务端下限 {bound}；阈值只允许收紧（{bound}..1）",
                        code="THRESHOLD_RELAXATION_FORBIDDEN", reasons=[f"{section}.{k}"],
                        details={"section": section, "field": k, "requested": v, "server_bound": bound, "allowed_range": [bound, 1.0]})
            defaults[k] = v
    return merged


def _precision_capability_plan(config_dict: dict, kind: str) -> dict:
    """Architecture/precision capability plan for preflight (metadata-only, no weight load)."""
    import torch
    cfg = config_dict if isinstance(config_dict, dict) else {}
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    model_type = cfg.get("model_type") if isinstance(cfg.get("model_type"), str) else None
    hidden = tc.get("hidden_size")
    inter = tc.get("intermediate_size")
    engine = torch.backends.quantized.engine
    support: dict[str, dict] = {}
    support["FP16"] = {
        "supported": True, "code": None,
        "reason": "CPU FP16 safetensors 存储（重载后 FP32 前向比对）",
    }
    if model_type != "qwen3":
        support["Q8"] = {
            "supported": False, "code": "Q8_ARCH_UNSUPPORTED",
            "reason": f"Q8 动态 INT8 PTQ 当前仅支持 model_type='qwen3'（当前 {model_type!r}）；可选 FP16 / Q4，不静默降级",
        }
    elif engine not in X86_CPU_ENGINES:
        support["Q8"] = {
            "supported": False, "code": "Q8_BACKEND_UNSUPPORTED",
            "reason": f"当前量化引擎 {engine!r} 非原生 x86/oneDNN 族；Q8 不可用，可选 FP16 / Q4",
        }
    else:
        support["Q8"] = {
            "supported": True, "code": None,
            "reason": "Qwen3 dense 原生动态 INT8 Linear（onednn/x86 族）",
        }
    aligned_dims = [d for d in (hidden, inter) if type(d) is int and d > 0 and d % 32 == 0]
    if aligned_dims:
        support["Q4"] = {
            "supported": True, "code": None,
            "reason": "GGUF Q4_0（32 权重/块）可作用于对齐维度的 model.layers Linear 权重；容器重载+反量化 CPU 前向（llama.cpp 内核 NOT_RUN）",
        }
    else:
        support["Q4"] = {
            "supported": False, "code": "Q4_BLOCK_ALIGNMENT_UNSUPPORTED",
            "reason": f"hidden_size={hidden!r}/intermediate_size={inter!r} 均不满足 32 块对齐，无法产生非空 Q4_0 权重张量；可选 FP16（Qwen3 下还可选 Q8）",
        }

    if kind == "MERGE":
        supported = [p for p in ("FP16", "Q8", "Q4") if support[p]["supported"]]
        recommended = list(supported) or ["FP16"]
        unsupported = {p: {"code": support[p]["code"], "reason": support[p]["reason"]}
                       for p in ("FP16", "Q8", "Q4") if not support[p]["supported"]}
    else:  # QUANTIZE
        supported = [p for p in ("Q8", "Q4") if support[p]["supported"]]
        recommended = ["Q8"] if support["Q8"]["supported"] else (["Q4"] if support["Q4"]["supported"] else [])
        unsupported = {p: {"code": support[p]["code"], "reason": support[p]["reason"]}
                       for p in ("Q8", "Q4") if not support[p]["supported"]}

    return {
        "model_type": model_type, "kind": kind,
        "supported_precisions": supported,
        "recommended_default_precisions": recommended,
        "unsupported_precisions": unsupported,
        "all_precision_support": support,
        "q8_arch_scope": "QWEN3_DENSE_NATIVE_INT8_ONLY",
        "q4_container_scope": "GGUF_Q4_0_BLOCK32_PACK_RELOAD_DEQUANT_CPU_FORWARD",
    }


def _normalize_transform(transform, *, threshold_policy=None) -> dict:
    if not isinstance(transform, dict):
        raise CandidateTransformError("transform must be a dict", code="INVALID_TRANSFORM")
    _reject_forbidden_and_unknown(transform, _TRANSFORM_KEYS, "TRANSFORM")
    kind = transform.get("kind")
    if not isinstance(kind, str) or kind.strip().upper() not in TRANSFORM_KINDS:
        raise CandidateTransformError("transform.kind must be REGISTER_ADAPTER, MERGE or QUANTIZE",
                                      code="UNSUPPORTED_TRANSFORM_KIND")
    kind = kind.strip().upper()

    precisions = None
    precisions_explicit = False
    precision = None
    if kind == "REGISTER_ADAPTER":
        if transform.get("precisions") is not None or transform.get("precision") is not None:
            raise CandidateTransformError("REGISTER_ADAPTER does not take precision/precisions", code="UNSUPPORTED_TRANSFORM_FIELD")
        precisions = []
    elif kind == "MERGE":
        if transform.get("precision") is not None:
            raise CandidateTransformError("MERGE uses precisions list, not precision", code="UNSUPPORTED_TRANSFORM_FIELD")
        raw_p = transform.get("precisions")
        if raw_p is None:
            # Architecture-dependent default resolved at preflight against base model config.
            precisions = None
            precisions_explicit = False
        else:
            if not isinstance(raw_p, (list, tuple)) or not raw_p:
                raise CandidateTransformError("precisions must be a non-empty list", code="INVALID_PRECISIONS")
            if not all(isinstance(x, str) and x in PRECISIONS for x in raw_p):
                raise CandidateTransformError("precisions entries must be in FP16,Q8,Q4", code="INVALID_PRECISIONS")
            if len(set(raw_p)) != len(raw_p):
                raise CandidateTransformError("precisions entries must be unique", code="INVALID_PRECISIONS")
            precisions = [p for p in PRECISIONS if p in raw_p]
            precisions_explicit = True
    else:  # QUANTIZE
        raw_prec = transform.get("precision")
        raw_ps = transform.get("precisions")
        if raw_prec is not None and raw_ps is not None:
            raise CandidateTransformError("specify either precision or precisions for QUANTIZE, not both", code="INVALID_PRECISIONS")
        if raw_prec is None and isinstance(raw_ps, (list, tuple)) and len(raw_ps) == 1:
            raw_prec = raw_ps[0]
        if raw_prec not in ("Q8", "Q4"):
            raise CandidateTransformError("QUANTIZE precision must be Q8 or Q4", code="INVALID_PRECISIONS")
        precision = raw_prec
        precisions = [raw_prec]
        precisions_explicit = True

    mult = transform.get("merge_scale_multiplier", 1.0)
    if isinstance(mult, bool) or type(mult) not in (int, float) or not math.isfinite(mult) or not (0 < mult <= 10.0):
        raise CandidateTransformError("merge_scale_multiplier must be finite in (0,10]", code="INVALID_MERGE_SCALE")
    if kind != "MERGE" and float(mult) != 1.0:
        raise CandidateTransformError("merge_scale_multiplier is only valid for MERGE", code="UNSUPPORTED_TRANSFORM_FIELD")

    max_length = transform.get("max_length", 64)
    if type(max_length) is not int or not (4 <= max_length <= 512):
        raise CandidateTransformError("max_length must be int in [4,512]", code="INVALID_MAX_LENGTH")

    raw_prompts = transform.get("eval_prompts", list(DEFAULT_EVAL_PROMPTS))
    if not isinstance(raw_prompts, (list, tuple)) or not (1 <= len(raw_prompts) <= 16):
        raise CandidateTransformError("eval_prompts must be 1..16 prompts", code="INVALID_EVAL_PROMPTS")
    prompts = []
    for item in raw_prompts:
        if isinstance(item, str):
            p = item
        elif isinstance(item, dict):
            _reject_forbidden_and_unknown(item, frozenset({"prompt", "role", "id"}), "EVAL_PROMPT")
            role = item.get("role")
            if role is not None and role != "ENGINEERING_SMOKE":
                raise CandidateTransformError("仅允许 ENGINEERING_SMOKE 工程提示词；拒绝 HOLDOUT/受保护/其他角色输入",
                                              code="EVAL_PROMPT_ROLE_FORBIDDEN", reasons=[str(role)])
            p = item.get("prompt")
        else:
            raise CandidateTransformError("eval_prompts items must be strings or prompt dicts", code="INVALID_EVAL_PROMPTS")
        if not isinstance(p, str) or not p.strip() or len(p) > 256 or "\x00" in p:
            raise CandidateTransformError("eval prompt must be non-empty string <=256 chars", code="INVALID_EVAL_PROMPTS")
        prompts.append(p)

    recipe_digest = transform.get("recipe_digest")
    if recipe_digest is not None and not _is_hex64(recipe_digest):
        raise CandidateTransformError("recipe_digest must be 64-hex", code="INVALID_RECIPE_DIGEST")

    out = {
        "kind": kind,
        "precisions": precisions,
        "precisions_explicit": precisions_explicit,
        "precision": precision,
        "thresholds": _merge_thresholds(transform.get("thresholds"), base_policy=threshold_policy),
        "eval_prompts": prompts,
        "max_length": max_length,
        "merge_scale_multiplier": float(mult),
        "scope": "R6_08B_CANDIDATE_TRANSFORM",
    }
    if recipe_digest is not None:
        out["recipe_digest"] = recipe_digest.lower()
    return out


# ---------------------------------------------------------------------------
# CPU model loading, forward measurement and Q4 GGUF container roundtrip.
# ---------------------------------------------------------------------------

def _encode_prompts(tokenizer, prompts: list[str], max_length: int):
    import torch
    ids_list = []
    for p in prompts:
        enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=max_length,
                        add_special_tokens=False)
        ids = enc["input_ids"].to(dtype=torch.long, device="cpu")
        if ids.shape[-1] < 1:
            raise CandidateTransformError("prompt tokenized to empty sequence", code="INVALID_EVAL_PROMPTS")
        ids_list.append(ids)
    return ids_list


def _corpus_nll(logits_list, ids_list) -> tuple[float | None, int]:
    import torch
    import torch.nn.functional as F
    total_loss = 0.0
    total_tokens = 0
    for lg, ids in zip(logits_list, ids_list):
        if ids.shape[-1] < 2:
            continue
        lp = lg[:, :-1, :].float()
        target = ids[:, 1:].reshape(-1)
        loss = F.cross_entropy(lp.reshape(-1, lp.shape[-1]), target, reduction="sum")
        total_loss += float(loss.item())
        total_tokens += int(target.numel())
    if total_tokens == 0:
        return None, 0
    return total_loss / total_tokens, total_tokens


def _forward_logits(model, ids_list) -> list:
    import torch
    out = []
    mode = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for ids in ids_list:
                lg = model(input_ids=ids).logits.detach().cpu().float()
                out.append(lg)
    finally:
        model.train(mode)
    return out


def _compare_logits(ref_list, cand_list, ref_nll, ids_list, reference_label="MERGED_FP32_LOGITS") -> dict:
    import torch
    finite = all(bool(torch.isfinite(t).all().item()) for t in cand_list)
    ref_cat = torch.cat([t.reshape(-1) for t in ref_list]).float()
    cand_cat = torch.cat([t.reshape(-1) for t in cand_list]).float()
    diff = (cand_cat - ref_cat).abs()
    n_ref = float(torch.linalg.vector_norm(ref_cat).item())
    n_cand = float(torch.linalg.vector_norm(cand_cat).item())
    if n_ref < 1e-20 and n_cand < 1e-20:
        cos = 1.0
    elif n_ref < 1e-20 or n_cand < 1e-20:
        cos = 0.0
    else:
        cos = float(torch.nn.functional.cosine_similarity(ref_cat, cand_cat, dim=0).item())
    matches = 0
    total_top1 = 0
    for r, c in zip(ref_list, cand_list):
        if r.shape != c.shape:
            raise CandidateTransformError("reloaded logits shape differs from reference", code="RELOAD_SHAPE_MISMATCH",
                                          details={"expected": list(r.shape), "actual": list(c.shape)})
        ra = r.argmax(dim=-1)
        ca = c.argmax(dim=-1)
        matches += int((ra == ca).sum().item())
        total_top1 += int(ra.numel())
    nll, nll_tokens = _corpus_nll(cand_list, ids_list)
    nll_increase = (float(nll - ref_nll) if (nll is not None and ref_nll is not None) else None)
    return {
        "finite": bool(finite),
        "mean_abs_error": float(diff.mean().item()) if finite else None,
        "max_abs_error": float(diff.max().item()) if finite else None,
        "cosine_similarity": float(cos) if math.isfinite(cos) else 0.0,
        "token_agreement": (float(matches / total_top1) if total_top1 else 0.0),
        "nll": float(nll) if nll is not None and math.isfinite(nll) else None,
        "perplexity": float(math.exp(min(nll, 700))) if nll is not None and math.isfinite(nll) else None,
        "nll_increase": nll_increase,
        "nll_tokens": int(nll_tokens),
        "prompt_count": len(ids_list),
        "reference": reference_label,
    }


def _check_quant_thresholds(metrics: dict, t: dict, *, precision: str, fp16=False):
    if not metrics.get("finite"):
        raise QuantizationDegradationError(f"{precision} produced non-finite logits",
                                          code="QUANTIZATION_DEGRADATION", reasons=["NONFINITE_LOGITS"],
                                          details={"metrics": metrics, "thresholds": t, "violations": ["finite"]})
    violations = []
    if fp16:
        checks = (
            ("mean_abs_error", metrics["mean_abs_error"] <= t["vs_fp32_mean_abs_error"]),
            ("max_abs_error", metrics["max_abs_error"] <= t["vs_fp32_max_abs_error"]),
            ("reload_max_abs_error", metrics["reload_max_abs_error"] <= t["reload_max_abs_error"]),
        )
    else:
        checks = (
            ("mean_abs_error", metrics["mean_abs_error"] <= t["mean_abs_error"]),
            ("max_abs_error", metrics["max_abs_error"] <= t["max_abs_error"]),
            ("cosine_similarity", metrics["cosine_similarity"] >= t["min_cosine"]),
            ("token_agreement", metrics["token_agreement"] >= t["min_token_agreement"]),
            ("max_nll_increase", metrics["nll_increase"] is not None and metrics["nll_increase"] <= t["max_nll_increase"]),
            ("reload_max_abs_error", metrics["reload_max_abs_error"] <= t["reload_max_abs_error"]),
        )
    for name, ok in checks:
        if not ok:
            violations.append(name)
    if violations:
        raise QuantizationDegradationError(
            f"{precision} 实测指标超出预声明退化阈值: " + ", ".join(violations),
            code="QUANTIZATION_DEGRADATION", reasons=violations,
            details={"metrics": metrics, "thresholds": t, "violations": violations, "precision": precision})


def _export_gguf_q4(model, tokenizer, path: Path, *, model_name: str) -> dict:
    import numpy as np
    import torch
    import gguf
    from xmodel_ext.adapters.quantization.ptq import _linear_paths

    path = Path(path)
    if path.exists() or path.is_symlink():
        raise CandidateTransformError("Q4 export directory must be new", code="EXPORT_DIR_EXISTS")
    linear_modules = _linear_paths(model)
    linear_names = {n + ".weight" for n in linear_modules}
    sd = model.state_dict()
    q4_names = []
    for name in sorted(linear_names):
        if name in sd and sd[name].ndim == 2 and sd[name].shape[-1] % 32 == 0 and sd[name].numel() >= 32:
            q4_names.append(name)
    if not q4_names:
        raise CandidateTransformError("no model.layers Linear weights have last dim divisible by 32 for Q4_0",
                                      code="Q4_NO_COMPATIBLE_TENSORS")

    path.mkdir(parents=True, exist_ok=False)
    q4_set = set(q4_names)
    ggml_q4 = gguf.GGMLQuantizationType.Q4_0
    writer = gguf.GGUFWriter(str(path / "model.gguf"), model.config.model_type)
    writer.add_name(model_name[:128])
    cfg = model.config
    for attr, method in (("max_position_embeddings", "add_context_length"),
                         ("hidden_size", "add_embedding_length"),
                         ("num_hidden_layers", "add_block_count"),
                         ("intermediate_size", "add_feed_forward_length"),
                         ("num_attention_heads", "add_head_count"),
                         ("num_key_value_heads", "add_head_count_kv")):
        v = getattr(cfg, attr, None)
        if isinstance(v, int) and v > 0 and hasattr(writer, method):
            getattr(writer, method)(v)

    tensor_infos = []
    q4_payload_bytes = 0
    f32_payload_bytes = 0
    q4_elements = 0
    for name in sorted(sd):
        t = sd[name].detach().cpu().to(dtype=torch.float32).contiguous()
        arr = t.numpy()
        if not np.isfinite(arr).all():
            raise CandidateTransformError("nonfinite weight in Q4 source", code="NONFINITE_BASE_WEIGHT")
        if name in q4_set:
            enc = np.ascontiguousarray(gguf.quantize(arr, ggml_q4))
            elements = int(t.numel())
            expected_bytes = (elements // 32) * 18
            if int(enc.nbytes) != expected_bytes or (elements % 32) != 0:
                raise CandidateTransformError("GGUF Q4_0 packed byte size invariant failed", code="Q4_PACK_SIZE_INVALID",
                                              details={"name": name, "nbytes": int(enc.nbytes), "expected": expected_bytes})
            decoded = gguf.dequantize(enc, ggml_q4)
            if tuple(decoded.shape) != tuple(arr.shape) or not np.isfinite(decoded).all():
                raise CandidateTransformError("GGUF Q4_0 self-dequantize check failed", code="Q4_SELF_DEQUANT_FAILED")
            writer.add_tensor(name, enc, raw_dtype=ggml_q4)
            packed_bytes = enc.tobytes()
            tensor_infos.append({
                "name": name, "ggml_type": "Q4_0", "shape": list(t.shape), "elements": elements,
                "bytes": int(enc.nbytes), "blocks": elements // 32, "block_size": 32, "block_bytes": 18,
                "packed_sha256": hashlib.sha256(packed_bytes).hexdigest(),
            })
            q4_payload_bytes += int(enc.nbytes)
            q4_elements += elements
        else:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            writer.add_tensor(name, arr)
            tensor_infos.append({
                "name": name, "ggml_type": "F32", "shape": list(t.shape), "elements": int(t.numel()),
                "bytes": int(arr.nbytes),
            })
            f32_payload_bytes += int(arr.nbytes)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    old_name = getattr(cfg, "_name_or_path", None)
    try:
        cfg._name_or_path = model_name
        cfg.save_pretrained(path)
    finally:
        cfg._name_or_path = old_name
    cfg_path = path / "config.json"
    cfg_json = loads(cfg_path.read_bytes())
    cfg_json["_name_or_path"] = model_name
    cfg_json["torch_dtype"] = "float32"
    cfg_json.pop("dtype", None)
    cfg_path.write_bytes(canonical(cfg_json))
    tokenizer.save_pretrained(path)

    meta = {
        "format": Q4_FORMAT, "method": "gguf_q4_0", "quant_method": "gguf_q4_0",
        "bit_width": 4, "bits": 4, "ggml_type": "Q4_0", "engine": "gguf",
        "block_size": 32, "block_bytes": 18, "file_name": "model.gguf",
        "tensors": tensor_infos, "q4_tensor_count": len(q4_names),
        "f32_tensor_count": len(tensor_infos) - len(q4_names),
        "q4_payload_bytes": q4_payload_bytes, "f32_payload_bytes": f32_payload_bytes,
        "q4_elements": q4_elements,
        "effective_q4_bits_per_weight": (q4_payload_bytes * 8 / q4_elements) if q4_elements else None,
        "source_format": "FP32_MERGED_WEIGHTS",
        "inference_runtime": "GGUF_RELOAD_DEQUANTIZED_TORCH_CPU",
        "native_q4_kernel": False,
    }
    (path / "quantization.json").write_bytes(canonical(meta))
    fls = _files(path)
    return {
        "format": Q4_FORMAT, "artifact_digest": digest(fls),
        "file_bytes": sum(x["bytes"] for x in fls),
        "q4_tensor_count": len(q4_names), "q4_block_size": 32, "q4_block_bytes": 18,
        "q4_payload_bytes": q4_payload_bytes, "f32_payload_bytes": f32_payload_bytes,
        "q4_elements": q4_elements,
        "q4_effective_bits_per_weight": (q4_payload_bytes * 8 / q4_elements) if q4_elements else None,
    }


def _reload_gguf_q4_model(path: Path, expected_artifact_digest: str):
    import numpy as np
    import torch
    import gguf
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    path = Path(path)
    if digest(_files(path)) != expected_artifact_digest:
        raise ValueError("quantized artifact changed")
    meta = loads((path / "quantization.json").read_bytes())
    if meta.get("format") != Q4_FORMAT or meta.get("bit_width") != 4 or meta.get("method") != "gguf_q4_0":
        raise ValueError("unsupported Q4 container format")
    reader = gguf.GGUFReader(str(path / "model.gguf"))
    by_name = {}
    for t in reader.tensors:
        if t.name in by_name:
            raise ValueError("duplicate tensor in GGUF file")
        by_name[t.name] = t
    rows = meta["tensors"]
    if len(by_name) != len(reader.tensors) or set(by_name) != {r["name"] for r in rows}:
        raise ValueError("GGUF tensor set mismatch")

    state = {}
    verified_packed = 0
    types_seen = set()
    for row in rows:
        t = by_name[row["name"]]
        t_type = gguf.GGMLQuantizationType(int(t.tensor_type)).name
        if t_type != row["ggml_type"]:
            raise ValueError("GGUF tensor type mismatch for " + row["name"])
        types_seen.add(t_type)
        if int(t.n_bytes) != int(row["bytes"]):
            raise ValueError("GGUF tensor byte count mismatch")
        if row["ggml_type"] == "Q4_0":
            raw_bytes = np.ascontiguousarray(t.data).tobytes()
            if len(raw_bytes) != row["bytes"] or hashlib.sha256(raw_bytes).hexdigest() != row["packed_sha256"]:
                raise ValueError("GGUF Q4 packed bytes sha256 mismatch")
            verified_packed += 1
        arr = gguf.dequantize(t.data, t.tensor_type)
        arr = np.asarray(arr, dtype=np.float32)
        if tuple(arr.shape) != tuple(row["shape"]) or int(arr.size) != int(row["elements"]):
            raise ValueError("GGUF dequantized shape mismatch")
        if not np.isfinite(arr).all():
            raise ValueError("non-finite dequantized tensor")
        state[row["name"]] = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))

    cfg = AutoConfig.from_pretrained(str(path), local_files_only=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg).cpu()
    model.load_state_dict(state, strict=True)
    model.tie_weights()
    model.eval()
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    info = {"packed_bytes_verified": verified_packed == meta["q4_tensor_count"] and verified_packed > 0,
            "packed_tensors_verified": verified_packed, "ggml_types": sorted(types_seen)}
    return model, tok, info


def _load_runtime_model(kind: str, precision: str | None, model_path, base_model_path, artifact_digest: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_path = Path(model_path)
    if kind == "QUANTIZED" and precision == "Q8":
        model, tok = reload_int8_cpu(model_path, artifact_digest)
        return model.cpu().eval(), tok
    if kind == "QUANTIZED" and precision == "Q4":
        model, tok, _ = _reload_gguf_q4_model(model_path, artifact_digest)
        return model.cpu().eval(), tok
    if kind == "ADAPTER":
        from peft import PeftModel
        base_model_path = Path(base_model_path) if base_model_path else None
        if base_model_path is None or not base_model_path.is_dir():
            raise ValueError("base model path required to load adapter")
        base = AutoModelForCausalLM.from_pretrained(
            str(base_model_path), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float32).cpu().eval()
        model = PeftModel.from_pretrained(base, str(model_path), is_trainable=False, local_files_only=True).cpu().eval()
        tok_dir = model_path if (model_path / "tokenizer.json").is_file() else base_model_path
        tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True, trust_remote_code=False)
        return model, tok
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32).cpu().eval()
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    return model, tok


def _model_detail_href_local(ref: dict) -> str:
    from urllib.parse import quote
    base = f"#/projects/{quote(str(ref['project_id']), safe='')}/models/{quote(str(ref['id']), safe='')}"
    qs = []
    if ref.get("revision") is not None:
        qs.append(f"revision={ref['revision']}")
    if ref.get("digest"):
        qs.append(f"digest={ref['digest']}")
    return base + ("?" + "&".join(qs) if qs else "")


def _inspect_stage(stage_dir: Path, allowed_root: Path, artifact_kind: str, license_name, license_source: str) -> dict:
    rep = inspect_model_import(stage_dir, allowed_root=allowed_root, license_name=license_name,
                               license_source=license_source, artifact_kind=artifact_kind)
    if not rep.get("usable"):
        raise CandidateTransformError(f"{artifact_kind} 暂存产物检查未通过: {rep.get('errors')}",
                                      code="STAGE_INSPECTION_UNUSABLE", reasons=rep.get("errors") or ["UNUSABLE"],
                                      details={"errors": rep.get("errors"), "warnings": rep.get("warnings")})
    return rep


def _max_pair_abs_diff(a_list, b_list) -> float:
    mx = 0.0
    if len(a_list) != len(b_list):
        raise CandidateTransformError("reload prompt count mismatch", code="RELOAD_SHAPE_MISMATCH")
    for a, b in zip(a_list, b_list):
        if a.shape != b.shape:
            raise CandidateTransformError("reload logits shape mismatch", code="RELOAD_SHAPE_MISMATCH")
        mx = max(mx, float((a - b).abs().max().item()))
    return mx


def _stage_q8(model, tokenizer, stage_dir: Path, model_name: str, ref_logits, ref_nll, t: dict,
              ids_list, allowed_root: Path, lic, lic_src: str, ref_label: str):
    import torch
    if getattr(model.config, "model_type", None) != "qwen3":
        raise CandidateTransformError("Q8 dynamic INT8 PTQ is scoped to Qwen3 dense models (ST04.2)",
                                      code="Q8_ARCH_UNSUPPORTED")
    old_name = getattr(model.config, "_name_or_path", None)
    try:
        model.config._name_or_path = model_name
        a8 = export_int8_cpu(model, tokenizer, stage_dir)
    finally:
        model.config._name_or_path = old_name
    q1, _ = reload_int8_cpu(stage_dir, a8["artifact_digest"])
    q2, _ = reload_int8_cpu(stage_dir, a8["artifact_digest"])
    y1 = _forward_logits(q1, ids_list)
    y2 = _forward_logits(q2, ids_list)
    reload_max = _max_pair_abs_diff(y1, y2)
    native_count = sum(1 for m in q1.modules() if isinstance(m, torch.ao.nn.quantized.dynamic.Linear))
    if native_count != a8["quantized_modules"]:
        raise CandidateTransformError("native quantized Linear count mismatch after reload",
                                      code="Q8_NATIVE_MODULE_MISMATCH")
    rep = _inspect_stage(stage_dir, allowed_root, "QUANTIZED", lic, lic_src)
    m = _compare_logits(ref_logits, y1, ref_nll, ids_list, reference_label=ref_label)
    m.update({
        "precision": "Q8", "bits": 8, "quantized_modules": a8["quantized_modules"],
        "native_quantized_linear_count": native_count, "int8_payload_bytes": a8["int8_payload_bytes"],
        "format": a8["format"], "engine": a8.get("engine"), "artifact_digest": a8["artifact_digest"],
        "file_bytes": a8["file_bytes"], "reload_max_abs_error": reload_max,
        "reload_finite": True, "manifest_digest": rep["manifest_digest"], "dtypes": rep["header_summary"]["dtypes"],
    })
    _check_quant_thresholds(m, t, precision="Q8")
    return m, rep


def _stage_q4(model, tokenizer, stage_dir: Path, model_name: str, ref_logits, ref_nll, t: dict,
              ids_list, allowed_root: Path, lic, lic_src: str, ref_label: str):
    info = _export_gguf_q4(model, tokenizer, stage_dir, model_name=model_name)
    m1, _, ri1 = _reload_gguf_q4_model(stage_dir, info["artifact_digest"])
    m2, _, ri2 = _reload_gguf_q4_model(stage_dir, info["artifact_digest"])
    y1 = _forward_logits(m1, ids_list)
    y2 = _forward_logits(m2, ids_list)
    reload_max = _max_pair_abs_diff(y1, y2)
    packed_ok = bool(ri1["packed_bytes_verified"] and ri2["packed_bytes_verified"])
    rep = _inspect_stage(stage_dir, allowed_root, "QUANTIZED", lic, lic_src)
    m = _compare_logits(ref_logits, y1, ref_nll, ids_list, reference_label=ref_label)
    m.update({
        "precision": "Q4", "bits": 4, "format": info["format"],
        "q4_tensor_count": info["q4_tensor_count"], "q4_block_size": info["q4_block_size"],
        "q4_block_bytes": info["q4_block_bytes"], "q4_payload_bytes": info["q4_payload_bytes"],
        "f32_payload_bytes": info["f32_payload_bytes"], "q4_elements": info["q4_elements"],
        "q4_effective_bits_per_weight": info["q4_effective_bits_per_weight"],
        "packed_bytes_verified": packed_ok, "packed_tensors_verified": ri1["packed_tensors_verified"],
        "ggml_types": ri1["ggml_types"], "artifact_digest": info["artifact_digest"],
        "file_bytes": info["file_bytes"], "reload_max_abs_error": reload_max, "reload_finite": True,
        "manifest_digest": rep["manifest_digest"], "dtypes": sorted(ri1["ggml_types"]),
        "runtime": "GGUF_Q4_0_RELOAD_DEQUANTIZED_TORCH_CPU",
        "native_q4_kernel_executed": False, "inference_runtime_qualified": False, "llama_cpp_runtime": "NOT_RUN",
    })
    if not packed_ok:
        raise CandidateTransformError("Q4 packed byte roundtrip verification failed", code="Q4_PACK_RELOAD_MISMATCH",
                                      details={"metrics": m, "thresholds": t})
    _check_quant_thresholds(m, t, precision="Q4")
    return m, rep


def _stage_fp16(model_fp32, tokenizer, stage_dir: Path, model_name: str, ref_logits, ref_nll, t: dict,
                ids_list, allowed_root: Path, lic, lic_src: str, ref_label: str):
    import torch
    from transformers import AutoModelForCausalLM
    old_name = getattr(model_fp32.config, "_name_or_path", None)
    try:
        model_fp32.config._name_or_path = model_name
        model_fp32.to(dtype=torch.float16)
        for attr in ("torch_dtype", "dtype"):
            try:
                setattr(model_fp32.config, attr, torch.float16)
            except Exception:
                pass
        model_fp32.save_pretrained(stage_dir, safe_serialization=True)
        tokenizer.save_pretrained(stage_dir)
    finally:
        model_fp32.config._name_or_path = old_name
    fls = _files(stage_dir)
    art = digest(fls)
    m1 = AutoModelForCausalLM.from_pretrained(str(stage_dir), local_files_only=True, trust_remote_code=False,
                                              use_safetensors=True, dtype=torch.float32).cpu().eval()
    m2 = AutoModelForCausalLM.from_pretrained(str(stage_dir), local_files_only=True, trust_remote_code=False,
                                              use_safetensors=True, dtype=torch.float32).cpu().eval()
    y1 = _forward_logits(m1, ids_list)
    y2 = _forward_logits(m2, ids_list)
    reload_max = _max_pair_abs_diff(y1, y2)
    rep = _inspect_stage(stage_dir, allowed_root, "MERGED", lic, lic_src)
    m = _compare_logits(ref_logits, y1, ref_nll, ids_list, reference_label=ref_label)
    m.update({
        "precision": "FP16", "bits": 16, "artifact_digest": art, "file_bytes": sum(x["bytes"] for x in fls),
        "reload_max_abs_error": reload_max, "reload_finite": True,
        "manifest_digest": rep["manifest_digest"], "dtypes": rep["header_summary"]["dtypes"],
    })
    if m["dtypes"] != ["F16"]:
        raise CandidateTransformError("FP16 safetensors header dtype is not F16", code="FP16_DTYPE_MISMATCH",
                                      details={"metrics": m, "thresholds": t, "dtypes": m["dtypes"]})
    _check_quant_thresholds(m, t, precision="FP16", fp16=True)
    return m, rep


# ---------------------------------------------------------------------------
# CandidateModelService.
# ---------------------------------------------------------------------------

class CandidateModelService:
    def __init__(self, registry: ModelImportRegistry, output_root, *, authorize_project: Callable | None = None,
                 allow_unscoped_projects: bool = False, allow_adapter_path: bool = True, threshold_policy=None):
        if not isinstance(registry, ModelImportRegistry):
            raise TypeError("registry must be a ModelImportRegistry")
        if type(allow_unscoped_projects) is not bool or type(allow_adapter_path) is not bool:
            raise CandidateTransformError("boolean policy flags required", code="INVALID_SERVICE_POLICY")
        if authorize_project is None and not allow_unscoped_projects:
            raise CandidateTransformError(
                "authorize_project callable is required (fail-closed); pass allow_unscoped_projects=True only for isolated offline tooling",
                code="PROJECT_AUTHORIZER_REQUIRED")
        if authorize_project is not None and not callable(authorize_project):
            raise CandidateTransformError("authorize_project must be a callable returning truthy/falsy", code="INVALID_PROJECT_AUTHORIZER")
        self.registry = registry
        self.approved_roots = tuple(Path(p).resolve() for p in registry.approved_roots)
        self.output_root = Path(output_root).expanduser().resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        if self.approved_roots:
            approved = self.approved_roots + tuple(Path(p).resolve() for p in registry.cache_roots)
            if not any(self.output_root.is_relative_to(a) for a in approved):
                raise ValueError("candidate output_root outside approved storage roots")
        self.staging_root = self.output_root / ".staging"
        self.staging_root.mkdir(parents=True, exist_ok=True)
        self.authorize_project = authorize_project
        self.allow_unscoped_projects = allow_unscoped_projects
        self.allow_adapter_path = allow_adapter_path
        self.threshold_policy = (_validate_threshold_policy(threshold_policy, "threshold_policy")
                                 if threshold_policy is not None else copy.deepcopy(DEFAULT_THRESHOLDS))
        with self.registry._connect() as db:
            db.executescript(_SIDE_SCHEMA)
            _install_side_triggers(db)

    # -- project / transaction helpers --------------------------------------

    def _authorize(self, project_id):
        try:
            _check_project_id(project_id)
        except Exception as exc:
            raise CandidateTransformError("invalid project_id", code="INVALID_PROJECT_ID") from exc
        if self.authorize_project is None:
            if self.allow_unscoped_projects is True:
                return
            raise CandidateTransformError("project authorizer is not configured (fail-closed)", code="PROJECT_FORBIDDEN")
        try:
            ok = self.authorize_project(project_id)
        except Exception as exc:
            raise CandidateTransformError("project access denied", code="PROJECT_FORBIDDEN") from exc
        if not ok:
            raise CandidateTransformError("project access denied", code="PROJECT_FORBIDDEN")

    def _is_inside_approved(self, path: Path) -> bool:
        rp = Path(path).resolve()
        return bool(self.approved_roots) and any(rp.is_relative_to(a) for a in self.approved_roots)

    def _is_allowed_storage_path(self, path: Path) -> bool:
        rp = Path(path).resolve()
        return rp.is_relative_to(self.output_root) or self._is_inside_approved(rp)

    @contextmanager
    def _write_tx(self):
        conn = sqlite3.connect(str(self.registry.db_path), timeout=30)
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # -- lookup and integrity -----------------------------------------------

    def _get_revision(self, project_id, model_id, *, revision=None, digest_val=None) -> ModelRevision:
        try:
            rev = self.registry.get_model(project_id, model_id, revision=revision)
        except KeyError as exc:
            raise CandidateTransformError("model revision not found in project", code="MODEL_REVISION_NOT_FOUND") from exc
        if digest_val is not None and rev.digest != digest_val:
            raise CandidateTransformError("model revision digest mismatch", code="MODEL_DIGEST_MISMATCH")
        return rev

    def _verify_model_bytes(self, rev: ModelRevision) -> None:
        ver = self.registry.verify_model(rev["project_id"], rev["id"], revision=rev["revision"])
        if not ver["ok"]:
            raise CandidateTransformError("model bytes missing or changed: " + rev["id"],
                                          code="MODEL_BYTES_CHANGED", reasons=ver["issues"])

    def _resolve_ref(self, project_id, ref_value, *, parent=True) -> ModelRevision:
        err_cls = CandidateParentError if parent else CandidateTransformError
        plain = _ref_to_plain(ref_value, "parent_ref" if parent else "source_ref")
        pid = plain.get("project_id", plain.get("project", project_id))
        if pid != project_id:
            raise err_cls("cross-project model reference rejected", code="CROSS_PROJECT_PARENT",
                          reasons=["CROSS_PROJECT_PARENT"])
        rkind = plain.get("kind", "model")
        if rkind != "model":
            raise err_cls("model reference kind must be model", code="INVALID_PARENT_REF")
        rid = plain.get("id") or plain.get("model_id")
        if not isinstance(rid, str) or not rid.strip():
            raise err_cls("model reference id required", code="INVALID_PARENT_REF")
        rrev = plain.get("revision")
        if rrev is not None and (type(rrev) is not int or rrev < 1):
            raise err_cls("model reference revision invalid", code="INVALID_PARENT_REF")
        rdig = plain.get("digest")
        if rdig is not None and not _is_hex64(rdig):
            raise err_cls("model reference digest must be 64-hex", code="INVALID_PARENT_REF")
        try:
            rev = self.registry.get_model(project_id, rid, revision=rrev)
        except KeyError as exc:
            with self.registry._connect() as db:
                row = db.execute("SELECT 1 FROM model_revisions WHERE project_id=? AND id=? LIMIT 1",
                                 (project_id, rid)).fetchone()
                if row is None:
                    row2 = db.execute("SELECT 1 FROM model_revisions WHERE project_id=? AND model_id=? LIMIT 1",
                                      (project_id, rid)).fetchone()
                else:
                    row2 = row
            if rrev is not None and row2 is not None:
                code = "PARENT_REVISION_MISMATCH"
            else:
                code = "PARENT_NOT_FOUND"
            raise err_cls("父模型引用未在项目内解析: " + rid, code=code,
                          reasons=[code, "MISSING_PARENT"] if parent else [code]) from exc
        if rdig is not None and rev.digest != rdig.lower():
            raise err_cls("父引用锁定 digest 与实际不一致", code="PARENT_DIGEST_MISMATCH" if parent else "SOURCE_DIGEST_MISMATCH",
                          reasons=["PARENT_DIGEST_MISMATCH"])
        ver = self.registry.verify_model(project_id, rev["id"], revision=rev["revision"])
        if not ver["ok"]:
            raise err_cls("父模型字节缺失或已变化，拒绝使用", code="PARENT_BYTES_CHANGED" if parent else "SOURCE_BYTES_CHANGED",
                          reasons=ver["issues"])
        return rev

    def _load_metas(self, project_id, db=None) -> list[dict]:
        if db is not None:
            rows = db.execute("SELECT record_json FROM candidate_revision_meta WHERE project_id=? ORDER BY rowid",
                              (project_id,)).fetchall()
        else:
            with self.registry._connect() as c:
                rows = c.execute("SELECT record_json FROM candidate_revision_meta WHERE project_id=? ORDER BY rowid",
                                 (project_id,)).fetchall()
        out = []
        for (raw,) in rows:
            m = loads(raw)
            if not _seal_ok(m, "meta_digest") or m.get("project_id") != project_id:
                raise CandidateTransformError("candidate metadata integrity check failed", code="META_INTEGRITY")
            out.append(m)
        return out

    # -- parent and adapter resolution --------------------------------------

    def _resolve_adapter_source(self, project_id, cand_norm):
        """Returns (adapter_src_dir, adapter_config_dict, existing_adapter_rev_or_None, adapter_ref_files)."""
        adapter_path = cand_norm.get("adapter_path")
        adapter_ref = cand_norm.get("adapter_ref")
        existing_rev = None
        if adapter_path is None and adapter_ref is None:
            raise CandidateTransformError("candidate requires adapter_path or adapter_ref", code="ADAPTER_SOURCE_REQUIRED")
        if adapter_ref is not None:
            plain = adapter_ref
            pid = plain.get("project_id", project_id)
            if pid != project_id:
                raise CandidateParentError("adapter_ref belongs to another project", code="CROSS_PROJECT_PARENT")
            existing_rev = self._resolve_ref(project_id, adapter_ref, parent=False)
            if existing_rev["artifact_kind"] != "ADAPTER":
                raise CandidateTransformError("adapter_ref must point to an ADAPTER ModelRevision", code="ADAPTER_KIND_REQUIRED")
            adapter_src = Path(existing_rev["path"]).resolve(strict=True)
            if not self._is_allowed_storage_path(adapter_src):
                raise CandidateTransformError("adapter_ref 指向的路径不在批准存储或候选输出根内", code="ADAPTER_PATH_NOT_APPROVED")
        else:
            if not self.allow_adapter_path:
                raise CandidateTransformError("服务端策略仅允许 adapter_ref 登记，已拒绝 adapter_path",
                                              code="ADAPTER_PATH_DISABLED")
            p = Path(adapter_path).expanduser()
            try:
                adapter_src = p.resolve(strict=True)
            except OSError as exc:
                raise CandidateTransformError("adapter_path 不存在或不可解析", code="INVALID_ADAPTER_PATH") from exc
            if not adapter_src.is_dir() or not self._is_inside_approved(adapter_src):
                # Never read/copy external directories outside approved_roots (anti-exfiltration).
                raise CandidateTransformError("adapter_path 不在服务端批准的 approved_roots 内，拒绝读取或登记",
                                              code="ADAPTER_PATH_NOT_APPROVED",
                                              reasons=["ADAPTER_PATH_NOT_APPROVED"],
                                              details={"approved_roots_count": len(self.approved_roots)})
        fls = _files(adapter_src)
        names = {x["path"] for x in fls}
        if "adapter_config.json" not in names or "adapter_model.safetensors" not in names:
            raise CandidateTransformError("PEFT safetensors adapter files required", code="ADAPTER_FILES_MISSING")
        if any(Path(n).suffix.lower() in {".py", ".so", ".bin", ".pt", ".pkl", ".pth"} for n in names):
            raise CandidateTransformError("unsafe or pickle adapter files not accepted", code="UNSAFE_ADAPTER_FILES")
        cfg = loads((adapter_src / "adapter_config.json").read_bytes())
        if not isinstance(cfg, dict) or cfg.get("peft_type") != "LORA":
            raise CandidateTransformError("only LoRA adapters are supported for merge/registration", code="UNSUPPORTED_PEFT_TYPE")
        return adapter_src, cfg, existing_rev, fls

    def _resolve_base_parent(self, project_id, cand_norm, adapter_cfg: dict,
                             existing_adapter_rev: ModelRevision | None):
        parent_val = cand_norm.get("parent_ref")
        if parent_val is None and existing_adapter_rev is not None:
            parent_val = existing_adapter_rev.get("parent_ref")
        if parent_val is not None:
            base_rev = self._resolve_ref(project_id, parent_val, parent=True)
        else:
            declared = adapter_cfg.get("base_model_name_or_path")
            matches = []
            for m in self.registry.list_models(project_id):
                if _declared_matches_parent(declared, m.to_dict()):
                    matches.append(m)
            uniq = {}
            for m in matches:
                uniq[m["id"]] = m
            matches = list(uniq.values())
            if not matches:
                raise CandidateParentError(
                    "候选 Adapter 父基模缺失或未显式指定 parent_ref；项目内其他基座不会被顶替",
                    code="MISSING_PARENT", reasons=["MISSING_PARENT", "ADAPTER_BASE_NOT_RESOLVED"])
            if len(matches) > 1:
                raise CandidateParentError("声明基模匹配到多个不同模型实体，拒绝猜测基模",
                                           code="PARENT_REF_AMBIGUOUS", reasons=["PARENT_REF_AMBIGUOUS"])
            base_rev = matches[0]
            self._verify_model_bytes(base_rev)

        if base_rev["artifact_kind"] not in _BASE_PARENT_KINDS:
            raise CandidateParentError("父模型格式不能作为未合并权重基座: " + str(base_rev["artifact_kind"]),
                                       code="PARENT_KIND_INCOMPATIBLE")
        declared = adapter_cfg.get("base_model_name_or_path")
        if declared is not None and not _declared_matches_parent(declared, base_rev.to_dict()):
            raise CandidateParentError(
                f"Adapter 声明的基模 {declared!r} 与指定父模型不一致，拒绝错误基模合并",
                code="DECLARED_BASE_MISMATCH", reasons=["DECLARED_BASE_MISMATCH"])
        self._verify_model_bytes(base_rev)
        return base_rev, base_rev

    # -- lineage and detail read models -------------------------------------

    def trace_chain(self, start_key: str, next_fn: Callable[[str], str | None]) -> list[str]:
        chain = [start_key]
        seen = {start_key}
        cur = start_key
        while True:
            nxt = next_fn(cur)
            if nxt is None:
                return chain
            if nxt in seen:
                raise CandidateLineageError("lineage cycle detected", code="LINEAGE_CYCLE",
                                            reasons=["LINEAGE_CYCLE"], details={"at": nxt, "chain": chain + [nxt]})
            if len(chain) >= MAX_LINEAGE_CHAIN:
                raise CandidateLineageError("lineage depth limit exceeded", code="LINEAGE_DEPTH_EXCEEDED")
            seen.add(nxt)
            chain.append(nxt)
            cur = nxt

    def _assemble_lineage(self, project_id: str, root_rev: ModelRevision, metas: list[dict],
                          revs_by_key: dict, model_lineage: dict | None = None) -> dict:
        meta_by_key = {}
        for m in metas:
            mk = _node_key(m["ref"])
            meta_by_key[mk] = m

        def parent_key_of(key: str) -> str | None:
            r = revs_by_key.get(key)
            if r is None:
                return None
            pref = r.get("parent_ref")
            if isinstance(pref, dict) and pref.get("id"):
                return _node_key(pref)
            return None

        chain_keys = self.trace_chain(_node_key(_ref(root_rev)), parent_key_of)
        chain_refs = []
        nodes = []
        edges = []
        seen_nodes = set()
        for depth, k in enumerate(chain_keys):
            r = revs_by_key.get(k)
            if r is None:
                raise CandidateLineageError("lineage parent revision not found", code="LINEAGE_PARENT_MISSING",
                                            details={"key": k})
            ref = _ref(r)
            chain_refs.append(ref)
            if k not in seen_nodes:
                seen_nodes.add(k)
                nodes.append({
                    "node_id": k, "ref": ref, "model_id": r["model_id"],
                    "artifact_kind": r["artifact_kind"], "precision": r.get("precision"),
                    "depth": depth, "resolved": True, "state": "ROOT" if depth == 0 else "RESOLVED",
                })
        for i in range(len(chain_refs) - 1):
            child_ref, parent_ref = chain_refs[i], chain_refs[i + 1]
            ck, pk = _node_key(child_ref), _node_key(parent_ref)
            m = meta_by_key.get(ck) or {}
            edges.append({
                "edge_id": "ce-" + digest({"from": ck, "to": pk, "transform": m.get("producing_transform")})[:24],
                "from": ck, "to": pk, "child_ref": child_ref, "parent_ref": parent_ref,
                "state": "RESOLVED", "resolved": True,
                "transform": m.get("producing_transform") or m.get("transform"),
                "transform_digest": m.get("transform_digest"),
                "run_id": m.get("run_id"), "task_id": m.get("task_id"),
                "recipe_digest": m.get("recipe_digest"),
                "artifact_digest": m.get("artifact_digest"),
            })
        leaf = chain_refs[-1]
        leaf_rev = revs_by_key[_node_key(leaf)]
        base_state = "RESOLVED" if (len(chain_refs) > 1 and leaf_rev["artifact_kind"] in _BASE_PARENT_KINDS) else (
            "ROOT_BASE" if len(chain_refs) == 1 and leaf_rev["artifact_kind"] == "BASE_WEIGHTS" else "NOT_RECORDED")
        lin = {
            "schema": CANDIDATE_LINEAGE_SCHEMA,
            "version": "r6-08b-lineage-v1",
            "project_id": project_id,
            "root_ref": chain_refs[0],
            "root_node_id": _node_key(chain_refs[0]),
            "nodes": nodes,
            "edges": edges,
            "chain": chain_refs,
            "immediate_parent_ref": chain_refs[1] if len(chain_refs) > 1 else None,
            "base_ref": leaf if len(chain_refs) > 1 or leaf_rev["artifact_kind"] == "BASE_WEIGHTS" else None,
            "base_state": base_state,
            "complete": base_state == "RESOLVED",
            "requires_parent": root_rev["artifact_kind"] != "BASE_WEIGHTS",
            "cycles": [],
            "dag": True,
            "runnable": False,
            "training_authorized": False,
            "mobile_usable": False,
            "quality_qualified": False,
        }
        if model_lineage is None:
            model_lineage = build_model_lineage(_ref(root_rev), project_id=project_id, registry=self.registry)
        lin["model_lineage"] = model_lineage
        lin["lineage_digest"] = digest(lin)
        return lin

    def build_lineage(self, project_id: str, model_id, *, revision=None, digest=None) -> dict:
        self._authorize(project_id)
        root_rev = self._resolve_revision_arg(project_id, model_id, revision=revision, digest_val=digest)
        metas = self._load_metas(project_id)
        revs_by_key = self._project_rev_map(project_id, metas)
        if _node_key(_ref(root_rev)) not in revs_by_key:
            revs_by_key[_node_key(_ref(root_rev))] = root_rev
        return self._assemble_lineage(project_id, root_rev, metas, revs_by_key)

    def _resolve_revision_arg(self, project_id, model_id, *, revision=None, digest_val=None) -> ModelRevision:
        if isinstance(model_id, ModelRevision):
            model_id, revision, digest_val = model_id["id"], revision or model_id["revision"], digest_val or model_id.digest
        elif isinstance(model_id, dict):
            refd = model_id
            pid = refd.get("project_id", refd.get("project", project_id))
            if pid != project_id:
                raise CandidateTransformError("cross-project model reference rejected", code="CROSS_PROJECT_MODEL_REF")
            model_id = refd.get("id") or refd.get("model_id")
            revision = revision if revision is not None else refd.get("revision")
            digest_val = digest_val if digest_val is not None else refd.get("digest")
        rev = self._get_revision(project_id, model_id, revision=revision, digest_val=digest_val)
        return rev

    def _project_rev_map(self, project_id: str, metas: list[dict]) -> dict:
        revs = {}
        for r in self.registry.list_models(project_id):
            revs[_node_key(_ref(r))] = r
        for m in metas:
            r = self._get_revision(project_id, m["ref"]["id"], revision=m["ref"]["revision"])
            revs[_node_key(_ref(r))] = r
        return revs

    # -- public full detail --------------------------------------------------

    def detail(self, project_id: str, model_id, *, revision=None, digest=None, verify_bytes=True,
               slot="default") -> dict:
        self._authorize(project_id)
        rev = self._resolve_revision_arg(project_id, model_id, revision=revision, digest_val=digest)
        rev_key = (rev["id"], rev["revision"])
        metas = self._load_metas(project_id)
        meta = next((m for m in metas if (m["entity_id"], m["revision"]) == rev_key), None)
        all_recs = []
        for m in metas:
            mr = self._get_revision(project_id, m["ref"]["id"], revision=m["ref"]["revision"])
            all_recs.append(mr.to_dict())
        edges = [m["lineage_edge"] for m in metas if isinstance(m.get("lineage_edge"), dict)]

        trials = self._trials_for(project_id, rev["id"], rev["revision"])
        exports = self._exports_for(project_id, rev["id"], rev["revision"])
        evidence = {}
        if meta is not None:
            evidence["evaluations"] = meta.get("evaluation_evidence") or []
            evidence["training"] = [{
                "model_ref": _ref(rev), "method": meta.get("producing_transform"),
                "transform": meta.get("producing_transform"), "state": "SUCCEEDED",
                "recipe_digest": meta.get("recipe_digest"),
                "parameters": meta.get("parameters_summary"),
            }] if meta.get("parameters_summary") else []
        if trials:
            evidence["trial_receipts"] = trials
        if exports:
            ex_items = []
            for e in exports:
                item = dict(e)
                item["receipt_verified"] = _seal_ok(e)
                item["export_verified"] = True
                item["artifact_status"] = "VERIFIED"
                ex_items.append(item)
            evidence["exports"] = ex_items

        capabilities = {
            "trial": True,
            "trial_href": f"/api/v1/projects/{project_id}/candidate-models/{rev['id']}/trial",
            "export": True,
            "compare": True,
        }
        model_detail = build_model_detail(
            _ref(rev), project_id=project_id, registry=self.registry, records=all_recs,
            edges=edges, evidence=evidence, capabilities=capabilities,
            verify_bytes=verify_bytes, check_files=True)
        revs_by_key = self._project_rev_map(project_id, metas)
        revs_by_key[_node_key(_ref(rev))] = rev
        lineage = self._assemble_lineage(project_id, rev, metas, revs_by_key, model_detail["lineage"])

        adoption = self.adoption_state(project_id, slot)
        body = {
            "schema": CANDIDATE_DETAIL_SCHEMA,
            "version": "r6-08b-candidate-detail-v1",
            "project_id": project_id,
            "ref": _ref(rev),
            "model_revision": rev.to_dict(),
            "model_detail": model_detail,
            "lineage": lineage,
            "derivation": ({
                "kind": meta["transform"], "producing_transform": meta["producing_transform"],
                "transform_digest": meta["transform_digest"], "run_id": meta["run_id"],
                "task_id": meta.get("task_id"), "recipe_digest": meta.get("recipe_digest"),
                "parent_ref": meta.get("parent_ref"), "base_ref": meta.get("base_ref"),
                "precision": meta.get("precision"), "bits": meta.get("bits"),
            } if meta else {
                "kind": "IMPORTED_REVISION", "producing_transform": rev.get("producing_transform", {}).get("transform")
                if isinstance(rev.get("producing_transform"), dict) else None,
                "parent_ref": rev.get("parent_ref"), "precision": rev.get("precision"), "bits": rev.get("bits"),
            }),
            "metrics": (meta.get("metrics") if meta else {}),
            "boundaries": _boundaries(),
            "trials": trials,
            "exports": exports,
            "adoption": adoption,
            "adopted_in_any_slot": self._adopted_slots_for(project_id, rev["id"], rev["revision"], rev.digest),
            "links": {
                "trial_href": capabilities["trial_href"],
                "adopt_href": f"/api/v1/projects/{project_id}/candidate-models/{rev['id']}/adopt",
                "export_href": f"/api/v1/projects/{project_id}/candidate-models/{rev['id']}/export",
                "lineage_href": _model_detail_href_local(_ref(rev)),
            },
            "base_replaced": False,
            "replaces_base": False,
            "mobile_usable": False,
            "mobile_device_tested": False,
            "quality_qualified": False,
            "selected_model_qualified": False,
            "v100_tested": False,
            "runnable": False,
            "training_authorized": False,
        }
        from ...contracts import digest as _contract_digest
        body["detail_digest"] = _contract_digest(body)
        return body

    def overview(self, project_id: str, *, slot="default") -> dict:
        self._authorize(project_id)
        metas = self._load_metas(project_id)
        items = []
        for m in metas:
            rev = self._get_revision(project_id, m["ref"]["id"], revision=m["ref"]["revision"])
            items.append({
                "id": rev["id"], "model_id": rev["model_id"], "revision": rev["revision"],
                "digest": rev["digest"], "ref": _ref(rev),
                "artifact_kind": rev["artifact_kind"], "precision": m.get("precision"),
                "bits": m.get("bits"), "parent_ref": m.get("parent_ref"), "base_ref": m.get("base_ref"),
                "artifact_digest": m.get("artifact_digest"), "manifest_digest": m.get("manifest_digest"),
                "file_bytes": m.get("file_bytes"), "file_count": len(rev.get("files") or []),
                "producing_transform": m.get("producing_transform"), "run_id": m.get("run_id"),
                "metrics": m.get("metrics"), "export_format": m.get("export_format"),
                "mobile_usable": False, "quality_qualified": False, "runnable": False,
                "detail_href": _model_detail_href_local(_ref(rev)),
                "candidate_detail_href": f"/api/v1/projects/{project_id}/candidate-models/{rev['id']}?revision={rev['revision']}&digest={rev['digest']}",
            })
        items.sort(key=lambda x: (-int(x["revision"]), x["id"]))
        return {
            "schema": CANDIDATE_OVERVIEW_SCHEMA,
            "project_id": project_id,
            "items": items,
            "adoption": self.adoption_state(project_id, slot),
            "recent_runs": self.list_transform_runs(project_id, limit=20),
            "boundaries": _boundaries(),
            "base_replaced": False,
            "mobile_usable": False,
            "quality_qualified": False,
            "runnable": False,
        }

    def _adopted_slots_for(self, project_id, entity_id, revision, rev_digest) -> list[str]:
        with self.registry._connect() as db:
            rows = db.execute(
                "SELECT slot, record_json FROM candidate_adoption_current WHERE project_id=? AND decision_id IN "
                "(SELECT decision_id FROM candidate_adoption_decisions WHERE decision='ADOPT')",
                (project_id,)).fetchall()
        out = []
        for slot, raw in rows:
            rec = loads(raw)
            if rec.get("decision") == "ADOPT" and rec.get("ref", {}).get("id") == entity_id \
                    and rec["ref"].get("revision") == revision and rec["ref"].get("digest") == rev_digest:
                out.append(slot)
        return sorted(out)

    # -- transform execution and atomic publication --------------------------

    def _replay_row(self, project_id, row, *, request_key=None):
        status, _c_dg, _t_dg, e_code, raw = row
        rec = loads(raw)
        if not isinstance(rec, dict) or not _seal_ok(rec, "receipt_digest"):
            raise CandidateTransformError("stored transform receipt integrity failed", code="META_INTEGRITY")
        if status == "SUCCEEDED":
            refs = rec["model_revision_refs"]
            revs = tuple(self._get_revision(r["project_id"], r["id"], revision=r["revision"], digest_val=r["digest"])
                         for r in refs)
            pref = rec["primary_ref"]
            primary = self._get_revision(pref["project_id"], pref["id"], revision=pref["revision"], digest_val=pref["digest"])
            lineage = self.build_lineage(pref["project_id"], primary)
            return CandidateTransformResult(primary, lineage, revs, rec, replayed=True)
        raise _exc_for_code(e_code or rec.get("error_code") or "CANDIDATE_TRANSFORM_FAILED",
                            rec.get("message") or "stored transform failure",
                            receipt=rec, reasons=rec.get("reasons"), details=rec.get("details"), replayed=True)

    def _check_request_replay(self, project_id, request_key, candidate_digest, transform_digest):
        if request_key is None:
            return None
        with self.registry._connect() as db:
            row = db.execute(
                "SELECT status, candidate_digest, transform_digest, error_code, record_json FROM candidate_transform_runs "
                "WHERE project_id=? AND request_key=?", (project_id, request_key)).fetchone()
        if row is None:
            return None
        if row[1] != candidate_digest or row[2] != transform_digest:
            raise CandidateConflictError("request_key already used with different candidate/transform payload",
                                         code="REQUEST_KEY_CONFLICT")
        return self._replay_row(project_id, row, request_key=request_key)

    def _record_failed_run(self, pid, run_id, request_key, candidate_digest, transform_digest, receipt):
        created = _now_iso()
        try:
            with self._write_tx() as db:
                db.execute(
                    "INSERT INTO candidate_transform_runs(run_id,project_id,request_key,status,candidate_digest,transform_digest,"
                    "error_code,record_json,receipt_digest,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (run_id, pid, request_key, "FAILED", candidate_digest, transform_digest,
                     receipt["error_code"], canonical(receipt).decode("utf-8"), receipt["receipt_digest"], created))
        except sqlite3.IntegrityError:
            # Concurrent writer claimed request_key: surface the durable winner instead of masking.
            if request_key is not None:
                with self.registry._connect() as db:
                    row = db.execute(
                        "SELECT status, candidate_digest, transform_digest, error_code, record_json FROM candidate_transform_runs "
                        "WHERE project_id=? AND request_key=?", (pid, request_key)).fetchone()
                if row is not None and row[1] == candidate_digest and row[2] == transform_digest:
                    return self._replay_row(pid, row, request_key=request_key)
            raise

    def _ultimate_base(self, rev: ModelRevision) -> ModelRevision:
        cur = rev
        seen = {_node_key(_ref(cur))}
        while True:
            pref = cur.get("parent_ref")
            if not isinstance(pref, dict) or not pref.get("id"):
                return cur
            nxt = self._resolve_ref(cur["project_id"], pref, parent=True)
            k = _node_key(_ref(nxt))
            if k in seen:
                raise CandidateLineageError("cycle while resolving ultimate base", code="LINEAGE_CYCLE")
            seen.add(k)
            cur = nxt

    def _model_config_dict(self, model_path) -> dict:
        p = Path(model_path) / "config.json"
        if not p.is_file():
            raise CandidateTransformError("model config.json missing for precision preflight", code="MODEL_CONFIG_MISSING")
        try:
            cfg = loads(p.read_bytes())
        except Exception as exc:
            raise CandidateTransformError("model config.json invalid JSON", code="MODEL_CONFIG_INVALID") from exc
        if not isinstance(cfg, dict):
            raise CandidateTransformError("model config.json must be object", code="MODEL_CONFIG_INVALID")
        return cfg

    def _precision_plan_and_selection(self, cfg, kind: str, tr_norm: dict):
        plan = _precision_capability_plan(cfg, kind)
        if kind == "QUANTIZE":
            req = [tr_norm["precision"]]
            bad = [p for p in req if p not in plan["supported_precisions"]]
            if bad:
                raise CandidateTransformError(
                    f"预检不支持量化精度 {bad[0]}（model_type={plan['model_type']}）；可选量化精度: {', '.join(plan['supported_precisions']) or '无'}；"
                    f"推荐: {', '.join(plan['recommended_default_precisions']) or 'MERGE 派生 FP16'}。系统不静默降级。",
                    code="PRECISION_UNSUPPORTED",
                    reasons=[plan["all_precision_support"][b]["code"] for b in bad],
                    details={"kind": kind, "requested_precisions": req,
                             "unsupported_precisions": {b: plan["all_precision_support"][b] for b in bad},
                             "supported_precisions": plan["supported_precisions"],
                             "recommended_default_precisions": plan["recommended_default_precisions"],
                             "model_type": plan["model_type"]})
            sel = {"mode": "EXPLICIT_SUPPORTED", "explicit_request": True, "requested_precisions": req,
                   "effective_precisions": req, "supported_precisions": plan["supported_precisions"],
                   "recommended_default_precisions": plan["recommended_default_precisions"],
                   "omitted_unsupported": {}, "model_type": plan["model_type"]}
            return plan, req, sel

        if tr_norm["precisions_explicit"]:
            req = list(tr_norm["precisions"])
            bad = [p for p in req if p not in plan["supported_precisions"]]
            if bad:
                raise CandidateTransformError(
                    f"预检不支持精度 {', '.join(bad)}（model_type={plan['model_type']}）；可选精度: {', '.join(plan['supported_precisions'])}；"
                    f"推荐默认: {', '.join(plan['recommended_default_precisions'])}。系统不静默降级，请显式选择支持列表或改用推荐默认。",
                    code="PRECISION_UNSUPPORTED",
                    reasons=[plan["all_precision_support"][b]["code"] for b in bad],
                    details={"kind": kind, "requested_precisions": req,
                             "unsupported_precisions": {b: plan["all_precision_support"][b] for b in bad},
                             "supported_precisions": plan["supported_precisions"],
                             "recommended_default_precisions": plan["recommended_default_precisions"],
                             "model_type": plan["model_type"]})
            eff = req
            sel = {"mode": "EXPLICIT_SUPPORTED", "explicit_request": True, "requested_precisions": req,
                   "effective_precisions": eff, "supported_precisions": plan["supported_precisions"],
                   "recommended_default_precisions": plan["recommended_default_precisions"],
                   "omitted_unsupported": {}, "model_type": plan["model_type"]}
        else:
            eff = list(plan["recommended_default_precisions"]) or ["FP16"]
            sel = {"mode": "AUTO_DEFAULT_SUPPORTED_LIST", "explicit_request": False, "requested_precisions": None,
                   "effective_precisions": eff, "supported_precisions": plan["supported_precisions"],
                   "recommended_default_precisions": plan["recommended_default_precisions"],
                   "omitted_unsupported": dict(plan["unsupported_precisions"]), "model_type": plan["model_type"]}
        return plan, eff, sel

    def preflight_transform(self, project_id: str, candidate, transform) -> dict:
        """Metadata-only preflight: supported precisions, default list, unsupported reasons, threshold bounds.

        Security/threshold policy violations raise typed 400 errors; domain/parent/
        unsupported-precision blockers return a structured ``ok=False`` report with
        ``supported_precisions`` and ``recommended_default_precisions``.
        """
        self._authorize(project_id)
        cand_norm = _normalize_candidate(candidate)
        tr_norm = _normalize_transform(transform, threshold_policy=self.threshold_policy)
        kind = tr_norm["kind"]
        base_out = {
            "schema": "xmodel-ext-candidate-preflight-v1", "project_id": project_id, "kind": kind,
            "weights_loaded": False, "staging_written": False,
            "allow_adapter_path": self.allow_adapter_path,
            "threshold_policy": copy.deepcopy(self.threshold_policy),
            "boundaries": _boundaries(),
            "runnable": False, "training_authorized": False,
        }
        try:
            if kind == "QUANTIZE":
                if not cand_norm.get("source_ref"):
                    raise CandidateTransformError("QUANTIZE requires candidate.source_ref", code="SOURCE_REF_REQUIRED")
                source_rev = self._resolve_ref(project_id, cand_norm["source_ref"], parent=False)
                if source_rev["artifact_kind"] not in _BASE_PARENT_KINDS:
                    raise CandidateTransformError("QUANTIZE source kind unsupported", code="QUANTIZE_SOURCE_KIND_UNSUPPORTED")
                cfg = self._model_config_dict(source_rev["path"])
                plan, eff, sel = self._precision_plan_and_selection(cfg, "QUANTIZE", tr_norm)
            else:
                _adapter_src, adapter_cfg, existing_adapter_rev, _fls = self._resolve_adapter_source(project_id, cand_norm)
                base_rev, _ = self._resolve_base_parent(project_id, cand_norm, adapter_cfg, existing_adapter_rev)
                if kind == "MERGE":
                    cfg = self._model_config_dict(base_rev["path"])
                    plan, eff, sel = self._precision_plan_and_selection(cfg, "MERGE", tr_norm)
                else:
                    plan, eff, sel = None, [], {"mode": "REGISTER_ADAPTER_ONLY"}
            body = {**base_out, "ok": True, "error_code": None, "blockers": [], "message": "",
                    "supported_precisions": (list(plan["supported_precisions"]) if plan else []),
                    "recommended_default_precisions": (list(plan["recommended_default_precisions"]) if plan else []),
                    "unsupported_precisions": (dict(plan["unsupported_precisions"]) if plan else {}),
                    "precision_plan": plan, "precision_selection": sel,
                    "effective_precisions_preview": list(eff)}
        except CandidateTransformError as exc:
            det = exc.details or {}
            body = {**base_out, "ok": False, "error_code": exc.code, "blockers": list(exc.reasons or [exc.code]),
                    "message": str(exc),
                    "supported_precisions": list(det.get("supported_precisions") or []),
                    "recommended_default_precisions": list(det.get("recommended_default_precisions") or []),
                    "unsupported_precisions": det.get("unsupported_precisions") or {},
                    "precision_plan": None, "precision_selection": None,
                    "effective_precisions_preview": [], "details": dict(det)}
        body["preflight_digest"] = digest(body)
        return body

    def execute(self, candidate, transform, *, project_id=None, expected_revision=None,
                request_key=None) -> CandidateTransformResult:
        cand_norm = _normalize_candidate(candidate)
        tr_norm = _normalize_transform(transform, threshold_policy=self.threshold_policy)
        pid = project_id or cand_norm.get("project_id") or (cand_norm.get("parent_ref") or {}).get("project_id")
        if pid is None:
            raise CandidateTransformError("project_id is required (argument or candidate.project_id)", code="PROJECT_ID_REQUIRED")
        if cand_norm.get("project_id") is not None and cand_norm["project_id"] != pid:
            raise CandidateTransformError("candidate.project_id disagrees with project_id", code="CROSS_PROJECT_CANDIDATE")
        cand_norm["project_id"] = pid
        self._authorize(pid)
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 0):
            raise CandidateTransformError("expected_revision must be int >= 0", code="INVALID_EXPECTED_REVISION")
        if request_key is not None and (not isinstance(request_key, str) or request_key != request_key.strip()
                                        or not (1 <= len(request_key) <= 200)):
            raise CandidateTransformError("request_key must be 1..200 trimmed chars", code="INVALID_REQUEST_KEY")

        candidate_digest = digest(cand_norm)
        transform_digest = digest(tr_norm)
        replay = self._check_request_replay(pid, request_key, candidate_digest, transform_digest)
        if replay is not None:
            return replay

        run_id = "ctr-" + uuid.uuid4().hex
        eff_thresholds = tr_norm["thresholds"]
        boundaries = _boundaries()
        recipe_digest = tr_norm.get("recipe_digest")
        kind = tr_norm["kind"]

        run_stage = self.staging_root / f"run-{uuid.uuid4().hex[:12]}"
        created_final_dirs: list[Path] = []
        committed = False
        stage = "INIT"
        base_path = None
        base_before_files = None
        base_ref_for_receipt = None
        adapter_src = None
        adapter_before_files = None
        source_path_for_check = None
        source_before_files = None
        source_ref_for_receipt = None
        precision_selection = None
        precisions_effective = None
        stages: dict[str, dict] = {}

        try:
            try:
                if kind == "QUANTIZE":
                    stage = "PARENT_RESOLVE"
                    if not cand_norm.get("source_ref"):
                        raise CandidateTransformError("QUANTIZE requires candidate.source_ref", code="SOURCE_REF_REQUIRED")
                    source_rev = self._resolve_ref(pid, cand_norm["source_ref"], parent=False)
                    if source_rev["artifact_kind"] not in _BASE_PARENT_KINDS:
                        raise CandidateTransformError("QUANTIZE source must be float safetensors model (BASE_WEIGHTS/MERGED/PRUNED)",
                                                      code="QUANTIZE_SOURCE_KIND_UNSUPPORTED")
                    source_path = Path(source_rev["path"]).resolve(strict=True)
                    source_path_for_check = source_path
                    source_before_files = _files(source_path)
                    source_ref_for_receipt = _ref(source_rev)
                    source_art_stored = source_rev.get("artifact_digest")
                    if source_art_stored is not None and digest(source_before_files) != source_art_stored:
                        raise CandidateTransformError("QUANTIZE source artifact_digest mismatch with current bytes",
                                                      code="SOURCE_BYTES_CHANGED")
                    stage = "PREFLIGHT"
                    src_cfg = self._model_config_dict(source_path)
                    _plan, precisions_effective, precision_selection = self._precision_plan_and_selection(
                        src_cfg, "QUANTIZE", tr_norm)
                    base_rev = self._ultimate_base(source_rev)
                    base_ref_for_receipt = _ref(base_rev)
                    base_path = Path(base_rev["path"])
                    base_before_files = _files(base_path)
                    lic = cand_norm.get("license") or source_rev.get("license")
                    lic_src = "CALLER_DECLARED" if cand_norm.get("license") else "INHERITED_PARENT"
                    stage = "SOURCE_LOAD"
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                    model = AutoModelForCausalLM.from_pretrained(
                        str(source_path), local_files_only=True, trust_remote_code=False,
                        use_safetensors=True, dtype=torch_dtype_float32()).cpu().eval()
                    tok = AutoTokenizer.from_pretrained(str(source_path), local_files_only=True, trust_remote_code=False)
                    ids_list = _encode_prompts(tok, tr_norm["eval_prompts"], tr_norm["max_length"])
                    ref_logits = _forward_logits(model, ids_list)
                    ref_nll, _ = _corpus_nll(ref_logits, ids_list)
                    prec = tr_norm["precision"]
                    stage = prec
                    run_stage.mkdir(parents=True, exist_ok=True)
                    name = cand_norm["name"]
                    if prec == "Q8":
                        st, rep = _stage_q8(model, tok, run_stage / "q8", name, ref_logits, ref_nll,
                                            eff_thresholds["Q8"], ids_list, self.output_root, lic, lic_src,
                                            "SOURCE_MODEL_FP32_LOGITS")
                        akind, bits = "QUANTIZED", 8
                    else:
                        st, rep = _stage_q4(model, tok, run_stage / "q4", name, ref_logits, ref_nll,
                                            eff_thresholds["Q4"], ids_list, self.output_root, lic, lic_src,
                                            "SOURCE_MODEL_FP32_LOGITS")
                        akind, bits = "QUANTIZED", 4
                    stages[prec] = st
                    items = [{
                        "key": prec, "model_id_name": name, "artifact_kind": akind, "precision": prec, "bits": bits,
                        "stage_dir": Path(rep["path"]), "rep": rep, "stage_info": st,
                        "parent_key": None, "external_parent_rev": source_rev, "is_primary": True,
                        "explicit_entity_id": cand_norm.get("entity_id"),
                    }]
                    prefix_bundle_revs = []
                    primary_key = prec
                else:
                    # REGISTER_ADAPTER or MERGE from a LoRA adapter candidate.
                    stage = "PARENT_RESOLVE"
                    adapter_src, adapter_cfg, existing_adapter_rev, adapter_before_files = self._resolve_adapter_source(pid, cand_norm)
                    base_rev, _ = self._resolve_base_parent(pid, cand_norm, adapter_cfg, existing_adapter_rev)
                    base_ref_for_receipt = _ref(base_rev)
                    base_path = Path(base_rev["path"])
                    base_before_files = _files(base_path)
                    if kind == "MERGE":
                        stage = "PREFLIGHT"
                        base_cfg = self._model_config_dict(base_path)
                        _plan, precisions_effective, precision_selection = self._precision_plan_and_selection(
                            base_cfg, "MERGE", tr_norm)
                    else:
                        precisions_effective = []
                        precision_selection = {"mode": "REGISTER_ADAPTER_ONLY", "effective_precisions": []}
                    lic = cand_norm.get("license") or base_rev.get("license") or (existing_adapter_rev.get("license") if existing_adapter_rev else None)
                    lic_src = "CALLER_DECLARED" if cand_norm.get("license") else "INHERITED_PARENT"
                    adapter_load_dir = Path(existing_adapter_rev["path"]) if existing_adapter_rev is not None else None

                    from transformers import AutoModelForCausalLM, AutoTokenizer
                    base_tok = AutoTokenizer.from_pretrained(str(base_path), local_files_only=True, trust_remote_code=False)
                    ids_list = _encode_prompts(base_tok, tr_norm["eval_prompts"], tr_norm["max_length"])

                    if kind == "REGISTER_ADAPTER":
                        stage = "ADAPTER"
                        prefix_bundle_revs = []
                        items = []
                        if existing_adapter_rev is not None:
                            st, rep = self._adapter_smoke_only(adapter_load_dir, base_path, ids_list, lic, lic_src, base_rev)
                            stages["ADAPTER"] = st
                            prefix_bundle_revs = [existing_adapter_rev]
                            primary_key = "ADAPTER"
                        else:
                            run_stage.mkdir(parents=True, exist_ok=True)
                            stage_adapter = run_stage / "adapter"
                            _copy_tree_immutable(adapter_src, stage_adapter)
                            rep = _inspect_stage(stage_adapter, self.output_root, "ADAPTER", lic, lic_src)
                            ad_art = digest(_files(stage_adapter))
                            st = self._adapter_smoke_metrics(stage_adapter, base_path, ids_list, rep, ad_art)
                            stages["ADAPTER"] = st
                            items.append({
                                "key": "ADAPTER", "model_id_name": cand_norm["name"], "artifact_kind": "ADAPTER",
                                "precision": "ADAPTER", "bits": None, "stage_dir": stage_adapter, "rep": rep, "stage_info": st,
                                "parent_key": None, "external_parent_rev": base_rev, "is_primary": True,
                                "explicit_entity_id": cand_norm.get("entity_id"),
                            })
                            primary_key = "ADAPTER"
                    else:  # MERGE
                        stage = "MERGE"
                        if existing_adapter_rev is not None:
                            adapter_load_dir = Path(existing_adapter_rev["path"])
                            prefix_bundle_revs = [existing_adapter_rev]
                            adapter_items = []
                        else:
                            run_stage.mkdir(parents=True, exist_ok=True)
                            stage_adapter = run_stage / "adapter"
                            _copy_tree_immutable(adapter_src, stage_adapter)
                            rep_adp = _inspect_stage(stage_adapter, self.output_root, "ADAPTER", lic, lic_src)
                            ad_art = digest(_files(stage_adapter))
                            adapter_load_dir = stage_adapter
                            prefix_bundle_revs = []
                            adapter_items = [{
                                "key": "ADAPTER", "model_id_name": cand_norm["name"] + "-adapter", "artifact_kind": "ADAPTER",
                                "precision": "ADAPTER", "bits": None, "stage_dir": stage_adapter, "rep": rep_adp, "stage_info": None,
                                "parent_key": None, "external_parent_rev": base_rev, "is_primary": False,
                                "explicit_entity_id": None,
                            }]

                        import torch
                        base_model = AutoModelForCausalLM.from_pretrained(
                            str(base_path), local_files_only=True, trust_remote_code=False,
                            use_safetensors=True, dtype=torch.float32).cpu().eval()
                        base_logits = _forward_logits(base_model, ids_list)
                        base_nll, _ = _corpus_nll(base_logits, ids_list)
                        from peft import PeftModel
                        pm = PeftModel.from_pretrained(base_model, str(adapter_load_dir), is_trainable=False,
                                                       local_files_only=True).cpu().eval()
                        lora_delta_sq = 0.0
                        lora_modules = 0
                        lora_b_params = []
                        for mod in pm.modules():
                            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "scaling"):
                                for ad in list(mod.lora_A.keys()):
                                    A = mod.lora_A[ad].weight.detach().float()
                                    B = mod.lora_B[ad].weight.detach().float()
                                    s = float(mod.scaling[ad])
                                    lora_delta_sq += float((s * (B @ A)).square().sum().item())
                                    lora_modules += 1
                                    lora_b_params.append(mod.lora_B[ad].weight)
                        if lora_modules == 0:
                            raise MergeEquivalenceError("adapter exposes no LoRA modules to merge", code="MERGE_NO_LORA_MODULES",
                                                        details={"metrics": {"lora_modules": 0}})
                        pm_logits = _forward_logits(pm, ids_list)
                        pm_nll, _ = _corpus_nll(pm_logits, ids_list)
                        mult = tr_norm["merge_scale_multiplier"]
                        if mult != 1.0:
                            with torch.no_grad():
                                for w in lora_b_params:
                                    w.mul_(mult)
                        merged = pm.merge_and_unload().to(dtype=torch.float32).cpu().eval()
                        merged_logits = _forward_logits(merged, ids_list)
                        merged_nll, _ = _corpus_nll(merged_logits, ids_list)
                        m_cmp = _compare_logits(pm_logits, merged_logits, pm_nll, ids_list, reference_label="PEFT_BASE_PLUS_ADAPTER_FP32")
                        base_vs_pm = _compare_logits(base_logits, pm_logits, base_nll, ids_list, reference_label="BASE_FP32_LOGITS")
                        mt = eff_thresholds["merge"]
                        mviol = []
                        if not m_cmp["finite"]:
                            mviol.append("finite")
                        else:
                            if m_cmp["max_abs_error"] > mt["max_abs_error"]:
                                mviol.append("max_abs_error")
                            if m_cmp["mean_abs_error"] > mt["mean_abs_error"]:
                                mviol.append("mean_abs_error")
                        m_cmp.update({
                            "equivalent": not mviol, "merge_scale_multiplier": mult,
                            "lora_delta_l2": math.sqrt(lora_delta_sq), "lora_module_count": lora_modules,
                            "tolerance": dict(mt), "base_to_adapter_mean_abs_logit_diff": base_vs_pm["mean_abs_error"],
                            "base_to_adapter_max_abs_logit_diff": base_vs_pm["max_abs_error"],
                        })
                        stages["MERGE"] = m_cmp
                        if mviol:
                            raise MergeEquivalenceError(
                                "合并后模型输出与 基座+Adapter 参照不等价: " + ", ".join(mviol),
                                code="MERGE_NOT_EQUIVALENT", reasons=mviol,
                                details={"metrics": m_cmp, "thresholds": eff_thresholds, "violations": mviol})
                        del pm, base_model  # merged owns standalone merged weights

                        prec_set = set(precisions_effective or [])
                        # Derive Q8 and Q4 from FP32 master BEFORE casting master to FP16.
                        parent_for_quant_key = "FP16" if "FP16" in prec_set else ("ADAPTER" if adapter_items else None)
                        quant_specs = []
                        if "Q8" in prec_set:
                            stage = "Q8"
                            q8_name = cand_norm["name"] + "-q8"
                            st8, rep8 = _stage_q8(merged, base_tok, run_stage / "q8", q8_name, merged_logits, merged_nll,
                                                  eff_thresholds["Q8"], ids_list, self.output_root, lic, lic_src,
                                                  "MERGED_FP32_LOGITS")
                            stages["Q8"] = st8
                            quant_specs.append(("Q8", q8_name, "QUANTIZED", 8, run_stage / "q8", rep8, st8))
                        if "Q4" in prec_set:
                            stage = "Q4"
                            q4_name = cand_norm["name"] + "-q4"
                            st4, rep4 = _stage_q4(merged, base_tok, run_stage / "q4", q4_name, merged_logits, merged_nll,
                                                  eff_thresholds["Q4"], ids_list, self.output_root, lic, lic_src,
                                                  "MERGED_FP32_LOGITS")
                            stages["Q4"] = st4
                            quant_specs.append(("Q4", q4_name, "QUANTIZED", 4, run_stage / "q4", rep4, st4))
                        if "FP16" in prec_set:
                            stage = "FP16"
                            st16, rep16 = _stage_fp16(merged, base_tok, run_stage / "fp16", cand_norm["name"],
                                                      merged_logits, merged_nll, eff_thresholds["FP16"], ids_list,
                                                      self.output_root, lic, lic_src, "MERGED_FP32_LOGITS")
                            stages["FP16"] = st16
                            fp16_spec = ("FP16", cand_norm["name"], "MERGED", 16, run_stage / "fp16", rep16, st16)
                        else:
                            fp16_spec = None

                        # Build topological publication order: adapter, FP16, Q8, Q4.
                        adapter_parent_key_for_children = "ADAPTER" if adapter_items else None
                        items = list(adapter_items)
                        if fp16_spec is not None:
                            items.append({
                                "key": "FP16", "model_id_name": fp16_spec[1], "artifact_kind": fp16_spec[2],
                                "precision": "FP16", "bits": 16, "stage_dir": fp16_spec[4], "rep": fp16_spec[5],
                                "stage_info": fp16_spec[6], "parent_key": adapter_parent_key_for_children,
                                "external_parent_rev": None if adapter_parent_key_for_children else existing_adapter_rev,
                                "is_primary": True, "explicit_entity_id": cand_norm.get("entity_id"),
                            })
                        for spec in quant_specs:
                            key = spec[0]
                            items.append({
                                "key": key, "model_id_name": spec[1], "artifact_kind": spec[2], "precision": key,
                                "bits": spec[3], "stage_dir": spec[4], "rep": spec[5], "stage_info": spec[6],
                                "parent_key": parent_for_quant_key,
                                "external_parent_rev": (None if parent_for_quant_key is not None else existing_adapter_rev),
                                "is_primary": False, "explicit_entity_id": None,
                            })
                        primary_key = "FP16" if "FP16" in prec_set else prec_set_ordered_first(prec_set)
                        # Fill adapter smoke stage info after merge check so adapter row also carries metrics.
                        if adapter_items:
                            adapter_items[0]["stage_info"] = self._adapter_smoke_metrics(
                                adapter_load_dir, base_path, ids_list, adapter_items[0]["rep"],
                                digest(_files(adapter_load_dir)))
                            stages["ADAPTER"] = adapter_items[0]["stage_info"]

                # Publish atomically (items may be empty only if reusing an already-registered adapter).
                res = self._publish_batch(
                    pid=pid, items=items, prefix_bundle_revs=prefix_bundle_revs, primary_key=primary_key,
                    base_rev=base_rev, run_id=run_id, transform_digest=transform_digest,
                    candidate_digest=candidate_digest, recipe_digest=recipe_digest,
                    eff_thresholds=eff_thresholds, boundaries=boundaries,
                    expected_revision=expected_revision, request_key=request_key,
                    cand_norm=cand_norm, tr_norm=tr_norm, stages=stages, created_final_dirs=created_final_dirs,
                    base_before_files=base_before_files, base_path=base_path,
                    adapter_before_files=adapter_before_files, adapter_src=adapter_src,
                    precision_selection=precision_selection,
                    source_path_for_check=source_path_for_check,
                    source_before_files=source_before_files,
                    source_ref_for_receipt=source_ref_for_receipt,
                )
                committed = True
            finally:
                if not committed:
                    for d in reversed(created_final_dirs):
                        try:
                            rp = Path(d).resolve()
                            if rp.is_relative_to(self.output_root) and rp.is_dir() and (base_path is None or rp != base_path.resolve()):
                                shutil.rmtree(rp, ignore_errors=True)
                        except Exception:
                            pass
                if run_stage.exists():
                    shutil.rmtree(run_stage, ignore_errors=True)
            return self._finish_success_result(pid, res)
        except Exception as raw_exc:
            if isinstance(raw_exc, sqlite3.IntegrityError):
                row = None
                matched_by = None
                with self.registry._connect() as db:
                    if request_key is not None:
                        row = db.execute(
                            "SELECT status, candidate_digest, transform_digest, error_code, record_json FROM candidate_transform_runs "
                            "WHERE project_id=? AND request_key=?", (pid, request_key)).fetchone()
                        if row is not None:
                            matched_by = "request_key"
                    if row is None:
                        row = db.execute(
                            "SELECT status, candidate_digest, transform_digest, error_code, record_json FROM candidate_transform_runs "
                            "WHERE run_id=?", (run_id,)).fetchone()
                        if row is not None:
                            matched_by = "run_id"
                same_payload = row is not None and row[1] == candidate_digest and row[2] == transform_digest
                if row is not None and row[0] == "SUCCEEDED" and same_payload:
                    # Concurrent identical run already committed SUCCEEDED: replay stored success, never leak IntegrityError.
                    return self._replay_row(pid, row, request_key=request_key)
                if row is not None and row[0] == "FAILED" and same_payload:
                    self._replay_row(pid, row, request_key=request_key)
                    raise CandidateConflictError("unreachable failed replay", code="PUBLISH_INTEGRITY_CONFLICT")
                if row is not None and matched_by == "request_key" and not same_payload:
                    raw_exc = CandidateConflictError("request_key already used with different candidate/transform payload",
                                                     code="REQUEST_KEY_CONFLICT")
                elif row is not None:
                    raw_exc = CandidateConflictError("transform run_id or publication key conflicted with different stored payload",
                                                     code="TRANSFORM_RUN_CONFLICT")
                else:
                    raw_exc = CandidateConflictError("atomic publish integrity conflict (no committed run to replay)",
                                                     code="PUBLISH_INTEGRITY_CONFLICT",
                                                     details={"sqlite_error_type": type(raw_exc).__name__})
            exc = raw_exc
            # Cleanup already executed by inner finally. Re-check base bytes AFTER cleanup.
            base_after_files = None
            base_path_verified = False
            if base_path is not None and Path(base_path).is_dir():
                try:
                    base_after_files = _files(base_path)
                    base_path_verified = True
                except OSError:
                    base_after_files = None
            base_unchanged = (base_before_files == base_after_files) if base_before_files is not None else True
            adp_unchanged = True
            if adapter_src is not None and adapter_before_files is not None:
                try:
                    adp_unchanged = adapter_before_files == _files(adapter_src)
                except OSError:
                    adp_unchanged = False
            staging_cleaned = (not run_stage.exists()) and not any(Path(d).exists() for d in created_final_dirs)

            if isinstance(exc, CandidateTransformError):
                err = exc
            else:
                err = CandidateTransformError(str(exc)[:300] or type(exc).__name__,
                                              code="STAGE_EXECUTION_FAILED",
                                              details={"error_type": type(exc).__name__})
            source_after_files = None
            if source_path_for_check is not None and Path(source_path_for_check).is_dir():
                try:
                    source_after_files = _files(source_path_for_check)
                except OSError:
                    source_after_files = None
            source_unchanged = (source_before_files == source_after_files) if source_before_files is not None else True
            fail_body = {
                "schema": CANDIDATE_RECEIPT_SCHEMA,
                "scope": "CANDIDATE_TRANSFORM_RECEIPT",
                "status": "FAILED",
                "run_id": run_id,
                "project_id": pid,
                "request_key": request_key,
                "transform_kind": kind,
                "candidate_digest": candidate_digest,
                "transform_digest": transform_digest,
                "error_code": err.code,
                "message": str(err),
                "reasons": list(err.reasons),
                "failed_stage": stage,
                "details": dict(err.details),
                "thresholds": eff_thresholds,
                "stages": {k: v for k, v in stages.items() if isinstance(v, dict)},
                "base_ref": base_ref_for_receipt or cand_norm.get("parent_ref") or cand_norm.get("source_ref"),
                "base_artifact_digest_before": digest(base_before_files) if base_before_files is not None else None,
                "base_artifact_digest_after": digest(base_after_files) if base_after_files is not None else None,
                "base_path_verified": base_path_verified or base_before_files is None,
                "base_unchanged": bool(base_unchanged),
                "adapter_unchanged": bool(adp_unchanged),
                "source_unchanged": bool(source_unchanged),
                "source_ref": source_ref_for_receipt,
                "source_artifact_digest_before": digest(source_before_files) if source_before_files is not None else None,
                "source_artifact_digest_after": digest(source_after_files) if source_after_files is not None else None,
                "precision_selection": precision_selection,
                "precisions_effective": precisions_effective,
                "base_replaced": False,
                "replaces_base": False,
                "model_revisions_published": 0,
                "published": [],
                "model_revision_refs": [],
                "staging_cleaned": bool(staging_cleaned),
                "adoption_changed": False,
                "adoption": {"status": "UNCHANGED", "auto_adopted": False},
                "mobile_usable": False,
                "quality_qualified": False,
                "runnable": False,
                "training_authorized": False,
                "boundaries": boundaries,
                "created_at": _now_iso(),
            }
            fail_rec = _seal(fail_body, "receipt_digest")
            err.receipt = fail_rec
            err.replayed = False
            try:
                replay_after = self._record_failed_run(
                    pid, run_id, request_key, candidate_digest, transform_digest, fail_rec)
            except sqlite3.IntegrityError:
                try:
                    replay_after = self._check_request_replay(pid, request_key, candidate_digest, transform_digest) if request_key else None
                except CandidateTransformError:
                    raise
                except Exception:
                    replay_after = None
                if replay_after is None:
                    raise err from exc
            except CandidateTransformError as replay_err:
                # A concurrent identical failed run already sealed the outcome.
                raise replay_err from err
            except Exception:
                # Never mask the original typed failure if audit persistence itself fails.
                raise err from exc
            if isinstance(replay_after, CandidateTransformResult):
                return replay_after
            if err is exc:
                raise
            raise err from exc

    def _finish_success_result(self, pid, published_tuple):
        primary_rev, ordered_revs, receipt = published_tuple
        lineage = self.build_lineage(pid, primary_rev)
        return CandidateTransformResult(primary_rev, lineage, tuple(ordered_revs), receipt, replayed=False)

    def _adapter_smoke_only(self, adapter_dir, base_path, ids_list, lic, lic_src, base_rev):
        rep = _inspect_stage(Path(adapter_dir), self.output_root, "ADAPTER", lic, lic_src)
        art = digest(_files(adapter_dir))
        return self._adapter_smoke_metrics(Path(adapter_dir), Path(base_path), ids_list, rep, art), rep

    def _adapter_smoke_metrics(self, adapter_dir, base_path, ids_list, rep, ad_art):
        import torch
        from transformers import AutoModelForCausalLM
        base_model = AutoModelForCausalLM.from_pretrained(
            str(base_path), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float32).cpu().eval()
        base_logits = _forward_logits(base_model, ids_list)
        base_nll, _ = _corpus_nll(base_logits, ids_list)
        try:
            pm1, _ = _load_runtime_model("ADAPTER", "ADAPTER", adapter_dir, base_path, ad_art)
            pm2, _ = _load_runtime_model("ADAPTER", "ADAPTER", adapter_dir, base_path, ad_art)
            y1 = _forward_logits(pm1, ids_list)
            y2 = _forward_logits(pm2, ids_list)
        except Exception as exc:
            raise CandidateParentError("Adapter 无法在父基座上加载或前向", code="ADAPTER_BASE_INCOMPATIBLE",
                                       reasons=["ADAPTER_BASE_INCOMPATIBLE"],
                                       details={"error_type": type(exc).__name__, "message": str(exc)[:200]}) from exc
        reload_max = _max_pair_abs_diff(y1, y2)
        m = _compare_logits(base_logits, y1, base_nll, ids_list, reference_label="BASE_FP32_LOGITS")
        m.update({
            "precision": "ADAPTER", "bits": None, "artifact_digest": ad_art, "manifest_digest": rep["manifest_digest"],
            "file_bytes": sum(x["bytes"] for x in _files(adapter_dir)), "reload_max_abs_error": reload_max,
            "reload_finite": bool(torch.isfinite(torch.cat([t.reshape(-1) for t in y1])).all().item()),
            "reference": "BASE_FP32_LOGITS",
        })
        if not m["finite"] or reload_max > 1e-5:
            raise CandidateTransformError("Adapter 重载或前向校验失败", code="ADAPTER_RELOAD_FAILED", details={"metrics": m})
        return m

    def _dedup_meta_checked(self, meta_row, rev_obj, derivation_digest: str) -> dict:
        if meta_row is None or not meta_row[0]:
            raise CandidateTransformError("dedup matched model_revision but candidate_revision_meta is missing; refusing empty meta",
                                          code="ORPHAN_REVISION_MISSING_META")
        meta = loads(meta_row[0])
        if not isinstance(meta, dict) or not meta or not _seal_ok(meta, "meta_digest"):
            raise CandidateTransformError("stored candidate meta integrity failed", code="META_INTEGRITY")
        if (meta.get("entity_id") != rev_obj["id"] or meta.get("revision") != rev_obj["revision"]
                or not isinstance(meta.get("ref"), dict) or meta["ref"].get("digest") != rev_obj.digest
                or meta.get("lineage_source_digest") != derivation_digest
                or not isinstance(meta.get("lineage_edge"), dict)):
            raise CandidateTransformError("dedup meta does not match revision/derivation identity", code="META_INTEGRITY")
        return meta

    def _publish_batch(self, *, pid, items, prefix_bundle_revs, primary_key, base_rev, run_id,
                       transform_digest, candidate_digest, recipe_digest, eff_thresholds, boundaries,
                       expected_revision, request_key, cand_norm, tr_norm, stages, created_final_dirs,
                       base_before_files, base_path, adapter_before_files, adapter_src,
                       precision_selection=None, source_path_for_check=None, source_before_files=None,
                       source_ref_for_receipt=None):
        ordered_bundle_revs = []
        published_infos = []
        new_row_count = 0
        built_revs: dict[str, ModelRevision] = {}
        built_metas: dict[str, dict] = {}

        with self._write_tx() as db:
            for it in items:
                key = it["key"]
                name = it["model_id_name"]
                akind = it["artifact_kind"]
                prec = it["precision"]
                rep = it["rep"]
                st = it["stage_info"]
                parent_rev_obj = (built_revs[it["parent_key"]] if it["parent_key"] is not None
                                  else it["external_parent_rev"])
                if parent_rev_obj is None:
                    raise CandidateParentError("direct parent revision missing during publish", code="MISSING_PARENT")
                parent_deriv = (deriv_parent_digest(built_metas, it, base_rev))
                derivation_digest = digest({
                    "precision": prec, "artifact_digest": st["artifact_digest"],
                    "parent_derivation": parent_deriv, "transform_digest": transform_digest,
                })
                explicit_eid = it.get("explicit_entity_id")
                entity_id = explicit_eid or f"{ENTITY_PREFIX[prec]}-{digest({'name': name, 'derivation': derivation_digest})[:20]}"
                if not MODEL_ENTITY_ID.fullmatch(entity_id):
                    raise CandidateTransformError("entity_id invalid", code="INVALID_ENTITY_ID")

                # 重名 guard: model_id name cannot belong to a different entity; entity id cannot change name.
                other_ids = db.execute(
                    "SELECT DISTINCT id FROM model_revisions WHERE project_id=? AND model_id=? AND id<>?",
                    (pid, name, entity_id)).fetchall()
                if other_ids:
                    raise CandidateConflictError(
                        f"模型名称 {name!r} 已被项目内其他实体使用 ({other_ids[0][0]})，拒绝重名覆盖",
                        code="DUPLICATE_MODEL_NAME", reasons=["DUPLICATE_MODEL_NAME"])
                existing_name_rows = db.execute(
                    "SELECT DISTINCT model_id FROM model_revisions WHERE project_id=? AND id=?",
                    (pid, entity_id)).fetchall()
                if any(r[0] != name for r in existing_name_rows):
                    raise CandidateConflictError("entity_id already bound to a different model_id name",
                                                 code="ENTITY_NAME_CONFLICT")

                content_key = digest({"derivation": "R6_08B", "content_digest": derivation_digest,
                                      "model_id_name": name})
                dup = db.execute(
                    "SELECT revision, record_json FROM model_revisions WHERE project_id=? AND id=? AND content_key=? "
                    "ORDER BY revision DESC LIMIT 1", (pid, entity_id, content_key)).fetchone()

                if dup is not None:
                    rev_obj = _revision_from_record(loads(dup[1]))
                    self._verify_model_bytes(rev_obj)
                    meta_row = db.execute(
                        "SELECT record_json FROM candidate_revision_meta WHERE project_id=? AND entity_id=? AND revision=?",
                        (pid, rev_obj["id"], rev_obj["revision"])).fetchone()
                    meta = self._dedup_meta_checked(meta_row, rev_obj, derivation_digest)
                    is_new = False
                else:
                    cur_row = db.execute("SELECT revision FROM model_current WHERE project_id=? AND id=?",
                                         (pid, entity_id)).fetchone()
                    current = cur_row[0] if cur_row is not None else 0
                    if it.get("is_primary") and expected_revision is not None and current != expected_revision:
                        raise CandidateConflictError("model current revision does not match expected_revision",
                                                     code="REVISION_CONFLICT")
                    next_rev = current + 1
                    pub_parent = (self.output_root / pid).resolve()
                    final_dir = (pub_parent / f"{entity_id}-r{next_rev}-{rep['manifest_digest'][:12]}").resolve()
                    if not final_dir.is_relative_to(self.output_root) or final_dir == Path(base_path).resolve():
                        raise CandidateTransformError("publish path escapes approved output root", code="PATH_ESCAPE")

                    stage_dir = Path(it["stage_dir"])
                    if final_dir.exists():
                        if _files(final_dir) != _files(stage_dir):
                            raise CandidateConflictError("immutable publish directory exists with different content",
                                                         code="IMMUTABLE_TARGET_CONFLICT")
                    else:
                        final_dir.parent.mkdir(parents=True, exist_ok=True)
                        renamed = False
                        for attempt in range(15):
                            try:
                                os.rename(str(stage_dir), str(final_dir))
                                renamed = True
                                break
                            except PermissionError:
                                time.sleep(min(0.02 * (attempt + 1), 0.2))
                        if not renamed:
                            if stage_dir.exists():
                                _copy_tree_immutable(stage_dir, final_dir)
                            elif not final_dir.is_dir():
                                raise CandidateTransformError("staging directory vanished before publish", code="STAGING_MISSING")
                        created_final_dirs.append(final_dir)

                    if digest(_files(final_dir)) != st["artifact_digest"]:
                        raise CandidateTransformError("published files changed during atomic rename",
                                                      code="POST_MOVE_BYTES_MISMATCH")

                    parent_ref_dict = _ref(parent_rev_obj)
                    producing = {
                        "transform": PRODUCING_LABELS[prec], "transform_digest": transform_digest,
                        "run_id": run_id, "task_id": f"{run_id}-{key.lower()}", "recipe_digest": recipe_digest,
                    }
                    if isinstance(cand_norm.get("metadata"), dict) and cand_norm["metadata"]:
                        # Caller-declared provenance (e.g. the R6 DAG run / winner / selection that
                        # produced the candidate) travels on the published revision so the model
                        # detail can show the real training source, not only the transform run id.
                        producing["source"] = _json_copy(cand_norm["metadata"])
                    lic_val = rep.get("license")
                    lic_src_val = rep.get("license_source")
                    rev_body = {
                        "schema": REVISION_SCHEMA, "record_type": "MODEL_REVISION",
                        "project_id": pid, "kind": "model", "id": entity_id, "revision": next_rev,
                        "model_id": name,
                        "source": {"kind": "local", "locator": str(final_dir), "revision": None},
                        "source_kind": "LOCAL", "commit": None, "source_revision": None, "requested_revision": None,
                        "preview_digest": None, "manifest_digest": rep["manifest_digest"],
                        "license": lic_val, "license_source": lic_src_val, "license_info": rep.get("license_info") or {},
                        "files": rep["files"], "file_count": rep["file_count"], "total_bytes": rep["total_bytes"],
                        "weight_bytes": rep["weight_bytes"], "weight_files": rep["weight_files"],
                        "formats": rep["formats"], "shards": rep["shards"], "shard_count": rep["shard_count"],
                        "expected_shard_count": rep["expected_shard_count"], "missing_shards": [],
                        "index_status": rep.get("index_status") or "NOT_PRESENT",
                        "config_digest": rep.get("config_digest"), "model_type": rep.get("model_type"),
                        "architectures": rep.get("architectures") or [], "header_summary": rep.get("header_summary"),
                        "artifact_kind": akind, "artifact_digest": st["artifact_digest"],
                        "precision": prec, "bits": it["bits"],
                        "selection": {}, "path": str(final_dir), "availability": "LOCAL_BYTES_VERIFIED",
                        "bytes_verified": True, "state": "REGISTERED", "usable": True,
                        "runnable": False, "training_authorized": False, "download_authorized": False,
                        "acquisition_policy": "NEVER",
                        "parent_ref": parent_ref_dict,
                        "base_model_ref": _ref(base_rev),
                        "producing_transform": producing,
                        "candidate_name": cand_norm["name"],
                        "adoption_status": "CANDIDATE_UNADOPTED",
                        "mobile_usable": False, "quality_qualified": False,
                    }
                    rev_digest = digest(rev_body)
                    record = {**rev_body, "digest": rev_digest}
                    rev_obj = ModelRevision(RevisionRef(pid, "model", entity_id, next_rev, rev_digest), record)
                    child_ref = _ref(rev_obj)
                    created_at = _now_iso()
                    db.execute(
                        "INSERT INTO model_revisions(project_id,id,revision,model_id,commit_sha,content_key,digest,record_json,created_at) "
                        "VALUES(?,?,?,?,?,?,?,?,?)",
                        (pid, entity_id, next_rev, name, None, content_key, rev_digest,
                         canonical(record).decode("utf-8"), created_at))
                    if cur_row is None:
                        db.execute("INSERT INTO model_current(project_id,id,revision) VALUES(?,?,?)",
                                   (pid, entity_id, next_rev))
                    else:
                        changed = db.execute(
                            "UPDATE model_current SET revision=? WHERE project_id=? AND id=? AND revision=?",
                            (next_rev, pid, entity_id, current)).rowcount
                        if changed != 1:
                            raise CandidateConflictError("concurrent model current pointer update",
                                                         code="REVISION_CONFLICT")

                    edge = {
                        "child": child_ref, "parent": parent_ref_dict, "transform": PRODUCING_LABELS[prec],
                        "run_id": run_id, "task_id": producing["task_id"], "recipe_digest": recipe_digest,
                    }
                    eval_ev = [_seal({
                        "id": f"ev-{run_id[-12:]}-{key.lower()}", "evaluation_id": f"ev-{run_id[-12:]}-{key.lower()}",
                        "model_ref": child_ref, "evaluation_status": "PARTIAL", "quality_status": "UNEVALUATED",
                        "protocol_digest": transform_digest, "namespace": "ENGINEERING_CPU_SMOKE",
                        "metrics": st, "run_id": run_id,
                        "href": f"/api/v1/projects/{pid}/candidate-models/transform-runs",
                    })]
                    meta_body = {
                        "schema": CANDIDATE_META_SCHEMA, "project_id": pid, "entity_id": entity_id,
                        "revision": next_rev, "ref": child_ref, "model_id_name": name,
                        "parent_ref": parent_ref_dict, "base_ref": _ref(base_rev),
                        "transform": tr_norm["kind"], "producing_transform": PRODUCING_LABELS[prec],
                        "precision": prec, "bits": it["bits"],
                        "artifact_digest": st["artifact_digest"], "manifest_digest": rep["manifest_digest"],
                        "file_bytes": st["file_bytes"],
                        "export_format": EXPORT_FORMATS[prec],
                        "lineage_source_digest": derivation_digest,
                        "lineage_edge": edge,
                        "task_id": producing["task_id"], "run_id": run_id, "recipe_digest": recipe_digest,
                        "transform_digest": transform_digest, "candidate_digest": candidate_digest,
                        "metrics": st, "evaluation_evidence": eval_ev,
                        "parameters_summary": {
                            "transform_kind": tr_norm["kind"], "precision": prec,
                            "merge_scale_multiplier": tr_norm["merge_scale_multiplier"],
                            "max_length": tr_norm["max_length"], "eval_prompts_digest": digest(tr_norm["eval_prompts"]),
                            "precisions_effective": (list(precision_selection.get("effective_precisions") or [])
                                                     if isinstance(precision_selection, dict) else None),
                        },
                        "boundaries": boundaries, "candidate_metadata": cand_norm.get("metadata"),
                    }
                    meta = _seal(meta_body, "meta_digest")
                    db.execute(
                        "INSERT INTO candidate_revision_meta(project_id,entity_id,revision,record_json,meta_digest,created_at) "
                        "VALUES(?,?,?,?,?,?)",
                        (pid, entity_id, next_rev, canonical(meta).decode("utf-8"), meta["meta_digest"], created_at))
                    is_new = True
                    new_row_count += 1

                built_revs[key] = rev_obj
                built_metas[key] = meta
                published_infos.append({
                    "key": key, "ref": _ref(rev_obj), "artifact_kind": akind, "precision": prec,
                    "artifact_digest": st["artifact_digest"], "manifest_digest": rep["manifest_digest"],
                    "file_bytes": st["file_bytes"], "is_new_row": is_new,
                })

            ordered_bundle_revs = list(prefix_bundle_revs) + [built_revs[it["key"]] for it in items]
            primary_rev = built_revs[primary_key] if primary_key in built_revs else prefix_bundle_revs[0]

            base_after_files = _files(base_path) if base_path is not None and Path(base_path).is_dir() else None
            base_unchanged = (base_before_files == base_after_files) if base_before_files is not None else True
            adapter_unchanged = True
            if adapter_src is not None and adapter_before_files is not None:
                adapter_unchanged = adapter_before_files == _files(adapter_src)
            source_after_files = (_files(source_path_for_check)
                                  if source_path_for_check is not None and Path(source_path_for_check).is_dir() else None)
            source_unchanged = (source_before_files == source_after_files) if source_before_files is not None else True
            if not base_unchanged:
                raise CandidateTransformError("基座文件在变换期间发生变化，拒绝提交派生版本", code="BASE_CHANGED_DURING_TRANSFORM")
            if not adapter_unchanged:
                raise CandidateTransformError("Adapter 源文件在变换期间发生变化，拒绝提交派生版本",
                                              code="ADAPTER_SOURCE_CHANGED_DURING_TRANSFORM")
            if not source_unchanged:
                raise CandidateTransformError("QUANTIZE 源模型文件在变换/发布期间发生变化，拒绝提交派生版本",
                                              code="SOURCE_BYTES_CHANGED_DURING_TRANSFORM")

            model_revision_refs = [_ref(r) for r in ordered_bundle_revs]
            prec_eff = (list(precision_selection.get("effective_precisions") or [])
                        if isinstance(precision_selection, dict) else None)
            receipt_body = {
                "schema": CANDIDATE_RECEIPT_SCHEMA, "scope": "CANDIDATE_TRANSFORM_RECEIPT",
                "status": "SUCCEEDED", "run_id": run_id, "project_id": pid, "request_key": request_key,
                "transform_kind": tr_norm["kind"], "candidate_digest": candidate_digest,
                "transform_digest": transform_digest, "thresholds": eff_thresholds,
                "eval_prompts_digest": digest(tr_norm["eval_prompts"]), "eval_prompt_count": len(tr_norm["eval_prompts"]),
                "stages": stages, "published": published_infos,
                "model_revision_refs": model_revision_refs, "primary_ref": _ref(primary_rev),
                "base_ref": _ref(base_rev),
                "base_artifact_digest_before": digest(base_before_files) if base_before_files is not None else None,
                "base_artifact_digest_after": digest(base_after_files) if base_after_files is not None else None,
                "base_unchanged": bool(base_unchanged), "adapter_unchanged": bool(adapter_unchanged),
                "source_ref": source_ref_for_receipt, "source_unchanged": bool(source_unchanged),
                "source_artifact_digest_before": (digest(source_before_files) if source_before_files is not None else None),
                "source_artifact_digest_after": (digest(source_after_files) if source_after_files is not None else None),
                "precision_selection": precision_selection, "precisions_effective": prec_eff,
                "base_replaced": False, "replaces_base": False,
                "model_revisions_published": new_row_count,
                "adoption": {"status": "CANDIDATE_UNADOPTED", "auto_adopted": False, "changed": False},
                "trial": {"transform_reload_verified": True, "user_trial_recorded": False},
                "export": {"exported": False},
                "mobile_usable": False, "quality_qualified": False, "selected_model_qualified": False,
                "runnable": False, "training_authorized": False,
                "boundaries": boundaries, "created_at": _now_iso(),
            }
            receipt = _seal(receipt_body, "receipt_digest")
            db.execute(
                "INSERT INTO candidate_transform_runs(run_id,project_id,request_key,status,candidate_digest,transform_digest,"
                "error_code,record_json,receipt_digest,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (run_id, pid, request_key, "SUCCEEDED", candidate_digest, transform_digest, None,
                 canonical(receipt).decode("utf-8"), receipt["receipt_digest"], _now_iso()))
        return primary_rev, ordered_bundle_revs, receipt

    # -- trials, manual adoption, export -------------------------------------

    def _trials_for(self, project_id, entity_id, revision) -> list[dict]:
        with self.registry._connect() as db:
            rows = db.execute(
                "SELECT record_json FROM candidate_trials WHERE project_id=? AND entity_id=? AND revision=? ORDER BY rowid ASC",
                (project_id, entity_id, revision)).fetchall()
        out = []
        for (raw,) in rows:
            rec = loads(raw)
            if not _seal_ok(rec, "trial_digest"):
                raise CandidateTransformError("stored trial receipt integrity failed", code="META_INTEGRITY")
            out.append(rec)
        return out

    def _exports_for(self, project_id, entity_id, revision) -> list[dict]:
        with self.registry._connect() as db:
            rows = db.execute(
                "SELECT record_json FROM candidate_exports WHERE project_id=? AND entity_id=? AND revision=? ORDER BY rowid ASC",
                (project_id, entity_id, revision)).fetchall()
        out = []
        for (raw,) in rows:
            rec = loads(raw)
            if not _seal_ok(rec, "receipt_digest"):
                raise CandidateTransformError("stored export receipt integrity failed", code="META_INTEGRITY")
            out.append(rec)
        return out

    def trial(self, project_id, model_id, *, revision=None, expected_digest, prompt="hello world",
              mode="in_process", max_length=64, timeout=300) -> dict:
        import numpy as np
        import torch
        self._authorize(project_id)
        if mode not in ("in_process", "new_process"):
            raise CandidateTransformError("trial mode must be in_process or new_process", code="INVALID_TRIAL_MODE")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 512:
            raise CandidateTransformError("prompt must be 1..512 chars", code="INVALID_TRIAL_PROMPT")
        if type(max_length) is not int or not (4 <= max_length <= 512):
            raise CandidateTransformError("max_length must be int in [4,512]", code="INVALID_MAX_LENGTH")
        if isinstance(timeout, bool) or type(timeout) not in (int, float) or not math.isfinite(timeout) or not (1 <= timeout <= 1800):
            raise CandidateTransformError("timeout must be number in [1,1800] seconds", code="INVALID_TIMEOUT")
        if not _is_hex64(expected_digest):
            raise CandidateTransformError("expected_digest (64-hex) is required for trial", code="DIGEST_REQUIRED")
        rev = self._resolve_revision_arg(project_id, model_id, revision=revision, digest_val=expected_digest)
        self._verify_model_bytes(rev)
        metas = self._load_metas(project_id)
        meta = next((m for m in metas if m["entity_id"] == rev["id"] and m["revision"] == rev["revision"]), None)
        kind = rev["artifact_kind"]
        precision = rev.get("precision") or (meta.get("precision") if meta else None)
        artifact_digest = (digest(_files(Path(rev["path"]))))
        base_model_path = None
        if kind == "ADAPTER":
            pref = rev.get("parent_ref") or (meta.get("parent_ref") if meta else None)
            if not isinstance(pref, dict):
                raise CandidateParentError("adapter base parent_ref missing for trial", code="MISSING_PARENT")
            base_rev = self._resolve_ref(project_id, pref, parent=True)
            base_model_path = base_rev["path"]

        threads = torch.get_num_threads()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            ref_model, ref_tok = _load_runtime_model(kind, precision, rev["path"], base_model_path, artifact_digest)
            ids = _encode_prompts(ref_tok, [prompt], max_length)[0]
            y_ref = _forward_logits(ref_model, [ids])[0]
        if not bool(torch.isfinite(y_ref).all().item()):
            raise CandidateTransformError("trial forward produced non-finite logits", code="TRIAL_NONFINITE")

        server_pid = os.getpid()
        if mode == "in_process":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                m2, _ = _load_runtime_model(kind, precision, rev["path"], base_model_path, artifact_digest)
                y2 = _forward_logits(m2, [ids])[0]
            reload_max = float((y_ref - y2).abs().max().item())
            logits_sha = hashlib.sha256(y_ref.contiguous().numpy().tobytes()).hexdigest()
            child_pid = None
            proc_isolated = False
        else:
            child_pid = None
            proc_isolated = True
            with tempfile.TemporaryDirectory(prefix="cand-trial-", dir=str(self.staging_root)) as td:
                tdp = Path(td)
                ref_path = tdp / "ref_logits.npy"
                np.save(str(ref_path), y_ref.contiguous().numpy())
                spec = {
                    "version": "candidate-trial-v1", "kind": kind, "precision": precision,
                    "model_path": str(rev["path"]), "base_model_path": base_model_path,
                    "artifact_digest": artifact_digest, "input_ids": [int(x) for x in ids.reshape(-1).tolist()],
                    "threads": threads, "ref_logits_npy": str(ref_path),
                }
                spec_path = tdp / "spec.json"
                spec_path.write_bytes(canonical(spec))
                pkg_root = str(Path(__file__).resolve().parents[3])
                env = dict(os.environ)
                env.update({
                    "PYTHONPATH": pkg_root, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
                    "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "CUDA_VISIBLE_DEVICES": "",
                })
                try:
                    proc = subprocess.run(
                        [sys.executable, "-P", "-m", "xmodel_ext.models.registry.candidates", "--candidate-trial", str(spec_path)],
                        capture_output=True, text=True, encoding="utf-8", errors="replace",
                        timeout=timeout, check=False, shell=False, env=env, cwd=td)
                except subprocess.TimeoutExpired as exc_to:
                    raise CandidateTransformError(
                        f"new-process trial reload 超时（>{timeout}s），子进程已终止并回收临时目录",
                        code="TRIAL_TIMEOUT", details={"timeout_seconds": float(timeout), "process_isolated": True}) from exc_to
                except OSError as exc_os:
                    raise CandidateTransformError("启动 trial 重载子进程失败",
                                                  code="TRIAL_SUBPROCESS_ERROR",
                                                  details={"error_type": type(exc_os).__name__}) from exc_os
            if proc.returncode != 0:
                lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
                raise CandidateTransformError(
                    "new-process trial reload failed: " + (lines[-1][:200] if lines else str(proc.returncode)),
                    code="TRIAL_CHILD_FAILED")
            payload = None
            for line in reversed((proc.stdout or "").splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    cand = loads(line)
                except Exception:
                    continue
                if isinstance(cand, dict) and "receipt" in cand:
                    payload = cand
                    break
            if not isinstance(payload, dict) or type(payload.get("child_pid")) is not int or payload["child_pid"] == os.getpid():
                raise CandidateTransformError("invalid new-process trial envelope", code="TRIAL_CHILD_PROTOCOL")
            child_pid = payload["child_pid"]
            cp = payload["receipt"]
            if not _seal_ok(cp, "receipt_digest") or cp.get("finite") is not True or cp.get("selected_model_qualified") is not False:
                raise CandidateTransformError("child trial receipt integrity failed", code="TRIAL_CHILD_PROTOCOL")
            reload_max = float(cp["reload_max_abs_error"])
            logits_sha = cp["logits_sha256"]

        if not math.isfinite(reload_max) or reload_max > 1e-4:
            raise CandidateTransformError("重载后再测输出与参照偏差超界", code="TRIAL_RELOAD_MISMATCH",
                                          details={"reload_max_abs_error": reload_max})
        probe = _seal({
            "scope": "ARTIFACT_NATIVE_RELOAD", "format": kind, "precision": precision,
            "artifact_digest": artifact_digest, "manifest_digest": rev.get("manifest_digest"),
            "finite": True, "logits_shape": [int(x) for x in y_ref.shape], "logits_sha256": logits_sha,
            "reload_max_abs_error": reload_max, "selected_model_qualified": False,
            "device": "cpu", "gpu_used": False,
        }, "receipt_digest")
        rec = _seal({
            "trial_id": "trl-" + uuid.uuid4().hex[:24], "model_ref": _ref(rev),
            "mode": mode, "process_isolated": proc_isolated, "server_pid": server_pid,
            "child_pid": child_pid, "exit_code": 0, "receipt": probe,
            "device": "cpu", "gpu_used": False, "adoption_changed": False, "base_replaced": False,
            "selected_model_qualified": False, "prompt_digest": digest(prompt),
        }, "trial_digest")
        with self._write_tx() as db:
            db.execute(
                "INSERT INTO candidate_trials(trial_id,project_id,entity_id,revision,record_json,created_at) VALUES(?,?,?,?,?,?)",
                (rec["trial_id"], project_id, rev["id"], rev["revision"], canonical(rec).decode("utf-8"), _now_iso()))
        self._verify_model_bytes(rev)
        return rec

    def adoption_state(self, project_id, slot="default") -> dict:
        self._authorize(project_id)
        with self.registry._connect() as db:
            cur_row = db.execute(
                "SELECT record_json FROM candidate_adoption_current WHERE project_id=? AND slot=?",
                (project_id, slot)).fetchone()
            hist_rows = db.execute(
                "SELECT record_json, decision_digest FROM candidate_adoption_decisions WHERE project_id=? AND slot=? "
                "ORDER BY adoption_seq ASC", (project_id, slot)).fetchall()
        history = []
        for raw, dg in hist_rows:
            rec = loads(raw)
            if not _seal_ok(rec, "decision_digest") or rec["decision_digest"] != dg:
                raise CandidateTransformError("adoption decision integrity failed", code="META_INTEGRITY")
            history.append(rec)
        current = None
        if cur_row is not None:
            current = loads(cur_row[0])
            if not _seal_ok(current, "decision_digest"):
                raise CandidateTransformError("current adoption integrity failed", code="META_INTEGRITY")
        adopted_ref = current["ref"] if (current and current.get("decision") == "ADOPT") else None
        return {
            "slot": slot, "adoption_seq": current["adoption_seq"] if current else 0,
            "current": current, "adopted_ref": adopted_ref, "history": history, "auto_adopted": False,
        }

    def adopt(self, project_id, model_id, *, revision=None, expected_digest, slot="default", decision="ADOPT",
              confirmed=False, expected_adoption_seq=None, note=None) -> dict:
        self._authorize(project_id)
        if not _is_hex64(expected_digest):
            raise CandidateTransformError("expected_digest (64-hex) is required for adoption", code="DIGEST_REQUIRED")
        if confirmed is not True:
            raise CandidateTransformError("手工采纳/撤回必须显式 confirmed=True", code="CONFIRMATION_REQUIRED")
        if decision not in ("ADOPT", "REJECT", "REVOKE"):
            raise CandidateTransformError("decision must be ADOPT, REJECT or REVOKE", code="INVALID_ADOPTION_DECISION")
        if not isinstance(slot, str) or not (1 <= len(slot) <= 64) or slot != slot.strip() or any(ord(c) < 32 for c in slot):
            raise CandidateTransformError("slot must be 1..64 trimmed chars", code="INVALID_ADOPTION_SLOT")
        if note is not None and (not isinstance(note, str) or len(note) > 500):
            raise CandidateTransformError("note must be string <=500 chars", code="INVALID_NOTE")
        if expected_adoption_seq is not None and (type(expected_adoption_seq) is not int or expected_adoption_seq < 0):
            raise CandidateTransformError("expected_adoption_seq must be int >= 0", code="INVALID_ADOPTION_SEQ")

        viewed_rev = None
        target_rev = None
        if decision != "REVOKE":
            viewed_rev = self._resolve_revision_arg(project_id, model_id, revision=revision, digest_val=expected_digest)
            self._verify_model_bytes(viewed_rev)
            target_rev = viewed_rev
        else:
            if isinstance(model_id, str) and model_id:
                try:
                    viewed_rev = self._resolve_revision_arg(project_id, model_id, revision=None)
                except CandidateTransformError:
                    viewed_rev = None

        with self._write_tx() as db:
            cur_row = db.execute(
                "SELECT adoption_seq, record_json FROM candidate_adoption_current WHERE project_id=? AND slot=?",
                (project_id, slot)).fetchone()
            cur_seq = cur_row[0] if cur_row is not None else 0
            if expected_adoption_seq is not None and expected_adoption_seq != cur_seq:
                raise CandidateConflictError("adoption pointer changed (CAS mismatch)", code="ADOPTION_CONFLICT")
            prev_rec = loads(cur_row[1]) if cur_row is not None else None
            if prev_rec is not None and not _seal_ok(prev_rec, "decision_digest"):
                raise CandidateTransformError("current adoption integrity failed", code="META_INTEGRITY")

            extra_fields = {}
            if decision == "REVOKE":
                if prev_rec is None or prev_rec.get("decision") != "ADOPT" or not isinstance(prev_rec.get("ref"), dict):
                    raise CandidateTransformError("槽位当前无生效中的手工采纳可撤回", code="NO_ACTIVE_ADOPTION_TO_REVOKE")
                target_ref = prev_rec["ref"]
                if expected_digest.lower() != target_ref.get("digest"):
                    raise CandidateConflictError(
                        "REVOKE expected_digest 必须等于当前槽位已采纳版本 digest（拒绝按当前查看版本撤回）",
                        code="REVOKE_TARGET_MISMATCH", reasons=["REVOKE_TARGET_MISMATCH"],
                        details={"current_adopted_digest": target_ref.get("digest"), "expected_digest": expected_digest.lower()})
                target_rev = self._get_revision(project_id, target_ref["id"],
                                                revision=target_ref.get("revision"), digest_val=target_ref.get("digest"))
                self._verify_model_bytes(target_rev)
                extra_fields["revoke_binding"] = "CURRENT_ADOPTED_REF_AND_EXPECTED_DIGEST"
                extra_fields["requested_context_model_id"] = (viewed_rev["id"] if viewed_rev is not None else str(model_id))

            next_seq = cur_seq + 1
            decision_id = "dec-" + uuid.uuid4().hex[:24]
            body = {
                "scope": "MANUAL_ADOPTION_DECISION", "decision_id": decision_id, "project_id": project_id,
                "slot": slot, "adoption_seq": next_seq, "previous_adoption_seq": cur_seq,
                "decision": decision, "ref": _ref(target_rev), "model_id": target_rev["model_id"],
                "artifact_kind": target_rev["artifact_kind"], "precision": target_rev.get("precision"),
                "artifact_digest": target_rev.get("artifact_digest"), "confirmed_by_user": True,
                "expected_digest_verified": True,
                "previous_ref": prev_rec.get("ref") if prev_rec else None,
                "note": note, "export_created": False, "trial_implied": False,
                "base_replaced": False, "replaces_base": False,
                "mobile_usable": False, "mobile_device_tested": False, "quality_qualified": False,
                "deployment_authorized": False, "scientific_adoption": "HUMAN_CHOICE_RECORDED",
                "created_at": _now_iso(),
            }
            body.update(extra_fields)
            rec = _seal(body, "decision_digest")
            db.execute(
                "INSERT INTO candidate_adoption_decisions(decision_id,project_id,slot,adoption_seq,decision,record_json,decision_digest,created_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (decision_id, project_id, slot, next_seq, decision, canonical(rec).decode("utf-8"), rec["decision_digest"], _now_iso()))
            if cur_row is None:
                db.execute(
                    "INSERT INTO candidate_adoption_current(project_id,slot,adoption_seq,decision_id,record_json,updated_at) "
                    "VALUES(?,?,?,?,?,?)",
                    (project_id, slot, next_seq, decision_id, canonical(rec).decode("utf-8"), _now_iso()))
            else:
                changed = db.execute(
                    "UPDATE candidate_adoption_current SET adoption_seq=?, decision_id=?, record_json=?, updated_at=? "
                    "WHERE project_id=? AND slot=? AND adoption_seq=?",
                    (next_seq, decision_id, canonical(rec).decode("utf-8"), _now_iso(), project_id, slot, cur_seq)).rowcount
                if changed != 1:
                    raise CandidateConflictError("concurrent adoption pointer update", code="ADOPTION_CONFLICT")
        return rec

    def export_candidate(self, project_id, model_id, *, revision=None, expected_digest, confirmed=False, format=None) -> dict:
        self._authorize(project_id)
        if not _is_hex64(expected_digest):
            raise CandidateTransformError("expected_digest (64-hex) is required for export", code="DIGEST_REQUIRED")
        if confirmed is not True:
            raise CandidateTransformError("导出必须显式 confirmed=True", code="CONFIRMATION_REQUIRED")
        rev = self._resolve_revision_arg(project_id, model_id, revision=revision, digest_val=expected_digest)
        self._verify_model_bytes(rev)
        src_dir = Path(rev["path"]).resolve()
        if not self._is_allowed_storage_path(src_dir):
            raise CandidateTransformError("导出源路径不在批准存储或候选输出根内，拒绝导出",
                                          code="EXPORT_SOURCE_NOT_APPROVED")
        src_files = _files(src_dir)
        src_artifact = digest(src_files)
        precision = rev.get("precision") or ("ADAPTER" if rev["artifact_kind"] == "ADAPTER"
                                             else "FP16" if rev["artifact_kind"] == "MERGED" else None)
        meta = next((m for m in self._load_metas(project_id)
                     if m["entity_id"] == rev["id"] and m["revision"] == rev["revision"]), None)
        fmt = (meta.get("export_format") if meta else None) or EXPORT_FORMATS.get(precision, "safetensors")
        if format is not None and format != fmt:
            raise CandidateTransformError(f"导出格式须为该版本已验证原生格式 {fmt}，格式转换请使用 transform",
                                          code="EXPORT_FORMAT_UNSUPPORTED")

        exports_root = (self.output_root / project_id / "exports").resolve()
        prior = [e for e in self._exports_for(project_id, rev["id"], rev["revision"])
                 if e.get("format") == fmt and e.get("artifact_digest") == src_artifact]
        for e in prior:
            p = Path(e["export_path"]).resolve()
            if p.is_relative_to(exports_root) and p != exports_root and p.is_dir() and _files(p) == src_files:
                return {**e, "replayed": True}

        export_id = "exp-" + digest({"pid": project_id, "id": rev["id"], "rev": rev["revision"],
                                     "fmt": fmt, "artifact_digest": src_artifact})[:24]
        target_dir = (self.output_root / project_id / "exports" /
                      f"{rev['id']}-r{rev['revision']}-{fmt}-{src_artifact[:12]}").resolve()
        if not target_dir.is_relative_to(self.output_root):
            raise CandidateTransformError("export target escapes output root", code="PATH_ESCAPE")

        primary_file = PRIMARY_WEIGHT_FILE.get(precision)
        names = {f["path"] for f in src_files}
        if primary_file not in names:
            wf = rev.get("weight_files") or []
            primary_file = wf[0] if wf else sorted(names)[0]

        created_now = False
        committed = False
        try:
            created_now = _copy_tree_immutable(src_dir, target_dir)
            body = {
                "scope": "CANDIDATE_EXPORT_RECEIPT", "export_id": export_id, "project_id": project_id,
                "entity_id": rev["id"], "revision": rev["revision"], "model_ref": _ref(rev),
                "export_path": str(target_dir), "path": str(target_dir), "format": fmt,
                "kind": rev["artifact_kind"], "precision": precision,
                "artifact_digest": src_artifact, "artifact_status": "VERIFIED",
                "export_verified": True, "files": src_files,
                "file_bytes": sum(x["bytes"] for x in src_files),
                "primary_file": primary_file,
                "download_href": f"/api/v1/projects/{project_id}/candidate-models/exports/{export_id}/files/{primary_file}",
                "confirmed_by_user": True, "adoption_changed": False, "trial_implied": False,
                "base_replaced": False, "replaces_base": False,
                "mobile_usable": False, "selected_model_qualified": False, "quality_qualified": False,
            }
            rec = _seal(body, "receipt_digest")
            with self._write_tx() as db:
                existing = db.execute("SELECT record_json FROM candidate_exports WHERE export_id=?", (export_id,)).fetchone()
                if existing is not None:
                    prev = loads(existing[0])
                    if prev.get("artifact_digest") != src_artifact:
                        raise CandidateConflictError("export id collision", code="EXPORT_TARGET_CONFLICT")
                    rec = prev
                else:
                    db.execute(
                        "INSERT INTO candidate_exports(export_id,project_id,entity_id,revision,record_json,created_at) VALUES(?,?,?,?,?,?)",
                        (export_id, project_id, rev["id"], rev["revision"], canonical(rec).decode("utf-8"), _now_iso()))
            committed = True
            return {**rec, "replayed": False}
        finally:
            if not committed and created_now and target_dir.is_dir():
                shutil.rmtree(target_dir, ignore_errors=True)

    def _download_export(self, project_id, export_id, file_name) -> Path:
        self._authorize(project_id)
        with self.registry._connect() as db:
            row = db.execute("SELECT record_json FROM candidate_exports WHERE project_id=? AND export_id=?",
                             (project_id, export_id)).fetchone()
        if row is None:
            raise CandidateTransformError("export not found", code="EXPORT_NOT_FOUND")
        ex = loads(row[0])
        if not _seal_ok(ex, "receipt_digest"):
            raise CandidateTransformError("export record integrity failed", code="META_INTEGRITY")
        exports_root = (self.output_root / project_id / "exports").resolve()
        src = Path(ex["export_path"]).resolve()
        if not src.is_relative_to(exports_root) or src == exports_root:
            raise CandidateTransformError("export path outside controlled export root", code="EXPORT_PATH_NOT_APPROVED")
        if not src.is_dir() or _files(src) != ex["files"]:
            raise CandidateTransformError("export bytes missing or changed since export", code="EXPORT_BYTES_CHANGED")
        names = {f["path"] for f in ex["files"]}
        if not isinstance(file_name, str) or file_name not in names:
            raise CandidateTransformError("requested file is not in verified export manifest", code="EXPORT_FILE_NOT_ALLOWED")
        parts = PurePosixPath(file_name).parts
        if any(p in ("", ".", "..") for p in parts) or "\\" in file_name:
            raise CandidateTransformError("unsafe relative file path", code="EXPORT_FILE_NOT_ALLOWED")
        target = (src / Path(*parts)).resolve()
        if not target.is_relative_to(src) or not target.is_file():
            raise CandidateTransformError("export file not available", code="EXPORT_FILE_NOT_ALLOWED")
        return target

    def list_transform_runs(self, project_id, *, limit=100) -> list[dict]:
        self._authorize(project_id)
        if type(limit) is not int or not (1 <= limit <= 1000):
            raise CandidateTransformError("limit must be int in [1,1000]", code="INVALID_LIMIT")
        with self.registry._connect() as db:
            rows = db.execute(
                "SELECT run_id,project_id,request_key,status,candidate_digest,transform_digest,error_code,record_json,created_at "
                "FROM candidate_transform_runs WHERE project_id=? ORDER BY rowid DESC LIMIT ?",
                (project_id, limit)).fetchall()
        out = []
        for run_id, pid, rk, status, cdg, tdg, ecode, raw, created in rows:
            rec = loads(raw)
            if not _seal_ok(rec, "receipt_digest") or rec["receipt_digest"] != rec.get("receipt_digest"):
                raise CandidateTransformError("transform run receipt integrity failed", code="META_INTEGRITY")
            out.append({
                "run_id": run_id, "project_id": pid, "request_key": rk, "status": status,
                "candidate_digest": cdg, "transform_digest": tdg, "error_code": ecode,
                "receipt": rec, "receipt_digest": rec["receipt_digest"], "created_at": created,
            })
        return out


# ---------------------------------------------------------------------------
# Helpers for batch publication and new-process trial child.
# ---------------------------------------------------------------------------

def torch_dtype_float32():
    import torch
    return torch.float32


def deriv_parent_digest(built_metas: dict, item: dict, base_rev) -> str:
    pk = item.get("parent_key")
    if pk is not None and pk in built_metas:
        return built_metas[pk]["lineage_source_digest"]
    ext = item.get("external_parent_rev")
    if ext is not None:
        return ext.digest
    return base_rev.digest


def prec_set_ordered_first(prec_set):
    for p in ("Q8", "Q4", "FP16"):
        if p in prec_set:
            return p
    raise ValueError("empty precision set")


def _candidate_trial_child(argv: list[str]) -> int:
    import torch
    import numpy as np
    if len(argv) != 2 or argv[0] != "--candidate-trial":
        return 64
    p = Path(argv[1])
    if not p.is_absolute() or not p.is_file() or p.is_symlink():
        return 64
    try:
        spec = loads(p.read_bytes().decode("utf-8"))
        expected = {"version", "kind", "precision", "model_path", "base_model_path", "artifact_digest",
                    "input_ids", "threads", "ref_logits_npy"}
        if not isinstance(spec, dict) or set(spec) != expected or spec["version"] != "candidate-trial-v1":
            return 64
        threads = max(1, min(64, int(spec["threads"])))
        torch.set_num_threads(threads)
        ref_arr = np.load(spec["ref_logits_npy"], allow_pickle=False)
        ids = torch.tensor([spec["input_ids"]], dtype=torch.long, device="cpu")
        if ids.shape[-1] != ref_arr.shape[1]:
            return 65
        model, _ = _load_runtime_model(spec["kind"], spec["precision"], spec["model_path"],
                                       spec["base_model_path"], spec["artifact_digest"])
        logits = _forward_logits(model, [ids])[0]
        arr = logits.contiguous().numpy()
        if not np.isfinite(arr).all() or arr.shape != ref_arr.shape:
            return 66
        max_err = float(np.max(np.abs(arr - ref_arr)))
        mean_err = float(np.mean(np.abs(arr - ref_arr)))
        probe = _seal({
            "scope": "ARTIFACT_NATIVE_RELOAD", "format": spec["kind"], "precision": spec["precision"],
            "artifact_digest": spec["artifact_digest"], "finite": True, "logits_shape": [int(x) for x in logits.shape],
            "logits_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "reload_max_abs_error": max_err, "mean_abs_error": mean_err,
            "selected_model_qualified": False, "device": "cpu", "gpu_used": False,
        }, "receipt_digest")
        sys.stdout.write(json.dumps({"child_pid": os.getpid(), "receipt": probe}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    except Exception as exc:
        sys.stderr.write(type(exc).__name__ + ": " + str(exc)[:300] + "\n")
        return 1


def create_candidate_router(service: CandidateModelService, *, authorize_project: Callable | None = None,
                            prefix="/api/v1/projects"):
    """Build a mountable FastAPI router without touching api/__init__.py or service.py.

    Coordinator mount snippet:
        app.include_router(create_candidate_router(candidate_service, authorize_project=lambda pid: ...bool...))
    ``authorize_project`` is REQUIRED (fail-closed); None is rejected at startup.
    """
    from fastapi import APIRouter, Body, HTTPException, Query
    from fastapi.responses import FileResponse

    if not callable(authorize_project):
        raise CandidateTransformError("create_candidate_router requires a callable authorize_project (fail-closed)",
                                      code="PROJECT_AUTHORIZER_REQUIRED")
    router = APIRouter()
    base = prefix.rstrip("/") + "/{project_id}/candidate-models"

    def _guard(project_id):
        try:
            _check_project_id(project_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail={"code": "INVALID_PROJECT_ID", "message": str(exc)}) from exc
        try:
            ok = authorize_project(project_id)
        except Exception as exc:
            raise HTTPException(status_code=404, detail={"code": "PROJECT_FORBIDDEN", "message": "unknown project"}) from exc
        if not ok:
            raise HTTPException(status_code=404, detail={"code": "PROJECT_FORBIDDEN", "message": "unknown project"})
        service._authorize(project_id)

    def _run(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except CandidateTransformError as exc:
            if exc.code in ("DUPLICATE_MODEL_NAME", "ENTITY_NAME_CONFLICT", "REQUEST_KEY_CONFLICT",
                            "REVISION_CONFLICT", "ADOPTION_CONFLICT", "EXPORT_TARGET_CONFLICT",
                            "IMMUTABLE_TARGET_CONFLICT", "EXPORT_BYTES_CHANGED", "TRANSFORM_RUN_CONFLICT",
                            "PUBLISH_INTEGRITY_CONFLICT", "REVOKE_TARGET_MISMATCH", "META_INTEGRITY",
                            "ORPHAN_REVISION_MISSING_META"):
                status = 409
            elif exc.code == "TRIAL_TIMEOUT":
                status = 504
            elif exc.code in ("MODEL_REVISION_NOT_FOUND", "EXPORT_NOT_FOUND", "EXPORT_FILE_NOT_ALLOWED", "PROJECT_FORBIDDEN", "EXPORT_PATH_NOT_APPROVED"):
                status = 404
            else:
                status = 400
            raise HTTPException(status_code=status, detail={
                "code": exc.code, "message": str(exc), "reasons": exc.reasons,
                "details": exc.details, "receipt": exc.receipt, "replayed": exc.replayed,
            }) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": str(exc)}) from exc
        except ContractError as exc:
            raise HTTPException(status_code=400, detail={"code": "CONTRACT_ERROR", "message": str(exc)}) from exc
        except sqlite3.Error as exc:
            raise HTTPException(status_code=409, detail={"code": "STORAGE_CONFLICT", "message": "storage conflict",
                                                        "error_type": type(exc).__name__}) from exc

    def _check_body(body, allowed, required=()):
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail={"code": "INVALID_BODY", "message": "JSON object required"})
        extra = set(body) - set(allowed)
        if extra:
            raise HTTPException(status_code=400, detail={"code": "UNSUPPORTED_REQUEST_FIELD",
                                                        "message": "unsupported fields: " + ", ".join(sorted(extra))})
        missing = [k for k in required if k not in body]
        if missing:
            raise HTTPException(status_code=400, detail={"code": "MISSING_REQUEST_FIELD",
                                                        "message": "missing fields: " + ", ".join(missing)})

    @router.post(base + "/transform")
    def post_transform(project_id: str, body: dict = Body(...)):
        _guard(project_id)
        _check_body(body, {"candidate", "transform", "project_id", "expected_revision", "request_key"},
                    required=("candidate", "transform"))
        if body.get("project_id") is not None and body["project_id"] != project_id:
            raise HTTPException(status_code=400, detail={"code": "CROSS_PROJECT_CANDIDATE", "message": "body project_id differs from path"})
        return _run(service.execute, body["candidate"], body["transform"],
                    project_id=project_id, expected_revision=body.get("expected_revision"),
                    request_key=body.get("request_key")).to_dict()

    @router.post(base + "/preflight")
    def post_preflight(project_id: str, body: dict = Body(...)):
        _guard(project_id)
        _check_body(body, {"candidate", "transform", "project_id"}, required=("candidate", "transform"))
        if body.get("project_id") is not None and body["project_id"] != project_id:
            raise HTTPException(status_code=400, detail={"code": "CROSS_PROJECT_CANDIDATE", "message": "body project_id differs from path"})
        return _run(service.preflight_transform, project_id, body["candidate"], body["transform"])

    @router.get(base + "/transform-runs")
    def get_transform_runs(project_id: str, limit: int = Query(50, ge=1, le=500)):
        _guard(project_id)
        return _run(lambda: {"items": service.list_transform_runs(project_id, limit=limit)})

    @router.get(base + "/exports/{export_id}/files/{file_name:path}")
    def get_export_file(project_id: str, export_id: str, file_name: str):
        _guard(project_id)
        target = _run(service._download_export, project_id, export_id, file_name)
        return FileResponse(str(target), filename=target.name)

    @router.get(base)
    def get_overview(project_id: str, slot: str = "default"):
        _guard(project_id)
        return _run(service.overview, project_id, slot=slot)

    @router.get(base + "/{model_id}")
    def get_detail(project_id: str, model_id: str, revision: int | None = None,
                   digest: str | None = None, slot: str = "default"):
        _guard(project_id)
        return _run(service.detail, project_id, model_id, revision=revision, digest=digest, slot=slot)

    @router.post(base + "/{model_id}/trial")
    def post_trial(project_id: str, model_id: str, body: dict = Body(...)):
        _guard(project_id)
        _check_body(body, {"revision", "expected_digest", "prompt", "mode", "max_length"}, required=("expected_digest",))
        return _run(service.trial, project_id, model_id,
                    revision=body.get("revision"), expected_digest=body.get("expected_digest"),
                    prompt=body.get("prompt") or "hello world", mode=body.get("mode") or "in_process",
                    max_length=body.get("max_length") or 64)

    @router.post(base + "/{model_id}/adopt")
    def post_adopt(project_id: str, model_id: str, body: dict = Body(...)):
        _guard(project_id)
        _check_body(body, {"revision", "expected_digest", "slot", "decision", "confirmed",
                           "expected_adoption_seq", "note"}, required=("expected_digest",))
        return _run(service.adopt, project_id, model_id,
                    revision=body.get("revision"), expected_digest=body.get("expected_digest"),
                    slot=body.get("slot") or "default", decision=body.get("decision") or "ADOPT",
                    confirmed=body.get("confirmed", False),
                    expected_adoption_seq=body.get("expected_adoption_seq"), note=body.get("note"))

    @router.post(base + "/{model_id}/export")
    def post_export(project_id: str, model_id: str, body: dict = Body(...)):
        _guard(project_id)
        _check_body(body, {"revision", "expected_digest", "confirmed", "format"}, required=("expected_digest",))
        return _run(service.export_candidate, project_id, model_id,
                    revision=body.get("revision"), expected_digest=body.get("expected_digest"),
                    confirmed=body.get("confirmed", False), format=body.get("format"))

    return router


if __name__ == "__main__":
    raise SystemExit(_candidate_trial_child(sys.argv[1:]))
