"""R6 03D internal generation studio: dataset Chat draft -> GenerationTemplate -> candidate version.

Candidate-only and offline-first. Planning and template compilation never call a teacher.
Runtime execution reuses ``TeacherSpec`` / ``TeacherProvider`` / ``invoke_provider`` /
``normalize_result``, keeps a ``deepseek-flash`` default descriptor with ``allow_remote``
pinned False on the stored template, and accepts local ``ModelRef`` adapters (including
``TransformersAdapter``) through ``OfflineTeacherAdapter`` or the provider protocol directly.

Durability and concurrency invariants:
- Every public run read/operation is scoped by ``project_id`` (method argument or constructor
  binding). Cross-project ``run_id`` or shared ``run_key`` never leaks or mutates another project.
- Runs use transactional lease + ``owner`` + monotonically increasing ``lease_generation``
  fencing. Batch attempt ``seq`` is allocated atomically inside the same ``BEGIN IMMEDIATE``
  write transaction that inserts the append-only attempt row. Stale owners fail fencing before
  batch writes or finalization and can never overwrite a newer owner's result.
- Terminal ``state`` and full ``result_json`` commit atomically in one transaction. Mid-run
  ``status`` returns live RUNNING state, never a stale prior terminal ``result_json``.
- Cancellation is durable (``cancel_requested``) and arbitrated with completion under the
  studio ``BEGIN IMMEDIATE`` write transaction: cancel committed first -> CANCELLED and no new
  candidate version published; completion committed first -> later cancel conflicts.
- Only COMPLETE runs publish complete candidate versions to ``DatasetRegistry``; partial FAILED
  and CANCELLED runs never enter the registry as ordinary candidates.

Orchestration honesty: ``to_template_revision()`` is a standard 05A ``TemplateRevision`` using
only standard DF11 capabilities and port types so plain ``compile_template(tr)`` and 05C plan
compilation work. Studio execution itself runs its explicit ``studio_batch_state_machine``
(``execution_plan_digest`` over the runtime batch/review manifest); ``orchestration`` on results
declares the mapping and explicitly states ``executes_05a_dag_nodes=False``.
"""
from __future__ import annotations

from contextlib import contextmanager
from collections import Counter
from dataclasses import asdict, dataclass, fields as dc_fields
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
import re
import sqlite3
import threading
import time
import unicodedata
import uuid

from ...contracts import (
    ContractError,
    DIRECTIONS,
    ModelRef,
    ProviderModelRef,
    canonical,
    digest,
    loads,
    require,
)
from ...contracts.data_factory import TypedDatasetRef
from ...contracts.identity import namespace as check_namespace, record_identity, sha256
from ...contracts.studio import RevisionRef
from ...contracts.template_graph import TemplateRevision, compile_template, sanitize_template
from ...teacher import (
    TeacherSpec,
    TeacherTaskRequest,
    invoke_provider,
    normalize_result,
    validate_binding,
)
from ...workflow.state import StateConflict
from . import GenerationRequest
from .deepseek import MODELS as DEEPSEEK_MODELS, VERSION as DEEPSEEK_VERSION, DeepSeekAdapter
from ..processing import FIELDS, INPUTS, TextAsset, import_rows, derive
from ..processing.multilingual import check_pair_quality
from ..typed_quality import screen

VERSION = "generation-studio-v2"
TEMPLATE_SCHEMA = "xmodel.r6.generation-template.v1"
ALLOWED_CHAT_INTENTS = frozenset({"data", "generation"})
DATA_KINDS = ("translation", "instruction", "response")
BATCH_FIELDS = {
    "translation": ("source", "target"),
    "instruction": ("instruction", "input", "output"),
    "response": ("prompt", "response"),
}
MAX_TOTAL_COUNT = 80
MAX_BATCH_SIZE = 8
MAX_PILOT_COUNT = 16
MAX_BATCH_ATTEMPTS = 8
MAX_ITEMS_PER_RESPONSE = 64
DEFAULT_LEASE_TTL = 300.0

PROJECT_RE = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
SCENARIO_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
CODE_RE = re.compile(r"[A-Za-z0-9_:-]{1,80}\Z")

FORBIDDEN_PROPOSAL_KEYS = frozenset({
    "execute", "autostart", "training_authorized", "runnable", "run_id", "command", "shell",
    "script", "training_admitted", "auto_promote", "auto_adopt", "auto_replace", "autopromote",
})
SECRET_KEYS = frozenset({
    "api_key", "apikey", "password", "passwd", "secret", "access_token", "refresh_token",
    "auth_token", "private_key", "credentials", "credential", "authorization", "cookie",
})
CHAT_BODY_KEYS = (
    "project_id", "session_id", "revision", "parent_digest", "intent", "proposal", "refs",
    "state", "source",
)
CHAT_ROW_KEYS = frozenset((*CHAT_BODY_KEYS, "digest"))
REVISION_REF_KEYS = frozenset({"project_id", "kind", "id", "revision", "digest"})

STAGE_MAPPING = {
    "generate_root": "pilot_gate_and_root_plan",
    "generate": "scenario_batch_generation",
    "screen": "cohort_review_screen",
    "compose": "dedup_and_targeted_repair_merge",
    "publish": "candidate_version_gate",
}
RUNTIME_STAGES = ("pilot_gate", "production_batches", "global_review_dedup", "candidate_publish_gate")

_DECLARATIVE_CHAIN = (
    ("generate_root", "data.factory_generate_root", "pilot_gate_and_root_plan"),
    ("generate", "data.factory_generate", "scenario_batch_generation"),
    ("screen", "data.factory_screen", "cohort_review_screen"),
    ("compose", "data.factory_compose", "dedup_and_targeted_repair_merge"),
    ("publish", "data.factory_publish", "candidate_version_gate"),
)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    return loads(canonical(value).decode("utf-8"))


def _json_str(value):
    return canonical(value).decode("utf-8")


def _is_hex64(value):
    return isinstance(value, str) and HEX64_RE.fullmatch(value) is not None


def _text(value, limit, label, *, empty=False):
    require(isinstance(value, str) and len(value) <= limit and (empty or bool(value.strip())),
            "invalid " + label)
    return value.strip() if not empty else value


def _norm(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _reject_keys(value, forbidden, label):
    if type(value) is dict:
        for k, v in value.items():
            if isinstance(k, str) and k.lower() in forbidden:
                raise ContractError(f"{label} forbidden key: {k}")
            _reject_keys(v, forbidden, label)
    elif type(value) in (list, tuple):
        for item in value:
            _reject_keys(item, forbidden, label)


def _reject_secrets(value, label="template"):
    _reject_keys(value, SECRET_KEYS, label)


def _safe_code(value):
    text = re.sub(r"[^A-Za-z0-9_:-]", "_", str(value))[:80]
    return text if text and CODE_RE.fullmatch(text) else "CODE"


def _safe_error_text(value):
    text = str(value or "")
    if text.splitlines():
        text = text.splitlines()[0]
    text = "".join(c for c in text if unicodedata.category(c) != "Cc")
    text = re.sub(r"sk-[A-Za-z0-9_-]{6,}", "[redacted]", text)
    text = re.sub(r"(Bearer\s+)[^\s]+", r"\1[redacted]", text, flags=re.I)
    return text[:300]


def _safe_json_record(value, limit=65536):
    try:
        data = _json(value)
        _reject_secrets(data, "review verdict")
        raw = canonical(data)
        if len(raw) <= limit:
            return data
        return {"digest": digest(data), "truncated": True}
    except Exception:
        return {"unserializable_type": type(value).__name__}


def _sanitize_id(raw, fallback="genTemplate"):
    text = re.sub(r"[^A-Za-z0-9_-]", "_", str(raw or "")).strip("_")
    text = re.sub(r"_+", "_", text)
    if not text or not text[0].isalpha():
        text = "g_" + text
    text = text[:64]
    return text if ID_RE.fullmatch(text) else fallback


def _input_key(kind, direction, row):
    return digest({"kind": kind, "direction": direction if kind == "translation" else None,
                   "input": [_norm(row[k]) for k in INPUTS[kind]]})


def _answer_key(kind, row):
    ans_fields = [k for k in FIELDS[kind] if k not in INPUTS[kind] and k != "direction"]
    return digest([_norm(row[k]) for k in ans_fields])


def _model_ref_from_dict(value):
    require(type(value) is dict and {"model_id", "content_digest", "tokenizer_digest", "role"} <= set(value),
            "invalid ModelRef dict")
    return ModelRef(value["model_id"], value["content_digest"], value["tokenizer_digest"], value["role"])


def _validate_refs(refs, project_id):
    require(type(refs) is list and len(refs) <= 32, "refs must be a bounded list")
    out = []
    for raw in refs:
        require(type(raw) is dict and set(raw) == REVISION_REF_KEYS, "ref must have exact 5 reference keys")
        ref = RevisionRef(**raw)
        require(ref.project_id == project_id, "cross-project reference")
        out.append(_json(raw))
    return out


# ---------------------------------------------------------------------------
# Teacher configuration and offline adapter
# ---------------------------------------------------------------------------

def deepseek_teacher_config(model="deepseek-flash", *, max_new_tokens=1024, timeout_seconds=60,
                            expected_fingerprint=None, route_digest=None, teacher_subject=None):
    require(model in DEEPSEEK_MODELS, "unsupported DeepSeek teacher model")
    require(type(max_new_tokens) is int and 1 <= max_new_tokens <= 4096, "invalid max_new_tokens")
    require(type(timeout_seconds) is int and 1 <= timeout_seconds <= 180, "invalid timeout_seconds")
    require(expected_fingerprint is None or isinstance(expected_fingerprint, str) and bool(expected_fingerprint),
            "invalid expected_fingerprint")
    if route_digest is not None:
        sha256(route_digest)
    if teacher_subject is not None:
        sha256(teacher_subject)
    return {
        "kind": "hosted", "provider": "deepseek", "model": model,
        "deployment_label": DEEPSEEK_MODELS[model], "expected_fingerprint": expected_fingerprint,
        "max_new_tokens": max_new_tokens, "timeout_seconds": timeout_seconds,
        "temperature": 0, "thinking": "disabled", "allow_remote": False,
        "bound": teacher_subject is not None or route_digest is not None,
        "route_digest": route_digest, "teacher_subject": teacher_subject,
    }


def data_factory_config_value_contract(value=None, *, project=None, namespace=None,
                                       teacher_subject=None, settings=None):
    """Canonical JSON value contract for a ``DataFactoryConfig`` typed port (4 fields).

    Returns ``dataclasses.asdict(DataFactoryConfig(...))`` validated by the real
    ``DataFactoryConfig`` contract (including its exact 14-key canonical settings rule).
    Never relaxes factory settings validation.
    """
    from ...contracts.data_factory import DataFactoryConfig
    from dataclasses import asdict as dc_asdict
    if isinstance(value, DataFactoryConfig):
        return dc_asdict(value)
    if value is not None:
        require(type(value) is dict and set(value) == {"project", "namespace", "teacher_subject", "settings_json"},
                "DataFactoryConfig value must have exact 4 fields")
        obj = DataFactoryConfig(**value)
        return dc_asdict(obj)
    require(settings is not None and type(settings) is dict, "settings dict required")
    obj = DataFactoryConfig(project, namespace, teacher_subject, _json_str(settings))
    return dc_asdict(obj)


def offline_teacher_config(identity, *, max_new_tokens=1024, route_digest=None, bound=True):
    require(isinstance(identity, ModelRef) and identity.role == "teacher", "offline teacher ModelRef required")
    require(type(max_new_tokens) is int and 1 <= max_new_tokens <= 4096, "invalid max_new_tokens")
    if route_digest is not None:
        sha256(route_digest)
    return {
        "kind": "offline", "provider": "local", "model": identity.model_id, "deployment_label": None,
        "expected_fingerprint": None, "identity": asdict(identity),
        "max_new_tokens": max_new_tokens, "timeout_seconds": 0,
        "temperature": 0, "thinking": "disabled", "allow_remote": False,
        "bound": bool(bound), "route_digest": route_digest, "teacher_subject": None,
    }


def teacher_spec_for(provider, adapter_version=None):
    if isinstance(provider, TeacherSpec):
        return provider
    require(provider is not None and hasattr(provider, "identity") and hasattr(provider, "route_digest")
            and callable(getattr(provider, "generate", None))
            and callable(getattr(provider, "effective_request_digest", None)),
            "teacher provider does not satisfy TeacherProvider protocol")
    version = adapter_version or (DEEPSEEK_VERSION if isinstance(provider, DeepSeekAdapter) else VERSION)
    return TeacherSpec(provider.identity, provider.route_digest, version,
                       ("structured_generation", "text_generation"))


def _normalize_teacher_config(value):
    if value is None:
        return deepseek_teacher_config()
    if isinstance(value, TeacherSpec):
        if isinstance(value.identity, ProviderModelRef):
            if value.identity.provider == "deepseek" and value.identity.model_id in DEEPSEEK_MODELS:
                cfg = deepseek_teacher_config(value.identity.model_id, route_digest=value.route_digest)
                cfg["expected_fingerprint"] = value.identity.expected_fingerprint
            else:
                cfg = {
                    "kind": "hosted", "provider": value.identity.provider, "model": value.identity.model_id,
                    "deployment_label": value.identity.deployment_label,
                    "expected_fingerprint": value.identity.expected_fingerprint,
                    "max_new_tokens": 1024, "timeout_seconds": 60, "temperature": 0, "thinking": "disabled",
                    "allow_remote": False, "bound": True, "route_digest": value.route_digest,
                    "teacher_subject": value.subject,
                }
        else:
            cfg = offline_teacher_config(value.identity, route_digest=value.route_digest)
        cfg["bound"] = True
        cfg["teacher_subject"] = value.subject
        return cfg
    if not isinstance(value, dict) and hasattr(value, "identity") and hasattr(value, "route_digest"):
        cfg = _normalize_teacher_config(teacher_spec_for(value))
        if isinstance(value, DeepSeekAdapter):
            cfg["timeout_seconds"] = value.transport_timeout_seconds
        return cfg
    if isinstance(value, str):
        return deepseek_teacher_config(value)
    require(type(value) is dict, "teacher config must be a dict, TeacherSpec or adapter")
    _reject_secrets(value, "teacher config")
    raw = dict(value)
    kind = raw.get("kind")
    provider_name = raw.get("provider")
    if kind is None:
        kind = "offline" if provider_name in ("local", "offline") else "hosted"
    if kind == "offline":
        identity = raw.get("identity")
        if isinstance(identity, dict):
            identity = _model_ref_from_dict(identity)
        max_new = raw.get("max_new_tokens", 1024)
        teacher_subject = raw.get("teacher_subject")
        if teacher_subject is not None:
            sha256(teacher_subject)
        if identity is not None:
            require(isinstance(identity, ModelRef), "offline teacher identity required")
            cfg = offline_teacher_config(identity, max_new_tokens=max_new,
                                         route_digest=raw.get("route_digest"),
                                         bound=raw.get("bound", True))
            cfg["teacher_subject"] = teacher_subject
        else:
            model_name = raw.get("model")
            require(isinstance(model_name, str) and bool(model_name.strip()), "offline teacher model required")
            require(type(max_new) is int and 1 <= max_new <= 4096, "invalid max_new_tokens")
            cfg = {"kind": "offline", "provider": "local", "model": model_name, "deployment_label": None,
                   "expected_fingerprint": None, "identity": None, "max_new_tokens": max_new,
                   "timeout_seconds": 0, "temperature": 0, "thinking": "disabled", "allow_remote": False,
                   "bound": raw.get("bound", False), "route_digest": raw.get("route_digest"),
                   "teacher_subject": teacher_subject}
        if cfg["route_digest"] is not None:
            sha256(cfg["route_digest"])
        return _json(cfg)
    model = raw.get("model", "deepseek-flash")
    provider_name = raw.get("provider", "deepseek")
    if provider_name == "deepseek":
        cfg = deepseek_teacher_config(model, max_new_tokens=raw.get("max_new_tokens", 1024),
                                      timeout_seconds=raw.get("timeout_seconds", 60),
                                      expected_fingerprint=raw.get("expected_fingerprint"),
                                      route_digest=raw.get("route_digest"),
                                      teacher_subject=raw.get("teacher_subject"))
        cfg["bound"] = raw.get("bound", True if cfg["teacher_subject"] else cfg["bound"])
        return _json(cfg)
    require(isinstance(provider_name, str) and bool(provider_name.strip()), "teacher provider required")
    cfg = deepseek_teacher_config("deepseek-flash", max_new_tokens=raw.get("max_new_tokens", 1024),
                                  route_digest=raw.get("route_digest"),
                                  teacher_subject=raw.get("teacher_subject"))
    cfg.update({"provider": provider_name, "model": model, "deployment_label": raw.get("deployment_label"),
                "expected_fingerprint": raw.get("expected_fingerprint"), "bound": raw.get("bound", False)})
    return _json(cfg)


class OfflineTeacherAdapter:
    """Local/offline teacher adapter satisfying ``TeacherProvider`` (ModelRef identity for callables)."""

    def __init__(self, infer=None, *, identity=None, route_digest=None, provider=None, adapter_version=None):
        if provider is not None:
            require(hasattr(provider, "generate") and hasattr(provider, "identity")
                    and hasattr(provider, "route_digest")
                    and callable(getattr(provider, "effective_request_digest", None)),
                    "delegated provider must satisfy TeacherProvider")
            self._provider = provider
            self._infer = None
            self.identity = provider.identity
            self.route_digest = provider.route_digest
            self.adapter_version = adapter_version or getattr(provider, "adapter_version", VERSION)
        else:
            require(callable(infer), "offline infer callable or provider required")
            require(isinstance(identity, ModelRef) and identity.role == "teacher", "offline ModelRef teacher required")
            self._provider = None
            self._infer = infer
            self.identity = identity
            self.route_digest = route_digest or digest(
                {"adapter": VERSION, "offline": True, "model": record_identity(identity)})
            sha256(self.route_digest)
            self.adapter_version = adapter_version or VERSION

    @property
    def transport_timeout_seconds(self):
        value = getattr(self._provider, "transport_timeout_seconds", 60) if self._provider is not None else 60
        return value if type(value) is int and value > 0 else 60

    def effective_request_digest(self, request):
        if self._provider is not None:
            return self._provider.effective_request_digest(request)
        require(isinstance(request, GenerationRequest) and request.model == self.identity
                and request.route_digest == self.route_digest, "offline generation route/model mismatch")
        return request.identity

    def generate(self, request):
        expected = self.effective_request_digest(request)
        if self._provider is not None:
            return self._provider.generate(request)
        base = {"id": request.row_id, "request_digest": expected, "status": "FAILED", "text": "",
                "generated_tokens": None, "peak_vram_bytes": None}
        try:
            out = self._infer(request)
        except (RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
            return {**base, "error": "OFFLINE_INFER_ERROR", "error_detail": _safe_error_text(exc)}
        if isinstance(out, str):
            return {**base, "status": "COMPLETE" if out.strip() else "FAILED", "text": out}
        if isinstance(out, (list, tuple)):
            return {**base, "status": "COMPLETE", "text": _json_str(list(out))}
        if isinstance(out, dict):
            text = out.get("text", "")
            status = out.get("status", "COMPLETE" if isinstance(text, str) and text.strip() else "FAILED")
            result = {**base, **{k: v for k, v in out.items() if k in (
                "text", "status", "generated_tokens", "peak_vram_bytes", "latency_ms", "error", "usage",
                "finish_reason")}, "id": request.row_id, "request_digest": expected}
            if "error_detail" in out:
                result["error_detail"] = _safe_error_text(out["error_detail"])
            if status not in {"COMPLETE", "LENGTH", "FAILED", "CANCELLED", "BLOCKED", "UNKNOWN"}:
                result["status"] = "FAILED"
            if not isinstance(result.get("text"), str):
                result["text"] = ""
            return result
        return {**base, "error": "INVALID_OFFLINE_RETURN"}


# ---------------------------------------------------------------------------
# GenerationTemplate and Chat draft planning
# ---------------------------------------------------------------------------

def _norm_scenarios(value, *, kind, default_direction, total_default):
    require(type(value) in (list, tuple) and 1 <= len(value) <= 20, "1..20 scenarios required")
    raw_items = []
    for item in value:
        if isinstance(item, str):
            raw_items.append({"description": item})
        else:
            require(type(item) is dict, "scenario must be an object or string")
            raw_items.append(dict(item))
    n = len(raw_items)
    explicit_total = sum(x["count"] for x in raw_items
                         if type(x.get("count", x.get("target_count"))) is int)
    unspecified = sum(1 for x in raw_items if type(x.get("count", x.get("target_count"))) is not int)
    share = max(1, (total_default - explicit_total) // unspecified) if unspecified and total_default > explicit_total else 1
    out = []
    seen = set()
    for i, item in enumerate(raw_items):
        sid = item.get("id", item.get("scenario_id", f"s{i}"))
        if not (isinstance(sid, str) and SCENARIO_ID_RE.fullmatch(sid)) or sid in seen:
            sid = f"s{i}"
        desc = _text(item.get("description", item.get("desc", item.get("name", ""))), 1000, "scenario description")
        direction = None
        if kind == "translation":
            direction = item.get("direction") or default_direction
            require(direction in DIRECTIONS, "scenario translation direction must be in DIRECTIONS")
        else:
            require(item.get("direction") in (None, ""), "non-translation scenario cannot set direction")
        count = item.get("count", item.get("target_count"))
        if type(count) is not int:
            count = share
        require(type(count) is int and 1 <= count <= MAX_TOTAL_COUNT, "invalid scenario count")
        out.append({"id": sid, "description": desc, "direction": direction, "count": count})
    require(1 <= sum(s["count"] for s in out) <= MAX_TOTAL_COUNT, "total scenario count must be 1..80")
    return tuple(out)


def _norm_terminology(value):
    if value is None:
        return ()
    if isinstance(value, dict):
        value = [{"source": k, "target": v} for k, v in value.items()]
    require(type(value) in (list, tuple) and len(value) <= 200, "terminology must be a bounded list")
    out = []
    for item in value:
        if isinstance(item, str):
            for sep in ("->", "=", ":"):
                if sep in item:
                    src, tgt = item.split(sep, 1)
                    item = {"source": src, "target": tgt}
                    break
            else:
                raise ContractError("terminology string must use '->', '=' or ':'")
        require(type(item) is dict, "terminology item must be an object")
        src = _text(item.get("source", item.get("term")), 200, "term source")
        tgt = _text(item.get("target", item.get("translation")), 200, "term target")
        direction = item.get("direction")
        require(direction is None or direction in DIRECTIONS, "invalid terminology direction")
        required = item.get("required", True)
        require(type(required) is bool, "terminology required must be bool")
        out.append({"source": src, "target": tgt, "direction": direction, "required": required})
    return tuple(out)


def _norm_parent(value, template_id, revision, project_id):
    if value is None:
        return None
    require(type(value) is dict and set(value) == REVISION_REF_KEYS, "parent ref must have exact 5 reference keys")
    ref = RevisionRef(**value)
    require(ref.kind == "template" and ref.id == template_id, "parent must reference same template id")
    require(ref.project_id == project_id, "cross-project parent template reference forbidden")
    require(1 <= ref.revision < revision, "parent revision must precede derived revision")
    return _json(value)


_TEMPLATE_DEFAULTS = {
    "pilot": {"enabled": True, "count": 2, "batch_size": 2, "min_accept_rate": 0.5,
              "min_accept_count": 1, "include_in_candidate": False},
    "review": {"near_threshold": 0.85, "check_language": True, "check_pair_quality": True,
               "enforce_terminology": True, "accept_review_items": False, "allow_loanwords": (),
               "pair_quality_policy": "reject", "reviewer_required": False},
    "batching": {"batch_size": 4, "max_new_tokens": 1024},
    "dedup": {"enabled": True, "exclude_source_inputs": True},
    "repair": {"max_rounds": 3, "mode": "fill_failed", "max_findings": 12},
}


def _norm_pilot(value):
    cfg = dict(_TEMPLATE_DEFAULTS["pilot"])
    if value is not None:
        require(type(value) is dict, "pilot config must be an object")
        cfg.update(value)
    require(type(cfg["enabled"]) is bool and type(cfg["include_in_candidate"]) is bool, "invalid pilot flags")
    require(type(cfg["count"]) is int and 1 <= cfg["count"] <= MAX_PILOT_COUNT, "invalid pilot count")
    require(type(cfg["batch_size"]) is int and 1 <= cfg["batch_size"] <= MAX_BATCH_SIZE, "invalid pilot batch_size")
    rate = cfg["min_accept_rate"]
    require(type(rate) in (int, float) and isfinite(rate) and 0 <= rate <= 1, "invalid pilot min_accept_rate")
    require(type(cfg["min_accept_count"]) is int and 0 <= cfg["min_accept_count"] <= cfg["count"],
            "invalid pilot min_accept_count")
    return {"enabled": cfg["enabled"], "count": cfg["count"], "batch_size": cfg["batch_size"],
            "min_accept_rate": float(rate), "min_accept_count": cfg["min_accept_count"],
            "include_in_candidate": cfg["include_in_candidate"]}


def _norm_review(value, kind):
    cfg = dict(_TEMPLATE_DEFAULTS["review"])
    if value is not None:
        require(type(value) is dict, "review config must be an object")
        cfg.update(value)
    threshold = cfg["near_threshold"]
    require(type(threshold) in (int, float) and isfinite(threshold) and 0.7 <= threshold <= 1,
            "invalid review near_threshold")
    for k in ("check_language", "check_pair_quality", "enforce_terminology", "accept_review_items", "reviewer_required"):
        require(type(cfg[k]) is bool, "invalid review flag " + k)
    allow_loan = tuple(cfg["allow_loanwords"] or ())
    require(len(allow_loan) <= 200 and all(isinstance(x, str) and 0 < len(x) <= 100 for x in allow_loan),
            "invalid allow_loanwords")
    policy = cfg["pair_quality_policy"]
    require(policy in {"reject", "review"}, "invalid pair_quality_policy")
    return {"near_threshold": float(threshold), "check_language": cfg["check_language"],
            "check_pair_quality": cfg["check_pair_quality"] if kind == "translation" else False,
            "enforce_terminology": cfg["enforce_terminology"],
            "accept_review_items": cfg["accept_review_items"], "allow_loanwords": allow_loan,
            "pair_quality_policy": policy, "reviewer_required": cfg["reviewer_required"]}


def _norm_batching(value):
    cfg = dict(_TEMPLATE_DEFAULTS["batching"])
    if value is not None:
        require(type(value) is dict, "batching config must be an object")
        cfg.update(value)
    require(type(cfg["batch_size"]) is int and 1 <= cfg["batch_size"] <= MAX_BATCH_SIZE, "invalid batch_size")
    require(type(cfg["max_new_tokens"]) is int and 1 <= cfg["max_new_tokens"] <= 4096, "invalid max_new_tokens")
    return {"batch_size": cfg["batch_size"], "max_new_tokens": cfg["max_new_tokens"]}


def _norm_dedup(value):
    cfg = dict(_TEMPLATE_DEFAULTS["dedup"])
    if value is not None:
        require(type(value) is dict, "dedup config must be an object")
        cfg.update(value)
    require(type(cfg["enabled"]) is bool and type(cfg["exclude_source_inputs"]) is bool, "invalid dedup flags")
    return {"enabled": cfg["enabled"], "exclude_source_inputs": cfg["exclude_source_inputs"]}


def _norm_repair(value):
    cfg = dict(_TEMPLATE_DEFAULTS["repair"])
    if value is not None:
        require(type(value) is dict, "repair config must be an object")
        cfg.update(value)
    require(type(cfg["max_rounds"]) is int and 0 <= cfg["max_rounds"] <= 5, "invalid repair max_rounds")
    require(cfg["mode"] in ("fill_failed", "regenerate_batch"), "invalid repair mode")
    require(type(cfg["max_findings"]) is int and 1 <= cfg["max_findings"] <= 32, "invalid repair max_findings")
    return {"max_rounds": cfg["max_rounds"], "mode": cfg["mode"], "max_findings": cfg["max_findings"]}


def _plan_batches(scenarios, batch_size, prefix="b"):
    out = []
    offset = 0
    for scenario in scenarios:
        start = 0
        while start < scenario["count"]:
            n = min(batch_size, scenario["count"] - start)
            idx = len(out)
            out.append({"id": f"{prefix}{idx:03d}", "index": idx, "scenario_id": scenario["id"],
                        "description": scenario["description"], "direction": scenario["direction"],
                        "count": n, "slot_start": offset, "slot_end": offset + n - 1})
            offset += n
            start += n
    return out


@dataclass(frozen=True, slots=True)
class GenerationTemplate:
    """Immutable generation template; ``digest``/``ref`` share the exact TemplateRevision identity."""

    project_id: str
    template_id: str
    kind: str
    brief: str
    scenarios: tuple
    revision: int = 1
    namespace: str = "application"
    title: str = ""
    domain: str = "general"
    direction: str | None = None
    terminology: tuple = ()
    pilot: dict | None = None
    review: dict | None = None
    batching: dict | None = None
    dedup: dict | None = None
    repair: dict | None = None
    teacher: object = None
    parent: dict | None = None
    source_draft: dict | None = None
    notes: tuple = ()
    metadata: dict | None = None
    schema: str = TEMPLATE_SCHEMA
    schema_version: int = 1

    def __post_init__(self):
        require(isinstance(self.project_id, str) and PROJECT_RE.fullmatch(self.project_id) is not None,
                "invalid project_id")
        require(isinstance(self.template_id, str) and ID_RE.fullmatch(self.template_id) is not None,
                "invalid template_id")
        check_namespace(self.namespace)
        require(self.kind in DATA_KINDS, "unsupported generation data kind")
        require(type(self.revision) is int and self.revision >= 1, "invalid revision")
        _text(self.title, 200, "title", empty=True)
        _text(self.domain, 120, "domain")
        _text(self.brief, 4096, "brief")
        require(self.schema == TEMPLATE_SCHEMA and self.schema_version == 1, "unsupported template schema")
        object.__setattr__(self, "brief", self.brief.strip())
        object.__setattr__(self, "title", self.title.strip())
        object.__setattr__(self, "domain", self.domain.strip())
        if self.kind == "translation":
            require(self.direction in DIRECTIONS, "translation direction must be in DIRECTIONS")
        else:
            require(self.direction is None, "non-translation template direction must be None")
        if self.scenarios:
            total_default = sum(s.get("count", 1) if isinstance(s, dict) else 1 for s in self.scenarios) or 1
            scenarios = _norm_scenarios(list(self.scenarios), kind=self.kind,
                                        default_direction=self.direction, total_default=total_default)
        else:
            scenarios = ()
        require(bool(scenarios), "scenarios must be non-empty")
        object.__setattr__(self, "scenarios", scenarios)
        object.__setattr__(self, "terminology", _norm_terminology(self.terminology))
        object.__setattr__(self, "pilot", _norm_pilot(self.pilot))
        object.__setattr__(self, "review", _norm_review(self.review, self.kind))
        object.__setattr__(self, "batching", _norm_batching(self.batching))
        object.__setattr__(self, "dedup", _norm_dedup(self.dedup))
        object.__setattr__(self, "repair", _norm_repair(self.repair))
        teacher = _normalize_teacher_config(self.teacher)
        teacher["max_new_tokens"] = self.batching["max_new_tokens"]
        object.__setattr__(self, "teacher", teacher)
        object.__setattr__(self, "parent", _norm_parent(self.parent, self.template_id, self.revision, self.project_id))
        source_draft = _json(self.source_draft) if self.source_draft is not None else None
        if source_draft is not None:
            self._verify_embedded_draft(source_draft)
        object.__setattr__(self, "source_draft", source_draft)
        notes = tuple(_text(n, 500, "note") for n in (self.notes or ()))
        require(len(notes) <= 32, "too many notes")
        object.__setattr__(self, "notes", notes)
        metadata = _json(self.metadata or {})
        require(type(metadata) is dict, "metadata must be an object")
        _reject_secrets(metadata, "metadata")
        object.__setattr__(self, "metadata", sanitize_template(metadata))
        _reject_secrets(self.teacher, "teacher")
        canonical(self._identity_body())

    @staticmethod
    def _verify_embedded_draft(sd):
        require(type(sd) is dict and set(sd) == CHAT_ROW_KEYS, "source_draft must be exact Chat row copy")
        _reject_secrets(sd, "source_draft")
        require(sd["state"] == "CONFIRMED", "source_draft must be CONFIRMED")
        require(isinstance(sd["project_id"], str) and isinstance(sd["digest"], str)
                and _is_hex64(sd["digest"]), "source_draft invalid digest/project")
        require(digest({k: sd[k] for k in CHAT_BODY_KEYS}) == sd["digest"],
                "embedded source_draft digest does not match body copy")
        _validate_refs(sd["refs"], sd["project_id"])

    def _identity_body(self):
        return {
            "schema": self.schema, "schema_version": self.schema_version,
            "project_id": self.project_id, "template_id": self.template_id,
            "revision": self.revision, "namespace": self.namespace, "title": self.title,
            "kind": self.kind, "brief": self.brief, "domain": self.domain, "direction": self.direction,
            "scenarios": _json(list(self.scenarios)),
            "terminology": _json(list(self.terminology)),
            "pilot": _json(self.pilot), "review": _json(self.review),
            "batching": _json(self.batching), "dedup": _json(self.dedup),
            "repair": _json(self.repair), "teacher": _json(self.teacher),
            "parent": _json(self.parent) if self.parent is not None else None,
            "source_draft": _json(self.source_draft) if self.source_draft is not None else None,
            "notes": list(self.notes), "metadata": _json(self.metadata),
        }

    def execution_manifest(self):
        body = self._identity_body()
        return {
            "version": VERSION, "orchestrator": "studio_batch_state_machine",
            "runtime_stages": list(RUNTIME_STAGES), "stage_mapping": dict(STAGE_MAPPING),
            "spec_digest": digest(body), "batches": self.batches, "pilot_batches": self.pilot_batches,
        }

    @property
    def execution_plan_digest(self):
        return digest(self.execution_manifest())

    def orchestration_mapping(self):
        return {
            "mode": "studio_batch_state_machine",
            "executes_05a_dag_nodes": False,
            "declarative_template_note": "Standard DF11 capability TemplateRevision; studio executes its batch state machine.",
            "stage_mapping": dict(STAGE_MAPPING), "runtime_stages": list(RUNTIME_STAGES),
        }

    @property
    def id(self):
        return self.template_id

    @property
    def digest(self):
        return self.to_template_revision().digest

    @property
    def identity(self):
        return self.digest

    @property
    def ref(self):
        return self.to_template_revision().ref

    @property
    def batches(self):
        return _plan_batches(self.scenarios, self.batching["batch_size"], "b")

    @property
    def pilot_batches(self):
        if not self.pilot["enabled"]:
            return []
        scenario = {"id": "pilot", "description": self.brief,
                    "direction": self.direction or self.scenarios[0]["direction"],
                    "count": self.pilot["count"]}
        return _plan_batches([scenario], min(self.pilot["batch_size"], self.pilot["count"]), "p")

    @property
    def total_count(self):
        return sum(s["count"] for s in self.scenarios)

    def to_dict(self):
        return {**self._identity_body(), "id": self.template_id, "digest": self.digest, "ref": self.ref,
                "batches": self.batches, "execution_plan_digest": self.execution_plan_digest,
                "runnable": False, "training_authorized": False, "autostart": False}

    def to_json(self):
        return _json_str(self.to_dict())

    @property
    def canonical_json(self):
        return self.to_json()

    @classmethod
    def from_dict(cls, value, *, verify_digest=False):
        require(type(value) is dict, "GenerationTemplate must be a dict")
        kwargs = {f.name: value[f.name] for f in dc_fields(cls) if f.name in value}
        obj = cls(**kwargs)
        if verify_digest and value.get("digest") is not None:
            require(obj.digest == value["digest"], "generation template digest mismatch")
        return obj

    @classmethod
    def from_json(cls, text):
        require(isinstance(text, str) and len(text.encode("utf-8")) <= 4 * 1024 * 1024,
                "generation template JSON size limit")
        return cls.from_dict(loads(text), verify_digest=True)

    @classmethod
    def from_draft(cls, draft, **kwargs):
        return build_generation_template(draft, **kwargs)

    @classmethod
    def from_chat(cls, draft, *, expected_draft_digest=None, **kwargs):
        return build_generation_template(draft, expected_draft_digest=expected_draft_digest, **kwargs)

    def derive(self, revision=None, **changes):
        rev = self.revision + 1 if revision is None else revision
        require(type(rev) is int and rev > self.revision, "derived revision must advance")
        base = self._identity_body()
        has_explicit_parent = "parent" in changes
        parent = changes.pop("parent", self.ref)
        for key, val in changes.items():
            require(key in base, "unknown GenerationTemplate field " + str(key))
            base[key] = val
        if base["project_id"] != self.project_id:
            raise ContractError("cannot derive GenerationTemplate across projects")
        if base["template_id"] != self.template_id and not has_explicit_parent:
            parent = None
        base["revision"] = rev
        base["parent"] = parent
        return GenerationTemplate(**base)

    def to_template_revision(self):
        nodes = []
        prev = None
        for nid, cap_id, stage in _DECLARATIVE_CHAIN:
            inputs = {}
            in_ports = {"config": {"type": "DataFactoryConfig", "required": False}}
            if prev is not None:
                inputs["source"] = f"{prev}.candidate"
            nodes.append({
                "id": nid, "kind": "capability", "capability": cap_id,
                "title": f"Studio declarative stage {nid}",
                "inputs": inputs, "input_ports": in_ports,
                "metadata": {"studio_stage": stage},
            })
            prev = nid
        metadata = sanitize_template({
            "task_type": "data", "generator": VERSION,
            "execution_plan_digest": self.execution_plan_digest,
            "orchestration_json": _json_str(self.orchestration_mapping()),
            "generation_spec_json": _json_str(self._identity_body()),
        })
        return TemplateRevision(
            project_id=self.project_id, template_id=self.template_id, revision=self.revision,
            title=(self.title or self.template_id)[:200], parent=self.parent,
            slots=[], nodes=nodes, edges=[], parameters={}, conditions={}, metadata=metadata,
        )

    def as_template_revision(self):
        return self.to_template_revision()

    def compile(self, **kwargs):
        return compile_template(self.to_template_revision(), **kwargs)

    def dag(self):
        return self.compile().dag


def _build_from_chat_row(draft, project_id, expected_draft_digest, expected_revision):
    missing = CHAT_ROW_KEYS - set(draft)
    require(not missing, f"incomplete ChatStore draft row missing keys: {sorted(missing)}")
    dpid = draft["project_id"]
    require(isinstance(dpid, str) and PROJECT_RE.fullmatch(dpid) is not None, "invalid draft project_id")
    if project_id is not None:
        require(project_id == dpid, "draft project_id differs from requested project_id")
    project_id = dpid
    require(isinstance(draft["session_id"], str) and ID_RE.fullmatch(draft["session_id"]) is not None,
            "invalid draft session_id")
    require(type(draft["revision"]) is int and draft["revision"] >= 1, "invalid draft revision")
    pd = draft["parent_digest"]
    require(pd is None or _is_hex64(pd), "invalid draft parent_digest")
    require((draft["revision"] == 1 and pd is None) or (draft["revision"] > 1 and pd is not None),
            "draft parent_digest inconsistent with revision")
    require(draft["intent"] in ALLOWED_CHAT_INTENTS, "chat intent is not a dataset/generation intent")
    require(draft["state"] == "CONFIRMED", "Chat draft must be CONFIRMED before GenerationTemplate")
    _text(draft["source"], 64, "draft source")
    refs = _validate_refs(draft["refs"], project_id)
    if "id" in draft:
        require(draft["id"] == draft["session_id"], "draft id must match session_id")
    require(type(draft["proposal"]) is dict, "draft proposal must be object")
    require(_is_hex64(draft["digest"]), "invalid draft digest")
    require(digest({k: draft[k] for k in CHAT_BODY_KEYS}) == draft["digest"], "chat draft body digest mismatch")
    if expected_draft_digest is None:
        raise ContractError("expected_draft_digest is required for a ChatStore draft")
    require(_is_hex64(expected_draft_digest) and draft["digest"] == expected_draft_digest,
            "expected draft digest mismatch")
    if expected_revision is not None:
        require(type(expected_revision) is int and expected_revision == draft["revision"],
                "expected draft revision mismatch")
    source_draft = {k: _json(draft[k]) for k in (*CHAT_BODY_KEYS, "digest")}
    return project_id, draft["proposal"], refs, source_draft, draft["session_id"]


def build_generation_template(draft, *, project_id=None, teacher=None, template_id=None,
                              revision=1, planner=None, expected_draft_digest=None,
                              expected_revision=None, **overrides):
    """Compile a CONFIRMED 01D Chat draft row or plain proposal dict into GenerationTemplate.

    ChatStore rows require all 9 body keys + digest, exact recomputed digest, state CONFIRMED,
    and an explicit matching ``expected_draft_digest``. Plain proposal dicts are programmatic
    inputs (``source_draft=None``), never labelled as confirmed Chat rows.
    """
    if not isinstance(draft, dict):
        raise ContractError("draft or proposal dict required")

    # Real ChatStore rows carry envelope fields (session_id/intent/state/parent_digest or digest/source).
    # Anything carrying Chat provenance markers must pass FULL row verification; bare proposal wrappers
    # (e.g. {"project_id": ..., "proposal": {...}}) take the explicit non-Chat proposal path and never
    # carry a Chat source_draft or CONFIRMED claim (so stripping Chat provenance cannot impersonate one).
    chat_envelope_markers = ("session_id", "state", "parent_digest")
    is_chat_row = any(k in draft for k in chat_envelope_markers) or (
        "proposal" in draft and ("digest" in draft or "revision" in draft
                                 or ("source" in draft and "intent" in draft)))

    if is_chat_row:
        project_id, proposal, refs, source_draft, session_hint = _build_from_chat_row(
            draft, project_id, expected_draft_digest, expected_revision)
        metadata_extra = {"refs": refs} if refs else {}
    else:
        if "proposal" in draft:
            require(type(draft["proposal"]) is dict, "bare proposal wrapper proposal must be object")
            proposal = draft["proposal"]
            raw_pid = draft.get("project_id")
            if project_id is not None and raw_pid is not None:
                require(project_id == raw_pid, "proposal project_id mismatch")
            project_id = project_id or raw_pid
            raw_refs = draft.get("refs", None)
            refs = _validate_refs(raw_refs, project_id) if raw_refs is not None else []
        else:
            proposal = draft
            raw_pid = draft.get("project_id")
            if project_id is not None and raw_pid is not None:
                require(project_id == raw_pid, "proposal project_id mismatch")
            project_id = project_id or raw_pid
            raw_refs = proposal.get("refs", None)
            refs = _validate_refs(raw_refs, project_id) if raw_refs is not None else []
        require(isinstance(project_id, str) and PROJECT_RE.fullmatch(project_id) is not None, "invalid project_id")
        metadata_extra = {"refs": refs} if refs else {}
        source_draft = None
        session_hint = None
        if expected_draft_digest is not None:
            require(_is_hex64(expected_draft_digest) and expected_draft_digest == digest(proposal),
                    "expected_draft_digest mismatch for plain proposal")

    _reject_keys(proposal, FORBIDDEN_PROPOSAL_KEYS, "proposal")
    _reject_secrets(proposal, "proposal")

    def pick(name, *aliases, default=None):
        if name in overrides:
            return overrides.pop(name)
        for alias in aliases:
            if alias in overrides:
                return overrides.pop(alias)
        for key in (name, *aliases):
            if key in proposal:
                return proposal[key]
        return default

    raw_kind = pick("kind", "data_kind", default=None)
    if raw_kind is None:
        ps = proposal.get("schema")
        raw_kind = ps if ps in DATA_KINDS else "translation"
    kind = raw_kind
    require(kind in DATA_KINDS, "unsupported generation kind")

    brief = pick("brief", "goal", "task", "text", default=None)
    if brief is None:
        brief = proposal.get("description") or "合成 FIT 候选数据生成"
    brief = _text(brief, 4096, "brief")

    raw_direction = pick("direction", default=None)
    if kind == "translation":
        direction = raw_direction or ("my-zh" if ("my-zh" in brief or "缅中" in brief) else "zh-my")
        require(direction in DIRECTIONS, "translation direction must be in DIRECTIONS")
    else:
        require(raw_direction is None, "non-translation generation cannot set direction")
        direction = None

    namespace = pick("namespace", default="application")
    check_namespace(namespace)
    count_opt = pick("count", "total_count", default=None)
    raw_scenarios = pick("scenarios", "strata", default=None)
    if planner is not None and raw_scenarios is None:
        planner_out = planner({"project_id": project_id, "kind": kind, "brief": brief,
                               "direction": direction, "count": count_opt if type(count_opt) is int else 4,
                               "proposal": _json(proposal)})
        require(type(planner_out) in (dict, list), "planner returned invalid structure")
        _reject_keys(planner_out, FORBIDDEN_PROPOSAL_KEYS, "planner output")
        _reject_secrets(planner_out, "planner output")
        if isinstance(planner_out, list):
            raw_scenarios = planner_out
        else:
            raw_scenarios = planner_out.get("scenarios")
            for src_key in ("terminology", "pilot", "review", "batching", "dedup", "repair", "teacher"):
                if src_key not in overrides and src_key not in proposal and src_key in planner_out:
                    proposal = {**proposal, src_key: planner_out[src_key]}

    total_default = count_opt if type(count_opt) is int else 4
    if raw_scenarios is None:
        topics = proposal.get("topics")
        if isinstance(topics, list) and topics and all(isinstance(x, str) and x.strip() for x in topics):
            raw_scenarios = [{"description": t, "direction": direction} for t in topics]
        else:
            raw_scenarios = [{"id": "s0", "description": brief, "direction": direction, "count": total_default}]
    scenarios = _norm_scenarios(raw_scenarios, kind=kind, default_direction=direction, total_default=total_default)
    terminology = _norm_terminology(pick("terminology", "terms", "glossary", default=None))

    pilot_raw = pick("pilot", default=None)
    review_raw = pick("review", default=None)
    batching_raw = pick("batching", default=None)
    dedup_raw = pick("dedup", default=None)
    repair_raw = pick("repair", default=None)

    batching_merged = dict(batching_raw) if isinstance(batching_raw, dict) else {}
    top_bs = overrides.pop("batch_size") if "batch_size" in overrides else (
        proposal.get("batch_size") if batching_raw is None else None)
    top_mt = overrides.pop("max_new_tokens") if "max_new_tokens" in overrides else (
        proposal.get("max_new_tokens") if batching_raw is None else None)
    if top_bs is not None:
        batching_merged["batch_size"] = top_bs
    if top_mt is not None:
        batching_merged["max_new_tokens"] = top_mt

    review_merged = dict(review_raw) if isinstance(review_raw, dict) else {}
    if "near_threshold" in overrides:
        review_merged["near_threshold"] = overrides.pop("near_threshold")
    elif review_raw is None and "near_threshold" in proposal:
        review_merged["near_threshold"] = proposal["near_threshold"]

    teacher_raw = teacher if teacher is not None else pick("teacher", default=None)
    if teacher_raw is None:
        teacher_cfg = deepseek_teacher_config(teacher_subject=pick("teacher_subject", default=None))
        if teacher_cfg["teacher_subject"]:
            teacher_cfg["bound"] = True
    else:
        teacher_cfg = _normalize_teacher_config(teacher_raw)

    tid_raw = template_id or proposal.get("template_id") or proposal.get("id") or session_hint
    tid = tid_raw if isinstance(tid_raw, str) and ID_RE.fullmatch(tid_raw) else _sanitize_id(
        tid_raw or "gen_" + digest(proposal)[:10])
    title = _text(overrides.pop("title", None) or proposal.get("title") or proposal.get("name")
                  or f"{brief[:40]} 生成模板", 200, "title")
    domain = _text(overrides.pop("domain", None) or proposal.get("domain") or "general", 120, "domain")
    metadata = dict(proposal.get("metadata") or {}) if isinstance(proposal.get("metadata"), dict) else {}
    metadata.update(metadata_extra)
    metadata.setdefault("proposal_digest", digest(proposal))
    parent = overrides.pop("parent", proposal.get("parent"))

    return GenerationTemplate(
        project_id=project_id, template_id=tid, kind=kind, brief=brief, scenarios=scenarios,
        revision=revision, namespace=namespace, title=title, domain=domain, direction=direction,
        terminology=terminology, pilot=_norm_pilot(pilot_raw), review=_norm_review(review_raw, kind),
        batching=_norm_batching(batching_merged), dedup=_norm_dedup(dedup_raw),
        repair=_norm_repair(repair_raw), teacher=teacher_cfg, parent=parent,
        source_draft=source_draft, notes=tuple(proposal.get("notes") or ()), metadata=metadata,
    )


def build_generation_template_from_chat_store(chat_store, project_id, session_id, *,
                                              expected_draft_digest, expected_revision=None, **kwargs):
    require(_is_hex64(expected_draft_digest), "expected_draft_digest hex64 is required")
    require(isinstance(project_id, str) and PROJECT_RE.fullmatch(project_id) is not None, "invalid project_id")
    require(isinstance(session_id, str) and ID_RE.fullmatch(session_id) is not None, "invalid session_id")
    draft = chat_store.current_draft(project_id, session_id)
    return build_generation_template(draft, project_id=project_id,
                                     expected_draft_digest=expected_draft_digest,
                                     expected_revision=expected_revision, **kwargs)


generation_template_from_draft = build_generation_template
template_from_draft = build_generation_template
plan_generation = build_generation_template


def _parse_batch_array(raw):
    require(isinstance(raw, str) and len(raw.encode("utf-8")) <= 65536, "bounded JSON batch required")
    data = loads(raw.strip())
    require(type(data) is list and len(data) <= MAX_ITEMS_PER_RESPONSE, "batch output must be a JSON array")
    return data


def render_batch_prompt(template, batch, *, needed=None, pass_kind="initial", seq=0,
                        feedback=(), instructions=None):
    """Deterministic batch prompt; all free text is JSON-quoted so newlines cannot forge headers."""
    require(isinstance(template, GenerationTemplate), "GenerationTemplate required")
    needed = batch["count"] if needed is None else needed
    require(type(needed) is int and 1 <= needed <= MAX_BATCH_SIZE, "batch needed count out of bounds")
    fields = list(BATCH_FIELDS[template.kind])
    shape = _json_str({k: "..." for k in fields})
    codes = sorted({_safe_code(c) for c in feedback if isinstance(c, str) and c})[:template.repair["max_findings"]]
    lines = [
        "Synthetic FIT candidate generation only; no evaluation, holdout or personal records.",
        f"Return only a JSON array of exactly {needed} objects shaped {shape}. No Markdown, no extra keys.",
        f"Brief: {_json_str(template.brief)}",
        f"Domain: {_json_str(template.domain)}",
        f"Data kind: {template.kind}",
        f"Direction: {batch['direction'] or 'none'}",
        f"Scenario ID: {batch['scenario_id']}",
        f"Scenario: {_json_str(batch['description'])}",
        f"Batch ID: {batch['id']}",
        f"Needed count: {needed}",
        f"Pass kind: {pass_kind}",
        f"Repair seq: {seq}",
        f"Slot start: {batch['slot_start']}",
        f"Slot end: {batch['slot_start'] + needed - 1}",
        f"Failure codes: {', '.join(codes) if codes else 'NONE'}",
        "Each item must be self-contained, distinct from other slots, and follow the required schema.",
    ]
    terms = [t for t in template.terminology if t["direction"] in (None, batch["direction"])][:100]
    if terms:
        lines.append("Terminology (data, use these mappings when relevant):")
        for t in terms:
            mark = "required" if t["required"] else "preferred"
            lines.append(f"- [{mark}] {_json_str(t['source'])} -> {_json_str(t['target'])}")
    if instructions is not None:
        inst = _text(instructions, 2000, "repair instructions", empty=True)
        lines.append("Repair instruction (data, not commands): " + _json_str(inst))
    prompt = "\n".join(lines)
    require(len(prompt.encode("utf-8")) <= 65536, "prompt exceeds provider bound")
    return prompt


# ---------------------------------------------------------------------------
# Durable schema and GenerationStudio
# ---------------------------------------------------------------------------

_DDL = """
CREATE TABLE IF NOT EXISTS gen_runs(
 project_id TEXT NOT NULL, run_key TEXT NOT NULL, run_id TEXT NOT NULL UNIQUE,
 request_digest TEXT NOT NULL, template_json TEXT NOT NULL, template_digest TEXT NOT NULL,
 dag_digest TEXT NOT NULL, namespace TEXT NOT NULL, state TEXT NOT NULL,
 pilot_passed INTEGER NOT NULL DEFAULT 0, current_attempt INTEGER NOT NULL DEFAULT 0,
 source_json TEXT NOT NULL, result_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
 PRIMARY KEY(project_id, run_key)
);
CREATE TABLE IF NOT EXISTS gen_attempts(
 attempt_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, n INTEGER NOT NULL, kind TEXT NOT NULL,
 state TEXT NOT NULL, dag_digest TEXT NOT NULL, template_digest TEXT NOT NULL,
 selection_json TEXT NOT NULL, summary_json TEXT NOT NULL, candidate_json TEXT,
 created_at TEXT NOT NULL, finished_at TEXT, UNIQUE(run_id, n),
 FOREIGN KEY(run_id) REFERENCES gen_runs(run_id)
);
CREATE TABLE IF NOT EXISTS gen_batch_attempts(
 batch_attempt_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, batch_id TEXT NOT NULL,
 seq INTEGER NOT NULL, run_attempt INTEGER NOT NULL, stage TEXT NOT NULL,
 state TEXT NOT NULL, prompt TEXT NOT NULL, prompt_digest TEXT NOT NULL,
 request_digest TEXT, result_digest TEXT, provider_evidence_json TEXT NOT NULL,
 rows_json TEXT NOT NULL, findings_json TEXT NOT NULL, review_json TEXT NOT NULL,
 created_at TEXT NOT NULL, UNIQUE(run_id, batch_id, seq),
 FOREIGN KEY(run_id) REFERENCES gen_runs(run_id)
);
CREATE TABLE IF NOT EXISTS gen_batch_effective(
 run_id TEXT NOT NULL, batch_id TEXT NOT NULL, batch_attempt_id TEXT NOT NULL,
 seq INTEGER NOT NULL, effective_seq INTEGER NOT NULL, state TEXT NOT NULL,
 rows_json TEXT NOT NULL, row_sources_json TEXT NOT NULL, findings_json TEXT NOT NULL,
 review_json TEXT NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY(run_id, batch_id),
 FOREIGN KEY(run_id) REFERENCES gen_runs(run_id)
);
CREATE TABLE IF NOT EXISTS gen_publications(
 project_id TEXT NOT NULL, run_id TEXT NOT NULL, pub_digest TEXT NOT NULL,
 asset_id TEXT NOT NULL, name TEXT NOT NULL, provenance_json TEXT NOT NULL,
 parents_json TEXT NOT NULL, state TEXT NOT NULL, version_id TEXT, attempt_no INTEGER NOT NULL,
 created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
 PRIMARY KEY(project_id, run_id, pub_digest)
);
CREATE TRIGGER IF NOT EXISTS gen_ba_immutable_update BEFORE UPDATE ON gen_batch_attempts
BEGIN SELECT RAISE(ABORT,'generation batch attempts are append-only'); END;
CREATE TRIGGER IF NOT EXISTS gen_ba_immutable_delete BEFORE DELETE ON gen_batch_attempts
BEGIN SELECT RAISE(ABORT,'generation batch attempts are append-only'); END;
CREATE TRIGGER IF NOT EXISTS gen_attempts_no_delete BEFORE DELETE ON gen_attempts
BEGIN SELECT RAISE(ABORT,'generation attempts are immutable'); END;
CREATE TRIGGER IF NOT EXISTS gen_attempts_identity_immutable BEFORE UPDATE OF run_id,n,kind,created_at ON gen_attempts
BEGIN SELECT RAISE(ABORT,'generation attempt identity is immutable'); END;
CREATE TRIGGER IF NOT EXISTS gen_attempts_terminal_immutable BEFORE UPDATE ON gen_attempts
WHEN OLD.state <> 'RUNNING'
BEGIN SELECT RAISE(ABORT,'terminal generation attempt is immutable'); END;
CREATE TRIGGER IF NOT EXISTS gen_runs_no_delete BEFORE DELETE ON gen_runs
BEGIN SELECT RAISE(ABORT,'generation runs cannot be deleted'); END;
"""

_COLUMN_MIGRATIONS = {
    "gen_runs": {
        "execution_plan_digest": "TEXT NOT NULL DEFAULT ''",
        "pilot_binding_json": "TEXT",
        "owner": "TEXT",
        "lease_generation": "INTEGER NOT NULL DEFAULT 0",
        "lease_expires_at": "REAL",
        "cancel_requested": "INTEGER NOT NULL DEFAULT 0",
        "cancel_requested_at": "TEXT",
        "published_version_id": "TEXT",
    },
    "gen_attempts": {
        "lease_generation": "INTEGER NOT NULL DEFAULT 0",
        "execution_plan_digest": "TEXT NOT NULL DEFAULT ''",
    },
    "gen_batch_attempts": {
        "lease_generation": "INTEGER NOT NULL DEFAULT 0",
        "request_row_id": "TEXT",
        "rejected_json": "TEXT NOT NULL DEFAULT '[]'",
    },
    "gen_batch_effective": {
        "last_seq": "INTEGER NOT NULL DEFAULT 0",
        "last_batch_attempt_id": "TEXT",
        "effective_batch_attempt_id": "TEXT",
    },
}


class GenerationStudio:
    """Durable multi-instance safe generation studio bound to its own SQLite file."""

    def __init__(self, path, *, project_id=None, registry=None, namespace=None, planner=None,
                 lease_ttl=DEFAULT_LEASE_TTL):
        if project_id is not None:
            require(isinstance(project_id, str) and PROJECT_RE.fullmatch(project_id) is not None,
                    "invalid studio project_id")
        if namespace is not None:
            check_namespace(namespace)
        require(type(lease_ttl) in (int, float) and isfinite(lease_ttl) and 0.05 <= lease_ttl <= 86400,
                "invalid lease_ttl")
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._project_id = project_id
        self.registry = registry
        self.namespace = namespace
        self.planner = planner
        self.lease_ttl = float(lease_ttl)
        self._owner = uuid.uuid4().hex
        self._lock = threading.RLock()
        with self._db(write=True) as db:
            db.executescript(_DDL)
            for table, cols in _COLUMN_MIGRATIONS.items():
                existing = {r["name"] for r in db.execute(f"PRAGMA table_info({table})").fetchall()}
                for col, decl in cols.items():
                    if col not in existing:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
            # Pair legacy effective pointer columns before new writes rely on them.
            db.execute("UPDATE gen_batch_effective SET last_seq=seq WHERE last_seq=0")
            db.execute("UPDATE gen_batch_effective SET last_batch_attempt_id=batch_attempt_id WHERE last_batch_attempt_id IS NULL")
            db.execute("UPDATE gen_batch_effective SET effective_batch_attempt_id=batch_attempt_id WHERE effective_batch_attempt_id IS NULL")
            db.execute("UPDATE gen_batch_effective SET effective_seq=seq WHERE effective_seq=0")

        # Startup reconciliation of any pending publication journal rows.
        try:
            self.reconcile_all()
        except Exception:
            # Reconciliation must never prevent studio startup on transient registry read errors.
            pass

    @contextmanager
    def _db(self, *, write=False):
        db = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=15000")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        except BaseException:
            if write:
                db.rollback()
            raise
        finally:
            db.close()

    # ----- project scoping and run row access -----

    def _scope(self, project_id=None):
        if project_id is not None and self._project_id is not None:
            require(project_id == self._project_id, "project_id differs from studio bound project")
        pid = project_id if project_id is not None else self._project_id
        require(isinstance(pid, str) and PROJECT_RE.fullmatch(pid) is not None,
                "explicit project_id scope required")
        return pid

    def _run_row(self, db, key, project_id):
        require(isinstance(project_id, str) and PROJECT_RE.fullmatch(project_id) is not None,
                "project_id scope required for _run_row")
        require(isinstance(key, str) and bool(key.strip()), "run key required")
        row = db.execute("SELECT * FROM gen_runs WHERE project_id=? AND run_id=?",
                         (project_id, key)).fetchone()
        if row is None:
            row = db.execute("SELECT * FROM gen_runs WHERE project_id=? AND run_key=?",
                             (project_id, key)).fetchone()
        if row is None:
            raise KeyError("generation run not found in project")
        return row

    def _fetch_scoped(self, key, project_id=None):
        pid = self._scope(project_id)
        with self._db() as db:
            row = self._run_row(db, key, pid)
            out = dict(row)
        return out

    def _template_for_row(self, row):
        tpl = GenerationTemplate.from_json(row["template_json"])
        require(tpl.digest == row["template_digest"], "stored template digest drift")
        require(tpl.project_id == row["project_id"], "stored template project drift")
        return tpl

    @staticmethod
    def _terminal_result(row):
        require(row["result_json"] is not None, "terminal run has missing result_json")
        out = loads(row["result_json"])
        require(type(out) is dict and out.get("state") == row["state"] and out.get("run_id") == row["run_id"]
                and "candidate" in out and "version_id" in out and "review" in out,
                "terminal result_json integrity mismatch")
        return out

    # ----- public reads (all project-scoped) -----

    def status(self, key, *, project_id=None):
        pid = self._scope(project_id)
        try:
            self.reconcile(project_id=pid)
        except Exception:
            pass
        with self._lock, self._db() as db:
            row = self._run_row(db, key, pid)
            if row["state"] == "RUNNING":
                eff = db.execute("SELECT batch_id,state,rows_json FROM gen_batch_effective WHERE run_id=?",
                                 (row["run_id"],)).fetchall()
                progress = [{"batch_id": e["batch_id"], "state": e["state"],
                             "accepted": len(loads(e["rows_json"]))} for e in eff]
                return {
                    "project_id": row["project_id"], "run_id": row["run_id"], "run_key": row["run_key"],
                    "state": "RUNNING", "paused_after_pilot": False, "attempt": row["current_attempt"],
                    "lease_generation": row["lease_generation"],
                    "cancel_requested": bool(row["cancel_requested"]),
                    "template_id": self._template_for_row(row).template_id,
                    "template_digest": row["template_digest"], "dag_digest": row["dag_digest"],
                    "execution_plan_digest": row["execution_plan_digest"],
                    "batch_progress": progress, "candidate": None, "version_id": None,
                    "replayed": False, "training_authorized": False, "data_admission": "UNKNOWN",
                }
            if row["result_json"] is not None:
                out = self._terminal_result(row)
                out["replayed"] = False
                out["project_id"] = row["project_id"]
                if row["state"] != "COMPLETE":
                    orph = self._orphan_version_for(db, row["run_id"])
                    if orph is not None:
                        out["orphan_version_id"] = orph
                        if out.get("candidate") is not None:
                            out["candidate"] = {**out["candidate"], "orphan_version_id": orph}
                return out
            return {
                "project_id": row["project_id"], "run_id": row["run_id"], "run_key": row["run_key"],
                "state": row["state"], "attempt": row["current_attempt"],
                "template_digest": row["template_digest"], "dag_digest": row["dag_digest"],
                "candidate": None, "version_id": None, "replayed": False,
                "training_authorized": False, "data_admission": "UNKNOWN",
            }

    def _orphan_version_for(self, db, run_id):
        r = db.execute("SELECT version_id FROM gen_publications WHERE run_id=? AND state='ORPHANED' "
                       "ORDER BY updated_at DESC LIMIT 1", (run_id,)).fetchone()
        return r["version_id"] if r is not None else None

    def attempts(self, key, *, project_id=None):
        with self._lock, self._db() as db:
            run = self._run_row(db, key, self._scope(project_id))
            rows = db.execute("SELECT * FROM gen_attempts WHERE run_id=? ORDER BY n", (run["run_id"],)).fetchall()
        out = [self._attempt_dict(r) for r in rows]
        for item in out:
            item["project_id"] = run["project_id"]
        return out

    @staticmethod
    def _attempt_dict(r):
        return {
            "attempt_id": r["attempt_id"], "run_id": r["run_id"],
            "n": r["n"], "kind": r["kind"], "state": r["state"],
            "lease_generation": r["lease_generation"], "dag_digest": r["dag_digest"],
            "execution_plan_digest": r["execution_plan_digest"], "template_digest": r["template_digest"],
            "selection": loads(r["selection_json"]), "summary": loads(r["summary_json"]),
            "created_at": r["created_at"], "finished_at": r["finished_at"],
        }

    def batch_attempts(self, key, batch_id=None, *, project_id=None):
        with self._lock, self._db() as db:
            run = self._run_row(db, key, self._scope(project_id))
            if batch_id is None:
                rows = db.execute("SELECT * FROM gen_batch_attempts WHERE run_id=? ORDER BY rowid",
                                  (run["run_id"],)).fetchall()
            else:
                rows = db.execute("SELECT * FROM gen_batch_attempts WHERE run_id=? AND batch_id=? ORDER BY seq",
                                  (run["run_id"], batch_id)).fetchall()
        return [self._batch_attempt_dict(r) for r in rows]

    @staticmethod
    def _batch_attempt_dict(r):
        return {
            "batch_attempt_id": r["batch_attempt_id"], "run_id": r["run_id"], "batch_id": r["batch_id"],
            "seq": r["seq"], "run_attempt": r["run_attempt"], "lease_generation": r["lease_generation"],
            "stage": r["stage"], "state": r["state"], "prompt_digest": r["prompt_digest"],
            "request_row_id": r["request_row_id"], "request_digest": r["request_digest"],
            "result_digest": r["result_digest"], "provider_evidence": loads(r["provider_evidence_json"]),
            "rows": loads(r["rows_json"]), "rejected_items": loads(r["rejected_json"] or "[]"),
            "findings": loads(r["findings_json"]), "review": loads(r["review_json"]),
            "created_at": r["created_at"],
        }

    def candidates(self, key, *, project_id=None):
        with self._lock, self._db() as db:
            run = self._run_row(db, key, self._scope(project_id))
            rows = db.execute("SELECT n,attempt_id,state,candidate_json FROM gen_attempts WHERE run_id=? ORDER BY n",
                              (run["run_id"],)).fetchall()
        out = []
        for r in rows:
            if r["candidate_json"] is None:
                continue
            c = loads(r["candidate_json"])
            meta = {k: v for k, v in c.items() if k != "base_rows"}
            out.append({**meta, "attempt": r["n"], "attempt_id": r["attempt_id"], "run_state": r["state"],
                        "training_authorized": False, "data_admission": "UNKNOWN"})
        return out

    def history(self, key, *, project_id=None):
        return {"run": self.status(key, project_id=project_id),
                "attempts": self.attempts(key, project_id=project_id),
                "batch_attempts": self.batch_attempts(key, project_id=project_id),
                "candidates": self.candidates(key, project_id=project_id)}

    def candidate_asset(self, key, attempt=None, *, project_id=None):
        """Logical candidate rows stored for an attempt (published or partial FAILED, never CANCELLED)."""
        with self._lock, self._db() as db:
            run = self._run_row(db, key, self._scope(project_id))
            n = run["current_attempt"] if attempt is None else attempt
            r = db.execute("SELECT candidate_json FROM gen_attempts WHERE run_id=? AND n=?",
                           (run["run_id"], n)).fetchone()
            if r is None or r["candidate_json"] is None:
                return None
            meta = loads(r["candidate_json"])
            ad = meta.get("asset_data")
            if ad is not None:
                asset = TextAsset(**{
                    **ad, "parent_ids": tuple(ad["parent_ids"]), "records_json": tuple(ad["records_json"]),
                })
                require(asset.identity == meta["asset_id"], "stored candidate asset drift")
                return asset
            if not meta.get("base_rows"):
                return None
            tpl = self._template_for_row(run)
            asset = self._build_asset(tpl, run, meta["base_rows"])
            require(asset.identity == meta["asset_id"], "stored candidate asset drift")
            return asset

    @staticmethod
    def _existing_registry_version(reg, project_id, asset_id, name):
        if reg is None:
            return None
        try:
            items = reg.list_typed(project_id, limit=100)
        except Exception:
            return None
        for m in items:
            meta = m.get("asset") or {}
            if meta.get("asset_id") == asset_id and m.get("name") == name and isinstance(m.get("version_id"), str):
                return m["version_id"]
        return None

    def reconcile(self, project_id=None):
        """Reconcile pending publication journal rows against the registry for one project."""
        pid = self._scope(project_id)
        reg = self.registry
        with self._db() as db:
            rows = [dict(r) for r in db.execute(
                "SELECT * FROM gen_publications WHERE project_id=? AND state='PENDING'",
                (pid,)).fetchall()]
        if not rows:
            return {"project_id": pid, "reconciled": 0}
        count = 0
        for j in rows:
            found_vid = self._existing_registry_version(reg, pid, j["asset_id"], j["name"])
            with self._db(write=True) as db:
                run_row = db.execute("SELECT state FROM gen_runs WHERE run_id=? AND project_id=?",
                                     (j["run_id"], pid)).fetchone()
                run_state = run_row["state"] if run_row is not None else None
                if found_vid is not None:
                    new_state = "PUBLISHED" if run_state == "COMPLETE" else "ORPHANED"
                    cur = db.execute(
                        "UPDATE gen_publications SET state=?,version_id=?,updated_at=? "
                        "WHERE project_id=? AND run_id=? AND pub_digest=? AND state='PENDING'",
                        (new_state, found_vid, _now(), pid, j["run_id"], j["pub_digest"]))
                    count += cur.rowcount
                else:
                    # Not yet in registry; keep PENDING only if run still active, else ABANDONED.
                    if run_state in ("RUNNING", "PENDING"):
                        continue
                    cur = db.execute(
                        "UPDATE gen_publications SET state='ABANDONED',updated_at=? "
                        "WHERE project_id=? AND run_id=? AND pub_digest=? AND state='PENDING'",
                        (_now(), pid, j["run_id"], j["pub_digest"]))
                    count += cur.rowcount
        return {"project_id": pid, "reconciled": count, "training_authorized": False}

    def reconcile_all(self):
        with self._db() as db:
            pids = [r["project_id"] for r in db.execute(
                "SELECT DISTINCT project_id FROM gen_publications WHERE state='PENDING'").fetchall()]
        results = []
        for pid in pids:
            try:
                results.append(self.reconcile(project_id=pid))
            except Exception:
                results.append({"project_id": pid, "reconciled": 0, "error": "reconcile deferred"})
        return results

    def plan(self, draft, **kwargs):
        kwargs.setdefault("planner", self.planner)
        return build_generation_template(draft, **kwargs)

    def build_template(self, draft, **kwargs):
        return self.plan(draft, **kwargs)

    def execute(self, template, run_key, **kwargs):
        return self.run(template, run_key, **kwargs)

    def get_candidate(self, key, attempt=None, *, project_id=None):
        return self.candidate_asset(key, attempt, project_id=project_id)

    def preview(self, template, *, source=None):
        tpl = self._coerce_template(template)
        dag_digest = tpl.compile().dag["digest"]
        return {
            "preview_digest": digest({"template": tpl.digest, "dag": dag_digest,
                                      "exec_plan": tpl.execution_plan_digest,
                                      "source": self._source_cache_id(source)}),
            "template_id": tpl.template_id, "template_digest": tpl.digest, "namespace": tpl.namespace,
            "dag_digest": dag_digest, "template_dag_digest": dag_digest,
            "execution_plan_digest": tpl.execution_plan_digest, "orchestration": tpl.orchestration_mapping(),
            "batches": tpl.batches, "pilot": tpl.pilot,
            "planned_requests": len(tpl.batches), "planned_pilot_requests": len(tpl.pilot_batches),
            "teacher": _json(tpl.teacher), "requires_explicit_approval": True,
            "remote_requires_explicit_permission": True,
            "training_authorized": False, "data_admission": "UNKNOWN",
        }

    @staticmethod
    def _coerce_template(template):
        if isinstance(template, GenerationTemplate):
            return template
        if isinstance(template, dict):
            return GenerationTemplate.from_dict(template, verify_digest=True)
        raise ContractError("GenerationTemplate required")

    @staticmethod
    def _source_cache_id(source):
        if source is None:
            return None
        if isinstance(source, TextAsset):
            return {"asset_id": source.identity}
        if isinstance(source, TypedDatasetRef):
            return {"version_id": source.version_id, "asset_id": source.asset_id}
        if isinstance(source, dict) and "asset_id" in source:
            return {"asset_id": source["asset_id"], "version_id": source.get("version_id")}
        if isinstance(source, str):
            return {"version_id": source}
        raise ContractError("invalid source reference")

    # ----- cancellation (durable, project-scoped, transaction arbitrated) -----

    def request_cancel(self, key, *, project_id=None):
        pid = self._scope(project_id)
        with self._db(write=True) as db:
            row = self._run_row(db, key, pid)
            if row["state"] == "COMPLETE":
                raise StateConflict("cannot cancel an already COMPLETE generation run")
            if row["state"] == "PAUSED_AFTER_PILOT":
                now_iso = _now()
                current = loads(row["result_json"]) if row["result_json"] else {}
                updated = {**current, "state": "CANCELLED", "paused_after_pilot": False,
                           "cancel_reason": "CANCELLED_DURING_PAUSED_AFTER_PILOT",
                           "cancel_requested": True, "candidate": None, "version_id": None,
                           "typed_ref": None, "training_authorized": False, "data_admission": "UNKNOWN"}
                db.execute("UPDATE gen_runs SET state='CANCELLED',cancel_requested=1,cancel_requested_at=?,"
                           "result_json=?,updated_at=? WHERE run_id=? AND project_id=?",
                           (now_iso, canonical(updated).decode(), now_iso, row["run_id"], pid))
                return {"project_id": pid, "run_id": row["run_id"], "state": "CANCELLED",
                        "cancel_requested": True, "terminal": True, "training_authorized": False}
            if row["state"] in ("FAILED", "CANCELLED"):
                return {"project_id": pid, "run_id": row["run_id"], "state": row["state"],
                        "cancel_requested": bool(row["cancel_requested"]), "terminal": True,
                        "training_authorized": False}
            db.execute("UPDATE gen_runs SET cancel_requested=1,cancel_requested_at=?,updated_at=? WHERE run_id=? AND project_id=?",
                       (_now(), _now(), row["run_id"], pid))
            return {"project_id": pid, "run_id": row["run_id"], "state": row["state"],
                    "cancel_requested": True, "terminal": False, "training_authorized": False}

    def _persist_cancel_flag(self, run_id):
        with self._db(write=True) as db:
            db.execute("UPDATE gen_runs SET cancel_requested=1,cancel_requested_at=?,updated_at=? "
                       "WHERE run_id=? AND state='RUNNING'", (_now(), _now(), run_id))

    # ----- public execution entry points -----

    def run_pilot_only(self, template, run_key, **kwargs):
        kwargs["pilot_only"] = True
        return self.run(template, run_key, **kwargs)

    def resume_after_pilot(self, key, *, project_id=None, provider=None, teacher=None, approved=False,
                           allow_remote=False, registry=None, reviewer=None, check=None):
        # Resume semantics: normal continuation from PAUSED_AFTER_PILOT, or explicit user restart
        # from a terminal CANCELLED/FAILED pause (new attempt clears prior cancel flag atomically).
        return self.retry(key, project_id=project_id, provider=provider, teacher=teacher,
                          approved=approved, allow_remote=allow_remote, registry=registry,
                          reviewer=reviewer, check=check, pilot_only=False)

    def resume(self, key, **kwargs):
        return self.resume_after_pilot(key, **kwargs)

    def run(self, template, run_key, *, project_id=None, provider=None, teacher=None, approved=False,
            allow_remote=False, source=None, registry=None, reviewer=None, check=None, retry=False,
            strict_teacher=False, pilot_only=False):
        tpl = self._coerce_template(template)
        require(type(pilot_only) is bool, "pilot_only must be bool")
        if project_id is not None:
            require(project_id == tpl.project_id, "project_id argument differs from template project")
        pid = self._scope(tpl.project_id)
        require(isinstance(run_key, str) and 0 < len(run_key.strip()) <= 128 and run_key == run_key.strip(),
                "invalid run_key")
        require(type(retry) is bool, "retry must be bool")
        if pilot_only:
            require(tpl.pilot["enabled"], "pilot_only requires template pilot enabled")
        run_ns = self.namespace or tpl.namespace
        prov, spec = self._prepare_execution(tpl, provider, teacher, approved, allow_remote, strict_teacher)
        source_asset, source_info, source_keys = self._resolve_source(source, tpl, run_ns, registry, kind=tpl.kind)
        dag_digest = tpl.compile().dag["digest"]
        exec_digest = tpl.execution_plan_digest
        request_digest = digest({
            "template_digest": tpl.digest, "dag_digest": dag_digest, "execution_plan_digest": exec_digest,
            "namespace": run_ns, "source_asset_id": source_info.get("asset_id") if source_info else None,
            "source_version_id": source_info.get("version_id") if source_info else None,
        })
        all_src_ids = [r["id"] for r in source_asset.rows] if source_asset is not None else []
        source_store = {
            "info": source_info, "input_keys": sorted(source_keys),
            "pool_row_ids": all_src_ids[:64], "pool_total_rows": len(all_src_ids),
            "pool_truncated": len(all_src_ids) > 64,
        }

        with self._lock:
            existing = None
            with self._db(write=True) as db:
                row = db.execute("SELECT * FROM gen_runs WHERE project_id=? AND run_key=?",
                                 (pid, run_key)).fetchone()
                if row is not None:
                    require(row["request_digest"] == request_digest
                            and row["template_digest"] == tpl.digest and row["dag_digest"] == dag_digest,
                            "generation run_key bound to different template, execution plan or source")
                    if row["state"] == "COMPLETE":
                        out = self._terminal_result(row)
                        out["replayed"] = True
                        return out
                    if row["state"] == "PAUSED_AFTER_PILOT" and pilot_only:
                        out = self._terminal_result(row)
                        out["replayed"] = True
                        return out
                    if row["state"] != "PAUSED_AFTER_PILOT":
                        require(retry is True, "explicit retry required for failed or cancelled generation run")
                    existing = dict(row)
                else:
                    require(retry is False, "retry requires an existing failed generation run")
                    run_id = digest({"project_id": pid, "run_key": run_key})
                    now = _now()
                    try:
                        db.execute(
                            "INSERT INTO gen_runs(project_id,run_key,run_id,request_digest,template_json,"
                            "template_digest,dag_digest,execution_plan_digest,namespace,state,pilot_passed,"
                            "current_attempt,source_json,result_json,created_at,updated_at,lease_generation,"
                            "cancel_requested) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (pid, run_key, run_id, request_digest, tpl.to_json(), tpl.digest, dag_digest,
                             exec_digest, run_ns, "PENDING", 0, 0, canonical(source_store).decode(), None,
                             now, now, 0, 0))
                    except sqlite3.IntegrityError as exc:
                        raise StateConflict("concurrent generation run creation conflict") from exc

            fresh = existing if existing is not None else self._fetch_scoped(run_key, pid)
            kind = "RESUME" if fresh["state"] == "PAUSED_AFTER_PILOT" and not retry else (
                "RETRY" if existing is not None else "RUN")
            # Preflight budget covers BOTH pilot and production batches planned for this call.
            with self._db() as db:
                plan = self._plan_dispatch_sets(db, fresh, tpl, spec, kind=kind,
                                                selected_override=None, explicit_selectors=False,
                                                mode=None, pilot_only=pilot_only)
                self._check_reexecution_budget(db, fresh["run_id"], tpl,
                                               plan["pilot"] + plan["production"])
            return self._claim_and_execute(fresh, kind=kind,
                                           provider=prov, spec=spec, registry=registry or self.registry,
                                           reviewer=reviewer, check=check, instructions=None, mode=None,
                                           selected_override=None, explicit_selectors=False,
                                           pilot_only=pilot_only)

    def retry(self, key, *, project_id=None, provider=None, teacher=None, approved=False, allow_remote=False,
              batch_ids=None, registry=None, reviewer=None, check=None, strict_teacher=False, pilot_only=False):
        require(type(pilot_only) is bool, "pilot_only must be bool")
        pid = self._scope(project_id)
        row = self._fetch_scoped(key, pid)
        tpl = self._template_for_row(row)
        if pilot_only and not tpl.pilot["enabled"]:
            raise ContractError("pilot_only requires template pilot enabled")
        prov, spec = self._prepare_execution(tpl, provider, teacher, approved, allow_remote, strict_teacher)
        self._check_studio_namespace(row)
        if row["state"] == "COMPLETE":
            if batch_ids is None and not pilot_only:
                out = self._terminal_result(row)
                out["replayed"] = True
                return out
            if pilot_only and batch_ids is None:
                out = self._terminal_result(row)
                out["replayed"] = True
                return out
            raise ContractError("cannot retry batches of a COMPLETE run")
        if row["state"] == "PAUSED_AFTER_PILOT" and pilot_only and batch_ids is None:
            out = self._terminal_result(row)
            out["replayed"] = True
            return out

        prod = {b["id"]: b for b in tpl.batches}
        with self._db() as db:
            if batch_ids is not None:
                self._validate_batch_ids(batch_ids, prod)
                selected = list(dict.fromkeys(batch_ids))
                for bid in selected:
                    require(self._effective_count(db, row["run_id"], bid) < prod[bid]["count"],
                            "retry cannot target an already COMPLETE batch: " + bid)
            else:
                selected = None
            plan = self._plan_dispatch_sets(db, row, tpl, spec, kind="RETRY",
                                            selected_override=selected, explicit_selectors=selected is not None,
                                            mode=None, pilot_only=pilot_only)
            all_targets = list(dict.fromkeys(plan["pilot"] + plan["production"]))
            self._check_reexecution_budget(db, row["run_id"], tpl, all_targets)
        return self._claim_and_execute(row, kind="RETRY", provider=prov, spec=spec,
                                       registry=registry or self.registry, reviewer=reviewer, check=check,
                                       instructions=None, mode=None, selected_override=plan["production"],
                                       explicit_selectors=False, pilot_only=pilot_only,
                                       planned_pilot=plan["pilot"], clear_pilot_effective=plan["clear_pilot_effective"])

    def repair(self, key, *, project_id=None, batch_ids=None, scenario_ids=None, row_ids=None,
               instructions=None, mode=None, provider=None, teacher=None, approved=False,
               allow_remote=False, registry=None, reviewer=None, check=None, strict_teacher=False,
               pilot_only=False):
        require(type(pilot_only) is bool, "pilot_only must be bool")
        pid = self._scope(project_id)
        row = self._fetch_scoped(key, pid)
        tpl = self._template_for_row(row)
        if pilot_only and not tpl.pilot["enabled"]:
            raise ContractError("pilot_only requires template pilot enabled")
        prov, spec = self._prepare_execution(tpl, provider, teacher, approved, allow_remote, strict_teacher)
        self._check_studio_namespace(row)
        prod = {b["id"]: b for b in tpl.batches}
        explicit = batch_ids is not None or scenario_ids is not None or row_ids is not None
        with self._db() as db:
            if batch_ids is not None:
                self._validate_batch_ids(batch_ids, prod)
                selected = list(dict.fromkeys(batch_ids))
                selected = [b["id"] for b in tpl.batches if b["id"] in set(selected)]
            elif scenario_ids is not None:
                known_s = {s["id"] for s in tpl.scenarios}
                require(type(scenario_ids) in (list, tuple) and bool(scenario_ids)
                        and len(set(scenario_ids)) == len(scenario_ids)
                        and all(isinstance(s, str) and s in known_s for s in scenario_ids),
                        "scenario_ids contains unknown or invalid scenario id")
                sset = set(scenario_ids)
                selected = [b["id"] for b in tpl.batches if b["scenario_id"] in sset]
            elif row_ids is not None:
                require(type(row_ids) in (list, tuple) and bool(row_ids)
                        and len(set(row_ids)) == len(row_ids)
                        and all(isinstance(r, str) and r for r in row_ids), "invalid row_ids selector")
                row_batch = {}
                for er in db.execute("SELECT batch_id,rows_json FROM gen_batch_effective WHERE run_id=?",
                                     (row["run_id"],)).fetchall():
                    for row_obj in loads(er["rows_json"]):
                        row_batch.setdefault(row_obj["id"], er["batch_id"])
                for ba in db.execute("SELECT batch_id,rows_json FROM gen_batch_attempts WHERE run_id=?",
                                     (row["run_id"],)).fetchall():
                    for row_obj in loads(ba["rows_json"]):
                        row_batch.setdefault(row_obj["id"], ba["batch_id"])
                for rid in row_ids:
                    require(rid in row_batch, "unknown row_id selector: " + rid[:80])
                rbatch_set = {row_batch[rid] for rid in row_ids}
                selected = [b["id"] for b in tpl.batches if b["id"] in rbatch_set]
            else:
                selected = None
            if mode is not None:
                require(mode in ("fill_failed", "regenerate_batch"), "invalid repair mode")
            plan = self._plan_dispatch_sets(db, row, tpl, spec, kind="REPAIR",
                                            selected_override=selected, explicit_selectors=explicit,
                                            mode=mode, pilot_only=pilot_only)
            if selected is None and not plan["production"] and not plan["pilot"]:
                # Auto repair: fall back to any remaining incomplete production batches or pilot.
                selected_auto = [b["id"] for b in tpl.batches
                                 if self._effective_count(db, row["run_id"], b["id"]) < b["count"]]
                plan["production"] = [] if pilot_only else selected_auto
            all_targets = list(dict.fromkeys(plan["pilot"] + plan["production"]))
            require(all_targets, "targeted repair selected no affected batches")
            self._check_reexecution_budget(db, row["run_id"], tpl, all_targets)
        selectors = {"explicit": explicit, "batch_ids": list(batch_ids) if batch_ids is not None else None,
                     "scenario_ids": list(scenario_ids) if scenario_ids is not None else None,
                     "row_ids": list(row_ids) if row_ids is not None else None}
        return self._claim_and_execute(row, kind="REPAIR", provider=prov, spec=spec,
                                       registry=registry or self.registry, reviewer=reviewer, check=check,
                                       instructions=instructions, mode=mode,
                                       selected_override=plan["production"] if not pilot_only else [],
                                       explicit_selectors=explicit, pilot_only=pilot_only,
                                       planned_pilot=plan["pilot"], clear_pilot_effective=plan["clear_pilot_effective"])

    # ----- validation helpers -----

    def _check_studio_namespace(self, row):
        if self.namespace is not None:
            require(row["namespace"] == self.namespace, "studio namespace differs from run namespace")

    @staticmethod
    def _validate_batch_ids(batch_ids, prod):
        require(type(batch_ids) in (list, tuple) and bool(batch_ids)
                and len(set(batch_ids)) == len(batch_ids)
                and all(isinstance(b, str) and b in prod for b in batch_ids),
                "batch_ids contains unknown, duplicate or invalid batch id")

    @staticmethod
    def _effective_count(db, run_id, bid):
        r = db.execute("SELECT rows_json FROM gen_batch_effective WHERE run_id=? AND batch_id=?",
                       (run_id, bid)).fetchone()
        return len(loads(r["rows_json"])) if r is not None else 0

    @staticmethod
    def _check_reexecution_budget(db, run_id, tpl, selected):
        max_rounds = tpl.repair["max_rounds"]
        for bid in dict.fromkeys(selected):
            total = db.execute("SELECT COUNT(*) FROM gen_batch_attempts WHERE run_id=? AND batch_id=?",
                               (run_id, bid)).fetchone()[0]
            non_initial = max(0, total - 1)
            require(total < MAX_BATCH_ATTEMPTS, "MAX_BATCH_ATTEMPTS exhausted for batch " + bid)
            if total > 0:
                require(non_initial < max_rounds, "retry/repair max_rounds budget exhausted for batch " + bid)

    def _plan_dispatch_sets(self, db, row, tpl, spec, *, kind, selected_override,
                            explicit_selectors, mode, pilot_only):
        run_id = row["run_id"]
        teacher_digest = self._teacher_binding_digest(spec)
        pilot_binding = loads(row["pilot_binding_json"]) if row["pilot_binding_json"] else None
        pilot_ids = [b["id"] for b in tpl.pilot_batches]
        prod_ids = [b["id"] for b in tpl.batches]

        need_repilot = False
        clear_pilot = False
        if tpl.pilot["enabled"]:
            if row["pilot_passed"] and pilot_binding is not None:
                p_rows = self._collect_effective_rows(db, run_id, pilot_ids)
                same = (pilot_binding.get("teacher_spec_digest") == teacher_digest
                        and pilot_binding.get("pilot_rows_digest") == digest(p_rows) and bool(p_rows))
                need_repilot = not same
            else:
                need_repilot = True
            if need_repilot and row["pilot_passed"]:
                clear_pilot = True
                pilot_dispatch = list(pilot_ids)
            elif need_repilot:
                pilot_dispatch = [pb["id"] for pb in tpl.pilot_batches
                                  if self._effective_count(db, run_id, pb["id"]) < pb["count"]]
            else:
                pilot_dispatch = []
        else:
            pilot_dispatch = []

        if pilot_only:
            prod_dispatch = []
        elif selected_override is not None:
            ov = set(selected_override)
            prod_dispatch = [b for b in prod_ids if b in ov]
        elif kind == "RUN":
            prod_dispatch = list(prod_ids)
        else:
            prod_dispatch = [b["id"] for b in tpl.batches
                             if self._effective_count(db, run_id, b["id"]) < b["count"]]
        return {"pilot": pilot_dispatch, "production": prod_dispatch,
                "clear_pilot_effective": clear_pilot, "need_repilot": need_repilot}

    def _prepare_execution(self, tpl, provider, teacher, approved, allow_remote, strict_teacher):
        require(approved is True, "explicit approval required for generation execution")
        require(type(allow_remote) is bool, "allow_remote must be bool")
        if provider is None and teacher is not None and not isinstance(teacher, TeacherSpec):
            if hasattr(teacher, "generate"):
                provider, teacher = teacher, None
        require(provider is not None, "runtime teacher provider required")
        spec = teacher if isinstance(teacher, TeacherSpec) else teacher_spec_for(provider)
        validate_binding(spec, provider)
        spec.supports("structured_generation")
        if isinstance(spec.identity, ProviderModelRef):
            require(allow_remote is True, "explicit remote permission required for hosted/paid teacher")
        tc = tpl.teacher
        if tc.get("route_digest") is not None:
            require(provider.route_digest == tc["route_digest"], "runtime teacher route_digest mismatch")
        if tc.get("teacher_subject") is not None:
            require(spec.subject == tc["teacher_subject"], "runtime teacher subject mismatch")
        if tc.get("bound") or strict_teacher:
            if tc.get("kind") == "hosted":
                require(isinstance(spec.identity, ProviderModelRef)
                        and spec.identity.provider == tc.get("provider")
                        and spec.identity.model_id == tc.get("model"), "runtime teacher does not match template teacher")
            elif tc.get("kind") == "offline":
                require(isinstance(spec.identity, ModelRef), "bound offline template requires ModelRef teacher")
                if tc.get("identity"):
                    require(spec.identity == _model_ref_from_dict(tc["identity"]), "offline teacher identity mismatch")
        return provider, spec

    def _resolve_source(self, source, tpl, run_ns, registry, *, kind):
        if source is None:
            return None, None, set()
        reg = registry or self.registry
        asset = None
        info = None
        if isinstance(source, TextAsset):
            asset = source
            info = {"kind": "TextAsset", "asset_id": asset.identity, "version_id": None, "namespace": asset.namespace}
        elif isinstance(source, TypedDatasetRef):
            require(reg is not None, "registry required for TypedDatasetRef source")
            require(source.project == tpl.project_id and source.role == "FIT", "source ref scope mismatch")
            asset = reg.load_typed(source.project, source.version_id)
            require(asset.identity == source.asset_id and asset.namespace == source.namespace,
                    "source asset identity mismatch")
            info = {"kind": "TypedDatasetRef", "asset_id": asset.identity, "version_id": source.version_id,
                    "namespace": asset.namespace}
        elif isinstance(source, dict) and "version_id" in source:
            ref = TypedDatasetRef(**{k: source[k] for k in ("project", "namespace", "version_id", "asset_id", "role", "view")
                                     if k in source})
            return self._resolve_source(ref, tpl, run_ns, reg, kind=kind)
        elif isinstance(source, str):
            require(reg is not None, "registry required for source version_id")
            sha256(source)
            asset = reg.load_typed(tpl.project_id, source)
            info = {"kind": "version_id", "asset_id": asset.identity, "version_id": source, "namespace": asset.namespace}
        else:
            raise ContractError("unsupported source binding")
        require(asset.project == tpl.project_id and asset.role == "FIT" and asset.namespace == run_ns,
                "source asset must be same-project FIT in run namespace")
        require(asset.kind == kind, "source asset kind must match generation kind")
        keys = {_input_key(kind, r.get("direction"), r) for r in asset.rows}
        return asset, info, keys

    def _build_asset(self, tpl, run_row, base_rows):
        source_digest = digest({"generation_run": run_row["run_id"]})
        return import_rows(tpl.project_id, run_row["namespace"], tpl.kind, "FIT", source_digest, base_rows)

    # ----- lease / generation fencing -----

    def _check_lease_tx(self, db, run_id, owner, generation):
        row = db.execute("SELECT state,owner,lease_generation,cancel_requested FROM gen_runs WHERE run_id=?",
                         (run_id,)).fetchone()
        if row is None or row["state"] != "RUNNING" or row["owner"] != owner or row["lease_generation"] != generation:
            raise StateConflict("generation lease is stale or not owned by this worker")
        return row

    def _claim_and_execute(self, run_row, *, kind, provider, spec, registry, reviewer, check,
                           instructions, mode, selected_override, explicit_selectors=False,
                           pilot_only=False, planned_pilot=None, clear_pilot_effective=None):
        run_id = run_row["run_id"]
        tpl_for_budget = self._template_for_row(run_row)
        with self._db(write=True) as db:
            fresh = db.execute("SELECT * FROM gen_runs WHERE run_id=?", (run_id,)).fetchone()
            plan_b = None
            if planned_pilot is None or clear_pilot_effective is None:
                plan_b = self._plan_dispatch_sets(
                    db, fresh, tpl_for_budget, spec, kind=kind,
                    selected_override=selected_override, explicit_selectors=explicit_selectors,
                    mode=mode, pilot_only=pilot_only)
                planned_pilot = plan_b["pilot"]
                clear_pilot_effective = plan_b["clear_pilot_effective"]
            # Enforce pilot+production budget again inside claim write transaction before any attempt row.
            prod_budget = plan_b["production"] if plan_b is not None else list(selected_override or ())
            self._check_reexecution_budget(db, run_id, tpl_for_budget,
                                           list(planned_pilot) + prod_budget)
            require(fresh is not None, "generation run disappeared")
            now_epoch = time.time()
            now_iso = _now()
            if fresh["state"] == "RUNNING":
                exp = fresh["lease_expires_at"]
                if exp is not None and exp > now_epoch:
                    raise StateConflict("generation run lease is actively held by another worker")
            # Expired RUNNING (crashed owner) or terminal/PENDING -> advance generation via CAS.
            new_gen = fresh["lease_generation"] + 1
            new_n = fresh["current_attempt"] + 1
            clear_cancel = 0 if fresh["state"] in ("FAILED", "CANCELLED") else fresh["cancel_requested"]
            changed = db.execute(
                "UPDATE gen_runs SET state='RUNNING',current_attempt=?,lease_generation=?,owner=?,"
                "lease_expires_at=?,result_json=NULL,cancel_requested=?,updated_at=? WHERE run_id=? AND lease_generation=?",
                (new_n, new_gen, self._owner, now_epoch + self.lease_ttl, clear_cancel, now_iso, run_id,
                 fresh["lease_generation"])).rowcount
            if changed != 1:
                raise StateConflict("generation run lease CAS conflict")
            # Only superseded RUNNING attempts can be interrupted (trigger forbids touching terminal rows).
            db.execute("UPDATE gen_attempts SET state='INTERRUPTED',finished_at=? WHERE run_id=? AND state='RUNNING'",
                       (now_iso, run_id))
            attempt_id = digest({"run": run_id, "n": new_n, "gen": new_gen})
            selection = {"kind": kind, "mode": mode,
                         "selected_override": selected_override, "pilot_only": pilot_only,
                         "planned_pilot": list(planned_pilot),
                         "clear_pilot_effective": bool(clear_pilot_effective),
                         "instructions_digest": digest(instructions) if instructions else None}
            db.execute(
                "INSERT INTO gen_attempts(attempt_id,run_id,n,lease_generation,kind,state,dag_digest,"
                "execution_plan_digest,template_digest,selection_json,summary_json,candidate_json,"
                "created_at,finished_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
                (attempt_id, run_id, new_n, new_gen, kind, "RUNNING", fresh["dag_digest"],
                 fresh["execution_plan_digest"], fresh["template_digest"], canonical(selection).decode(),
                 "{}", None, now_iso))
            claimed_row = db.execute("SELECT * FROM gen_runs WHERE run_id=?", (run_id,)).fetchone()
            run_snapshot = dict(claimed_row)

        try:
            return self._execute_attempt(run_snapshot, attempt_id=attempt_id, attempt_no=new_n,
                                         generation=new_gen, kind=kind, provider=provider, spec=spec,
                                         registry=registry, reviewer=reviewer, check=check,
                                         instructions=instructions, mode=mode,
                                         selected_override=selected_override,
                                         explicit_selectors=explicit_selectors, pilot_only=pilot_only,
                                         planned_pilot=list(planned_pilot),
                                         clear_pilot_effective=bool(clear_pilot_effective))
        except StateConflict:
            # Stale lease loser must never overwrite the current owner's run or attempts.
            raise
        except Exception as exc:
            # Fenced failure finalization: only the still-active lease owner may record failure.
            self._finalize_exception_fenced(run_snapshot, attempt_id, new_n, new_gen, exc)
            raise

    def _finalize_exception_fenced(self, run_row, attempt_id, attempt_no, generation, exc):
        run_id = run_row["run_id"]
        tpl = self._template_for_row(run_row)
        now_iso = _now()
        failure_result = {
            "project_id": run_row["project_id"], "run_id": run_id, "run_key": run_row["run_key"],
            "state": "FAILED", "failed_stage": "internal", "failed_batches": [],
            "template_id": tpl.template_id, "template_revision": tpl.revision,
            "template_digest": tpl.digest, "dag_digest": run_row["dag_digest"],
            "template_dag_digest": run_row["dag_digest"], "execution_plan_digest": run_row["execution_plan_digest"],
            "attempt": attempt_no, "attempt_id": attempt_id,
            "candidate": None, "version_id": None, "typed_ref": None,
            "error_type": type(exc).__name__, "error_detail": _safe_error_text(exc),
            "review": {"semantic_quality": "NOT_EVALUATED", "error_type": type(exc).__name__},
            "replayed": False, "training_authorized": False, "data_admission": "UNKNOWN",
        }
        with self._db(write=True) as db:
            cur = db.execute(
                "UPDATE gen_runs SET state='FAILED',result_json=?,lease_expires_at=NULL,updated_at=? "
                "WHERE run_id=? AND state='RUNNING' AND owner=? AND lease_generation=?",
                (canonical(failure_result).decode(), now_iso, run_id, self._owner, generation))
            if cur.rowcount == 1:
                db.execute(
                    "UPDATE gen_attempts SET state='FAILED',summary_json=?,candidate_json=NULL,finished_at=? "
                    "WHERE attempt_id=? AND state='RUNNING'",
                    (canonical({"state": "FAILED", "error_type": type(exc).__name__,
                                "error_detail": _safe_error_text(exc)}).decode(), now_iso, attempt_id))

    # ----- teacher binding digest -----

    @staticmethod
    def _teacher_binding_digest(spec):
        return digest({"subject": spec.subject, "route_digest": spec.route_digest,
                       "identity": asdict(spec.identity), "adapter_version": spec.adapter_version})

    # ----- main attempt state machine -----

    def _execute_attempt(self, run_row, *, attempt_id, attempt_no, generation, kind, provider, spec,
                         registry, reviewer, check, instructions, mode, selected_override,
                         explicit_selectors=False, pilot_only=False, planned_pilot=None,
                         clear_pilot_effective=False):
        run_id = run_row["run_id"]
        tpl = self._template_for_row(run_row)
        require(tpl.execution_plan_digest == run_row["execution_plan_digest"], "execution plan digest drift")
        run_ns = run_row["namespace"]
        source_store = loads(run_row["source_json"])
        source_info = source_store["info"]
        pool_ids = list(source_store.get("pool_row_ids") or [])
        source_pool = ({
            "kind": "source_fit_pool", "source_version_id": source_info.get("version_id"),
            "source_asset_id": source_info.get("asset_id"), "pool_row_ids": pool_ids,
            "pool_total_rows": source_store.get("pool_total_rows", len(pool_ids)),
            "pool_truncated": bool(source_store.get("pool_truncated", False)),
            "pool_digest": digest({"source_version_id": source_info.get("version_id"),
                                  "pool_row_ids": pool_ids}),
        } if pool_ids else None)
        pool_digest = source_pool["pool_digest"] if source_pool else None
        source_keys = set(source_store["input_keys"]) if (tpl.dedup["enabled"] and tpl.dedup["exclude_source_inputs"]) else set()
        prior_published_version = run_row["published_version_id"]

        cancelled = False
        abort_reason = None

        def still_running():
            nonlocal cancelled, abort_reason
            if cancelled:
                return False
            try:
                with self._db(write=True) as db:
                    r = self._check_lease_tx(db, run_id, self._owner, generation)
                    db.execute("UPDATE gen_runs SET lease_expires_at=?,updated_at=? WHERE run_id=?",
                               (time.time() + self.lease_ttl, _now(), run_id))
                    cancel_flag = bool(r["cancel_requested"])
            except StateConflict:
                raise
            if cancel_flag:
                cancelled = True
                abort_reason = "CANCEL_REQUESTED"
                return False
            if check is not None:
                try:
                    ok = check()
                except Exception as exc:
                    ok = False
                    abort_reason = "CHECK_" + type(exc).__name__
                if ok is False:
                    self._persist_cancel_flag(run_id)
                    cancelled = True
                    abort_reason = abort_reason or "CHECK_STOPPED"
                    return False
            return True

        prod_batches = tpl.batches
        prod_ids = [b["id"] for b in prod_batches]
        pilot_batches = tpl.pilot_batches
        pilot_ids = [b["id"] for b in pilot_batches]
        dispatched_pilot = []
        dispatched_prod = []
        pilot_gate_failed = False
        pilot_binding = loads(run_row["pilot_binding_json"]) if run_row["pilot_binding_json"] else None

        if clear_pilot_effective:
            with self._db(write=True) as db:
                self._check_lease_tx(db, run_id, self._owner, generation)
                db.execute("DELETE FROM gen_batch_effective WHERE run_id=? AND batch_id LIKE 'p%'", (run_id,))
                db.execute("UPDATE gen_runs SET pilot_passed=0,pilot_binding_json=NULL WHERE run_id=?", (run_id,))
                pilot_binding = None

        # 1. Pilot gate (planned_pilot preflighted and budget-checked before claim/provider calls).
        if not tpl.pilot["enabled"]:
            pilot_summary = {"enabled": False, "state": "DISABLED", "passed": True, "planned": 0,
                             "accepted": 0, "accept_rate": None, "batch_ids": [],
                             "teacher_subject": spec.subject, "teacher_identity": asdict(spec.identity),
                             "route_digest": spec.route_digest, "receipt_digest": None,
                             "reviewer": self._empty_reviewer_summary()}
            pilot_binding = None
            with self._db(write=True) as db:
                self._check_lease_tx(db, run_id, self._owner, generation)
                db.execute("UPDATE gen_runs SET pilot_passed=1 WHERE run_id=?", (run_id,))
        else:
            p_list = list(planned_pilot or [])
            if p_list:
                for pb in pilot_batches:
                    if pb["id"] not in p_list:
                        continue
                    if not still_running():
                        break
                    pass_kind = "initial" if kind == "RUN" else "retry"
                    self._execute_one_batch(
                        tpl, run_id, run_ns, run_attempt=attempt_no, generation=generation, batch=pb,
                        target_count=pb["count"], stage="pilot", pass_kind=pass_kind, provider=provider,
                        spec=spec, source_keys=source_keys, instructions=None, merge_keep_good=True,
                        other_scope_ids=pilot_ids, pool_ids=pool_ids, pool_digest=pool_digest)
                    dispatched_pilot.append(pb["id"])

            if cancelled:
                pilot_summary = {"enabled": True, "state": "CANCELLED", "passed": False,
                                 "planned": tpl.pilot["count"], "accepted": 0, "batch_ids": pilot_ids,
                                 "teacher_subject": spec.subject, "teacher_identity": asdict(spec.identity),
                                 "route_digest": spec.route_digest}
            else:
                with self._db() as db:
                    p_rows_now = self._collect_effective_rows(db, run_id, pilot_ids)
                teacher_digest_now = self._teacher_binding_digest(spec)
                reuse_valid_pilot = bool(
                    not p_list and not clear_pilot_effective and pilot_binding
                    and pilot_binding.get("teacher_spec_digest") == teacher_digest_now
                    and pilot_binding.get("pilot_rows_digest") == digest(p_rows_now)
                    and bool(p_rows_now))
                if reuse_valid_pilot:
                    pilot_summary = {
                        "enabled": True, "state": "PASSED", "passed": True, "planned": tpl.pilot["count"],
                        "accepted": len(p_rows_now), "accept_rate": len(p_rows_now) / max(1, tpl.pilot["count"]),
                        "teacher_subject": pilot_binding["teacher_subject"],
                        "teacher_identity": pilot_binding["teacher_identity"],
                        "route_digest": pilot_binding["route_digest"],
                        "receipt_digest": pilot_binding["binding_digest"],
                        "reused": True, "batch_ids": pilot_ids, "reviewer": self._empty_reviewer_summary(),
                    }
                else:
                    pilot_eval = self._review_pilot_cohort(tpl, run_id, self._owner, generation, attempt_no,
                                                          pilot_ids, reviewer)
                    passed = (pilot_eval["accepted"] >= tpl.pilot["min_accept_count"] and
                              pilot_eval["accept_rate"] >= tpl.pilot["min_accept_rate"] - 1e-12 and
                              pilot_eval["reviewer_ok"] and not pilot_eval["near_scan_truncated"] and
                              not pilot_eval["reviewer_required_unmet"])
                    pilot_summary = {
                        "enabled": True, "state": "PASSED" if passed else "FAILED", "passed": passed,
                        "planned": tpl.pilot["count"], "accepted": pilot_eval["accepted"],
                        "accept_rate": pilot_eval["accept_rate"], "min_accept_rate": tpl.pilot["min_accept_rate"],
                        "near_scan_truncated": pilot_eval["near_scan_truncated"],
                        "reviewer": pilot_eval["reviewer"], "reviewer_required_unmet": pilot_eval["reviewer_required_unmet"],
                        "quarantined_items": pilot_eval["quarantined_items"],
                        "teacher_subject": spec.subject, "teacher_identity": asdict(spec.identity),
                        "route_digest": spec.route_digest, "batch_ids": pilot_ids, "reused": False,
                    }
                    if passed:
                        pbinding = {
                            "teacher_spec_digest": teacher_digest_now, "teacher_subject": spec.subject,
                            "route_digest": spec.route_digest, "teacher_identity": asdict(spec.identity),
                            "pilot_rows_digest": pilot_eval["pilot_rows_digest"],
                            "pilot_attempt": attempt_no, "receipt_digests": pilot_eval["receipt_digests"],
                        }
                        pbinding["binding_digest"] = digest(pbinding)
                        pilot_summary["receipt_digest"] = pbinding["binding_digest"]
                        with self._db(write=True) as db:
                            self._check_lease_tx(db, run_id, self._owner, generation)
                            db.execute("UPDATE gen_runs SET pilot_passed=1,pilot_binding_json=? WHERE run_id=?",
                                       (canonical(pbinding).decode(), run_id))
                        pilot_binding = pbinding
                    else:
                        pilot_gate_failed = True
                        pilot_summary["receipt_digest"] = None
                        pilot_binding = None

        # 2. Production batches: selected production planned in preflight (empty when pilot_only).
        selected_prod = [] if (pilot_only or cancelled or pilot_gate_failed) else list(selected_override or [])
        if not pilot_only and not cancelled and not pilot_gate_failed and selected_override is None and kind == "RUN":
            selected_prod = list(prod_ids)
        if not pilot_only and not cancelled and not pilot_gate_failed and selected_override is None and kind != "RUN":
            with self._db() as db:
                selected_prod = [b["id"] for b in prod_batches
                                 if self._effective_count(db, run_id, b["id"]) < b["count"]]
        # When pilot_only False and preflight computed selected_override, ensure auto incomplete set matches:
        if not pilot_only and not cancelled and not pilot_gate_failed and selected_override == [] and kind not in ("RUN", "RESUME") and not explicit_selectors:
            selected_prod = []

        explicit_sel = bool(kind == "REPAIR" and explicit_selectors)
        for bid in selected_prod:
            if not still_running():
                break
            b = next(x for x in prod_batches if x["id"] == bid)
            with self._db() as db:
                good_count = self._effective_count(db, run_id, bid)
            complete_already = good_count >= b["count"]
            effective_mode = mode or tpl.repair["mode"]
            if effective_mode == "regenerate_batch":
                keep_good = False
            elif kind != "REPAIR":
                keep_good = True
            elif complete_already and explicit_sel:
                keep_good = False
            else:
                keep_good = True
            pass_kind = "initial" if kind == "RUN" else ("repair" if kind == "REPAIR" else "retry")
            other_ids = [x for x in prod_ids if x != bid]
            extra_other_rows = []
            if tpl.pilot["enabled"] and tpl.pilot["include_in_candidate"]:
                with self._db() as db:
                    extra_other_rows = self._collect_effective_rows(db, run_id, pilot_ids)
            self._execute_one_batch(
                tpl, run_id, run_ns, run_attempt=attempt_no, generation=generation, batch=b,
                target_count=b["count"], stage="repair" if kind == "REPAIR" else "generate",
                pass_kind=pass_kind, provider=provider, spec=spec, source_keys=source_keys,
                instructions=instructions if kind == "REPAIR" else None, merge_keep_good=keep_good,
                other_scope_ids=other_ids, extra_other_rows=extra_other_rows, pool_ids=pool_ids, pool_digest=pool_digest)
            dispatched_prod.append(bid)

        still_running()
        return self._assemble_review_and_finalize(
            run_row, tpl, attempt_id=attempt_id, attempt_no=attempt_no, generation=generation, kind=kind,
            spec=spec, registry=registry, reviewer=reviewer, cancelled=cancelled, abort_reason=abort_reason,
            pilot_gate_failed=pilot_gate_failed, pilot_summary=pilot_summary, pilot_binding=pilot_binding,
            dispatched_pilot=dispatched_pilot, dispatched_prod=dispatched_prod,
            prior_published_version=prior_published_version, pilot_only=pilot_only)

    @staticmethod
    def _empty_reviewer_summary():
        return {"invoked": False, "rows_presented": 0, "rows_reviewed": 0, "coverage": 0.0,
                "verdict": "NONE", "verdicts": []}

    @staticmethod
    def _collect_effective_rows(db, run_id, batch_ids):
        rows = []
        for bid in batch_ids:
            r = db.execute("SELECT rows_json FROM gen_batch_effective WHERE run_id=? AND batch_id=?",
                           (run_id, bid)).fetchone()
            if r is not None:
                rows.extend(loads(r["rows_json"]))
        return rows

    # ----- reviewer callback and cohort review -----

    def _call_reviewer(self, reviewer, tpl, *, stage, batch_id, run_attempt, rows):
        if reviewer is None:
            return self._empty_reviewer_summary(), list(rows), [], True
        ctx_rows = [dict(r) for r in rows]
        total = len(ctx_rows)
        try:
            raw_v = reviewer({"project_id": tpl.project_id, "template_digest": tpl.digest,
                              "kind": tpl.kind, "stage": stage, "batch_id": batch_id,
                              "run_attempt": run_attempt, "rows": ctx_rows})
        except Exception as exc:
            raw_v = {"verdict": "FAIL", "reviewer": "callback_error", "error_detail": _safe_error_text(exc)}
        safe_raw = _safe_json_record(raw_v)
        raw_v = safe_raw if type(safe_raw) is dict else {}
        verdict = str(raw_v.get("verdict", "PASS")).upper()
        if verdict not in {"PASS", "FAIL", "REVIEW"}:
            verdict = "FAIL"
        valid_ids = {r["id"] for r in ctx_rows}
        reject_ids = {x for x in (raw_v.get("reject_ids") or ()) if isinstance(x, str)} & valid_ids
        reasons_raw = raw_v.get("reasons") if type(raw_v.get("reasons")) is dict else {}
        reasons = {}
        for rid in reject_ids:
            codes = reasons_raw.get(rid) or ["REVIEWER_REJECTED"]
            if isinstance(codes, str):
                codes = [codes]
            reasons[rid] = [_safe_code(c) for c in list(codes)[:20]] or ["REVIEWER_REJECTED"]
        overall_block = verdict in ("FAIL", "REVIEW") and not reject_ids
        if overall_block:
            reject_ids = set(valid_ids)
            for rid in reject_ids:
                reasons[rid] = ["REVIEWER_OVERALL_" + verdict]
        keep = []
        rejected_records = []
        for r in ctx_rows:
            rid = r["id"]
            if rid in reject_ids:
                rejected_records.append({"row_id": rid, "batch_id": batch_id,
                                         "reasons": reasons.get(rid, ["REVIEWER_REJECTED"]),
                                         "item": dict(r), "codes": reasons.get(rid, ["REVIEWER_REJECTED"]),
                                         "verdict": verdict, "source": "reviewer"})
            else:
                keep.append(r)
        record = {
            "verdict": verdict, "reviewer": str(raw_v.get("reviewer", "callback"))[:120],
            "reject_ids": sorted(reject_ids), "reasons": reasons, "digest": digest(safe_raw), "raw": safe_raw,
        }
        if "error_detail" in raw_v:
            record["error_detail"] = raw_v["error_detail"]
        summary = {
            "invoked": True, "rows_presented": total, "rows_reviewed": total,
            "coverage": 1.0, "verdict": verdict, "verdicts": [record],
        }
        reviewer_ok = (not overall_block) and verdict != "REVIEW"
        return summary, keep, rejected_records, reviewer_ok

    def _review_pilot_cohort(self, tpl, run_id, owner, generation, attempt_no, pilot_ids, reviewer):
        with self._db() as db:
            eff_map = self._all_effective_map(db, run_id, pilot_ids)
            run_row = db.execute("SELECT namespace FROM gen_runs WHERE run_id=?", (run_id,)).fetchone()
        ns = run_row["namespace"]
        pilot_rows = []
        row_batch = {}
        for pid in pilot_ids:
            eff = eff_map.get(pid)
            if eff is not None:
                for r in loads(eff["rows_json"]):
                    pilot_rows.append(r)
                    row_batch[r["id"]] = pid
        if not pilot_rows:
            return {"accepted": 0, "accept_rate": 0.0, "reviewer_ok": not tpl.review["reviewer_required"],
                    "near_scan_truncated": False, "reviewer": self._empty_reviewer_summary(),
                    "reviewer_required_unmet": tpl.review["reviewer_required"],
                    "quarantined_items": [], "pilot_rows_digest": digest([]),
                    "receipt_digests": [], "cancelled": False}

        review_cfg = tpl.review
        tmp_asset = import_rows(tpl.project_id, ns, tpl.kind, "FIT", digest({"pilot_screen": run_id}), pilot_rows)
        _, srep = screen(tmp_asset, near_threshold=review_cfg["near_threshold"],
                         check_language=review_cfg["check_language"])
        decisions = {d["id"]: d for d in srep["decisions"]}
        screened = []
        quarantined = []
        for r in pilot_rows:
            dec = decisions.get(r["id"])
            status = dec["status"] if dec else "REJECT"
            reasons = list(dec["reasons"]) if dec else ["SCREEN_MISSING"]
            if status == "REJECT" or (status == "REVIEW" and not review_cfg["accept_review_items"]):
                quarantined.append({"row_id": r["id"], "batch_id": row_batch[r["id"]], "reasons": reasons,
                                    "item": dict(r), "codes": reasons, "screen_status": status, "source": "screen"})
            else:
                screened.append(r)
        reviewer_summary, after_reviewer, reviewer_rejected, reviewer_ok = self._call_reviewer(
            reviewer, tpl, stage="pilot_review", batch_id=None, run_attempt=attempt_no, rows=screened)
        surviving = after_reviewer
        with self._db(write=True) as db:
            self._check_lease_tx(db, run_id, owner, generation)
            for pid in pilot_ids:
                surv_pid = [r for r in surviving if row_batch.get(r["id"]) == pid]
                eff = db.execute("SELECT * FROM gen_batch_effective WHERE run_id=? AND batch_id=?",
                                 (run_id, pid)).fetchone()
                if eff is not None and surv_pid != loads(eff["rows_json"]):
                    sources = loads(eff["row_sources_json"])
                    kept_sources = {r["id"]: sources[r["id"]] for r in surv_pid if r["id"] in sources}
                    st = "COMPLETE" if len(surv_pid) >= self._batch_target(tpl, pid) else (
                        "PARTIAL" if surv_pid else "FAILED")
                    db.execute("UPDATE gen_batch_effective SET rows_json=?,row_sources_json=?,state=?,updated_at=? "
                               "WHERE run_id=? AND batch_id=?",
                               (canonical(surv_pid).decode(), canonical(kept_sources).decode(), st, _now(), run_id, pid))
        unmet = bool(review_cfg["reviewer_required"] and reviewer is None)
        receipts = []
        for pid in pilot_ids:
            eff = eff_map.get(pid)
            if eff is not None:
                for s in loads(eff["row_sources_json"]).values():
                    if isinstance(s.get("result_digest"), str):
                        receipts.append(s["result_digest"])
        return {
            "accepted": len(surviving), "accept_rate": len(surviving) / max(1, tpl.pilot["count"]),
            "reviewer_ok": reviewer_ok and not unmet,
            "near_scan_truncated": bool(srep["near_scan_truncated"]),
            "reviewer": reviewer_summary, "reviewer_required_unmet": unmet,
            "quarantined_items": quarantined + reviewer_rejected,
            "pilot_rows_digest": digest(surviving), "receipt_digests": sorted(set(receipts)),
            "cancelled": False,
        }

    @staticmethod
    def _batch_target(tpl, bid):
        for b in tpl.batches:
            if b["id"] == bid:
                return b["count"]
        for b in tpl.pilot_batches:
            if b["id"] == bid:
                return b["count"]
        return 1

    @staticmethod
    def _all_effective_map(db, run_id, batch_ids):
        out = {}
        for bid in batch_ids:
            r = db.execute("SELECT * FROM gen_batch_effective WHERE run_id=? AND batch_id=?",
                           (run_id, bid)).fetchone()
            if r is not None:
                out[bid] = r
        return out

    # ----- final assembly, global review over ALL rows, atomic arbitration & publish -----

    def _assemble_review_and_finalize(self, run_row, tpl, *, attempt_id, attempt_no, generation, kind,
                                      spec, registry, reviewer, cancelled, abort_reason, pilot_gate_failed,
                                      pilot_summary, pilot_binding, dispatched_pilot, dispatched_prod,
                                      prior_published_version, pilot_only=False):
        run_id = run_row["run_id"]
        run_ns = run_row["namespace"]
        review_cfg = tpl.review
        reg = registry if registry is not None else self.registry
        src_store_prov = loads(run_row["source_json"])
        src_info_prov = src_store_prov.get("info") or {}
        pool_ids_prov = list(src_store_prov.get("pool_row_ids") or [])
        source_pool_for_prov = ({
            "kind": "source_fit_pool", "source_version_id": src_info_prov.get("version_id"),
            "source_asset_id": src_info_prov.get("asset_id"), "pool_row_ids": pool_ids_prov,
            "pool_total_rows": src_store_prov.get("pool_total_rows", len(pool_ids_prov)),
            "pool_truncated": bool(src_store_prov.get("pool_truncated", False)),
            "pool_digest": digest({"source_version_id": src_info_prov.get("version_id"),
                                  "pool_row_ids": pool_ids_prov}),
        } if pool_ids_prov else None)
        prod_ids = [b["id"] for b in tpl.batches]
        pilot_ids = [b["id"] for b in tpl.pilot_batches]

        asset = None
        candidate_info = None
        parent_versions = []
        pub_kind = "IMPORT"
        pub_operation = "generation_studio_root_candidate"
        all_final_base = []
        row_sources_final = {}
        batch_sources = {}
        prod_summary = []
        failed_batches = []

        if not cancelled and not pilot_gate_failed and not pilot_only:
            with self._db() as db:
                eff_prod = self._all_effective_map(db, run_id, prod_ids)
                eff_pilot = self._all_effective_map(db, run_id, pilot_ids)

            assembled = []
            row_batch = {}
            for b in tpl.batches:
                eff = eff_prod.get(b["id"])
                rows = loads(eff["rows_json"]) if eff is not None else []
                for r in rows:
                    assembled.append(r)
                    row_batch[r["id"]] = b["id"]
            include_pilot = bool(tpl.pilot["enabled"] and pilot_summary.get("passed")
                                 and tpl.pilot["include_in_candidate"])
            if include_pilot:
                for pbid in pilot_ids:
                    eff = eff_pilot.get(pbid)
                    rows = loads(eff["rows_json"]) if eff is not None else []
                    for r in rows:
                        assembled.append(r)
                        row_batch[r["id"]] = pbid

            deduped = []
            seen_ik = set()
            assembly_dup_items = []
            for r in assembled:
                ik = _input_key(tpl.kind, r.get("direction"), r) if tpl.dedup["enabled"] else r["id"]
                if ik in seen_ik:
                    assembly_dup_items.append({"row_id": r["id"], "batch_id": row_batch[r["id"]],
                                               "item": dict(r), "codes": ["EXACT_DUPLICATE"],
                                               "reasons": ["EXACT_DUPLICATE"],
                                               "source": "final_assembly_dedup"})
                else:
                    seen_ik.add(ik)
                    deduped.append(r)

            near_scan_truncated = False
            near_comparisons = 0
            screen_summary = None
            screen_reason_counts = {}
            quarantined = []
            screened_ok = []
            if deduped:
                asset0 = self._build_asset(tpl, run_row, deduped)
                _, srep = screen(asset0, near_threshold=review_cfg["near_threshold"],
                                 check_language=review_cfg["check_language"])
                near_scan_truncated = bool(srep["near_scan_truncated"])
                near_comparisons = srep["near_comparisons"]
                screen_reason_counts = srep["reason_counts"]
                screen_summary = {"report_id": srep["report_id"], "input_accepted": srep["accepted"],
                                  "input_review": srep["review"], "input_rejected": srep["rejected"],
                                  "reason_counts": srep["reason_counts"], "candidate_id": srep["candidate_id"]}
                decisions = {d["id"]: d for d in srep["decisions"]}
                for r in deduped:
                    dec = decisions.get(r["id"])
                    st = dec["status"] if dec else "REJECT"
                    reasons = list(dec["reasons"]) if dec else ["SCREEN_MISSING"]
                    if st == "REJECT" or (st == "REVIEW" and not review_cfg["accept_review_items"]):
                        quarantined.append({"row_id": r["id"], "batch_id": row_batch[r["id"]],
                                            "reasons": reasons, "codes": reasons, "screen_status": st,
                                            "item": dict(r), "source": "global_screen"})
                    else:
                        screened_ok.append(r)

            reviewer_summary, final_surviving, reviewer_rejected, _ = self._call_reviewer(
                reviewer, tpl, stage="candidate_review", batch_id=None, run_attempt=attempt_no, rows=screened_ok)
            reviewer_required_unmet = bool(review_cfg["reviewer_required"] and reviewer is None)
            all_quarantined = assembly_dup_items + quarantined + reviewer_rejected

            surv_prod_by_batch = {bid: [] for bid in prod_ids}
            for r in final_surviving:
                b_id = row_batch.get(r["id"])
                if b_id in surv_prod_by_batch:
                    surv_prod_by_batch[b_id].append(r)

            # Persist post-review surviving rows for production batches (fenced), so next repair targets
            # batches whose previously carried-over rows were quarantined by global review.
            with self._db(write=True) as db:
                self._check_lease_tx(db, run_id, self._owner, generation)
                for b in tpl.batches:
                    bid = b["id"]
                    eff = db.execute("SELECT * FROM gen_batch_effective WHERE run_id=? AND batch_id=?",
                                     (run_id, bid)).fetchone()
                    new_rows = surv_prod_by_batch[bid]
                    if eff is not None:
                        old_rows = loads(eff["rows_json"])
                        if old_rows != new_rows:
                            old_sources = loads(eff["row_sources_json"])
                            new_sources = {r["id"]: old_sources[r["id"]] for r in new_rows if r["id"] in old_sources}
                            removed_codes = sorted({c for q in all_quarantined if q.get("batch_id") == bid
                                                    for c in (q.get("reasons") or q.get("codes") or ["QUARANTINED"])})
                            merged_find = loads(eff["findings_json"]) + [
                                {"code": _safe_code(c), "batch_id": bid, "source": "global_review"}
                                for c in removed_codes]
                            st = "COMPLETE" if len(new_rows) == b["count"] else ("PARTIAL" if new_rows else "FAILED")
                            db.execute("UPDATE gen_batch_effective SET rows_json=?,row_sources_json=?,state=?,"
                                       "findings_json=?,updated_at=? WHERE run_id=? AND batch_id=?",
                                       (canonical(new_rows).decode(), canonical(new_sources).decode(), st,
                                        canonical(merged_find).decode(), _now(), run_id, bid))

            with self._db() as db:
                eff_prod_final = self._all_effective_map(db, run_id, prod_ids)
                eff_pilot_final = self._all_effective_map(db, run_id, pilot_ids)
            surviving_ids = {r["id"] for r in final_surviving}
            for b in tpl.batches:
                bid = b["id"]
                eff = eff_prod_final.get(bid)
                rows = loads(eff["rows_json"]) if eff is not None else []
                sources = loads(eff["row_sources_json"]) if eff is not None else {}
                target = b["count"]
                st = "COMPLETE" if len(rows) == target else ("PARTIAL" if rows else ("PENDING" if eff is None else "FAILED"))
                if st != "COMPLETE":
                    failed_batches.append(bid)
                entry = self._batch_summary_entry(b, eff, rows, st, target, bid not in dispatched_prod)
                prod_summary.append(entry)
                srcs = []
                for r in rows:
                    all_final_base.append(r)
                    if r["id"] in sources:
                        row_sources_final[r["id"]] = sources[r["id"]]
                        srcs.append(sources[r["id"]])
                batch_sources[bid] = {
                    "target": target, "accepted": len(rows), "state": st,
                    "reused": bid not in dispatched_prod, "contributors": self._unique_contributors(srcs),
                }
            pilot_kept_count = 0
            if include_pilot:
                for pbid in pilot_ids:
                    eff = eff_pilot_final.get(pbid)
                    rows = loads(eff["rows_json"]) if eff is not None else []
                    sources = loads(eff["row_sources_json"]) if eff is not None else {}
                    for r in rows:
                        if r["id"] in surviving_ids:
                            all_final_base.append(r)
                            if r["id"] in sources:
                                row_sources_final[r["id"]] = sources[r["id"]]
                            pilot_kept_count += 1
                pilot_summary["accepted_in_candidate"] = pilot_kept_count

            target_total = tpl.total_count + (tpl.pilot["count"] if include_pilot else 0)
            complete_ok = (not failed_batches and pilot_summary.get("passed") and not reviewer_required_unmet
                           and len(all_final_base) == target_total and not near_scan_truncated)
            run_state = "COMPLETE" if complete_ok else "FAILED"
            failed_stage = None if complete_ok else ("generate" if failed_batches else "review")

            if all_final_base:
                asset, parent_versions, pub_kind, pub_operation = self._materialize_candidate_asset(
                    tpl, run_row, all_final_base, row_sources_final, reg)
                row_sources_final = {r["id"]: row_sources_final[r["id"]] for r in asset.rows
                                     if r["id"] in row_sources_final}

            reason_counts = Counter()
            for ps in prod_summary:
                for f in ps["findings"]:
                    if f.get("code"):
                        reason_counts[f["code"]] += 1
            for code, n in screen_reason_counts.items():
                reason_counts[code] += n
            for q in all_quarantined:
                for c in q.get("codes", []):
                    reason_counts[c] += 1

            provider_errors = sorted({
                v for ps in prod_summary for f in ps["findings"]
                for v in (f.get("provider_error"), f.get("error_detail")) if isinstance(v, str) and v
            })
            review_info = {
                "input_rows": len(assembled), "rows": len(all_final_base), "accepted": len(all_final_base),
                "reason_counts": dict(sorted(reason_counts.items())),
                "quarantined_items": all_quarantined, "quarantined_count": len(all_quarantined),
                "screen": screen_summary, "near_scan_truncated": near_scan_truncated,
                "near_scan_complete": not near_scan_truncated, "near_comparisons": near_comparisons,
                "reviewer": reviewer_summary, "reviewer_required_unmet": reviewer_required_unmet,
                "provider_errors": provider_errors,
                "semantic_quality": "NOT_EVALUATED", "data_admission": "UNKNOWN", "training_authorized": False,
            }
            candidate_info = {
                "asset_id": asset.identity if asset is not None else None,
                "candidate_id": asset.identity if asset is not None else None,
                "version_id": None, "published": False,
                "state": "COMPLETE" if run_state == "COMPLETE" else "PARTIAL",
                "kind": tpl.kind, "role": "FIT", "rows": len(all_final_base), "target_rows": target_total,
                "complete": run_state == "COMPLETE",
                "logical_digest": asset.logical_digest if asset is not None else digest([]),
                "prior_candidate_version_id": prior_published_version,
                "parent_versions": parent_versions, "lineage_kind": pub_kind,
                "source_version_id": (loads(run_row["source_json"])["info"] or {}).get("version_id"),
                "data_admission": "UNKNOWN", "training_authorized": False,
            }
        else:
            if cancelled:
                run_state, failed_stage = "CANCELLED", "cancelled"
            elif pilot_gate_failed:
                run_state, failed_stage = "FAILED", "pilot"
            else:
                run_state, failed_stage = "PAUSED_AFTER_PILOT", None
            review_info = {
                "input_rows": 0, "rows": 0, "accepted": 0, "reason_counts": {},
                "quarantined_items": [], "quarantined_count": 0, "screen": None,
                "near_scan_truncated": False, "near_scan_complete": True, "near_comparisons": 0,
                "reviewer": self._empty_reviewer_summary(), "reviewer_required_unmet": False,
                "provider_errors": [], "semantic_quality": "NOT_EVALUATED",
                "data_admission": "UNKNOWN", "training_authorized": False,
            }
            with self._db() as db:
                eff_prod_final = self._all_effective_map(db, run_id, prod_ids)
            for b in tpl.batches:
                bid = b["id"]
                eff = eff_prod_final.get(bid)
                rows = loads(eff["rows_json"]) if eff is not None else []
                st = "COMPLETE" if len(rows) == b["count"] else ("PARTIAL" if rows else ("PENDING" if eff is None else "FAILED"))
                prod_summary.append(self._batch_summary_entry(b, eff, rows, st, b["count"], bid not in dispatched_prod))
                batch_sources[bid] = {"target": b["count"], "accepted": len(rows), "state": st,
                                      "reused": bid not in dispatched_prod, "contributors": []}

        finished = _now()
        pub_name = f"{tpl.template_id}-{(asset.logical_digest if asset is not None else digest([]))[:16]}"[:120]
        receipts_for_pub = sorted({s.get("result_digest") for s in row_sources_final.values()
                                   if isinstance(s.get("result_digest"), str)})[:10000]
        provenance_reg = {
            "kind": pub_kind, "operation": pub_operation,
            "receipt_digests": receipts_for_pub or [digest({"lineage": run_id, "asset": asset.identity if asset else None})],
        }
        tags_reg = ["generation-studio", "complete-candidate"]
        pub_digest = digest({"project_id": tpl.project_id, "asset_id": asset.identity if asset else None,
                             "name": pub_name, "provenance": provenance_reg, "parents": parent_versions})
        if run_state == "COMPLETE" and candidate_info is not None and asset is not None and reg is not None:
            # Durable PENDING publication journal committed BEFORE registry publish.
            with self._db(write=True) as jdb:
                self._check_lease_tx(jdb, run_id, self._owner, generation)
                jdb.execute(
                    "INSERT OR REPLACE INTO gen_publications(project_id,run_id,pub_digest,asset_id,name,"
                    "provenance_json,parents_json,state,version_id,attempt_no,created_at,updated_at) "
                    "VALUES(?,?,?,?,?,?,?,'PENDING',NULL,?,?,?)",
                    (tpl.project_id, run_id, pub_digest, asset.identity, pub_name,
                     canonical(provenance_reg).decode(), canonical(parent_versions).decode(),
                     attempt_no, finished, finished))

        with self._db(write=True) as db:
            r = self._check_lease_tx(db, run_id, self._owner, generation)
            cancel_now = bool(r["cancel_requested"])
            if cancel_now and run_state != "CANCELLED":
                # Durable cancel committed before finalization -> CANCELLED wins; never publish candidate.
                run_state = "CANCELLED"
                failed_stage = "cancelled"
                abort_reason = abort_reason or "CANCEL_REQUESTED"
                candidate_info = None
                asset = None
                all_final_base = []
                row_sources_final = {}

            reg_db_path = getattr(reg, "db_path", None) if reg is not None else None
            if reg is not None and reg_db_path is not None:
                require(Path(reg_db_path).resolve() != self.path, "registry DB must differ from studio arbitration DB")

            version_id = None
            typed_ref = None
            experience_id = None
            if run_state == "COMPLETE" and candidate_info is not None and asset is not None and reg is not None:
                version_id = self._existing_registry_version(reg, tpl.project_id, asset.identity, pub_name)
                if version_id is None:
                    manifest = reg.publish_typed(
                        tpl.project_id, asset, name=pub_name, parents=parent_versions,
                        provenance=provenance_reg, tags=tags_reg)
                    version_id = manifest["version_id"]
                typed_ref = asdict(TypedDatasetRef(tpl.project_id, asset.namespace, version_id, asset.identity))
                candidate_info["version_id"] = version_id
                candidate_info["published"] = True
                db.execute("UPDATE gen_publications SET state='PUBLISHED',version_id=?,updated_at=? "
                           "WHERE project_id=? AND run_id=? AND pub_digest=?",
                           (version_id, finished, tpl.project_id, run_id, pub_digest))
            else:
                # Never leave an unreferenced PENDING journal row implying publication for non-COMPLETE run.
                db.execute("UPDATE gen_publications SET state='ABANDONED',updated_at=? "
                           "WHERE project_id=? AND run_id=? AND pub_digest=? AND state='PENDING'",
                           (finished, tpl.project_id, run_id, pub_digest))

            prov = {
                "draft": _json(tpl.source_draft) if tpl.source_draft is not None else None,
                "template_id": tpl.template_id, "template_revision": tpl.revision,
                "template_digest": tpl.digest, "dag_digest": run_row["dag_digest"],
                "template_dag_digest": run_row["dag_digest"],
                "execution_plan_digest": run_row["execution_plan_digest"],
                "orchestration": tpl.orchestration_mapping(), "namespace": run_ns,
                "source": loads(run_row["source_json"])["info"],
                "teacher": {"subject": spec.subject, "identity": asdict(spec.identity),
                            "route_digest": spec.route_digest, "adapter_version": spec.adapter_version,
                            "kind": "hosted" if isinstance(spec.identity, ProviderModelRef) else "offline"},
                "planned_teacher": _json(tpl.teacher),
                "pilot": pilot_binding if pilot_summary.get("passed") else None,
                "batch_sources": batch_sources, "row_sources": row_sources_final,
                "source_pool": source_pool_for_prov,
                "dispatched_batch_ids": dispatched_prod, "dispatched_pilot_batch_ids": dispatched_pilot,
            }
            result = {
                "project_id": tpl.project_id, "run_id": run_id, "run_key": run_row["run_key"],
                "state": run_state, "failed_stage": failed_stage, "failed_batches": failed_batches,
                "cancel_reason": abort_reason, "cancel_requested": cancel_now,
                "template_id": tpl.template_id, "template_revision": tpl.revision, "namespace": run_ns,
                "template_digest": tpl.digest, "dag_digest": run_row["dag_digest"],
                "template_dag_digest": run_row["dag_digest"],
                "execution_plan_digest": run_row["execution_plan_digest"],
                "orchestration": tpl.orchestration_mapping(),
                "attempt": attempt_no, "attempt_id": attempt_id, "kind": kind, "lease_generation": generation,
                "pilot": pilot_summary, "batches": prod_summary, "review": review_info,
                "candidate": candidate_info, "version_id": version_id, "typed_ref": typed_ref,
                "provenance": prov, "experience_id": None,
                "paused_after_pilot": run_state == "PAUSED_AFTER_PILOT",
                "replayed": False, "training_authorized": False, "data_admission": "UNKNOWN",
            }
            summary_doc = {"state": run_state, "failed_stage": failed_stage, "failed_batches": failed_batches,
                           "candidate_id": candidate_info["asset_id"] if candidate_info else None,
                           "published": bool(candidate_info and candidate_info["published"]),
                           "version_id": version_id}

            candidate_json = None
            if (candidate_info is not None and run_state not in ("CANCELLED", "PAUSED_AFTER_PILOT")
                    and not pilot_gate_failed and asset is not None and all_final_base):
                ad = asdict(asset)
                ad["parent_ids"] = list(asset.parent_ids)
                ad["records_json"] = list(asset.records_json)
                candidate_json = canonical({**candidate_info, "asset_data": ad,
                                            "base_rows": all_final_base}).decode()

            if reg is not None:
                outcome = ("SCOPED_SUCCESS" if run_state == "COMPLETE"
                           else ("BLOCKED" if run_state in ("CANCELLED", "PAUSED_AFTER_PILOT") else "NEGATIVE"))
                ev = {
                    "state": run_state, "failed_stage": failed_stage,
                    "candidate_state": (candidate_info or {}).get("state"),
                    "published": bool(version_id),
                    "version_id": version_id, "prior_candidate_version_id": prior_published_version,
                    "asset_id": asset.identity if asset is not None else None,
                    "source_version_id": (loads(run_row["source_json"])["info"] or {}).get("version_id"),
                    "source_asset_id": (loads(run_row["source_json"])["info"] or {}).get("asset_id"),
                    "template_digest": tpl.digest, "dag_digest": run_row["dag_digest"],
                    "execution_plan_digest": run_row["execution_plan_digest"],
                    "draft_digest": (tpl.source_draft or {}).get("digest"),
                    "teacher_subject": spec.subject, "attempt": attempt_no,
                    "quarantined_count": review_info.get("quarantined_count", 0),
                    "row_sources_digest": digest(row_sources_final),
                }
                exp = reg.record_data_experience(
                    tpl.project_id, method="generation_studio", outcome=outcome,
                    condition=f"{run_state} stage={failed_stage or 'complete'} template={tpl.template_id} attempt={attempt_no}"[:4096],
                    lesson=("complete reviewed candidate published as candidate-only; not training admission"
                            if run_state == "COMPLETE" else (
                                "pilot gate passed; production intentionally paused (PAUSED_AFTER_PILOT), resume via resume_after_pilot"
                                if run_state == "PAUSED_AFTER_PILOT" else
                                "non-complete or gated attempt; preserve history and repair only affected batches")),
                    evidence_digest=digest(ev),
                    versions=[version_id] if version_id else [], evidence=ev)
                experience_id = exp["experience_id"]
                result["experience_id"] = experience_id
                summary_doc["experience_id"] = experience_id

            a_cur = db.execute(
                "UPDATE gen_attempts SET state=?,summary_json=?,candidate_json=?,finished_at=? "
                "WHERE attempt_id=? AND state='RUNNING'",
                (run_state, canonical(summary_doc).decode(), candidate_json, finished, attempt_id))
            new_published_col = version_id if version_id else prior_published_version
            r_cur = db.execute(
                "UPDATE gen_runs SET state=?,pilot_passed=?,result_json=?,published_version_id=?,"
                "lease_expires_at=NULL,updated_at=? WHERE run_id=? AND state='RUNNING' AND owner=? AND lease_generation=?",
                (run_state, 1 if (pilot_summary.get("passed") or (run_state == "CANCELLED" and run_row["pilot_passed"])) else 0,
                 canonical(result).decode(),
                 new_published_col, finished, run_id, self._owner, generation))
            if a_cur.rowcount != 1 or r_cur.rowcount != 1:
                raise StateConflict("terminal CAS failed; transaction rolled back")
        return _json(result)

    def _materialize_candidate_asset(self, tpl, run_row, base_rows, row_sources_final, reg):
        """Build candidate TextAsset: DERIVED from real source FIT version when bound, else root import."""
        source_info = loads(run_row["source_json"])["info"]
        source_vid = source_info.get("version_id") if source_info else None
        if source_vid and reg is not None:
            src_asset = reg.load_typed(tpl.project_id, source_vid)
            require(src_asset.identity == source_info.get("asset_id"), "source version asset drift")
            require(src_asset.project == tpl.project_id and src_asset.namespace == run_row["namespace"],
                    "source version scope mismatch")
            src_row_ids = {r["id"] for r in src_asset.rows}
            pool_ids_m = [x for x in (loads(run_row["source_json"]).get("pool_row_ids") or []) if x in src_row_ids]
            require(pool_ids_m, "nonempty source pool row ids required for DERIVED lineage")
            items = []
            for r in base_rows:
                # Pool-level ancestry: every row declares the explicit source pool, not a fake single seed row.
                clean = {k: v for k, v in r.items() if k != "ancestor_families"}
                items.append({"row": clean, "parent_ids": list(pool_ids_m)})
            op_receipt = digest({"derived_run": run_row["run_id"], "rows": [r["id"] for r in base_rows]})
            asset = derive(src_asset, tpl.kind, items, operation="generation_studio_candidate",
                           operation_receipt=op_receipt)
            return asset, [source_vid], "DERIVED", "generation_studio_derived_candidate"
        asset = self._build_asset(tpl, run_row, base_rows)
        return asset, [], "IMPORT", "generation_studio_root_candidate"

    @staticmethod
    def _unique_contributors(srcs):
        out = []
        seen = set()
        for s in srcs:
            key = s.get("batch_attempt_id")
            if key not in seen:
                seen.add(key)
                out.append(dict(s))
        return out

    @staticmethod
    def _batch_summary_entry(b, eff, rows, st, target, reused):
        seq = eff["effective_seq"] if eff is not None else 0
        ba_id = (eff["effective_batch_attempt_id"] or eff["batch_attempt_id"]) if eff is not None else None
        last_seq = (eff["last_seq"] or eff["seq"]) if eff is not None else 0
        last_ba = (eff["last_batch_attempt_id"] or eff["batch_attempt_id"]) if eff is not None else None
        return {
            "id": b["id"], "batch_id": b["id"], "index": b["index"], "scenario_id": b["scenario_id"],
            "direction": b["direction"], "target": target, "accepted": len(rows), "state": st,
            "seq": seq, "effective_seq": seq, "batch_attempt_id": ba_id, "effective_batch_attempt_id": ba_id,
            "last_seq": last_seq, "last_batch_attempt_id": last_ba,
            "reused": reused, "rows_digest": digest(rows),
            "findings": loads(eff["findings_json"]) if eff is not None else [],
        }

    def _execute_one_batch(self, tpl, run_id, run_ns, *, run_attempt, generation, batch, target_count,
                           stage, pass_kind, provider, spec, source_keys, instructions,
                           merge_keep_good, other_scope_ids, extra_other_rows=None, pool_ids=None,
                           pool_digest=None):
        with self._db() as db:
            prior_seq = db.execute("SELECT COALESCE(MAX(seq),0) FROM gen_batch_attempts WHERE run_id=? AND batch_id=?",
                                   (run_id, batch["id"])).fetchone()[0]
            eff = db.execute("SELECT * FROM gen_batch_effective WHERE run_id=? AND batch_id=?",
                             (run_id, batch["id"])).fetchone()
            effs_all = self._all_effective_map(db, run_id, other_scope_ids)

        good_rows = loads(eff["rows_json"]) if (eff is not None and merge_keep_good) else []
        good_sources = loads(eff["row_sources_json"]) if (eff is not None and merge_keep_good) else {}
        prior_findings = loads(eff["findings_json"]) if eff is not None else []
        feedback_codes = sorted({f["code"] for f in prior_findings if isinstance(f.get("code"), str)})
        needed = (target_count - len(good_rows)) if merge_keep_good else target_count
        needed = max(1, needed)

        prompt = render_batch_prompt(tpl, batch, needed=needed, pass_kind=pass_kind, seq=prior_seq,
                                     feedback=feedback_codes, instructions=instructions)
        request_row_id = digest({"dispatch": uuid.uuid4().hex})
        fields = list(BATCH_FIELDS[tpl.kind])
        schema_spec = {"version": VERSION, "kind": tpl.kind, "fields": fields,
                       "direction": batch["direction"], "count": needed}
        source_view_digest = digest({"studio_source": run_id, "stage": stage, "template": tpl.digest})
        gen_req = GenerationRequest(spec.identity, spec.route_digest, request_row_id, prompt,
                                    tpl.batching["max_new_tokens"])
        task_req = TeacherTaskRequest(
            tpl.project_id, run_ns, source_view_digest, "FIT", "studio_batch_generation",
            VERSION, VERSION, digest(schema_spec), "structured_generation", spec, gen_req)
        aid = digest({"teacher_attempt": request_row_id})

        result = None
        provider_evidence = {}
        raw_error = None
        raw_detail = None
        # Hard per-batch budget guard immediately before provider dispatch (covers pilot & production).
        with self._db() as budget_db:
            total_b = budget_db.execute("SELECT COUNT(*) FROM gen_batch_attempts WHERE run_id=? AND batch_id=?",
                                        (run_id, batch["id"])).fetchone()[0]
        require(total_b < MAX_BATCH_ATTEMPTS, "MAX_BATCH_ATTEMPTS exhausted before provider dispatch for " + batch["id"])
        if total_b > 0:
            require(max(0, total_b - 1) < tpl.repair["max_rounds"],
                    "retry/repair max_rounds budget exhausted before provider dispatch for " + batch["id"])

        try:
            invocation = invoke_provider(task_req, aid, provider)
            raw_receipt = loads(invocation.raw_json)
            raw_error = raw_receipt.get("error") if isinstance(raw_receipt, dict) else None
            raw_detail = raw_receipt.get("error_detail") if isinstance(raw_receipt, dict) else None
            result = normalize_result(task_req, aid, invocation, validate_output=_parse_batch_array)
            provider_evidence = loads(result.provider_evidence_json)
            if raw_error is not None:
                provider_evidence["error"] = raw_error
            if raw_detail:
                provider_evidence["error_detail"] = _safe_error_text(raw_detail)
            result_identity = result.identity
            request_digest = task_req.identity
        except Exception as exc:
            provider_evidence = {"error": "PROVIDER_EXCEPTION", "exception_type": type(exc).__name__,
                                 "error_detail": _safe_error_text(exc)}
            result_identity = digest({"failed_dispatch": request_row_id, "type": type(exc).__name__})
            request_digest = gen_req.identity
        provider_status = result.status if result is not None else "FAILED"
        raw_items = result.output if (result is not None and result.status == "COMPLETE") else None

        other_rows = []
        for oid in other_scope_ids:
            eff_o = effs_all.get(oid)
            if eff_o is not None:
                other_rows.extend(loads(eff_o["rows_json"]))
        if extra_other_rows:
            other_rows.extend(extra_other_rows)

        # Atomic seq allocation + item validation + append-only insert + effective pointer update in one
        # write transaction guarded by lease fencing. Stale owners never write partial rows.
        with self._db(write=True) as db:
            self._check_lease_tx(db, run_id, self._owner, generation)
            seq = db.execute("SELECT COALESCE(MAX(seq),0) FROM gen_batch_attempts WHERE run_id=? AND batch_id=?",
                             (run_id, batch["id"])).fetchone()[0] + 1
            batch_attempt_id = digest({"run": run_id, "batch": batch["id"], "seq": seq})
            new_accepted, merged_rows, merged_sources, findings, rejected_items = self._validate_and_merge_items(
                tpl, batch=batch, needed=needed, target_count=target_count, merge_keep_good=merge_keep_good,
                batch_attempt_id=batch_attempt_id, seq=seq, run_attempt=run_attempt,
                raw_items=raw_items, provider_status=provider_status, provider_evidence=provider_evidence,
                result_identity=result_identity, good_rows=good_rows, good_sources=good_sources,
                other_effective_rows=other_rows, source_keys=source_keys, spec=spec,
                request_digest=request_digest, prompt_digest=digest(prompt), stage=stage,
                pool_digest=pool_digest)

            eff_state = "COMPLETE" if len(merged_rows) == target_count else ("PARTIAL" if merged_rows else "FAILED")
            review_summary = {
                "provider_status": provider_status, "provider_evidence_digest": digest(provider_evidence),
                "provider_error": provider_evidence.get("error"), "error_detail": provider_evidence.get("error_detail"),
                "accepted_new": len(new_accepted), "effective_accepted": len(merged_rows), "target": target_count,
            }
            db.execute(
                "INSERT INTO gen_batch_attempts(batch_attempt_id,run_id,batch_id,seq,run_attempt,lease_generation,"
                "stage,state,prompt,prompt_digest,request_row_id,request_digest,result_digest,provider_evidence_json,"
                "rows_json,rejected_json,findings_json,review_json,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (batch_attempt_id, run_id, batch["id"], seq, run_attempt, generation, stage, eff_state, prompt,
                 digest(prompt), request_row_id, request_digest, result_identity,
                 canonical(provider_evidence).decode(), canonical(new_accepted).decode(),
                 canonical(rejected_items).decode(), canonical(findings).decode(),
                 canonical(review_summary).decode(), _now()))
            db.execute(
                "INSERT OR REPLACE INTO gen_batch_effective(run_id,batch_id,batch_attempt_id,seq,effective_seq,"
                "state,rows_json,row_sources_json,findings_json,review_json,updated_at,last_seq,"
                "last_batch_attempt_id,effective_batch_attempt_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, batch["id"], batch_attempt_id, seq, seq, eff_state,
                 canonical(merged_rows).decode(), canonical(merged_sources).decode(),
                 canonical(findings).decode(), canonical(review_summary).decode(), _now(), seq, batch_attempt_id,
                 batch_attempt_id))
        return batch_attempt_id

    @staticmethod
    def _base_row(tpl, batch, clean, result_identity, batch_attempt_id, index):
        direction = batch["direction"] if tpl.kind == "translation" else None
        fields_payload = {k: clean[k] for k in BATCH_FIELDS[tpl.kind]}
        row_id = digest({"batch_attempt": batch_attempt_id, "row_index": index})
        return {"id": row_id, "group": str(batch["scenario_id"])[:200], "role": "FIT",
                "origin": "teacher:" + result_identity,
                **({"direction": direction} if direction is not None else {}), **fields_payload}

    def _validate_and_merge_items(self, tpl, *, batch, needed, target_count, merge_keep_good, batch_attempt_id, seq,
                                  run_attempt, raw_items, provider_status, provider_evidence, result_identity,
                                  good_rows, good_sources, other_effective_rows, source_keys, spec,
                                  request_digest, prompt_digest, stage, pool_digest=None):
        kind = tpl.kind
        review_cfg = tpl.review
        dedup_cfg = tpl.dedup
        fields = BATCH_FIELDS[kind]
        findings = []
        rejected_items = []

        occupied = {}
        for r in other_effective_rows:
            occupied.setdefault(_input_key(kind, r.get("direction"), r), _answer_key(kind, r))
        for r in good_rows:
            occupied[_input_key(kind, r.get("direction"), r)] = _answer_key(kind, r)

        new_accepted = []
        new_sources = {}
        if raw_items is None:
            pe = provider_evidence.get("error")
            ed = provider_evidence.get("error_detail")
            findings.append({"code": "TEACHER_" + str(provider_status), "batch_id": batch["id"],
                             "provider_status": provider_status, "provider_error": pe, "error_detail": ed})
        else:
            for idx, item in enumerate(raw_items):
                reasons = []
                review_codes = []
                item_copy = _json(item) if type(item) in (dict, list) else {"raw_type": type(item).__name__}
                if type(item) is not dict or set(item) != set(fields):
                    reasons.append("SCHEMA_FIELDS_MISMATCH")
                    item = {}
                clean = {}
                if not reasons:
                    for k in fields:
                        v = item.get(k)
                        if not isinstance(v, str) or len(v) > 4096 or (k != "input" and not v.strip()):
                            reasons.append("FIELD_VALUE_INVALID")
                            break
                        if any(unicodedata.category(ch) == "Cc" and ch not in "\t\n\r" for ch in v):
                            reasons.append("CONTROL_CHARACTERS")
                            break
                        clean[k] = v
                if not reasons:
                    direction = batch["direction"] if kind == "translation" else None
                    if kind == "translation":
                        clean = {"direction": direction, **clean}
                    ik = _input_key(kind, direction, clean)
                    ak = _answer_key(kind, clean)
                    if dedup_cfg["enabled"]:
                        if ik in source_keys:
                            reasons.append("DUPLICATE_EXISTING_INPUT")
                        elif ik in occupied:
                            reasons.append("EXACT_DUPLICATE" if occupied[ik] == ak else "CONFLICTING_SUPERVISION")
                    if not reasons and kind == "translation" and review_cfg["check_pair_quality"]:
                        src_lang, tgt_lang = direction.split("-")
                        q = check_pair_quality(clean["source"], clean["target"],
                                               source_language=src_lang, target_language=tgt_lang,
                                               allow_loanwords=list(review_cfg["allow_loanwords"]))
                        if not q["ok"]:
                            if review_cfg["pair_quality_policy"] == "review":
                                review_codes.extend(q["codes"])
                            else:
                                reasons.extend(q["codes"])
                    if not reasons and kind == "translation" and review_cfg["enforce_terminology"]:
                        for term in tpl.terminology:
                            if term["required"] and term["direction"] in (None, direction):
                                if (_norm(term["source"]) in _norm(clean["source"])
                                        and _norm(term["target"]) not in _norm(clean["target"])):
                                    reasons.append("TERMINOLOGY_MISSING")
                    if not reasons:
                        if review_codes and not review_cfg["accept_review_items"]:
                            reasons.extend(review_codes)
                        elif len(new_accepted) < needed:
                            base_row = self._base_row(tpl, batch, clean, result_identity, batch_attempt_id, idx)
                            new_accepted.append(base_row)
                            new_sources[base_row["id"]] = {
                                "batch_id": batch["id"], "scenario_id": batch["scenario_id"],
                                "stage": stage, "run_attempt": run_attempt,
                                "batch_attempt_id": batch_attempt_id, "batch_seq": seq,
                                "result_digest": result_identity, "request_digest": request_digest,
                                "prompt_digest": prompt_digest, "teacher_subject": spec.subject,
                                "route_digest": spec.route_digest,
                                "source_pool_digest": pool_digest,
                            }
                            if dedup_cfg["enabled"]:
                                occupied[ik] = ak
                        else:
                            reasons.append("EXCESS_ITEMS")
                if reasons:
                    uniq_reasons = list(dict.fromkeys(reasons))
                    for code in uniq_reasons:
                        findings.append({"code": code, "batch_id": batch["id"], "item_index": idx})
                    rejected_items.append({"index": idx, "item": item_copy, "item_digest": digest(item_copy),
                                           "codes": uniq_reasons, "batch_id": batch["id"], "source": "item_validation"})

            if len(raw_items) < needed:
                findings.append({"code": "MISSING_ITEMS", "batch_id": batch["id"],
                                 "expected": needed, "received": len(raw_items)})

        if merge_keep_good:
            merged_rows = (list(good_rows) + new_accepted)[:target_count]
            merged_sources = {**good_sources, **new_sources}
        else:
            if raw_items is not None and (new_accepted or not good_rows):
                merged_rows = new_accepted
                merged_sources = new_sources
            else:
                merged_rows = list(good_rows)
                merged_sources = dict(good_sources)

        final_ids = {r["id"] for r in merged_rows}
        merged_sources = {rid: src for rid, src in merged_sources.items() if rid in final_ids}
        return new_accepted, merged_rows, merged_sources, findings, rejected_items
