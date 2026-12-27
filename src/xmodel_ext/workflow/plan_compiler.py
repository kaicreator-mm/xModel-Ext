"""R6 05C plan instantiation & preflight: bindings + overrides -> PlanRevision + Preflight.

Pure CPU, offline and non-executing core (`compile_plan`) plus explicit
trusted-store-driven confirmation/run-submission verification functions:

Trust & authority model (fail-closed):
- `compile_plan` is a stateless computation. It NEVER issues or validates
  confirmation authority and NEVER writes to a trusted store.
- Confirmation authority comes ONLY from a trusted server store / loader set
  (`store` or `plan_loader` + `preflight_loader` + `confirmation_loader`), which
  returns authoritative records by digest (`PlanAuthorityStore` or
  `InMemoryTrustedPlanStore`). Client-supplied plan/preflight/confirmation bodies
  and `confirmed=True` are NEVER sufficient run authorization:
  * `verify_run_submission` returns `ok=False` (`TRUSTED_AUTHORITY_REQUIRED`)
    unless a trusted store/loaders for plan, preflight and confirmation are present.
  * `verify_confirmation` returns `valid=False` without a trusted confirmation
    store/loader.
  * `confirm_plan` raises `TRUSTED_AUTHORITY_REQUIRED` without a trusted store
    for plan and preflight records, and issues a `PlanConfirmation` only after
    loading stored records by digest and live-revalidating environment freshness
    and FIT admission (when verifier configured).
- Plan/preflight digests cover complete canonical semantic bodies (graph nodes,
  slots, edges, state, parameters, EffectiveConfig identity verified from inner
  config/parameters, environment freshness inputs on preflight). Stripping digest
  fields or mutating `state`, `blockers`, `graph` or `effective_config` fails
  `from_dict` / digest comparison.
- Live checks on confirm/submit recompute from `Preflight.input_context` and verify
  that recomputed `plan.digest` and `preflight_digest` still equal the stored
  digests; `input_context` is therefore transitively bound by equality to the
  hashed digests and never grants authority on its own.

Documented 03D DataFactoryConfig slot bridge (P2-4):
- Templates declaring a `config` slot bind `slots.config` / `factory_config` canonically.
- 03D `GenerationTemplate.to_template_revision()` templates declare `slots=[]` and
  `DataFactoryConfig` on node `input_ports`; for these ONLY `slots.config` is accepted as
  a documented implicit bridge to `factory_config` (same canonical value on plan and
  every DataFactoryConfig input port). Any other undeclared `slots` key (or `config`
  when neither a `config` slot nor a `DataFactoryConfig` input_port exists) fails
  closed with `UNKNOWN_SLOT`.

Never imports torch, never initializes CUDA or holds a CUDA context, never probes
environments (subprocesses), never downloads or loads model weights, never reads
protected row bodies, and never performs network I/O of its own. ``compile_plan``
and `_model_info` perform no filesystem I/O; only the explicitly parameterized
tokenizer identity bridge helpers read local tokenizer metadata files under an
explicit caller-supplied ``model_dir``.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import asdict, is_dataclass, replace as dc_replace
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import threading
import time

from ..contracts import ContractError, ROLES, canonical, digest, loads, require
from ..contracts.identity import DatasetManifest, EvaluationProtocol, ModelRef, MatchedBudgetPlan, VIEWS, record_identity
from ..contracts.data_factory import DataFactoryConfig
from ..contracts.methods import MethodRevision, Preset
from ..contracts.recipe import FieldError, Port, compatible, parameter_diff
from ..contracts.studio import (
    BINDING_REQUIREMENTS,
    PLAN_BINDING_NAMES,
    TASK_TYPES,
    TRAINING_TASK_TYPES,
    Objective,
    ObjectiveRevision,
    PlanConfirmation,
    PlanRevision,
    Preflight,
    RevisionRef,
    StartRef,
    binding_requirements,
    compile_effective_config,
    new_objective_revision,
    normalize_task_type,
)
from ..contracts.template_graph import TemplateRevision, compile_template
from ..data.processing.multilingual import Admission, ViewRef
from ..evaluation.protocol import EVAL_ROLES, ProtocolDigest, compile_protocol
from ..adapters.training.config import BACKEND_EXTRA_PARAMS, FIELD_SPECS
from .environments import (
    CLOCK_SKEW_TOLERANCE_SECONDS,
    DEFAULT_TTL_SECONDS,
    CapabilitySnapshot,
    EnvironmentRef,
    evaluate_capability_snapshot,
)

__all__ = [
    "PlanCompilation", "PlanCompiler", "InMemoryTrustedPlanStore", "PlanRevisionConflict",
    "compile_plan", "preview_plan", "confirm_plan", "verify_confirmation",
    "verify_preflight", "verify_run_submission", "compiler_for_service",
    "infer_task_type", "binding_requirements", "BINDING_REQUIREMENTS",
    "TOKENIZER_CANONICAL_ALGORITHM", "TokenizerIdentityMismatchError",
    "tokenizer_obj_digest_from_files", "tokenizer_manifest_file_aliases",
    "tokenizer_identity_bridge", "tokenizer_identity_aliases_for_model",
    "canonicalize_start_ref_tokenizer_pin",
]

_PLAN_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")

_AUTHORITY_BOOL_FLAGS = (
    "runnable", "training_authorized", "autostart", "auto_execute",
    "execution_authorized", "run_authorized",
)

# 04B blockers that are pure standing workflow reminders (never preflight failures).
# Everything else emitted by 04B EffectiveConfig.blockers blocks preflight READY.
_NON_BLOCKING_EFF_FLOW_CODES = frozenset({
    "PREFLIGHT_DATA_MODEL_AND_EXPLICIT_RUN_ADMISSION_REQUIRED",
})

_PLAN_CONTROL_OVERRIDE_KEYS = frozenset({"namespace", "sampling_budget", "adapter"})
_FORBIDDEN_TASK_OVERRIDE_KEYS = frozenset({"task_type", "from_scratch", "training_mode"})

_MAIN_BINDING_KEYS = ("objective", "template", "model", "view", "environment", "acceptance")
_DOMAIN_CODES = {
    "objective": {
        "OBJECTIVE_REQUIRED", "OBJECTIVE_INVALID", "OBJECTIVE_NOT_FOUND",
        "OBJECTIVE_REF_MISMATCH", "OBJECTIVE_REF_UNVERIFIED",
    },
    "template": {
        "TEMPLATE_REQUIRED", "TEMPLATE_INVALID", "TEMPLATE_NOT_FOUND", "TEMPLATE_REF_MISMATCH",
        "UNKNOWN_SLOT", "AMBIGUOUS_FACTORY_CONFIG",
    },
    "model": {
        "MODEL_REQUIRED", "BASE_MODEL_REQUIRED", "BASE_MODEL_MISSING", "BASE_MODEL_MISMATCH",
        "MODEL_NOT_WEIGHTS", "MODEL_NOT_USABLE", "MODEL_NOT_FOUND", "MODEL_REF_MISMATCH",
        "MODEL_REF_INVALID", "MODEL_REF_REQUIRED", "MODEL_REF_UNVERIFIED", "START_REF_REQUIRED",
    },
    "view": {
        "VIEW_REQUIRED", "FIT_VIEW_REQUIRED", "FIT_ROLE_REQUIRED", "FIT_VIEW_REF_REQUIRED",
        "FIT_ADMISSION_REQUIRED", "FIT_ADMISSION_REJECTED", "FIT_ADMISSION_CHECK_FAILED",
        "FIT_ADMISSION_MISMATCH", "FIT_ADMISSION_UNVERIFIED", "VIEW_INVALID", "VIEW_REF_UNVERIFIED",
    },
    "environment": {
        "ENVIRONMENT_REQUIRED", "ENVIRONMENT_SNAPSHOT_MISSING", "ENVIRONMENT_LOOKUP_FAILED",
        "SNAPSHOT_STALE", "ENVIRONMENT_REF_MISMATCH", "INVALID_CAPABILITY_SNAPSHOT",
        "ENVIRONMENT_CAPABILITY_HOLD", "CUDA_DEVICE_UNAVAILABLE",
    },
    "acceptance": {
        "ACCEPTANCE_REQUIRED", "ACCEPTANCE_PROTOCOL_MISMATCH", "PROTOCOL_MISMATCH",
        "ACCEPTANCE_VIEW_MISMATCH", "ACCEPTANCE_VIEW_REQUIRED", "INVALID_ACCEPTANCE_PROTOCOL",
        "ACCEPTANCE_PROTOCOL_UNVERIFIED", "ACCEPTANCE_PROTOCOL_NOT_FOUND",
    },
    "structure": {"FROM_SCRATCH_STRUCTURE_REQUIRED", "STRUCTURE_INVALID"},
    "tokenizer": {"FROM_SCRATCH_TOKENIZER_REQUIRED", "INVALID_TOKENIZER_BINDING"},

    "start_ref": {
        "WRONG_START_J", "START_REF_REQUIRED", "START_REF_UNVERIFIED", "INVALID_START_REF",
    },
}

_WR_ITEM_FIELDS = tuple(ViewRef.__dataclass_fields__)
_ADM_FIELDS = tuple(Admission.__dataclass_fields__)

_MODEL_SLOT_TYPES = frozenset({
    "ModelRef", "ModelRevision", "ModelArtifact", "ProviderModelRef",
    "CheckpointRef", "StartRef",
})
_MODEL_VALUE_TYPES = ("ModelRef", "ModelRevision", "ModelArtifact", "CheckpointRef", "RevisionRef")
_VIEW_SLOT_TYPES = frozenset({"ViewRef", "DatasetManifest", "DatasetRevision", "TypedDatasetRef"})
_PROTOCOL_SLOT_TYPES = frozenset({"EvaluationProtocol", "ProtocolDigest", "SelectionPolicy"})
_ENV_SLOT_TYPES = frozenset({"EnvironmentRef", "CapabilitySnapshot"})

_DIRECT_SLOT_BINDING_KEYS = frozenset({
    "model", "base_model", "teacher", "environment", "objective", "view",
    "start_ref", "method", "preset", "structure", "tokenizer", "budget", "acceptance",
})

_DEFAULT_LEGACY_VIEW = {
    "FIT": "FIT_SOURCE_MANIFEST",
    "DEV_SELECTION": "DEV_SELECTION_EVAL_ONLY",
    "INDEPENDENT_EVAL": "INDEPENDENT_EVAL_ONLY",
    "RETENTION": "RETENTION_ONLY",
}


# ---------------------------------------------------------------------------
# Public result container
# ---------------------------------------------------------------------------

class PlanCompilation:
    """Bundle of (`plan`, `preflight`) plus non-authoritative diff/context metadata.

    `confirmation` is only populated by trusted store-backed helpers; stateless
    `compile_plan` always sets `confirmation=None` and `confirmation_verified=False`.
    """

    __slots__ = ("plan", "preflight", "confirmation", "confirmation_verified",
                 "confirmation_reasons", "requires_recompute", "diff", "changes")

    def __init__(self, *, plan, preflight, confirmation=None, confirmation_verified=False,
                 confirmation_reasons=(), requires_recompute=False, diff=None, changes=()):
        self.plan = plan
        self.preflight = preflight
        self.confirmation = confirmation
        self.confirmation_verified = bool(confirmation_verified and confirmation is not None)
        self.confirmation_reasons = tuple(confirmation_reasons)
        self.requires_recompute = bool(requires_recompute)
        self.diff = diff if isinstance(diff, dict) else {}
        self.changes = tuple(changes)

    @property
    def plan_revision(self):
        return self.plan

    @property
    def plan_digest(self):
        return self.plan.digest

    @property
    def preflight_digest(self):
        return self.preflight.preflight_digest

    def __iter__(self):
        yield self.plan
        yield self.preflight

    def to_dict(self):
        pd = self.plan.to_dict()
        pfd = self.preflight.to_dict()
        return {
            "plan": pd, "plan_revision": pd, "preflight": pfd,
            "confirmation": self.confirmation.to_dict() if self.confirmation is not None else None,
            "confirmation_valid": self.confirmation_verified,
            "confirmation_verified": self.confirmation_verified,
            "confirmation_reasons": list(self.confirmation_reasons),
            "plan_digest": self.plan.digest, "preflight_digest": self.preflight.preflight_digest,
            "requires_recompute": self.requires_recompute,
            "diff": _safe_json(self.diff)[0], "changes": _safe_json(list(self.changes))[0],
            "state": pfd["state"], "blockers": list(self.preflight.blockers),
            "field_errors": list(pfd["field_errors"]),
            "cost_range": pd["cost_range"], "resource_estimate": pd["resource_estimate"],
            "runnable": False, "training_authorized": False, "autostart": False,
        }

    def __getitem__(self, key):
        mapping = {
            "plan": self.plan, "plan_revision": self.plan, "preflight": self.preflight,
            "confirmation": self.confirmation, "confirmation_valid": self.confirmation_verified,
            "confirmation_verified": self.confirmation_verified,
            "confirmation_reasons": self.confirmation_reasons,
            "requires_recompute": self.requires_recompute, "diff": self.diff, "changes": self.changes,
        }
        if key in mapping:
            return mapping[key]
        return self.to_dict()[key]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _is_hex64(v):
    return isinstance(v, str) and _HEX64_RE.fullmatch(v) is not None


def _as_mapping(value):
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (ViewRef, Admission, CapabilitySnapshot, EnvironmentRef,
                          PlanConfirmation, TemplateRevision, MethodRevision, Preset,
                          ObjectiveRevision, ProtocolDigest)):
        return value.to_dict()
    if hasattr(value, "to_dict") and callable(value.to_dict):
        out = value.to_dict()
        if isinstance(out, Mapping):
            return dict(out)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return None


def _safe_json(value, *, _depth=0):
    if _depth > 40:
        return None, ["depth_limit"]
    bad = []
    if isinstance(value, float):
        if not math.isfinite(value):
            return None, ["$"]
        return value, []
    if isinstance(value, (int, str, bool)) or value is None:
        return value, []
    m = _as_mapping(value)
    if m is not None:
        value = m
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            cv, cb = _safe_json(v, _depth=_depth + 1)
            out[str(k)] = cv
            bad.extend(f"{k}.{p}" if p != "$" else str(k) for p in cb)
        return out, bad
    if isinstance(value, (list, tuple, set)):
        out = []
        for i, v in enumerate(value):
            cv, cb = _safe_json(v, _depth=_depth + 1)
            out.append(cv)
            bad.extend(f"{i}.{p}" if p != "$" else str(i) for p in cb)
        return out, bad
    return None, ["non_json"]


def _json_copy(value):
    return loads(canonical(value).decode("utf-8"))


def _to_storable(value, *, depth=0):
    """Convert typed contract objects to plain JSON-safe dicts (for input_context recompute)."""
    if depth > 30:
        return None
    if isinstance(value, (ViewRef, CapabilitySnapshot, EnvironmentRef, TemplateRevision,
                          MethodRevision, Preset, ObjectiveRevision, ProtocolDigest,
                          PlanConfirmation, PlanRevision, Preflight)):
        d = value.to_dict()
        if isinstance(value, TemplateRevision):
            d = {k: v for k, v in d.items() if k != "created_at"}
        return _safe_json(d)[0]
    if isinstance(value, Admission):
        d = value.to_dict()
        return _safe_json({k: d[k] for k in _ADM_FIELDS if k in d})[0]
    if isinstance(value, StartRef):
        return _safe_json(value.to_dict())[0]
    if is_dataclass(value) and not isinstance(value, type):
        return _safe_json(asdict(value))[0]
    if isinstance(value, Mapping):
        return {str(k): _to_storable(v, depth=depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_storable(v, depth=depth + 1) for v in value]
    clean, _ = _safe_json(value)
    return clean


def _strip_sensitive(value, *, depth=0):
    if depth > 16:
        return None
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            kl = str(k).lower()
            if any(s in kl for s in ("password", "secret", "private_key", "passphrase", "raw_token")):
                continue
            if kl in ("credential", "credential_value", "hmac_key", "ssh_key"):
                continue
            out[str(k)] = _strip_sensitive(v, depth=depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_strip_sensitive(v, depth=depth + 1) for v in value]
    clean, _ = _safe_json(value)
    return clean


def _call_flexible(fn, arg_candidates):
    """Call `fn` with first positional-args tuple compatible with its signature.

    Never swallows a TypeError raised *inside* `fn` when signature is inspectable.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        last_exc = None
        for args in arg_candidates:
            try:
                return fn(*args)
            except TypeError as exc:
                last_exc = exc
        raise last_exc
    for args in arg_candidates:
        try:
            sig.bind(*args)
        except TypeError:
            continue
        return fn(*args)
    raise TypeError(f"no compatible signature for callback {fn!r}")


def _call_loader(loader, ref, *, now=None):
    candidates = []
    if now is not None:
        try:
            sig = inspect.signature(loader)
            if "now" in sig.parameters or any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
                return loader(ref, now=now)
        except (TypeError, ValueError):
            pass
    return _call_flexible(loader, [(ref,), (ref["project_id"], ref["id"], ref.get("revision"))] if isinstance(ref, Mapping) and "project_id" in ref else [(ref,)])


def _call_fit_verifier(verifier, project_id, view_dict, credential):
    opts = {"credential": credential} if credential is not None else {}
    try:
        sig = inspect.signature(verifier)
        if "credential" in sig.parameters or any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
            return verifier(project_id, view_dict, **opts)
    except (TypeError, ValueError):
        pass
    return verifier(project_id, view_dict)


def _resolve_view_fit_credential(view_ref, credential):
    """Resolve a request-scoped FIT credential for one view (memory-only).

    Accepts a single signed HMAC credential dict or a selector map keyed by exact
    ViewRef digest (strongest), direction (e.g. ``"zh-my"``) or view id. Never
    returns another view's entry as a fallback: a missing/ambiguous entry returns
    None (registry then fails closed with FIT_CREDENTIAL_MISSING), and a wrong or
    cross-view/cross-project credential is rejected by registry expected bindings.
    Never embeds credential values in exceptions or logs.
    """
    if credential is None or not isinstance(credential, Mapping):
        return None
    if "signature" in credential or ("version_id" in credential and "key_id" in credential):
        return dict(credential)
    if not isinstance(view_ref, Mapping):
        return None
    selectors = []
    for field in ("digest", "direction", "id"):
        key = view_ref.get(field)
        if isinstance(key, str) and key and key not in selectors:
            selectors.append(key)
    for key in selectors:
        if key in credential:
            found = credential[key]
            return dict(found) if isinstance(found, Mapping) else None
    return None


class PlanRevisionConflict(ContractError):
    """Raised when a plan identity/revision is appended with different content."""


class _Bag:
    def __init__(self):
        self.issues = []
        self.field_errors = []
        self._seen = set()
        self._seen_fe = set()

    def _add(self, severity, code, field, reason, node=None, **extra):
        code = str(code or "INVALID_PLAN")
        field = str(field or "plan")
        reason = str(reason or code)
        row = {"code": code, "field": field, "reason": reason, "severity": severity}
        if node is not None:
            row["node"] = str(node)
        for k, v in extra.items():
            if v is not None:
                clean, bad = _safe_json(v)
                row[k] = clean if not bad else str(v)
        key = canonical(row).decode("utf-8")
        if key in self._seen:
            return row
        self._seen.add(key)
        self.issues.append(row)
        return row

    def error(self, code, field, reason, node=None, **extra):
        return self._add("error", code, field, reason, node=node, **extra)

    def warn(self, code, field, reason, node=None, **extra):
        return self._add("warning", code, field, reason, node=node, **extra)

    def add_field_error(self, entry, *, default_field="overrides"):
        clean, bad = _safe_json(entry)
        if not isinstance(clean, dict) or bad:
            clean = {"field": default_field, "reason": str(entry), "range": None, "code": "INVALID_PARAMETER"}
        row = {
            "field": str(clean.get("field") or default_field),
            "reason": str(clean.get("reason") or clean.get("code") or "invalid value"),
            "range": clean.get("range") if isinstance(clean.get("range"), (dict, type(None))) else None,
            "code": str(clean.get("code") or "INVALID_PARAMETER"),
        }
        if clean.get("allowed") is not None:
            row["allowed"] = clean.get("allowed")
        key = canonical(row).decode("utf-8")
        if key not in self._seen_fe:
            self._seen_fe.add(key)
            self.field_errors.append(row)
        extra = {"allowed": row["allowed"]} if "allowed" in row else {}
        self.error(row["code"], row["field"], row["reason"], **extra)

    def add_field_exception(self, exc, *, default_field="overrides"):
        fes = getattr(exc, "field_errors", None)
        if fes:
            for fe in fes:
                self.add_field_error(fe, default_field=default_field)
            return
        code = getattr(exc, "code", None) or "INVALID_PARAMETER"
        field = getattr(exc, "field", None) or default_field
        rng = getattr(exc, "range", None)
        self.add_field_error({"field": field, "reason": str(exc), "code": code, "range": rng},
                             default_field=default_field)

    def blockers(self):
        return list(dict.fromkeys(i["code"] for i in self.issues if i["severity"] != "warning"))

    def warnings(self):
        return list(dict.fromkeys(i["code"] for i in self.issues if i["severity"] == "warning"))


def _check_cross_project(value, project_id, field, bag):
    pid = value.get("project_id") if isinstance(value, Mapping) else None
    if pid is not None and pid != project_id:
        bag.error("CROSS_PROJECT_REFERENCE", field,
                  f"reference belongs to project {pid!r}, not {project_id!r}", ref_project_id=pid)
        return False
    return True


def _norm_5ref(raw, *, expected_kind=None, project_id=None, field="ref", bag=None):
    d = _as_mapping(raw)
    if d is None and isinstance(raw, RevisionRef):
        d = asdict(raw)
    if d is None:
        if bag is not None:
            bag.error("INVALID_REF", field, "reference must be a mapping")
        return None
    if isinstance(d.get("ref"), Mapping) and "digest" in d["ref"] and "revision" in d["ref"]:
        inner = d["ref"]
        if set(inner) >= {"project_id", "kind", "id", "revision", "digest"} and "digest" in d and len(d) <= 6:
            pass
        elif "project_id" not in d or "kind" not in d:
            d = dict(inner)
    if not {"project_id", "kind", "id", "revision", "digest"} <= set(d):
        if bag is not None:
            bag.error("INVALID_REF", field, "reference requires project_id/kind/id/revision/digest")
        return None
    try:
        rr = RevisionRef(d["project_id"], d["kind"], d["id"], d["revision"], d["digest"])
        out = asdict(rr)
    except ContractError:
        if not (isinstance(d["project_id"], str) and 0 < len(d["project_id"]) <= 128 and
                isinstance(d["kind"], str) and d["kind"] and
                isinstance(d["id"], str) and 0 < len(d["id"]) <= 128 and
                type(d["revision"]) is int and d["revision"] >= 1 and _is_hex64(d["digest"])):
            if bag is not None:
                bag.error("INVALID_REF", field, "invalid reference fields")
            return None
        out = {k: d[k] for k in ("project_id", "kind", "id", "revision", "digest")}
    if expected_kind is not None and out["kind"] != expected_kind:
        if bag is not None:
            bag.error("INVALID_REF", field, f"expected kind {expected_kind!r}, got {out['kind']!r}")
        return None
    if project_id is not None and out["project_id"] != project_id:
        if bag is not None:
            bag.error("CROSS_PROJECT_REFERENCE", field,
                      f"cross-project reference {out['project_id']!r} != {project_id!r}")
        return None
    return out


def _scan_authority(bindings, overrides, bag):
    def scan_flags(obj, prefix, depth):
        if depth > 14:
            return
        if isinstance(obj, Mapping):
            for flag in _AUTHORITY_BOOL_FLAGS:
                if obj.get(flag) is True:
                    bag.error("FORGED_CLAIM", f"{prefix}.{flag}",
                              "client input cannot assert execution or training authority")
            if obj.get("auto_promote") is True:
                bag.error("AUTO_PROMOTION_FORBIDDEN", f"{prefix}.auto_promote",
                          "automatic model adoption/promotion is forbidden")
            for k, v in obj.items():
                scan_flags(v, f"{prefix}.{k}", depth + 1)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                scan_flags(v, f"{prefix}.{i}", depth + 1)

    scan_flags(overrides, "overrides", 0)
    scan_flags({k: v for k, v in bindings.items() if k != "template"}, "bindings", 0)
    for cmd_key in ("command", "shell"):
        if bindings.get(cmd_key):
            bag.error("FORGED_CLAIM", f"bindings.{cmd_key}", "raw command/shell is not allowed in plan bindings")
        if overrides.get(cmd_key):
            bag.error("FORGED_CLAIM", f"overrides.{cmd_key}", "raw command/shell is not allowed in overrides")


def _catalog_items(catalog, key):
    if not isinstance(catalog, Mapping) or catalog.get(key) is None:
        return []
    raw = catalog[key]
    if isinstance(raw, (list, tuple, set)):
        return list(raw)
    if isinstance(raw, Mapping):
        if ("digest" in raw and "revision" in raw) or "nodes" in raw or "dimensions" in raw:
            return [raw]
        out = []
        for v in raw.values():
            if isinstance(v, (list, tuple, set)):
                out.extend(v)
            else:
                out.append(v)
        return out
    return [raw]


def _catalog_lookup(catalog, key, ref):
    for item in _catalog_items(catalog, key):
        d = _as_mapping(item)
        if d is None:
            continue
        rid = d.get("id") or d.get("template_id") or d.get("method_id") or d.get("preset_id")
        if ref.get("id") is not None and rid is not None and rid != ref["id"]:
            continue
        if ref.get("revision") is not None and d.get("revision") is not None and d.get("revision") != ref["revision"]:
            continue
        dg = d.get("digest")
        if dg is None and isinstance(d.get("ref"), Mapping):
            dg = d["ref"].get("digest")
        if ref.get("digest") is not None and dg is not None and dg != ref["digest"]:
            continue
        return item
    return None


# ---------------------------------------------------------------------------
# Task type inference and capability consistency
# ---------------------------------------------------------------------------

def _cap_is_training(cap):
    return isinstance(cap, str) and (cap.startswith("training.") or cap == "pruning.depth_recovery")


def _cap_is_data(cap):
    return isinstance(cap, str) and (cap.startswith("data.") or cap.startswith("generation."))


def _template_caps_kinds(t):
    if isinstance(t, TemplateRevision):
        nodes = t.nodes
    elif isinstance(t, Mapping):
        nodes = t.get("nodes") or []
    else:
        nodes = []
    caps = [n.get("capability") for n in nodes if isinstance(n, Mapping) and n.get("capability")]
    kinds = [n.get("kind", "capability") for n in nodes if isinstance(n, Mapping)]
    return caps, kinds


def infer_task_type(bindings=None, template=None, overrides=None, *, explicit=None):
    """Infer task_type from explicit kwarg, bindings['task_type'], metadata or capabilities.

    `overrides['task_type']` is NEVER read: parameter overrides must not reclassify a
    training graph into a model-exempt data task.
    """
    if explicit is not None:
        return normalize_task_type(explicit)
    bindings = bindings or {}
    b_tt = bindings.get("task_type")
    if isinstance(b_tt, str) and b_tt.strip():
        return normalize_task_type(b_tt)
    t = template if isinstance(template, TemplateRevision) else None
    if t is None and isinstance(template, Mapping) and "nodes" in template:
        try:
            t = TemplateRevision.from_dict({k: v for k, v in template.items() if k != "created_at"})
        except Exception:
            t = None
    if t is not None and isinstance(t.metadata, Mapping):
        md = t.metadata
        if isinstance(md.get("task_type"), str):
            return normalize_task_type(md["task_type"])
        if md.get("from_scratch") is True:
            return "from_scratch"

    caps, kinds = _template_caps_kinds(t if t is not None else template)
    if any(c in ("training.from_scratch", "training.pretrain") for c in caps):
        return "from_scratch"
    training_caps = [c for c in caps if _cap_is_training(c)]
    if training_caps:
        mr = bindings.get("method")
        m_dict = _as_mapping(mr)
        mid = (m_dict or {}).get("method_id")
        if mid in ("pruning", "ptq", "quantization", "prune", "layer_prune", "rtn", "gptq"):
            return "compression"
        if any("preference" in c for c in training_caps) and not any("sft" in c or "continue" in c for c in training_caps):
            return "compression"
        return "fine_tuning"
    if any(_cap_is_data(c) for c in caps):
        return "data"
    if any(isinstance(c, str) and c.startswith("evaluation.") for c in caps) or "selection" in kinds:
        return "evaluation"
    if bindings.get("model") is not None or bindings.get("base_model") is not None:
        return "fine_tuning"
    return "general"


def _check_task_capability_consistency(task_type, t, bag):
    """Reject task_type spoofing and return (is_data_task, has_training_security).

    Training capability graphs only accept training task types (never general/data/eval).
    """
    caps, kinds = _template_caps_kinds(t)
    has_training = any(_cap_is_training(c) for c in caps)
    has_data = any(_cap_is_data(c) for c in caps)
    has_eval = any(isinstance(c, str) and c.startswith("evaluation.") for c in caps) or "selection" in kinds

    if has_training:
        if task_type not in TRAINING_TASK_TYPES:
            bag.error("TASK_TYPE_CAPABILITY_MISMATCH", "task_type",
                      f"template contains training capabilities but task_type={task_type!r}; training graphs require a training task_type")
    elif task_type in TRAINING_TASK_TYPES:
        bag.error("TASK_TYPE_CAPABILITY_MISMATCH", "task_type",
                  f"task_type={task_type!r} requires a template with training capability nodes")
    elif has_data and not has_eval and task_type not in ("data", "general"):
        bag.error("TASK_TYPE_CAPABILITY_MISMATCH", "task_type",
                  f"data-only template cannot be instantiated as task_type={task_type!r}")

    is_data_task = (task_type == "data" and not has_training)
    has_training_security = has_training or (task_type in TRAINING_TASK_TYPES)
    return is_data_task, has_training_security



# ---------------------------------------------------------------------------
# Objective / Template / Method / Preset normalization (exact ref + loader checks)
# ---------------------------------------------------------------------------

def _normalize_objective(raw, project_id, bag, loaders, catalog):
    if raw is None:
        return None, None
    if isinstance(raw, Objective):
        rev_obj = new_objective_revision(project_id, "objective", 1, raw)
        return rev_obj.to_dict(), rev_obj.ref.digest

    if isinstance(raw, ObjectiveRevision):
        if raw.ref.project_id != project_id:
            bag.error("CROSS_PROJECT_REFERENCE", "bindings.objective", "objective belongs to another project")
            return None, None
        d = raw.to_dict()
    else:
        d = _as_mapping(raw)
        if d is None:
            bag.error("OBJECTIVE_INVALID", "bindings.objective", "objective must be Objective/ObjectiveRevision/ref")
            return None, None

    if isinstance(d.get("objective"), Mapping):
        if not _check_cross_project(d, project_id, "bindings.objective", bag):
            return None, None
        obj_fields = dict(d["objective"])
        obj_fields.setdefault("comparator", None)
        try:
            obj = Objective.from_dict(obj_fields)
            obj_id = d.get("id") or "objective"
            rev = d.get("revision") if type(d.get("revision")) is int and d["revision"] >= 1 else 1
            rev_obj = new_objective_revision(project_id, obj_id, rev, obj)
        except ContractError as exc:
            code = "CROSS_PROJECT_REFERENCE" if "cross-project" in str(exc) else "OBJECTIVE_INVALID"
            bag.error(code, "bindings.objective", str(exc))
            return None, None
        if d.get("digest") is None or d["digest"] != rev_obj.ref.digest:
            bag.error("DIGEST_MISMATCH", "bindings.objective", "objective revision digest mismatch or missing")
            return None, None
        ref = {"project_id": project_id, "kind": "objective", "id": obj_id,
               "revision": rev, "digest": rev_obj.ref.digest}
        # When a loader is configured, cross-check persisted ref via loader.
        loader = loaders.get("objective")
        if loader is not None:
            try:
                loaded = _call_loader(loader, ref, now=None)
                ld = _as_mapping(loaded)
                lrev = new_objective_revision(project_id, ld["id"], ld["revision"],
                                              Objective.from_dict(ld["objective"]))
                if lrev.ref.digest != ref["digest"] or lrev.ref.revision != ref["revision"]:
                    bag.error("OBJECTIVE_REF_MISMATCH", "bindings.objective",
                              "authoritative objective store disagrees with supplied objective revision")
            except KeyError:
                bag.error("OBJECTIVE_NOT_FOUND", "bindings.objective", "objective not found in registry store")
            except Exception as exc:
                bag.error("OBJECTIVE_REF_UNVERIFIED", "bindings.objective", f"objective loader check failed: {exc}")
        return d, ref["digest"]

    ref = _norm_5ref(d, expected_kind="objective", project_id=project_id, field="bindings.objective", bag=bag)
    if ref is None:
        return None, None
    loader = loaders.get("objective")
    found = _catalog_lookup(catalog, "objectives", ref)
    if found is None and loader is not None:
        try:
            found = _call_loader(loader, ref, now=None)
        except KeyError:
            found = None
        except Exception as exc:
            bag.error("OBJECTIVE_REF_UNVERIFIED", "bindings.objective", f"objective loader failed: {exc}")
            return None, ref["digest"]
    if found is None:
        bag.error("OBJECTIVE_REF_UNVERIFIED", "bindings.objective",
                  f"no read-only loader/catalog evidence for objective ref {ref['id']}@r{ref['revision']}")
        return None, ref["digest"]
    body, dg = _normalize_objective(found, project_id, _Bag(), {}, {})
    if body is None:
        bag.error("OBJECTIVE_INVALID", "bindings.objective", "loaded objective revision body invalid")
        return None, ref["digest"]
    if dg != ref["digest"] or body.get("revision") != ref["revision"] or body.get("id") != ref["id"]:
        bag.error("OBJECTIVE_REF_MISMATCH", "bindings.objective",
                  "loaded objective does not match pinned ref revision/digest")
        return None, ref["digest"]
    return body, dg


def _normalize_template(raw, project_id, bag, loaders, catalog, _depth=0):
    if raw is None:
        bag.error("TEMPLATE_REQUIRED", "bindings.template", "template binding is required for every plan")
        return None
    if _depth > 4:
        bag.error("TEMPLATE_REF_MISMATCH", "bindings.template", "template resolution depth exceeded")
        return None
    t = None
    requested_ref = None
    if isinstance(raw, TemplateRevision):
        t = raw
        requested_ref = t.ref
    else:
        d = _as_mapping(raw)
        if d is None:
            bag.error("TEMPLATE_INVALID", "bindings.template", "template must be a TemplateRevision or dict")
            return None
        if "nodes" not in d:
            ref = _norm_5ref(d, expected_kind="template", project_id=project_id,
                             field="bindings.template", bag=bag)
            if ref is None:
                return None
            requested_ref = ref
            found = _catalog_lookup(catalog, "templates", ref)
            if found is None and loaders.get("template") is not None:
                try:
                    found = _call_loader(loaders["template"], ref, now=None)
                except KeyError:
                    found = None
                except Exception as exc:
                    bag.error("TEMPLATE_NOT_FOUND", "bindings.template", f"template loader failed: {exc}")
                    return None
            if found is None:
                bag.error("TEMPLATE_NOT_FOUND", "bindings.template",
                          f"template {ref['id']}@r{ref['revision']} body not supplied")
                return None
            t = _normalize_template(found, project_id, bag, {}, {}, _depth=_depth + 1)
            if t is not None and (t.ref != ref):
                bag.error("TEMPLATE_REF_MISMATCH", "bindings.template",
                          "resolved template five-tuple (project/kind/id/revision/digest) does not match pinned ref")
                return None
            # Still cross-check loader below for the resolved template.
            requested_ref = ref
        else:
            clean = {k: v for k, v in d.items() if k != "created_at"}
            try:
                t = TemplateRevision.from_dict(clean, verify_digest=clean.get("digest") is not None)
            except Exception as exc:
                code = getattr(exc, "code", None) or "TEMPLATE_INVALID"
                bag.error(code, "bindings.template", f"invalid TemplateRevision: {exc}")
                return None
            requested_ref = t.ref

    if t is None:
        return None
    if t.project_id != project_id:
        bag.error("CROSS_PROJECT_REFERENCE", "bindings.template",
                  f"template project {t.project_id!r} != plan project {project_id!r}")
        return None

    loader = loaders.get("template")
    if loader is not None:
        try:
            loaded = _call_loader(loader, t.ref, now=None)
            clean = {k: v for k, v in _as_mapping(loaded).items() if k != "created_at"}
            lt = TemplateRevision.from_dict(clean, verify_digest=True)
            # Strict five-tuple comparison against both requested ref and supplied body ref.
            five_lt = {k: lt.ref[k] for k in ("project_id", "kind", "id", "revision", "digest")}
            five_req = {k: requested_ref[k] for k in ("project_id", "kind", "id", "revision", "digest")}
            if five_lt != five_req:
                bag.error("TEMPLATE_REF_MISMATCH", "bindings.template",
                          "template loader result five-tuple differs from pinned template ref")
                return None
            return lt
        except KeyError:
            bag.error("TEMPLATE_NOT_FOUND", "bindings.template", "template ref not found in template store")
            return None
        except Exception as exc:
            bag.error("TEMPLATE_REF_MISMATCH", "bindings.template", f"template loader verification failed: {exc}")
            return None
    return t




def _method_ref_of(obj):
    if isinstance(obj, MethodRevision):
        return dict(obj.ref)
    d = _as_mapping(obj)
    if d and isinstance(d.get("ref"), Mapping):
        return dict(d["ref"])
    return None


def _preset_ref_of(obj):
    if isinstance(obj, Preset):
        return dict(obj.ref)
    d = _as_mapping(obj)
    if d and isinstance(d.get("ref"), Mapping):
        return dict(d["ref"])
    return None


def _normalize_method(raw, project_id, bag, loaders, catalog, _depth=0):
    """Return (method_obj_or_None, method_ref_or_None). Full dicts (dimensions) never treated as refs."""
    if raw is None:
        return None, None
    if _depth > 4:
        bag.error("METHOD_REF_MISMATCH", "bindings.method", "method resolution depth exceeded")
        return None, None
    if isinstance(raw, MethodRevision):
        mr = raw
    else:
        d = _as_mapping(raw)
        if d is None:
            bag.error("METHOD_INVALID", "bindings.method", "method must be MethodRevision or method ref")
            return None, None
        is_ref_shape = "dimensions" not in d and (
            d.get("kind") == "method" or ("digest" in d and "revision" in d and "id" in d and "ref" not in d and "parameters" not in d))
        if is_ref_shape:
            ref = _norm_5ref(d, expected_kind="method", project_id=project_id, field="bindings.method", bag=bag)
            if ref is None:
                return None, None
            found = _catalog_lookup(catalog, "methods", ref)
            if found is None and loaders.get("method") is not None:
                try:
                    found = _call_loader(loaders["method"], ref, now=None)
                except KeyError:
                    found = None
                except Exception as exc:
                    bag.error("METHOD_REF_MISMATCH", "bindings.method", f"method loader failed: {exc}")
                    return None, ref
            if found is None:
                bag.error("METHOD_REF_UNVERIFIED", "bindings.method",
                          "method ref cannot be verified without method_loader or catalog body")
                return None, ref
            obj, loaded_ref = _normalize_method(found, project_id, bag, loaders, catalog, _depth=_depth + 1)
            if loaded_ref is None or any(loaded_ref[k] != ref[k] for k in ("project_id", "kind", "id", "revision", "digest")) or not isinstance(obj, MethodRevision):
                bag.error("METHOD_REF_MISMATCH", "bindings.method",
                          "loaded MethodRevision five-tuple does not match pinned method ref")
                return None, ref
            return obj, ref
        try:
            mr = MethodRevision.from_dict({k: v for k, v in d.items() if k != "created_at"})
        except ContractError as exc:
            bag.error("METHOD_INVALID", "bindings.method", f"invalid MethodRevision: {exc}")
            return None, None

    if mr.project_id != project_id:
        bag.error("CROSS_PROJECT_REFERENCE", "bindings.method", "MethodRevision belongs to another project")
        return None, None
    ref = dict(mr.ref)
    loader = loaders.get("method")
    if loader is not None:
        try:
            loaded = _call_loader(loader, ref, now=None)
            lobj = loaded if isinstance(loaded, MethodRevision) else MethodRevision.from_dict(
                {k: v for k, v in _as_mapping(loaded).items() if k != "created_at"})
            if dict(lobj.ref) != ref:
                bag.error("METHOD_REF_MISMATCH", "bindings.method",
                          "method store record five-tuple does not match supplied/pinned method ref")
                return None, ref
        except Exception as exc:
            bag.error("METHOD_REF_MISMATCH", "bindings.method", f"method ref not verified in store: {exc}")
            return None, ref
    return mr, ref




def _normalize_preset(raw, project_id, bag, loaders, catalog, _depth=0):
    """Return (preset_obj_or_PresetDict_or_None, preset_ref_or_None, preset_params_dict)."""
    if raw is None:
        return None, None, {}
    if _depth > 4:
        bag.error("PRESET_REF_MISMATCH", "bindings.preset", "preset resolution depth exceeded")
        return None, None, {}

    def check_loader_ref(ref):
        loader = loaders.get("preset")
        if loader is not None:
            try:
                loaded = _call_loader(loader, ref, now=None)
                lobj = loaded if isinstance(loaded, Preset) else Preset.from_dict(
                    {k: v for k, v in _as_mapping(loaded).items() if k != "created_at"})
                if dict(lobj.ref) != ref:
                    bag.error("PRESET_REF_MISMATCH", "bindings.preset", "preset store five-tuple mismatch")
                    return False
            except Exception as exc:
                bag.error("PRESET_REF_MISMATCH", "bindings.preset", f"preset ref not verified in store: {exc}")
                return False
        return True

    if isinstance(raw, Preset):
        p = raw
        if p.project_id != project_id:
            bag.error("CROSS_PROJECT_REFERENCE", "bindings.preset", "Preset belongs to another project")
            return None, None, {}
        if not check_loader_ref(dict(p.ref)):
            return None, dict(p.ref), {}
        return p, dict(p.ref), dict(p.parameters)

    d = _as_mapping(raw)
    if d is None:
        bag.error("PRESET_INVALID", "bindings.preset", "preset must be Preset, preset ref or parameter map")
        return None, None, {}

    # Ref shape ONLY when no `parameters` body key is present (full Preset.to_dict() has parameters!).
    is_ref_shape = "parameters" not in d and (
        d.get("kind") == "preset" or ("digest" in d and "revision" in d and ("preset_id" in d or "id" in d)))
    if is_ref_shape:
        ref = _norm_5ref(d, expected_kind="preset", project_id=project_id, field="bindings.preset", bag=bag)
        if ref is None:
            return None, None, {}
        found = _catalog_lookup(catalog, "presets", ref)
        if found is None and loaders.get("preset") is not None:
            try:
                found = _call_loader(loaders["preset"], ref, now=None)
            except KeyError:
                found = None
            except Exception as exc:
                bag.error("PRESET_REF_MISMATCH", "bindings.preset", f"preset loader failed: {exc}")
                return None, ref, {}
        if found is None:
            bag.error("PRESET_REF_UNVERIFIED", "bindings.preset",
                      "preset ref cannot be verified without preset_loader or catalog body")
            return None, ref, {}
        p_obj, pref, params = _normalize_preset(found, project_id, bag, loaders, catalog, _depth=_depth + 1)
        if pref != ref or not isinstance(p_obj, Preset):
            bag.error("PRESET_REF_MISMATCH", "bindings.preset",
                      "loaded Preset five-tuple does not match pinned preset ref")
            return None, ref, {}
        return p_obj, pref, params

    if "parameters" in d and isinstance(d.get("parameters"), Mapping):
        if "preset_id" in d or "method_id" in d:
            try:
                p = Preset.from_dict({k: v for k, v in d.items() if k != "created_at"})
                if p.project_id != project_id:
                    bag.error("CROSS_PROJECT_REFERENCE", "bindings.preset", "Preset belongs to another project")
                    return None, None, {}
                if not check_loader_ref(dict(p.ref)):
                    return None, dict(p.ref), {}
                return p, dict(p.ref), dict(p.parameters)
            except ContractError as exc:
                bag.error("PRESET_INVALID", "bindings.preset", f"invalid Preset: {exc}")
                return None, None, {}
        p_params = dict(d["parameters"])
    elif "preset_parameters" in d and isinstance(d.get("preset_parameters"), Mapping):
        p_params = dict(d["preset_parameters"])
    else:
        if any(k in d for k in ("digest", "revision", "project_id", "kind", "id", "ref")):
            bag.error("PRESET_INVALID", "bindings.preset",
                      "ambiguous preset dict: use exact preset ref or {'preset_parameters': {...}}")
            return None, None, {}
        p_params = dict(d)

    clean, bad = _safe_json(p_params)
    if bad or not isinstance(clean, dict):
        bag.error("INVALID_PRESET_PARAMETERS", "bindings.preset", "preset parameters must be finite JSON")
        return None, None, {}
    return {"parameters": clean}, None, clean




# ---------------------------------------------------------------------------
# Model normalization (ModelDetail, ModelCard, ModelRevision snapshot, ref)
# ---------------------------------------------------------------------------

def _model_info_reset(raw_present):
    return {
        "present": raw_present, "valid": False, "ref": None, "source_body": None,
        "artifact_kind": None, "is_adapter": False, "is_clue": False,
        "usable": None, "weight_count": None, "weights_present": None,
        "base_state": None, "base_resolved": False, "base_ref": None,
        "declared_base": None, "structure_known": False, "structure_summary": None,
        "structure_digest": None, "config_digest": None, "manifest_digest": None,
        "content_digest": None, "weight_hashes": set(), "base_digest": None,
        "tokenizer_digest": None, "tokenizer_present": False, "invalid_tokenizer": False,
        "tokenizer_alias_digests": [],
        "parameter_count": None, "model_id": None, "step": None, "checkpoint_label": None,
        "aliases": [], "path": None,
    }


def _norm_model_ref_fields(d):
    ref = d.get("ref") if isinstance(d.get("ref"), Mapping) else d
    keys = ("project_id", "kind", "id", "revision", "digest")
    if not all(k in ref for k in keys):
        return None
    try:
        rr = RevisionRef(ref["project_id"], ref["kind"], ref["id"], ref["revision"], ref["digest"])
    except ContractError:
        return None
    if rr.kind != "model":
        return None
    return asdict(rr)


def _parse_step_from_label(label):
    if isinstance(label, str):
        m = re.search(r"@(\d+)$", label)
        if m:
            return int(m.group(1))
    return None


def _tokenizer_from_files(items):
    tok = [f for f in items if isinstance(f, Mapping) and f.get("role") == "tokenizer"]
    if not tok:
        return None, 0, False
    logical = [{"path": str(f.get("path")), "sha256": f.get("sha256"),
                "bytes": f.get("bytes") if type(f.get("bytes")) is int else None}
               for f in sorted(tok, key=lambda x: str(x.get("path")))]
    commitment = digest({"tokenizer_files": logical})
    return commitment, len(tok), True


# ---------------------------------------------------------------------------
# Tokenizer canonical identity + controlled 05C / legacy / 06C bridge.
#
# Canonical cross-module value: 06C ``native_hf._tokenizer_obj_digest`` (semantic
# tokenizer identity: vocab + eos/bos/pad token ids + chat_template), computed via
# 06C's own digest function over a controlled file-derived view so no torch or
# transformers import is required. Legacy 05C file commitments and df13_arms
# ``student_ref.tokenizer_digest`` are NEVER blindly equated: they only become
# equivalent aliases of the canonical digest when bound to the exact same local
# tokenizer files (sha256 verified on disk). Pure manifest-only aliases are limited
# to deterministic functions of the same file_items manifest.
# ---------------------------------------------------------------------------

TOKENIZER_CANONICAL_ALGORITHM = "06C_TOKENIZER_OBJ_DIGEST_SHA256"
_TOKENIZER_LEGACY_REF_NAMES = frozenset({
    "special_tokens_map.json", "added_tokens.json", "vocab.json",
    "merges.txt", "chat_template.jinja",
})


class TokenizerIdentityMismatchError(ValueError):
    """Raised when a pinned tokenizer identity fails proven-identity verification."""

    code = "WRONG_START_J"


def _sha256_file_bytes(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _is_legacy_ref_tok_path(rel_path):
    p = str(rel_path)
    return p.startswith("tokenizer") or p in _TOKENIZER_LEGACY_REF_NAMES


def _is_non_weight_model_file(rel_path, item=None):
    low = str(rel_path).lower()
    if isinstance(item, Mapping) and item.get("role") == "weights":
        return False
    return not low.endswith((".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt"))


def tokenizer_manifest_file_aliases(items):
    """Pure (no-I/O) file-level aliases derivable from the SAME file_items manifest.

    Returns hex64 digests for 05C ``_tokenizer_from_files`` role commitment and the
    df13_arms ``student_ref.tokenizer_digest`` file-manifest commitment computed over
    the exact manifest file subset. Does NOT include 06C semantic object digest.
    """
    out = set()
    if not isinstance(items, (list, tuple)) or not items:
        return out
    fc, cnt, present = _tokenizer_from_files(items)
    if present and cnt > 0 and _is_hex64(fc):
        out.add(fc)
    entries = []
    ok = True
    for f in items:
        if not isinstance(f, Mapping):
            continue
        p = str(f.get("path") or "")
        if _is_legacy_ref_tok_path(p):
            if not _is_hex64(f.get("sha256")) or type(f.get("bytes")) is not int:
                ok = False
                break
            entries.append({"path": p, "bytes": f["bytes"], "sha256": f["sha256"]})
    if entries and ok:
        entries.sort(key=lambda x: tuple(x["path"].split("/")))
        lg = digest(entries)
        if _is_hex64(lg):
            out.add(lg)
    return out


def _tokenizer_obj_payload_from_dir(mdir):
    """Reconstruct 06C `_tokenizer_obj_digest` fields from local tokenizer files only.

    Uses only `tokenizers` + JSON/jinja files (never torch/transformers). Returns None
    when tokenizer.json is absent or not a parseable tokenizers serialization.
    """
    from tokenizers import Tokenizer as _HFTokenizer

    tj = mdir / "tokenizer.json"
    if not tj.is_file():
        return None
    try:
        tkj = _HFTokenizer.from_file(str(tj))
        vocab = sorted((str(k), int(v)) for k, v in tkj.get_vocab().items())
    except Exception:
        return None

    def _read_cfg(name):
        p = mdir / name
        if not p.is_file():
            return {}
        obj = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            raise ValueError(f"tokenizer json not object: {name}")
        return obj

    try:
        tcfg = _read_cfg("tokenizer_config.json")
        st = _read_cfg("special_tokens_map.json")
    except Exception:
        return None

    # Verified transformers 5.24 load precedence: chat_template.jinja file, then
    # special_tokens_map.json, then tokenizer_config.json.
    ct_jp = mdir / "chat_template.jinja"
    if ct_jp.is_file():
        try:
            ct = ct_jp.read_text(encoding="utf-8")
        except Exception:
            return None
    elif st.get("chat_template") is not None:
        ct = st.get("chat_template")
    elif tcfg.get("chat_template") is not None:
        ct = tcfg.get("chat_template")
    else:
        ct = None
    if isinstance(ct, list) and all(isinstance(x, Mapping) and "name" in x and "template" in x for x in ct):
        ct = {str(x["name"]): x["template"] for x in ct}

    def _token_id(key):
        val = st.get(key) if st.get(key) is not None else tcfg.get(key)
        if isinstance(val, Mapping):
            val = val.get("content")
        if not isinstance(val, str) or not val:
            return None
        tid = tkj.token_to_id(val)
        if tid is None:
            unk = st.get("unk_token") if st.get("unk_token") is not None else tcfg.get("unk_token")
            if isinstance(unk, Mapping):
                unk = unk.get("content")
            if isinstance(unk, str) and unk:
                tid = tkj.token_to_id(unk)
        return int(tid) if type(tid) is int else None

    return {
        "vocab": vocab,
        "eos_token_id": _token_id("eos_token"),
        "bos_token_id": _token_id("bos_token"),
        "pad_token_id": _token_id("pad_token"),
        "chat_template": ct,
    }


class _TokenizerDigestShim:
    """Controlled adapter exposing the exact attributes `_tokenizer_obj_digest` reads."""

    def __init__(self, payload):
        self._vocab = {k: v for k, v in payload["vocab"]}
        self.eos_token_id = payload["eos_token_id"]
        self.bos_token_id = payload["bos_token_id"]
        self.pad_token_id = payload["pad_token_id"]
        self.chat_template = payload["chat_template"]

    def get_vocab(self):
        return dict(self._vocab)


def tokenizer_obj_digest_from_files(model_dir):
    """Canonical 06C `_tokenizer_obj_digest` computed from local tokenizer files.

    Reuses 06C's `_tokenizer_obj_digest` function directly; returns None if the local
    tokenizer files cannot produce a complete semantic digest.
    """
    from ..adapters.training.native_hf import _tokenizer_obj_digest

    try:
        mdir = Path(model_dir).expanduser().resolve()
        if not mdir.is_dir():
            return None
        payload = _tokenizer_obj_payload_from_dir(mdir)
        if payload is None:
            return None
        return _tokenizer_obj_digest(_TokenizerDigestShim(payload))
    except Exception:
        return None


def _disk_tokenizer_digests_and_verify(mdir, file_items):
    """Hash small tokenizer/manifest files on disk and verify manifest consistency.

    Never hashes weight shard bodies. Returns (fc_dg_disk, legacy_dg_disk, verified_bool).
    """
    from ..models.inspector import _import_file_role

    entries_by_path = {}
    for p in sorted(mdir.rglob("*")):
        if p.is_symlink() or p.is_dir():
            continue
        rel = p.relative_to(mdir).as_posix()
        entries_by_path[rel] = p

    legacy_entries = []
    for rel, p in entries_by_path.items():
        if _is_legacy_ref_tok_path(rel):
            legacy_entries.append({"path": rel, "bytes": p.stat().st_size, "sha256": _sha256_file_bytes(p)})
    legacy_dg = digest(legacy_entries) if legacy_entries else None

    role_logical = []
    for rel in sorted(entries_by_path):
        if _import_file_role(rel) == "tokenizer":
            p = entries_by_path[rel]
            role_logical.append({"path": rel, "sha256": _sha256_file_bytes(p), "bytes": p.stat().st_size})
    fc_disk = digest({"tokenizer_files": role_logical}) if role_logical else None

    items_ok = True
    if file_items is not None:
        if not isinstance(file_items, (list, tuple)) or not file_items:
            items_ok = False
        else:
            for f in file_items:
                if not isinstance(f, Mapping):
                    items_ok = False
                    break
                rel = str(f.get("path") or "")
                if not rel or rel.startswith("/") or "\\" in rel or ".." in rel.split("/"):
                    items_ok = False
                    break
                if _is_non_weight_model_file(rel, f):
                    p = mdir / rel
                    if not p.is_file() or p.is_symlink():
                        items_ok = False
                        break
                    if not _is_hex64(f.get("sha256")) or _sha256_file_bytes(p) != f["sha256"]:
                        items_ok = False
                        break
            if items_ok:
                m_entries = []
                for f in file_items:
                    rel = str(f.get("path"))
                    if _is_legacy_ref_tok_path(rel):
                        m_entries.append({"path": rel, "bytes": f.get("bytes"), "sha256": f.get("sha256")})
                m_entries.sort(key=lambda x: tuple(x["path"].split("/")))
                legacy_entries_sorted = sorted(legacy_entries, key=lambda x: tuple(x["path"].split("/")))
                if m_entries != legacy_entries_sorted:
                    items_ok = False
    return fc_disk, legacy_dg, bool(items_ok and role_logical)


def tokenizer_identity_bridge(*, model_dir=None, file_items=None, tokenizer=None):
    """Prove which tokenizer digests denote the same tokenizer.

    - ``canonical_tokenizer_digest``: 06C semantic object digest (from verified local
      files and/or supplied live ``tokenizer`` object).
    - ``equivalent_tokenizer_digests``: canonical digest plus 05C file commitment and
      legacy ``student_ref`` file digest ONLY when local file bytes are verified.
      When local files are unverified/unavailable, no file commitment is aliased.
    """
    from ..adapters.training.native_hf import _tokenizer_obj_digest

    mdir = None
    if model_dir is not None and isinstance(model_dir, (str, Path)):
        try:
            cand = Path(model_dir).expanduser().resolve()
            if cand.is_dir():
                mdir = cand
        except Exception:
            mdir = None

    obj_from_tok = None
    if tokenizer is not None:
        try:
            obj_from_tok = _tokenizer_obj_digest(tokenizer)
        except Exception:
            obj_from_tok = None
    obj_from_disk = tokenizer_obj_digest_from_files(mdir) if mdir is not None else None

    tokenizer_matches_files = True
    if obj_from_tok is not None and obj_from_disk is not None:
        tokenizer_matches_files = (obj_from_tok == obj_from_disk)

    canonical = obj_from_tok if obj_from_tok is not None else obj_from_disk
    verified_local = False
    fc_disk = legacy_disk = None
    if mdir is not None:
        try:
            fc_disk, legacy_disk, items_ok = _disk_tokenizer_digests_and_verify(mdir, file_items)
            verified_local = bool(items_ok and (legacy_disk is not None or fc_disk is not None))
        except Exception:
            verified_local = False
        if obj_from_tok is not None and obj_from_disk is None and file_items is None:
            # Live tokenizer supplied alongside a non-standard local dir with no manifest:
            # never silently cross-alias unverified file digests to the live object.
            verified_local = False
        if not tokenizer_matches_files:
            verified_local = False

    equiv = set()
    if _is_hex64(canonical):
        equiv.add(canonical)
    fc_out = None
    legacy_out = legacy_disk if verified_local else None
    if verified_local:
        if file_items is not None:
            fc_out, cnt, present = _tokenizer_from_files(file_items)
            if present and cnt > 0 and _is_hex64(fc_out):
                equiv.add(fc_out)
        if fc_disk is not None and _is_hex64(fc_disk):
            equiv.add(fc_disk)
        if legacy_disk is not None and _is_hex64(legacy_disk):
            equiv.add(legacy_disk)
    elif fc_disk is not None and obj_from_tok is None:
        fc_out = fc_disk

    return {
        "algorithm": TOKENIZER_CANONICAL_ALGORITHM,
        "canonical_tokenizer_digest": canonical if _is_hex64(canonical) else None,
        "file_commitment_digest": fc_out if _is_hex64(fc_out) else None,
        "legacy_student_ref_digest": legacy_out if _is_hex64(legacy_out) else None,
        "equivalent_tokenizer_digests": sorted(equiv),
        "verified_local_files": bool(verified_local),
        "tokenizer_object_matches_files": bool(tokenizer_matches_files),
        "model_dir": str(mdir) if mdir is not None else None,
    }


def tokenizer_identity_aliases_for_model(*, model_dir=None, file_items=None, tokenizer=None):
    """Set of proven equivalent tokenizer digests for the explicit local evidence."""
    return set(tokenizer_identity_bridge(
        model_dir=model_dir, file_items=file_items, tokenizer=tokenizer)["equivalent_tokenizer_digests"])


def canonicalize_start_ref_tokenizer_pin(sr_raw, *, model_dir=None, tokenizer=None,
                                        file_items=None, project_id=None):
    """Verify a StartRef tokenizer pin and bridge it to canonical 06C object digest.

    Never mutates immutable input records; returns ``(new_sr_dict, bridge_info)``.
    Raises TokenizerIdentityMismatchError (code WRONG_START_J) if the pin is not a
    proven identity of the target tokenizer (or live tokenizer != local files).
    """
    if isinstance(sr_raw, StartRef):
        sr_dict = sr_raw.to_dict()
    elif isinstance(sr_raw, str):
        sr_dict = StartRef.parse(sr_raw, project_id=project_id).to_dict()
    elif isinstance(sr_raw, Mapping):
        sr_dict = StartRef.from_dict(dict(sr_raw), project_id=project_id or sr_raw.get("project_id")).to_dict()
    else:
        raise TokenizerIdentityMismatchError("start_ref must be a StartRef, mapping or canonical string")

    from ..adapters.training.native_hf import _tokenizer_obj_digest
    if model_dir is not None and tokenizer is not None:
        obj_live = _tokenizer_obj_digest(tokenizer)
        obj_disk = tokenizer_obj_digest_from_files(model_dir)
        if obj_disk is not None and obj_live != obj_disk:
            raise TokenizerIdentityMismatchError(
                "WRONG_START_J: live tokenizer object digest disagrees with local model tokenizer files")

    bridge = tokenizer_identity_bridge(
        model_dir=model_dir, file_items=file_items, tokenizer=tokenizer)
    pin = sr_dict.get("tokenizer_digest")
    aliases = set(bridge["equivalent_tokenizer_digests"])

    if model_dir is None and pin is not None and file_items is not None:
        manifest_aliases = tokenizer_manifest_file_aliases(file_items)
        if pin in manifest_aliases:
            info = dict(bridge, bridged_from_tokenizer_digest=pin, mode="manifest_file_aliases_only")
            return sr_dict, info

    if pin is not None:
        if pin not in aliases:
            raise TokenizerIdentityMismatchError(
                "WRONG_START_J: start_ref tokenizer_digest is not a verified identity of the bound tokenizer")
        canon = bridge.get("canonical_tokenizer_digest")
        if _is_hex64(canon) and sr_dict.get("tokenizer_digest") != canon:
            sr_dict["tokenizer_digest"] = canon
            # StartRef is content-addressed: drop old digest and re-derive via contract.
            sr_dict.pop("digest", None)
            sr_dict = StartRef.from_dict(sr_dict, project_id=sr_dict.get("project_id")).to_dict()

    info = dict(bridge, bridged_from_tokenizer_digest=pin, mode="canonical_object_bridge")
    return sr_dict, info


def _has_real_structure_dims(summary):
    """Require real architecture dims (hidden_size & num_hidden_layers positive ints + arch id)."""
    if not isinstance(summary, Mapping):
        return False
    if summary.get("structure_known") is False:
        return False
    h = summary.get("hidden_size")
    n = summary.get("num_hidden_layers")
    ident = summary.get("model_type") or summary.get("architecture") or summary.get("architectures")
    return (type(h) is int and h > 0 and type(n) is int and n > 0 and bool(ident))


def _structure_summary_from_dict(raw):
    cfg = raw.get("config") if isinstance(raw.get("config"), Mapping) else {}
    merged = {**cfg, **raw}
    n_layers = merged.get("num_hidden_layers")
    if n_layers is None:
        n_layers = merged.get("layers") if type(merged.get("layers")) is int else merged.get("num_layers")
    out = {
        "model_type": merged.get("model_type") or merged.get("architecture"),
        "architectures": merged.get("architectures") if isinstance(merged.get("architectures"), list) else None,
        "hidden_size": merged.get("hidden_size") if type(merged.get("hidden_size")) is int and not isinstance(merged.get("hidden_size"), bool) else None,
        "num_hidden_layers": n_layers if type(n_layers) is int and not isinstance(n_layers, bool) else None,
        "intermediate_size": merged.get("intermediate_size") if type(merged.get("intermediate_size")) is int else None,
        "vocab_size": merged.get("vocab_size") if type(merged.get("vocab_size")) is int else None,
        "structure_known": merged.get("structure_known", True) is not False,
    }
    clean = {k: v for k, v in out.items() if v is not None}
    if "stored_elements" in merged and type(merged["stored_elements"]) is int:
        clean["stored_elements"] = merged["stored_elements"]
    return _safe_json(clean)[0]


def _model_info(raw, project_id, field, bag, *, loader=None, catalog_models=(), depth=0):
    info = _model_info_reset(raw is not None)
    if raw is None:
        return info
    if depth > 4:
        bag.error("MODEL_REF_MISMATCH", field, "model resolution exceeded depth limit")
        return info

    d = _as_mapping(raw)
    if d is None:
        bag.error("MODEL_REF_INVALID", field, "model binding must be a model detail/card/ModelRevision/ref")
        return info

    # Loader is authoritative whenever configured: always verify through it.
    req_ref = _norm_model_ref_fields(d)
    if loader is not None:
        if req_ref is None:
            bag.error("MODEL_REF_REQUIRED", field, "model with loader requires exact model RevisionRef")
            return info
        if req_ref["project_id"] != project_id:
            bag.error("CROSS_PROJECT_REFERENCE", field, "model ref belongs to another project")
            return info
        try:
            loaded = _call_loader(loader, req_ref, now=None)
        except KeyError:
            bag.error("MODEL_NOT_FOUND", field, f"model {req_ref['id']}@r{req_ref['revision']} not found")
            info["ref"] = req_ref
            return info
        except Exception as exc:
            bag.error("MODEL_REF_MISMATCH", field, f"model loader could not verify pinned ref: {exc}")
            info["ref"] = req_ref
            return info
        sub = _model_info(loaded, project_id, field, bag, loader=None, catalog_models=(), depth=depth + 1)
        sref = sub.get("ref")
        if sref is None or sref["id"] != req_ref["id"] or sref["revision"] != req_ref["revision"] or sref["digest"] != req_ref["digest"]:
            bag.error("MODEL_REF_MISMATCH", field,
                      "model loader record does not match requested pinned ref id/revision/digest")
            info["ref"] = req_ref
            return info
        # If caller also supplied a full detail body, its ref must agree with requested ref.
        caller_detail_ref = _norm_model_ref_fields(d) if (isinstance(d.get("card"), Mapping) or d.get("record_type") == "MODEL_REVISION") else req_ref
        if caller_detail_ref != req_ref:
            bag.error("MODEL_REF_MISMATCH", field, "caller-supplied model body ref differs from pinned ref")
            return info
        return sub

    # No loader: self-verifying typed bodies allowed; bare refs rejected as unverified.
    if isinstance(d.get("detail"), Mapping):
        return _model_info(d["detail"], project_id, field, bag, loader=None, depth=depth + 1)

    # Normalize ModelCard-only dict into detail-like view.
    is_card_only = ("card_digest" in d and "identity" in d and "structure" in d and "card" not in d)
    if is_card_only:
        d = {"card": d, "ref": d.get("ref"), "project_id": d.get("project_id")}
    is_detail = isinstance(d.get("card"), Mapping)
    is_snapshot_record = (d.get("record_type") == "MODEL_REVISION" or
                          (d.get("kind") == "model" and "manifest_digest" in d and "header_summary" in d))

    ref = _norm_model_ref_fields(d)
    if ref is None and is_snapshot_record:
        ref = _norm_model_ref_fields({"project_id": d.get("project_id"), "kind": "model",
                                      "id": d.get("id"), "revision": d.get("revision"),
                                      "digest": d.get("digest")})
    if ref is not None:
        if ref["project_id"] != project_id:
            bag.error("CROSS_PROJECT_REFERENCE", field, "model ref belongs to another project")
            info["ref"] = ref
            return info
        info["ref"] = ref
    else:
        bag.error("MODEL_REF_REQUIRED", field, "model binding requires exact model RevisionRef")
        if isinstance(d.get("project_id"), str):
            _check_cross_project(d, project_id, field, bag)
        return info

    has_body_evidence = is_detail or is_snapshot_record or any(
        k in d for k in ("artifact_kind", "files", "weight_files", "structure", "content_digest"))
    if not has_body_evidence and catalog_models:
        for cand in catalog_models:
            cd = _as_mapping(cand)
            if cd is not None and _norm_model_ref_fields(cd) == ref:
                return _model_info(cd, project_id, field, bag, loader=None, depth=depth + 1)
    if not has_body_evidence:
        bag.error("MODEL_REF_UNVERIFIED", field,
                  f"bare model ref {ref['id']}@r{ref['revision']} has no loader or body evidence")
        info["ref"] = ref
        return info

    if is_snapshot_record and d.get("digest") is not None:
        body = {k: v for k, v in d.items() if k != "digest"}
        if not _is_hex64(d["digest"]) or digest(body) != d["digest"]:
            bag.error("DIGEST_MISMATCH", field, "ModelRevision snapshot digest mismatch")
            return info

    card = d.get("card") if is_detail else {}
    if not isinstance(card, Mapping):
        card = {}
    identity = card.get("identity") if isinstance(card.get("identity"), Mapping) else {}
    card_dg = card.get("card_digest")
    if isinstance(card_dg, str) and _is_hex64(card_dg) and is_detail:
        cbody = {k: v for k, v in card.items() if k != "card_digest"}
        if digest(cbody) != card_dg:
            bag.error("DIGEST_MISMATCH", field, "ModelCard card_digest mismatch")
            return info

    lineage = d.get("lineage") if isinstance(d.get("lineage"), Mapping) else {}
    base_model_block = lineage.get("base_model") if isinstance(lineage.get("base_model"), Mapping) else {}
    adapter_block = card.get("adapter") if isinstance(card.get("adapter"), Mapping) else None
    cfg = card.get("config") if isinstance(card.get("config"), Mapping) else {}
    struct = card.get("structure") if isinstance(card.get("structure"), Mapping) else {}
    files_block = d.get("files") if isinstance(d.get("files"), Mapping) else {}
    file_items = files_block.get("items") if isinstance(files_block.get("items"), list) else (
        d.get("files") if isinstance(d.get("files"), list) else [])

    artifact_kind = d.get("artifact_kind") or card.get("artifact_kind") or card.get("category")
    category = card.get("category")
    is_adapter = (artifact_kind == "ADAPTER" or category == "ADAPTER" or
                  bool(adapter_block and adapter_block.get("present")))
    is_clue = bool(d.get("clue_only") is True or card.get("clue_only") is True or
                   card.get("record_type") == "MODEL_CLUE" or d.get("record_type") == "MODEL_CLUE" or
                   card.get("state") == "CLUE_ONLY" or files_block.get("state") == "CLUE_ONLY")

    usable = d.get("usable") if "usable" in d else card.get("usable")
    weight_files = d.get("weight_files") if isinstance(d.get("weight_files"), list) else files_block.get("weight_files")
    weight_count = files_block.get("weight_file_count")
    if weight_count is None:
        if isinstance(weight_files, list):
            weight_count = len(weight_files)
        elif file_items:
            weight_count = sum(1 for f in file_items if isinstance(f, Mapping) and f.get("role") == "weights")
        elif is_snapshot_record:
            weight_count = len(d.get("weight_files") or [])

    base_state = lineage.get("base_state")
    base_ref = lineage.get("base_ref") or base_model_block.get("ref")
    if base_ref is not None:
        base_ref = _norm_model_ref_fields({"ref": base_ref}) or None
    if "resolved" in base_model_block:
        base_resolved = bool(base_model_block["resolved"])
    else:
        base_resolved = base_state in ("RESOLVED", "ROOT_BASE") and base_ref is not None
    declared_base = lineage.get("declared_base", base_model_block.get("declared"))
    if declared_base is None and adapter_block:
        declared_base = adapter_block.get("base_model_name_or_path")

    manifest_digest = d.get("manifest_digest") or identity.get("manifest_digest")
    artifact_digest = identity.get("artifact_digest") if _is_hex64(identity.get("artifact_digest")) else None
    content_digest = d.get("content_digest") or card.get("content_digest") or artifact_digest or manifest_digest
    config_digest = d.get("config_digest") or identity.get("config_digest")
    # Only true content/file-manifest/artifact digests may match a J content pin: never config_digest or record digest.
    weight_hashes = {h for h in (d.get("content_digest"), content_digest, artifact_digest, manifest_digest)
                     if _is_hex64(h)}

    tokenizer_digest = None
    invalid_tokenizer = False
    explicit_td = d.get("tokenizer_digest") or card.get("tokenizer_digest")
    if explicit_td is not None:
        if _is_hex64(explicit_td):
            tokenizer_digest = explicit_td
        else:
            invalid_tokenizer = True
    tok_from_files, tok_count, tok_present = _tokenizer_from_files(file_items)
    if tokenizer_digest is None and not invalid_tokenizer:
        tokenizer_digest = tok_from_files
    tokenizer_present = bool(_is_hex64(tokenizer_digest) and (tok_present or explicit_td is not None))

    manifest_tok_aliases = sorted(
        set(tokenizer_manifest_file_aliases(file_items)) |
        ({tokenizer_digest} if _is_hex64(tokenizer_digest) else set()))
    structure_summary = None
    if isinstance(d.get("structure"), Mapping) and not is_detail:
        s_in = dict(d["structure"])
        structure_summary = _structure_summary_from_dict(s_in)
    elif struct or cfg:
        structure_summary = _structure_summary_from_dict({**cfg, "structure_known": struct.get("structure_known", True)})
    elif d.get("model_type") or d.get("architectures"):
        structure_summary = _structure_summary_from_dict(d)

    if structure_summary is not None:
        real_dims = _has_real_structure_dims(structure_summary)
        structure_summary["structure_known"] = real_dims
        structure_summary = _safe_json(structure_summary)[0]
    structure_known = bool(structure_summary is not None and structure_summary.get("structure_known") is True)
    structure_digest = digest(structure_summary) if structure_known and structure_summary is not None else None

    parameter_count = struct.get("stored_elements") if struct.get("stored_elements") is not None else (
        d.get("parameter_count") if type(d.get("parameter_count")) is int else None)

    checkpoint_label = (d.get("start_label") or d.get("checkpoint_label") or d.get("checkpoint_id"))
    step = d.get("step") if type(d.get("step")) is int else _parse_step_from_label(checkpoint_label)
    model_id = card.get("model_id") or d.get("model_id")
    model_locator = None
    if isinstance(card.get("source"), Mapping) and isinstance(card["source"].get("locator"), str):
        model_locator = card["source"]["locator"]
    path = files_block.get("path") if isinstance(files_block.get("path"), str) else (
        d.get("path") if isinstance(d.get("path"), str) else None)
    aliases = []
    for a in (ref["id"], model_id, d.get("source_model_id"), model_locator, path):
        if isinstance(a, str) and a and a not in aliases:
            aliases.append(a)

    source_body = _to_storable(d)
    info.update({
        "valid": True, "ref": ref, "source_body": source_body,
        "artifact_kind": artifact_kind, "is_adapter": is_adapter, "is_clue": is_clue,
        "usable": usable, "weight_count": weight_count,
        "weights_present": (weight_count > 0) if type(weight_count) is int else None,
        "base_state": base_state, "base_resolved": base_resolved, "base_ref": base_ref,
        "declared_base": declared_base, "structure_known": structure_known,
        "structure_summary": structure_summary, "structure_digest": structure_digest,
        "config_digest": config_digest, "manifest_digest": manifest_digest,
        "content_digest": content_digest, "weight_hashes": weight_hashes,
        "base_digest": d.get("base_digest") if _is_hex64(d.get("base_digest")) else None,
        "tokenizer_digest": tokenizer_digest, "tokenizer_present": tokenizer_present,
        "invalid_tokenizer": invalid_tokenizer, "parameter_count": parameter_count,
        "tokenizer_alias_digests": manifest_tok_aliases,
        "model_id": model_id, "step": step, "checkpoint_label": checkpoint_label,
        "aliases": aliases, "path": path,
    })
    return info


def _normalize_explicit_structure(raw):
    """Return (summary_or_None, digest_or_None, ok_bool). Requires real dims."""
    if raw is None:
        return None, None, False
    if not isinstance(raw, Mapping):
        return None, None, False
    if isinstance(raw.get("card"), Mapping):
        card = raw["card"]
        st = card.get("structure") or {}
        cfg = card.get("config") or {}
        if st.get("structure_known") is False:
            return None, None, False
        summary = _structure_summary_from_dict(cfg)
        summary["structure_known"] = _has_real_structure_dims(summary)
        return summary, digest(summary) if summary["structure_known"] else None, summary["structure_known"]
    if raw.get("structure_known") is False:
        return None, None, False
    summary = _structure_summary_from_dict(dict(raw))
    ok = _has_real_structure_dims(summary)
    summary["structure_known"] = ok
    return summary, digest(summary) if ok else None, ok


def _normalize_tokenizer(raw, model_info, bag):
    """Return (tokenizer_summary_or_None, tokenizer_digest_or_None) — hex64 sha256 only."""
    if raw is not None:
        td = None
        src = "TOKENIZER_BINDING"
        if isinstance(raw, str):
            if not _is_hex64(raw):
                bag.error("INVALID_TOKENIZER_BINDING", "bindings.tokenizer", "tokenizer digest must be sha256 hex64")
                return None, None
            td = raw
            src = "DIGEST_REF"
        elif isinstance(raw, Mapping) or hasattr(raw, "to_dict"):
            d = _as_mapping(raw)
            if d is not None and isinstance(d.get("card"), Mapping):
                sub = _model_info(d, d["card"].get("project_id", ""), "bindings.tokenizer", _Bag())
                cand = sub.get("tokenizer_digest")
                if not _is_hex64(cand):
                    bag.error("INVALID_TOKENIZER_BINDING", "bindings.tokenizer", "model has no verifiable tokenizer digest")
                    return None, None
                td, src = cand, "MODEL_DETAIL"
            elif isinstance(d, Mapping):
                if "tokenizer_digest" in d:
                    cand = d["tokenizer_digest"]
                    if not _is_hex64(cand):
                        bag.error("INVALID_TOKENIZER_BINDING", "bindings.tokenizer", "tokenizer_digest must be sha256 hex64")
                        return None, None
                    td = cand
                elif isinstance(d.get("ref"), Mapping) and _is_hex64(d["ref"].get("digest")) and d.get("kind") in ("tokenizer", "dataset", "model"):
                    td = d["ref"]["digest"]
                    src = "TOKENIZER_REF"
                elif "files" in d and isinstance(d["files"], list) and d["files"]:
                    files = d["files"]
                    for f in files:
                        if not isinstance(f, Mapping) or not _is_hex64(f.get("sha256")):
                            bag.error("INVALID_TOKENIZER_BINDING", "bindings.tokenizer",
                                      "tokenizer file entries must carry sha256 sha256 hex64")
                            return None, None
                    logical = [{"name": Path_name(str(f.get("path", f.get("name", "")))),
                                "sha256": f["sha256"]} for f in sorted(files, key=lambda x: str(x.get("path", x.get("name", ""))))]
                    td = digest({"tokenizer_file_commitments": logical})
                    src = "TOKENIZER_FILES"
                elif _is_hex64(d.get("digest")) and ("tokenizer_id" in d or d.get("kind") == "tokenizer"):
                    td = d["digest"]
                    src = "TOKENIZER_REF"
            if td is None:
                bag.error("INVALID_TOKENIZER_BINDING", "bindings.tokenizer",
                          "tokenizer binding requires hex64 tokenizer_digest/ref or files with sha256")
                return None, None
        else:
            bag.error("INVALID_TOKENIZER_BINDING", "bindings.tokenizer", "unsupported tokenizer binding type")
            return None, None
        if not _is_hex64(td):
            bag.error("INVALID_TOKENIZER_BINDING", "bindings.tokenizer", "tokenizer digest must be sha256 hex64")
            return None, None
        out = {"tokenizer_digest": td}
        return out, td

    # Fallback to bound model's verified tokenizer digest only (never model record digest).
    if model_info is not None and model_info.get("present"):
        if model_info.get("invalid_tokenizer"):
            bag.error("INVALID_TOKENIZER_BINDING", "bindings.model", "bound model has invalid tokenizer_digest")
            return None, None
        td = model_info.get("tokenizer_digest")
        if _is_hex64(td) and model_info.get("tokenizer_present"):
            return {"tokenizer_digest": td}, td
    return None, None


def Path_name(p):
    norm = p.replace("\\", "/")
    return norm.rsplit("/", 1)[-1] if norm else p

# ---------------------------------------------------------------------------
# Views (03C ViewRef / legacy DatasetManifest / dataset ref) and Admission
# ---------------------------------------------------------------------------

def _coerce_view_ref(raw):
    d = _as_mapping(raw)
    if d is None:
        raise ContractError("ViewRef mapping required")
    sliced = {k: d[k] for k in _WR_ITEM_FIELDS if k in d}
    return ViewRef.from_dict(sliced)


def _coerce_admission(raw):
    if isinstance(raw, Admission):
        return raw
    d = _as_mapping(raw)
    if d is None:
        raise ContractError("Admission mapping required")
    kw = {k: d[k] for k in _ADM_FIELDS if k in d}
    return Admission(**kw)


def _view_info_from(raw, project_id, key, bag, role_hint=None, view_loader=None):
    if raw is None:
        return None
    attached_adm = None
    if isinstance(raw, Mapping) and ("view" in raw and "admission" in raw and "dataset_digest" not in raw):
        attached_adm = raw.get("admission")
        raw = raw.get("view")
    elif isinstance(raw, Mapping) and "view_ref" in raw and "dataset_digest" not in raw and isinstance(raw.get("view_ref"), (Mapping, ViewRef)):
        attached_adm = raw.get("admission")
        raw = raw.get("view_ref")

    if hasattr(raw, "view_refs") and isinstance(getattr(raw, "view_refs"), Mapping):
        out = []
        for k, vv in raw.view_refs.items():
            one = _view_info_from({"view": vv, "admission": (getattr(raw, "admissions", {}) or {}).get(k)},
                                  project_id, str(k), bag)
            if one is not None:
                out.extend(one if isinstance(one, list) else [one])
        return out

    d = _as_mapping(raw)
    if d is None:
        bag.error("VIEW_INVALID", f"bindings.views.{key}", "view binding must be ViewRef or dataset ref")
        return None

    if isinstance(raw, ViewRef) or ("dataset_digest" in d and "partition_digest" in d and "mapping_digest" in d):
        try:
            v = raw if isinstance(raw, ViewRef) else _coerce_view_ref(d)
        except ContractError as exc:
            bag.error("VIEW_INVALID", f"bindings.views.{key}", f"invalid ViewRef: {exc}")
            return None
        if v.project_id != project_id:
            bag.error("CROSS_PROJECT_REFERENCE", f"bindings.views.{key}", "ViewRef project mismatch")
            return None
        return {
            "kind": "view_ref", "view": v, "role": v.role, "direction": v.direction,
            "ref": v.ref(), "dataset_ref": v.dataset_ref(), "digest": v.digest,
            "dataset_digest": v.dataset_digest, "key": str(key), "attached_admission": attached_adm,
            "to_dict": v.to_dict,
        }

    if isinstance(raw, DatasetManifest) or ("manifest_digest" in d and "view" in d and "role" in d and "namespace" in d and "dataset_digest" not in d):
        try:
            dm = raw if isinstance(raw, DatasetManifest) else DatasetManifest(
                manifest_digest=d["manifest_digest"], role=d["role"], view=d["view"], namespace=d["namespace"])
        except ContractError as exc:
            bag.error("VIEW_INVALID", f"bindings.views.{key}", f"invalid DatasetManifest: {exc}")
            return None
        return {
            "kind": "dataset_manifest", "view": None, "manifest": dm, "role": dm.role,
            "direction": d.get("direction"), "ref": None,
            "digest": digest(asdict(dm)),
            "dataset_digest": None, "key": str(key), "attached_admission": attached_adm,
            "to_dict": lambda: {"manifest_digest": dm.manifest_digest, "role": dm.role,
                                "view": dm.view, "namespace": dm.namespace},
        }

    ref = None
    if d.get("kind") == "dataset" and {"project_id", "id", "revision", "digest"} <= set(d):
        if _is_hex64(d.get("digest")) and type(d.get("revision")) is int and d["revision"] >= 1:
            ref = {k: d[k] for k in ("project_id", "kind", "id", "revision", "digest")}
    elif isinstance(d.get("ref"), Mapping) and d["ref"].get("kind") == "dataset":
        cand = {k: d["ref"].get(k) for k in ("project_id", "kind", "id", "revision", "digest")}
        if _is_hex64(cand.get("digest")) and type(cand.get("revision")) is int:
            ref = cand
    if ref is not None:
        if ref["project_id"] != project_id:
            bag.error("CROSS_PROJECT_REFERENCE", f"bindings.views.{key}", "dataset ref belongs to another project")
            return None
        role = d.get("role") or role_hint
        direction = d.get("direction")
        if direction is None and isinstance(key, str) and re.fullmatch(r"[a-z]{2,3}-[a-z]{2,3}", key):
            direction = key
        return {
            "kind": "dataset", "view": None, "role": role, "direction": direction,
            "ref": ref, "dataset_ref": ref, "digest": ref["digest"],
            "dataset_digest": d.get("manifest_digest") or ref["digest"],
            "key": str(key), "attached_admission": attached_adm,
            "to_dict": lambda: dict(ref),
        }

    # Bare ViewRef ref (`kind == 'dataset_view'`) requires view_loader.
    if d.get("kind") == "dataset_view" and _is_hex64(d.get("digest")):
        if not _check_cross_project(d, project_id, f"bindings.views.{key}", bag):
            return None
        if view_loader is not None:
            try:
                loaded = _call_loader(view_loader, d, now=None)
                v = _coerce_view_ref(loaded)
                if v.digest != d["digest"]:
                    bag.error("VIEW_REF_UNVERIFIED", f"bindings.views.{key}", "view loader returned different digest")
                    return None
                return _view_info_from(v, project_id, key, bag)
            except Exception as exc:
                bag.error("VIEW_REF_UNVERIFIED", f"bindings.views.{key}", f"view loader failed: {exc}")
                return None
        bag.error("VIEW_REF_UNVERIFIED", f"bindings.views.{key}", "bare ViewRef ref requires full ViewRef or view_loader")
        return None

    bag.error("VIEW_INVALID", f"bindings.views.{key}", "unsupported view binding shape")
    return None


def _normalize_views(bindings, project_id, bag, view_loader=None):
    raw_entries = []

    def absorb(container, role_hint=None, is_eval=False):
        if container is None:
            return
        if hasattr(container, "view_refs") or (isinstance(container, Mapping) and "view_refs" in container):
            vr = container.view_refs if hasattr(container, "view_refs") else container["view_refs"]
            am = (getattr(container, "admissions", None) if hasattr(container, "admissions") else container.get("admissions")) or {}
            opid = getattr(container, "project_id", None) if hasattr(container, "project_id") else container.get("project_id")
            if opid is not None and opid != project_id:
                bag.error("CROSS_PROJECT_REFERENCE", "bindings.views", "MultilingualViewResult cross-project")
                return
            for k, vv in vr.items():
                absorb({"view": vv, "admission": am.get(k)}, role_hint=role_hint, is_eval=is_eval)
            return
        if isinstance(container, Mapping) and not (
                {"dataset_digest", "partition_digest"} <= set(container) or
                ("manifest_digest" in container and "role" in container) or
                (container.get("kind") == "dataset") or
                ("view" in container and "admission" in container) or
                ("view_ref" in container and "admission" in container)):
            for k, v in container.items():
                if isinstance(v, (list, tuple)):
                    for item in v:
                        raw_entries.append((str(k), item, role_hint, is_eval))
                else:
                    raw_entries.append((str(k), v, role_hint, is_eval))
            return
        if isinstance(container, (list, tuple)):
            for i, v in enumerate(container):
                raw_entries.append((f"{i}", v, role_hint, is_eval))
            return
        raw_entries.append(("single", container, role_hint, is_eval))

    if "views" in bindings and bindings["views"] is not None:
        views_raw = bindings["views"]
        if isinstance(views_raw, Mapping) and not (
                {"dataset_digest", "partition_digest"} <= set(views_raw) or
                ("manifest_digest" in views_raw and "role" in views_raw) or
                views_raw.get("kind") == "dataset" or "view_refs" in views_raw):
            for k, v in views_raw.items():
                if isinstance(v, (list, tuple)):
                    for item in v:
                        raw_entries.append((str(k), item, None, False))
                else:
                    raw_entries.append((str(k), v, None, False))
        else:
            absorb(views_raw)
    if "view" in bindings and bindings["view"] is not None:
        vraw = bindings["view"]
        if isinstance(vraw, (list, tuple)):
            for item in vraw:
                key_hint = "fit" if _guess_role(item) == "FIT" else "view"
                raw_entries.append((key_hint, item, None, False))
        else:
            key_hint = "fit" if _guess_role(vraw) == "FIT" else "view"
            raw_entries.append((key_hint, vraw, None, False))
    if "data" in bindings and bindings["data"] is not None:
        raw_entries.append(("data", bindings["data"], None, False))
    for role_key, rh in (("fit", "FIT"), ("dev", "DEV_SELECTION")):
        if role_key in bindings and bindings[role_key] is not None:
            raw_entries.append((role_key, bindings[role_key], rh, False))
    if "eval_views" in bindings and bindings["eval_views"] is not None:
        ev = bindings["eval_views"]
        if isinstance(ev, Mapping):
            for k, v in ev.items():
                if isinstance(v, (list, tuple)):
                    for item in v:
                        raw_entries.append((str(k), item, None, True))
                else:
                    raw_entries.append((str(k), v, None, True))
        else:
            absorb(ev, is_eval=True)

    infos, eval_infos = [], []
    seen = {}
    for key, raw_item, rh, is_eval in raw_entries:
        one = _view_info_from(raw_item, project_id, key, bag, role_hint=rh, view_loader=view_loader)
        if one is None:
            continue
        batch = one if isinstance(one, list) else [one]
        for vi in batch:
            v = vi["view"]
            dk = ("view", v.digest) if v is not None else (vi["kind"], vi["key"], digest(vi["to_dict"]()))
            if dk in seen:
                prev = seen[dk]
                if prev.get("attached_admission") is None and vi.get("attached_admission") is not None:
                    prev["attached_admission"] = vi["attached_admission"]
                continue
            seen[dk] = vi
            if is_eval:
                eval_infos.append(vi)
            else:
                infos.append(vi)
    return infos, eval_infos


def _guess_role(raw):
    d = _as_mapping(raw)
    if isinstance(d, Mapping):
        if isinstance(d.get("role"), str):
            return d["role"]
        inner = d.get("view")
        if isinstance(inner, Mapping) and isinstance(inner.get("role"), str):
            return inner["role"]
    return None


# ---------------------------------------------------------------------------
# Environment (07A) and pure freshness checks
# ---------------------------------------------------------------------------

def _device_type_of(value):
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "cpu":
            return "cpu"
        if low == "cuda" or low.startswith("cuda:") or low == "v100":
            return "cuda"
        return None
    if isinstance(value, Mapping):
        dt = value.get("device_type") or value.get("type")
        if isinstance(dt, str):
            low = dt.strip().lower()
            if low in ("cpu", "cuda"):
                return low
    return None


def _environment_stale_reasons(env_info, now=None):
    """Pure fail-closed freshness check at `now` from preflight environment inputs."""
    if not isinstance(env_info, Mapping):
        return ["SNAPSHOT_STALE"]
    current_now = time.time() if now is None else float(now)
    env_required = bool(env_info.get("environment_required"))
    present = bool(env_info.get("present"))
    if env_required and not present:
        return ["ENVIRONMENT_REQUIRED"]
    if not env_info.get("snapshot_present"):
        if present or env_required:
            return ["ENVIRONMENT_SNAPSHOT_MISSING"]
        return []
    if env_info.get("snapshot_stale_at_compile"):
        return ["SNAPSHOT_STALE"]
    sampled_at = env_info.get("sampled_at")
    if not isinstance(sampled_at, (int, float)) or isinstance(sampled_at, bool):
        return ["SNAPSHOT_STALE"]
    ttl = env_info.get("ttl_seconds")
    ttl_val = float(ttl) if isinstance(ttl, (int, float)) and ttl else float(DEFAULT_TTL_SECONDS)
    age = current_now - float(sampled_at)
    if age > ttl_val or age < -CLOCK_SKEW_TOLERANCE_SECONDS:
        return ["SNAPSHOT_STALE"]
    if env_info.get("reported_state") != "READY" or env_info.get("reported_status") != "OBSERVED":
        return ["ENVIRONMENT_CAPABILITY_HOLD"]
    if env_info.get("target_device_type") == "cuda" and env_info.get("cuda_available") is not True:
        return ["ENVIRONMENT_CAPABILITY_HOLD"]
    return []


def _normalize_environment(bindings, project_id, task_type, reqs, overrides, bag, loaders, current_now):
    env_raw = bindings.get("environment")
    snap_raw = None
    for k in ("snapshot", "environment_snapshot"):
        if k in bindings and bindings[k] is not None:
            snap_raw = bindings[k]
            break

    env_ref = None
    if isinstance(env_raw, CapabilitySnapshot):
        if snap_raw is None:
            snap_raw = env_raw
        env_raw = None
    elif isinstance(env_raw, Mapping) and (env_raw.get("scope") == "ENVIRONMENT_CAPABILITY_SNAPSHOT" or
                                           ("sampled_at" in env_raw and "ttl_seconds" in env_raw and
                                            "cuda_available" in env_raw and "card" not in env_raw)):
        if snap_raw is None:
            snap_raw = env_raw
        env_raw = None

    if env_raw is not None:
        d = _as_mapping(env_raw)
        if d is not None and isinstance(d.get("ref"), Mapping) and d["ref"].get("kind") == "environment":
            cand = d["ref"]
        elif d is not None:
            cand = d
        else:
            cand = None
        if cand is not None and {"project_id", "kind", "id", "revision", "digest"} <= set(cand):
            try:
                er = EnvironmentRef.from_dict({k: cand[k] for k in ("project_id", "kind", "id", "revision", "digest")})
                if er.project_id != project_id:
                    bag.error("CROSS_PROJECT_REFERENCE", "bindings.environment",
                              f"environment ref project {er.project_id} != plan project {project_id}")
                else:
                    env_ref = er.to_dict()
            except ContractError as exc:
                bag.error("ENVIRONMENT_REF_MISMATCH", "bindings.environment", f"invalid EnvironmentRef: {exc}")
        else:
            bag.error("ENVIRONMENT_REF_MISMATCH", "bindings.environment", "environment binding must be EnvironmentRef or CapabilitySnapshot")

    snap = None
    if snap_raw is None and env_ref is not None and loaders.get("environment_snapshot") is not None:
        try:
            snap_raw = _call_loader(loaders["environment_snapshot"], env_ref, now=current_now)
        except KeyError:
            snap_raw = None
        except Exception as exc:
            bag.error("ENVIRONMENT_LOOKUP_FAILED", "bindings.environment", f"environment snapshot lookup failed: {exc}")
            snap_raw = None

    if snap_raw is not None:
        try:
            snap = CapabilitySnapshot.from_dict(snap_raw)
            if snap.project_id is not None and snap.project_id != project_id:
                bag.error("CROSS_PROJECT_REFERENCE", "bindings.snapshot",
                          f"snapshot project {snap.project_id} != plan project {project_id}")
                snap = None
        except ContractError as exc:
            bag.error("INVALID_CAPABILITY_SNAPSHOT", "bindings.snapshot", f"invalid CapabilitySnapshot: {exc}")
            snap = None

    if snap is not None and env_ref is None and snap.ref is not None:
        env_ref = dict(snap.ref)

    if snap is not None and env_ref is not None:
        sref = snap.ref
        mismatch = False
        if sref is not None:
            for k in ("project_id", "id", "revision", "digest"):
                if sref.get(k) != env_ref.get(k):
                    mismatch = True
        if snap.environment_id is not None and snap.environment_id != env_ref.get("id"):
            mismatch = True
        if mismatch:
            bag.error("ENVIRONMENT_REF_MISMATCH", "bindings.environment",
                      "snapshot ref/id does not match bound environment revision ref")

    evaluated = None
    is_stale = False
    if snap is not None:
        evaluated = evaluate_capability_snapshot(snap, now=current_now)
        is_stale = bool(evaluated.stale) or evaluated.sampled_at is None

    explicit_device = overrides.get("device", bindings.get("device"))
    target_dt = _device_type_of(explicit_device) if explicit_device is not None else None
    if target_dt is None and snap is not None:
        target_dt = "cuda" if snap.cuda_available is True else "cpu"

    env_present = env_ref is not None or snap is not None
    if reqs["environment"] and not env_present:
        bag.error("ENVIRONMENT_REQUIRED", "bindings.environment",
                  f"environment binding is required for task_type {task_type!r}")
    if snap is not None:
        if is_stale:
            bag.error("SNAPSHOT_STALE", "bindings.environment",
                      f"environment capability snapshot stale or unprobed (sampled_at={snap.sampled_at}, ttl_seconds={snap.ttl_seconds})")
        elif evaluated is not None and (evaluated.state != "READY" or evaluated.status != "OBSERVED"):
            bag.error("ENVIRONMENT_CAPABILITY_HOLD", "bindings.environment",
                      f"environment capability snapshot is HOLD/{evaluated.status} (fail-closed, not READY even on CPU)")
        elif target_dt == "cuda" and evaluated is not None and evaluated.cuda_available is not True:
            bag.error("CUDA_DEVICE_UNAVAILABLE", "bindings.environment",
                      "CUDA target requested but environment snapshot reports CUDA unavailable")
    elif env_ref is not None:
        # Once an environment ref is bound, a capability snapshot must back it (never trust bare env ref).
        bag.error("ENVIRONMENT_SNAPSHOT_MISSING", "bindings.environment",
                  "bound environment ref has no capability snapshot")

    cap_digest = None
    cap_key = None
    if snap is not None and not is_stale and evaluated is not None and evaluated.state == "READY":
        cap_digest = evaluated.capability_digest
        cap_key = evaluated.capability_digest or cap_digest

    env_info = {
        "present": env_present, "snapshot_present": snap is not None,
        "ref": dict(env_ref) if env_ref else None,
        "environment_id": (env_ref or {}).get("id") or (snap.environment_id if snap else None),
        "environment_required": bool(reqs["environment"]),
        "target_device_type": target_dt,
        "sampled_at": snap.sampled_at if snap else None,
        "ttl_seconds": float(snap.ttl_seconds) if snap else None,
        "snapshot_stale_at_compile": bool(is_stale) if snap else False,
        "reported_state": snap.state if snap else None,
        "reported_status": snap.status if snap else None,
        "cuda_available": snap.cuda_available if snap else None,
        "evaluated_state": evaluated.state if evaluated is not None else None,
        "capability_digest": cap_digest, "capability_key": cap_key,
        "fresh": bool(snap is not None and not is_stale and evaluated is not None and evaluated.state == "READY"),
        "stale": bool(is_stale) if snap else False,
    }
    return env_ref, snap, env_info, explicit_device


# ---------------------------------------------------------------------------
# StartRef / J strict verification
# ---------------------------------------------------------------------------

def _normalize_start_ref(raw, project_id, field, bag):
    if raw is None:
        return None
    try:
        sr = StartRef.parse(raw, project_id=project_id)
        if sr.project_id != project_id:
            bag.error("CROSS_PROJECT_REFERENCE", field, "StartRef belongs to another project")
            return None
        return sr
    except ContractError as exc:
        msg = str(exc)
        code = "CROSS_PROJECT_REFERENCE" if "cross-project" in msg else "INVALID_START_REF"
        bag.error(code, field, f"invalid StartRef: {msg}")
        return None


def _expected_start_from(template, bindings, project_id, bag):
    for raw in (bindings.get("expected_start_ref"), bindings.get("expected_j")):
        if raw is not None:
            return _normalize_start_ref(raw, project_id, "bindings.expected_start_ref", bag)
    if template is not None and isinstance(template.metadata, Mapping):
        for key in ("start_ref", "expected_start_ref", "base"):
            val = template.metadata.get(key)
            if val is not None:
                if key == "base" and isinstance(val, str) and not re.fullmatch(r"[^@\s]+@\d+", val):
                    continue
                return _normalize_start_ref(val, project_id, "template.metadata." + key, bag)
    return None


def _start_refs_differ(expected, actual):
    """Strict field-by-field comparison including kind; expected pinned field missing on actual fails."""
    reasons = []
    if expected.kind != actual.kind:
        reasons.append(f"start_ref kind expected {expected.kind!r} != actual {actual.kind!r}")
    for f in ("label", "step", "content_digest", "model_ref", "base_digest", "tokenizer_digest", "adapter"):
        ev = getattr(expected, f)
        av = getattr(actual, f)
        if f == "model_ref" and ev is not None and av is not None:
            if ev != av:
                reasons.append("model_ref differs between expected start J and bound start_ref")
            continue
        if ev is not None and ev != av:
            reasons.append(f"{f} expected {ev!r} != actual {av!r}")
    return reasons




def _compare_start_to_model(sr, model_info, base_model_info, tok_digest, adapter_decl, bag,
                            field="bindings.start_ref"):
    """Strict J pin check: pinned fields must have matching evidence (never silently skipped)."""
    wrong_reasons = []
    unver_reasons = []

    if sr.model_ref is not None:
        mref = model_info.get("ref") if model_info else None
        if mref is None:
            unver_reasons.append("start_ref pins model_ref but bound model has no exact ModelRevision ref")
        elif mref != sr.model_ref:
            wrong_reasons.append(f"start_ref model_ref {sr.model_ref['id']}@r{sr.model_ref['revision']} != bound model ref")

    if sr.content_digest is not None:
        hashes = model_info.get("weight_hashes") if model_info else set()
        if not hashes:
            unver_reasons.append("start_ref pins content_digest but bound model lacks weights/manifest content digest")
        elif sr.content_digest not in hashes:
            wrong_reasons.append("start_ref content_digest does not match model content/manifest digest")

    if sr.step is not None:
        m_step = model_info.get("step") if model_info else None
        if m_step is not None:
            if m_step != sr.step:
                wrong_reasons.append(f"start step {sr.step} != bound model checkpoint step {m_step}")
        else:
            strong_pin_ok = (
                (sr.content_digest is not None and sr.content_digest in (model_info.get("weight_hashes") or set())) or
                (sr.model_ref is not None and model_info.get("ref") == sr.model_ref)
            )
            if not strong_pin_ok:
                unver_reasons.append(f"start_ref pins step={sr.step} without model step evidence or verified content/model_ref pin")

    chk_label = model_info.get("checkpoint_label") if model_info else None
    if sr.label and isinstance(chk_label, str):
        m_base = re.sub(r"@\d+$", "", chk_label)
        if m_base and m_base != sr.label:
            wrong_reasons.append(f"start label {sr.label!r} != bound checkpoint label {m_base!r}")

    if sr.base_digest is not None:
        base_hashes = set()
        if model_info and model_info.get("base_digest"):
            base_hashes.add(model_info["base_digest"])
        if base_model_info:
            base_hashes |= set(base_model_info.get("weight_hashes") or set())
            if base_model_info.get("content_digest"):
                base_hashes.add(base_model_info["content_digest"])
        if not base_hashes:
            unver_reasons.append("start_ref pins base_digest but no base model content digest evidence bound")
        elif sr.base_digest not in base_hashes:
            wrong_reasons.append("start_ref base_digest does not match bound base model content digest")

    if sr.tokenizer_digest is not None:
        eff_td = tok_digest or (model_info.get("tokenizer_digest") if model_info else None)
        known_tok = {x for x in ((model_info or {}).get("tokenizer_alias_digests") or ()) if _is_hex64(x)}
        if _is_hex64(eff_td):
            known_tok.add(eff_td)
        if _is_hex64(sr.tokenizer_digest) and sr.tokenizer_digest in known_tok:
            pass
        elif not known_tok and not _is_hex64(eff_td):
            unver_reasons.append("start_ref pins tokenizer_digest but no hex64 tokenizer digest bound")
        else:
            wrong_reasons.append("start_ref tokenizer_digest differs from bound tokenizer digest")

    if sr.adapter is not None:
        # Adapter pin NEVER self-authenticates: independent plan/bindings/overrides/template
        # adapter declaration is required even when adapter value came from start_ref itself.
        if adapter_decl is not None and sr.adapter != adapter_decl:
            wrong_reasons.append(f"start_ref adapter {sr.adapter!r} != declared adapter mode {adapter_decl!r}")
        elif adapter_decl is None:
            unver_reasons.append(f"start_ref pins adapter {sr.adapter!r} but no independent adapter mode evidence declared in plan/bindings/overrides")

    if wrong_reasons:
        bag.error("WRONG_START_J", field,
                  "wrong start J (起点 J 不匹配): " + "; ".join(wrong_reasons),
                  mismatch_details=wrong_reasons)
    if unver_reasons:
        bag.error("START_REF_UNVERIFIED", field,
                  "cannot verify pinned start J fields (fail-closed): " + "; ".join(unver_reasons),
                  unverified_details=unver_reasons)




# ---------------------------------------------------------------------------
# Acceptance protocol (04C)
# ---------------------------------------------------------------------------

def _coerce_pd_from_spec(d):
    pd = ProtocolDigest(d["protocol_digest"], d.get("role"), d["specification"])
    return pd


def _validate_pd_policy(pd, bag):
    spec = pd.specification or {}
    if spec.get("adoption_policy") not in (None, "HUMAN_DECISION_ONLY"):
        bag.error("ACCEPTANCE_PROTOCOL_POLICY_INVALID", "bindings.acceptance",
                  "acceptance protocol must keep adoption_policy='HUMAN_DECISION_ONLY'")
    if spec.get("auto_promote") is True:
        bag.error("AUTO_PROMOTION_FORBIDDEN", "bindings.acceptance", "acceptance cannot auto-promote")


def _protocol_from_loader_or_catalog(loader, catalog, project_id, p_digest):
    if loader is not None:
        try:
            res = _call_flexible(loader, [(project_id, p_digest), (p_digest,), (({"project_id": project_id, "kind": "evaluation_protocol", "digest": p_digest},))])
        except KeyError:
            res = None
        except Exception:
            res = None
        if res is not None:
            pd = _try_protocol_digest(res)
            if pd is not None:
                return pd
    for item in _catalog_items(catalog, "protocols"):
        pd = _try_protocol_digest(item)
        if pd is not None and pd.protocol_digest == p_digest:
            return pd
    return None


def _try_protocol_digest(obj):
    if obj is None:
        return None
    if isinstance(obj, ProtocolDigest):
        return obj
    if isinstance(obj, list) and obj:
        for it in obj:
            pd = _try_protocol_digest(it)
            if pd is not None:
                return pd
        return None
    if isinstance(obj, Mapping) and "body" in obj and isinstance(obj["body"], Mapping):
        return _try_protocol_digest(obj["body"])
    if isinstance(obj, EvaluationProtocol):
        return None
    d = _as_mapping(obj)
    if isinstance(d, Mapping) and "protocol_digest" in d and isinstance(d.get("specification"), Mapping):
        try:
            return _coerce_pd_from_spec(d)
        except ContractError:
            return None
    return None


def _normalize_acceptance(raw, project_id, task_type, template, bag, loaders, catalog):
    """Return (summary_or_None, pd_obj_or_None, role_or_None)."""
    if raw is None:
        # Template pin alone is NOT a verified acceptance protocol: still try to resolve via loader/catalog.
        if template is not None and template.protocol is not None:
            tp = template.protocol
            pin_dg = tp if isinstance(tp, str) else (tp.get("protocol_digest") if isinstance(tp, Mapping) else None)
            if _is_hex64(pin_dg):
                found = _protocol_from_loader_or_catalog(loaders.get("protocol"), catalog, project_id, pin_dg)
                if found is not None:
                    _validate_pd_policy(found, bag)
                    return {"protocol_digest": found.protocol_digest, "role": found.role}, found, found.role
                bag.error("ACCEPTANCE_PROTOCOL_UNVERIFIED", "bindings.acceptance",
                          "template pinned protocol_digest cannot be resolved without protocol_loader or catalog")
                return None, None, None
        return None, None, None

    try:
        if isinstance(raw, ProtocolDigest):
            pd = ProtocolDigest.from_dict(raw.to_dict())
            _validate_pd_policy(pd, bag)
            return {"protocol_digest": pd.protocol_digest, "role": pd.role}, pd, pd.role
        if isinstance(raw, EvaluationProtocol):
            raw = {"protocol_digest": raw.protocol_digest, "role": raw.role}

        d = _as_mapping(raw)
        if d is None:
            raise ContractError("acceptance must be ProtocolDigest, EvaluationProtocol or protocol dict")
        if d.get("auto_promote") is True:
            bag.error("AUTO_PROMOTION_FORBIDDEN", "bindings.acceptance", "acceptance cannot auto-promote models")
            return None, None, None
        if "eval_method" in d:
            pd = compile_protocol(d["eval_method"], d.get("selection_policy"), project_id=project_id)
            _validate_pd_policy(pd, bag)
            return {"protocol_digest": pd.protocol_digest, "role": pd.role}, pd, pd.role
        if "protocol_digest" in d and isinstance(d.get("specification"), Mapping):
            pd = _coerce_pd_from_spec(d)
            _validate_pd_policy(pd, bag)
            pid_hint = pd.specification.get("project_id")
            if pid_hint is not None and pid_hint != project_id:
                bag.error("CROSS_PROJECT_REFERENCE", "bindings.acceptance", "protocol specification cross-project")
                return None, None, None
            loader = loaders.get("protocol")
            if loader is not None:
                found = _protocol_from_loader_or_catalog(loader, {}, project_id, pd.protocol_digest)
                if found is not None and found.protocol_digest != pd.protocol_digest:
                    bag.error("ACCEPTANCE_PROTOCOL_MISMATCH", "bindings.acceptance", "protocol loader digest mismatch")
                    return None, None, None
            return {"protocol_digest": pd.protocol_digest, "role": pd.role}, pd, pd.role
        if _is_hex64(d.get("protocol_digest")):
            role = d.get("role")
            if role is not None and role not in EVAL_ROLES:
                bag.error("INVALID_ACCEPTANCE_PROTOCOL", "bindings.acceptance", f"invalid protocol role {role!r}")
                return None, None, None
            found = _protocol_from_loader_or_catalog(loaders.get("protocol"), catalog, project_id, d["protocol_digest"])
            if found is None:
                bag.error("ACCEPTANCE_PROTOCOL_UNVERIFIED", "bindings.acceptance",
                          "bare protocol_digest without specification requires protocol_loader or catalog evidence")
                return None, None, None
            if role is not None and found.role != role:
                bag.error("ACCEPTANCE_PROTOCOL_MISMATCH", "bindings.acceptance",
                          f"protocol role {found.role!r} != requested role {role!r}")
                return None, None, None
            _validate_pd_policy(found, bag)
            return {"protocol_digest": found.protocol_digest, "role": found.role}, found, found.role
        raise ContractError("acceptance dict requires protocol_digest (+ specification) or eval_method")
    except ContractError as exc:
        bag.error("INVALID_ACCEPTANCE_PROTOCOL", "bindings.acceptance", f"invalid acceptance protocol: {exc}")
        return None, None, None

# ---------------------------------------------------------------------------
# Slot binding (typed ports, training role guards, explicit slot hygiene)
# ---------------------------------------------------------------------------

def _port_dict(p):
    return {"type": list(p.types)[0] if len(p.types) == 1 else sorted(p.types), "role": p.role, "view": p.view}


def _consumer_port_consensus(dag, consumers):
    roles = set()
    views = set()
    data_port_names = set()
    training_consumers = set()
    node_by_id = {n["id"]: n for n in (dag or {}).get("nodes", [])}
    for c in consumers:
        if not isinstance(c, str) or "." not in c:
            continue
        nid, pname = c.split(".", 1)[0], c.split(".", 1)[1]
        n = node_by_id.get(nid)
        if n is None:
            continue
        ip = (n.get("input_ports") or {}).get(pname) or {}
        if ip.get("role") is not None:
            roles.add(ip["role"])
        if ip.get("view") is not None:
            views.add(ip["view"])
        if _is_training_node(n):
            training_consumers.add(c)
            if pname in ("data", "fit", "dataset", "fit_data", "train_data"):
                data_port_names.add(pname)
    consensus_role = next(iter(roles)) if len(roles) == 1 else None
    consensus_view = next(iter(views)) if len(views) == 1 else None
    return {
        "role": consensus_role, "view": consensus_view,
        "training_consumed": bool(training_consumers), "training_data_port": bool(data_port_names),
        "roles": sorted(roles),
    }


def _slot_actual_port_for_model(info, slot_port, role, start_ref, use_start_ref=False):
    types = slot_port.types
    if "StartRef" in types and start_ref is not None and use_start_ref:
        return Port(("StartRef",), None, None), start_ref.to_dict()
    for t in _MODEL_VALUE_TYPES:
        if t in types:
            r = role if role in ("student", "teacher") else "student"
            actual_role = r if t == "ModelRef" else role
            pt = Port((t,), actual_role, None)
            ref = info.get("ref")
            if t == "ModelRef":
                val = {
                    "model_id": info.get("model_id") or (ref["id"] if ref else None),
                    "content_digest": info.get("content_digest") or (ref["digest"] if ref else None),
                    "tokenizer_digest": info.get("tokenizer_digest") if _is_hex64(info.get("tokenizer_digest")) else None,
                    "role": r, "model_ref": ref, "artifact_kind": info.get("artifact_kind"),
                    "base_model_ref": info.get("base_ref"),
                }
            elif t == "CheckpointRef":
                val = {"checkpoint_id": info.get("checkpoint_label") or (ref["id"] if ref else None),
                       "step": info.get("step"), "content_digest": info.get("content_digest"),
                       "model_ref": ref}
            else:
                val = {"model_ref": ref, "ref": ref, "content_digest": info.get("content_digest"),
                       "artifact_kind": info.get("artifact_kind"), "base_model_ref": info.get("base_ref"),
                       "model_id": info.get("model_id") or (ref["id"] if ref else None)}
            return pt, _strip_sensitive(val)
    return None, None


def _candidate_view_port(vi, slot_port, *, is_training_fit_slot, eff_role, eff_view):
    types = slot_port.types
    if is_training_fit_slot:
        # Training data inputs MUST bind an exact 03C ViewRef with role FIT.
        if vi.get("view") is None or vi["view"].role != "FIT":
            return None
    else:
        v_role = vi.get("role")
        if eff_role is not None and v_role is not None and v_role != eff_role:
            return None
        if eff_role is not None and v_role is None and vi.get("kind") == "dataset":
            return None

    if "ViewRef" in types and vi.get("view") is not None:
        pt = Port(("ViewRef",), vi["view"].role, None)
        if compatible(pt, slot_port):
            return pt
    if "DatasetManifest" in types and vi.get("role") in VIEWS:
        role = vi["role"]
        v_view = slot_port.view if slot_port.view is not None else (eff_view if eff_view in VIEWS[role] else _DEFAULT_LEGACY_VIEW[role])
        if v_view in VIEWS[role]:
            pt = Port(("DatasetManifest",), role, v_view)
            if compatible(pt, slot_port):
                return pt
    if "DatasetRevision" in types and vi.get("dataset_ref") is not None:
        pt = Port(("DatasetRevision",), vi.get("role"), None)
        if compatible(pt, slot_port):
            return pt
    return None


def _materialize_view_value(cands, pt, slot_port, namespace):
    if pt.types == ("ViewRef",):
        ordered = sorted(cands, key=lambda vi: (vi.get("view").digest if vi.get("view") else vi.get("digest", "")))
        val = ordered[0]["view"].to_dict()
        if len(ordered) > 1:
            val["bound_view_digests"] = sorted(v["view"].digest for v in ordered if v.get("view") is not None)
            val["bound_directions"] = sorted({v["direction"] for v in ordered if v.get("direction")})
        return _strip_sensitive(val)

    # Sort candidates canonically so slot value (and plan digest) never depends on input dict key order.
    ordered = sorted(cands, key=lambda vi: vi.get("digest") or "")
    vrefs = [vi["view"].to_dict() for vi in ordered if vi.get("view") is not None]
    if len(ordered) == 1 and ordered[0].get("kind") == "dataset_manifest":
        val = dict(ordered[0]["to_dict"]())
        val["view_digests"] = []
        val["directions"] = [ordered[0]["direction"]] if ordered[0].get("direction") else []
        return _strip_sensitive(val)

    if len(ordered) == 1 and vrefs:
        manifest_dg = ordered[0].get("dataset_digest") or vrefs[0]["digest"]
    elif vrefs:
        manifest_dg = digest({"bound_view_digests": sorted(v["digest"] for v in vrefs)})
    else:
        manifest_dg = digest({"dataset_refs": [vi.get("dataset_ref") for vi in ordered]})
    directions = sorted({vi["direction"] for vi in ordered if vi.get("direction")})
    val = {
        "manifest_digest": manifest_dg, "role": pt.role, "view": pt.view, "namespace": namespace,
        "view_refs": vrefs, "view_ref": vrefs[0] if len(vrefs) == 1 else None,
        "view_digests": sorted(v["digest"] for v in vrefs),
        "directions": directions, "dataset_ref": ordered[0].get("dataset_ref"),
    }
    return _strip_sensitive(val)


# ---------------------------------------------------------------------------
# Canonical input_context bindings (P1-3) & unified model-slot checks (P1-1)
# ---------------------------------------------------------------------------

_LIFTED_SLOT_KEYS = frozenset({"student", "model", "base_model", "base", "teacher", "config"})
_FC_FIELDS = ("project", "namespace", "teacher_subject", "settings_json")
_REF5_KEYS = ("project_id", "kind", "id", "revision", "digest")


def _canon_fc_raw(v):
    if isinstance(v, DataFactoryConfig):
        return {k: getattr(v, k) for k in _FC_FIELDS}
    d = _as_mapping(v)
    if isinstance(d, Mapping) and all(k in d for k in _FC_FIELDS):
        return {k: _to_storable(d[k]) for k in _FC_FIELDS}
    return _to_storable(v)


def _canon_view_item(v):
    if isinstance(v, ViewRef):
        return _to_storable(v.to_dict())
    if isinstance(v, DatasetManifest):
        return _to_storable(asdict(v))
    if isinstance(v, Mapping):
        if "view" in v and "admission" in v and "dataset_digest" not in v:
            return _canon_view_item(v["view"])
        if "view_ref" in v and "dataset_digest" not in v and isinstance(v.get("view_ref"), (Mapping, ViewRef)):
            return _canon_view_item(v["view_ref"])
        if {"dataset_digest", "partition_digest", "mapping_digest"} <= set(v):
            try:
                return _to_storable(_coerce_view_ref(v).to_dict())
            except Exception:
                return _to_storable(v)
        if "manifest_digest" in v and "view" in v and "role" in v and "namespace" in v:
            out = {k: _to_storable(v[k]) for k in ("manifest_digest", "role", "view", "namespace")}
            if "direction" in v and v["direction"] is not None:
                out["direction"] = _to_storable(v["direction"])
            return out
    return _to_storable(v)


def _is_single_view_container(d):
    return isinstance(d, Mapping) and (
        {"dataset_digest", "partition_digest"} <= set(d) or
        ("manifest_digest" in d and "role" in d) or
        d.get("kind") == "dataset" or "view_refs" in d or
        ("view" in d and "admission" in d) or
        ("view_ref" in d and "admission" in d)
    )


def _canon_start_raw(v, project_id):
    try:
        sr = StartRef.parse(v, project_id=project_id)
        if sr.project_id == project_id:
            return _to_storable(sr.to_dict())
    except Exception:
        pass
    return _to_storable(v)


def _canon_slot_value(v, project_id):
    if isinstance(v, DataFactoryConfig):
        return _canon_fc_raw(v)
    if isinstance(v, ViewRef):
        return _canon_view_item(v)
    if isinstance(v, StartRef):
        return _to_storable(v.to_dict())
    if isinstance(v, Mapping):
        if "label" in v and "project_id" in v and ("step" in v or "digest" in v):
            return _canon_start_raw(v, project_id)
        if {"dataset_digest", "partition_digest", "mapping_digest"} <= set(v):
            return _canon_view_item(v)
        if set(v) <= set(_FC_FIELDS) and len(v) == 4:
            return _canon_fc_raw(v)
    return _to_storable(v)


_CANON_VIEW_ROLE_KEY_MAP = {
    "FIT": "fit",
    "DEV_SELECTION": "dev",
    "INDEPENDENT_EVAL": "independent_eval",
    "RETENTION": "retention",
}


def _canon_view_role_key(item):
    """Intrinsic canonical map key for a view item (independent of caller-provided alias key)."""
    role = None
    if isinstance(item, (ViewRef, DatasetManifest)):
        role = item.role
    elif isinstance(item, Mapping):
        if "view" in item and isinstance(item.get("view"), (Mapping, ViewRef)) and "dataset_digest" not in item:
            return _canon_view_role_key(item["view"])
        if "view_ref" in item and isinstance(item.get("view_ref"), (Mapping, ViewRef)) and "dataset_digest" not in item:
            return _canon_view_role_key(item["view_ref"])
        r = item.get("role")
        role = r if isinstance(r, str) else None
    else:
        r = getattr(item, "role", None)
        role = r if isinstance(r, str) else None
    if isinstance(role, str) and role in _CANON_VIEW_ROLE_KEY_MAP:
        return _CANON_VIEW_ROLE_KEY_MAP[role]
    if isinstance(role, str) and role.strip():
        return role.strip().lower()
    ci = _canon_view_item(item)
    return "item_" + digest(ci)[:16]


def _canonical_input_bindings(raw, project_id):
    """Canonical, alias-free and fixed-point representation of semantic bindings.

    Guarantees: (a) views.fit / fit, factory_config / slots.config, model / slots.student etc.
    collapse to single canonical keys and canonical value forms; (b) unknown explicit slot
    keys remain under "slots" so UNKNOWN_SLOT fires deterministically; (c) the output is a
    fixed point of this function so input_context recompute sees identical bindings.
    """
    if not isinstance(raw, Mapping):
        return {}
    slots_raw = raw.get("slots") if isinstance(raw.get("slots"), Mapping) else {}
    out = {}

    if isinstance(raw.get("task_type"), str) and raw.get("task_type"):
        out["task_type"] = raw["task_type"]
    if raw.get("template") is not None:
        tv = _to_storable(raw["template"])
        if isinstance(tv, dict):
            tv.pop("created_at", None)
        out["template"] = tv
    if raw.get("objective") is not None:
        out["objective"] = _to_storable(raw["objective"])

    def _model_alias_key(v):
        d = _as_mapping(v)
        r = _norm_model_ref_fields(d) if isinstance(d, Mapping) else None
        if r is not None:
            return ("ref", r["project_id"], r["id"], r["revision"], r["digest"])
        return ("body", canonical(_to_storable(v)).decode("utf-8"))

    absorbed_slot_keys = set()
    for canon_key, slot_keys in (
        ("model", ("student", "model")),
        ("base_model", ("base_model", "base")),
        ("teacher", ("teacher",)),
    ):
        top_v = raw.get(canon_key)
        slot_vals = [(sk, slots_raw.get(sk)) for sk in slot_keys]
        chosen = top_v if top_v is not None else next((sv for _, sv in slot_vals if sv is not None), None)
        if chosen is not None:
            out[canon_key] = _to_storable(chosen)
            chosen_k = _model_alias_key(chosen)
            for sk, sv in slot_vals:
                if sv is not None and _model_alias_key(sv) == chosen_k:
                    absorbed_slot_keys.add(sk)

    sr_raw = raw.get("start_ref") if raw.get("start_ref") is not None else raw.get("j")
    if sr_raw is not None:
        out["start_ref"] = _canon_start_raw(sr_raw, project_id)
    esr_raw = raw.get("expected_start_ref") if raw.get("expected_start_ref") is not None else raw.get("expected_j")
    if esr_raw is not None:
        out["expected_start_ref"] = _canon_start_raw(esr_raw, project_id)

    if raw.get("structure") is not None:
        s_sum, _, _ = _normalize_explicit_structure(raw["structure"])
        out["structure"] = s_sum if s_sum is not None else _to_storable(raw["structure"])

    if raw.get("tokenizer") is not None:
        sub_bag = _Bag()
        _, td = _normalize_tokenizer(raw["tokenizer"], None, sub_bag)
        if _is_hex64(td) and not sub_bag.blockers():
            out["tokenizer"] = {"tokenizer_digest": td}
        else:
            out["tokenizer"] = _to_storable(raw["tokenizer"])

    canon_views = {}

    def add_view(item):
        if item is None:
            return
        if isinstance(item, (list, tuple)):
            for sub in item:
                add_view(sub)
            return
        vrefs_obj = item.get("view_refs") if isinstance(item, Mapping) else getattr(item, "view_refs", None)
        if isinstance(vrefs_obj, Mapping) and not (isinstance(item, Mapping) and "dataset_digest" in item):
            for vv in vrefs_obj.values():
                add_view(vv)
            return
        # Canonical key is derived ONLY from intrinsic view role + canonical item digest (never caller map key).
        key_hint = _canon_view_role_key(item)
        canon_views.setdefault(key_hint, []).append(_canon_view_item(item))

    if raw.get("views") is not None:
        vr = raw["views"]
        if isinstance(vr, Mapping) and not _is_single_view_container(vr) and "view_refs" not in vr:
            for v in vr.values():
                add_view(v)
        else:
            add_view(vr)
    if raw.get("view") is not None:
        add_view(raw["view"])
    if raw.get("data") is not None:
        add_view(raw["data"])
    if raw.get("fit") is not None:
        add_view(raw["fit"])
    if raw.get("dev") is not None:
        add_view(raw["dev"])
    if canon_views:
        out_views = {}
        for k in sorted(canon_views):
            uniq = {}
            for ci in canon_views[k]:
                try:
                    uk = canonical(ci).decode("utf-8")
                except Exception:
                    uk = str(ci)
                uniq[uk] = ci
            ordered_keys = sorted(uniq)
            vals = [uniq[uk] for uk in ordered_keys]
            out_views[k] = vals[0] if len(vals) == 1 else vals
        out["views"] = out_views

    if raw.get("eval_views") is not None:
        ev = raw["eval_views"]
        items = []
        if isinstance(ev, Mapping) and not _is_single_view_container(ev):
            for k in sorted(ev, key=str):
                v = ev[k]
                for item in (v if isinstance(v, (list, tuple)) else [v]):
                    items.append(_canon_view_item(item))
        else:
            for item in (ev if isinstance(ev, (list, tuple)) else [ev]):
                items.append(_canon_view_item(item))
        uniq_ev = {}
        for ci in items:
            try:
                uk = canonical(ci).decode("utf-8")
            except Exception:
                uk = str(ci)
            uniq_ev[uk] = ci
        out["eval_views"] = [uniq_ev[uk] for uk in sorted(uniq_ev)]

    fc_sources = [raw.get("factory_config"), raw.get("data_factory_config"),
                  raw.get("config"), slots_raw.get("config")]
    fc_chosen = next((s for s in fc_sources if s is not None), None)
    if fc_chosen is not None:
        out["factory_config"] = _canon_fc_raw(fc_chosen)
        if slots_raw.get("config") is not None and _canon_fc_raw(slots_raw["config"]) == out["factory_config"]:
            absorbed_slot_keys.add("config")

    rem_slots = {}
    for k in sorted(slots_raw, key=lambda x: str(x)):
        ks = str(k)
        if ks in absorbed_slot_keys:
            continue
        rem_slots[ks] = _canon_slot_value(slots_raw[k], project_id)
    # Non-standard top-level model bindings named after a model slot (e.g. bindings["aux_model"])
    # are canonically explicit model slot bindings in slots[key] (never dropped silently).
    reserved_top = frozenset({
        "template", "objective", "views", "view", "fit", "dev", "data", "eval_views",
        "slots", "factory_config", "data_factory_config", "config", "structure",
        "tokenizer", "j", "expected_start_ref", "expected_j", "environment",
        "snapshot", "environment_snapshot", "acceptance", "protocol", "namespace",
        "backend", "device", "adapter", "task_type", "plan_id", "recipe", "budget",
        "model", "base_model", "teacher", "sampling_budget",
    })
    for tk in sorted(raw.keys(), key=lambda x: str(x)):
        tks = str(tk)
        if tks in reserved_top or tks in rem_slots or tks in absorbed_slot_keys:
            continue
        tv = raw.get(tk)
        if tv is not None and (_looks_like_model_binding(tv) or
                              (isinstance(tv, Mapping) and tv.get("kind") == "model" and "digest" in tv)):
            rem_slots[tks] = _canon_slot_value(tv, project_id)
    if rem_slots:
        out["slots"] = rem_slots

    acc_raw = raw.get("acceptance") if raw.get("acceptance") is not None else raw.get("protocol")
    if acc_raw is not None:
        if isinstance(acc_raw, ProtocolDigest):
            out["acceptance"] = _to_storable(acc_raw.to_dict())
        elif isinstance(acc_raw, EvaluationProtocol):
            out["acceptance"] = {"protocol_digest": acc_raw.protocol_digest, "role": acc_raw.role}
        else:
            ad = _as_mapping(acc_raw)
            if isinstance(ad, Mapping) and "protocol_digest" in ad and "specification" in ad:
                out["acceptance"] = {
                    "protocol_digest": _to_storable(ad["protocol_digest"]),
                    "role": _to_storable(ad.get("role")),
                    "specification": _to_storable(ad["specification"]),
                }
            elif isinstance(ad, Mapping) and "protocol_digest" in ad:
                out["acceptance"] = {k: _to_storable(ad[k]) for k in ("protocol_digest", "role") if k in ad}
            else:
                out["acceptance"] = _to_storable(acc_raw)

    for k in ("method", "preset", "namespace", "backend", "device", "adapter", "budget", "plan_id", "recipe"):
        if raw.get(k) is not None:
            out[k] = _to_storable(raw[k])

    env_raw = raw.get("environment")
    snap_raw = raw.get("snapshot") if raw.get("snapshot") is not None else raw.get("environment_snapshot")
    if isinstance(env_raw, CapabilitySnapshot) or (
            isinstance(env_raw, Mapping) and (env_raw.get("scope") == "ENVIRONMENT_CAPABILITY_SNAPSHOT" or
            ("sampled_at" in env_raw and "ttl_seconds" in env_raw and "cuda_available" in env_raw and "card" not in env_raw))):
        if snap_raw is None:
            snap_raw = env_raw
        env_raw = None

    snap_canon = None
    snap_ref = None
    if snap_raw is not None:
        try:
            snap_obj = snap_raw if isinstance(snap_raw, CapabilitySnapshot) else CapabilitySnapshot.from_dict(_as_mapping(snap_raw))
            snap_canon = _to_storable(snap_obj.to_dict())
            snap_ref = dict(snap_obj.ref) if snap_obj.ref is not None else None
        except Exception:
            snap_canon = _to_storable(snap_raw)

    env_canon = None
    if env_raw is not None:
        d = _as_mapping(env_raw)
        cand = d["ref"] if (isinstance(d, Mapping) and isinstance(d.get("ref"), Mapping) and d["ref"].get("kind") == "environment") else d
        if isinstance(cand, Mapping) and all(k in cand for k in _REF5_KEYS):
            env_canon = {k: _to_storable(cand[k]) for k in _REF5_KEYS}
        else:
            env_canon = _to_storable(env_raw)
    elif snap_ref is not None:
        env_canon = {k: snap_ref[k] for k in _REF5_KEYS if k in snap_ref}

    if env_canon is not None:
        out["environment"] = env_canon
    if snap_canon is not None:
        out["snapshot"] = snap_canon
    return out


def _check_adapter_base_evidence(minfo, explicit_base_info, field, bag):
    """Shared adapter->base consistency checks (used by top-level model and ALL model slots)."""
    base_model_info = None
    base_ref = None
    if minfo.get("base_state") == "REJECTED_WRONG_BASE":
        bag.error("BASE_MODEL_MISMATCH", field,
                  "adapter lineage rejected its declared base model (REJECTED_WRONG_BASE)")
    if explicit_base_info is not None and explicit_base_info.get("ref") is not None:
        bref = explicit_base_info["ref"]
        lref = minfo.get("base_ref")
        if lref is not None and (lref["id"] != bref["id"] or lref["digest"] != bref["digest"] or
                                 lref["revision"] != bref["revision"]):
            bag.error("BASE_MODEL_MISMATCH", field,
                      f"explicit base_model {bref['id']} != adapter resolved base {lref['id']}")
        elif minfo.get("base_state") != "REJECTED_WRONG_BASE":
            declared = minfo.get("declared_base")
            if minfo.get("base_state") != "RESOLVED" and isinstance(declared, str) and declared:
                if declared not in (explicit_base_info.get("aliases") or []):
                    bag.error("BASE_MODEL_MISMATCH", field,
                              f"explicit base_model does not match adapter declared base {declared!r}")
            if explicit_base_info.get("is_adapter"):
                bag.error("BASE_MODEL_MISMATCH", field, "explicit base_model is itself an adapter")
            if explicit_base_info.get("weights_present") is False:
                bag.error("BASE_MODEL_MISSING", field, "explicit base_model lacks weights")
        base_model_info = explicit_base_info
        base_ref = bref
    else:
        if minfo.get("base_resolved") and minfo.get("base_ref") is not None:
            base_ref = minfo["base_ref"]
            base_model_info = {"ref": base_ref}
        else:
            bag.error("BASE_MODEL_MISSING", field,
                      "adapter has no resolved base model (微调缺基模 / MISSING_PARENT)")
    return base_model_info, base_ref


def _consumer_input_ports_info(dag, consumers):
    node_by_id = {n["id"]: n for n in (dag or {}).get("nodes", []) if isinstance(n, Mapping) and "id" in n}
    names = set()
    roles = set()
    for c in consumers or []:
        if not isinstance(c, str) or "." not in c:
            continue
        nid, pname = c.split(".", 1)[0], c.split(".", 1)[1]
        names.add(pname)
        n = node_by_id.get(nid)
        if isinstance(n, Mapping):
            ip = (n.get("input_ports") or {}).get(pname)
            if isinstance(ip, Mapping) and isinstance(ip.get("role"), str):
                roles.add(ip["role"])
    return names, roles


def _check_slot_model_info(sname, minfo, consumers, slot_out, base_explicit_info, bag, dag):
    """Uniform weight/adapter base/role/ref checks for EVERY bound model slot (no slot-name exemption)."""
    field = f"slots.{sname}"
    consumers = slot_out.get("consumers") if isinstance(slot_out, Mapping) and slot_out.get("consumers") is not None else consumers
    consumers = list(consumers or [])
    slot_type = slot_out.get("type") if isinstance(slot_out, Mapping) else None
    st_list = slot_type if isinstance(slot_type, list) else [slot_type]

    if not minfo.get("ref"):
        bag.error("MODEL_REF_REQUIRED", field, f"model bound in slot '{sname}' lacks exact ModelRevision ref")
    if minfo.get("is_clue"):
        bag.error("MODEL_NOT_WEIGHTS", field, f"model in slot '{sname}' is a code clue, not weights")
    if minfo.get("usable") is False:
        bag.error("MODEL_NOT_USABLE", field, f"model in slot '{sname}' is marked unusable/incomplete")
    if minfo.get("invalid_tokenizer"):
        bag.error("INVALID_TOKENIZER_BINDING", field, f"model in slot '{sname}' has invalid tokenizer_digest")

    port_names, consumer_roles = _consumer_input_ports_info(dag, consumers)
    is_base_target = (
        sname in ("base", "base_model", "base_weights") or
        bool(port_names & {"base_model", "base", "base_weights"}) or
        (isinstance(slot_out, Mapping) and slot_out.get("role") == "base")
    )
    if is_base_target and minfo.get("is_adapter"):
        bag.error("BASE_MODEL_MISMATCH", field,
                  f"base model slot '{sname}' must bind base weights, not an adapter")
    if minfo.get("weights_present") is False:
        bag.error("BASE_MODEL_MISSING", field,
                  f"model in slot '{sname}' has no weight files (weights required)")
    if minfo.get("is_adapter"):
        _check_adapter_base_evidence(minfo, base_explicit_info, field, bag)

    # Role consistency when slot or consuming port pins teacher/student role explicitly.
    role_pin = slot_out.get("role") if isinstance(slot_out, Mapping) else None
    eff_r = role_pin if role_pin in ("student", "teacher") else (
        next(iter(consumer_roles)) if len(consumer_roles) == 1 else None)
    if eff_r in ("student", "teacher") and "ModelRef" in st_list:
        # ModelRef port compatibility already enforced actual Port role == slot port role in _bind_slots;
        # here verify explicit non-ModelRef ports that carry model role metadata.
        if slot_out.get("actual_port") and slot_out["actual_port"].get("role") not in (None, eff_r):
            bag.error("SLOT_TYPE_MISMATCH", field,
                      f"bound model role != pinned role {eff_r!r} on slot '{sname}'")


def _port_type_set_of(port_like):
    if port_like is None:
        return set()
    tv = getattr(port_like, "types", None)
    if tv is None and isinstance(port_like, Mapping):
        tv = port_like.get("type", port_like.get("types"))
    if isinstance(tv, str):
        return {tv}
    return set(tv or [])


def _declared_data_factory_slot_names(t, dag):
    names = set()
    for s in (getattr(t, "slots", None) or []):
        sname = s.get("name") if isinstance(s, Mapping) else getattr(s, "name", None)
        sport = s.get("port") if isinstance(s, Mapping) else getattr(s, "port", None)
        if sname and "DataFactoryConfig" in _port_type_set_of(sport):
            names.add(sname)
    for sn, sp in ((dag or {}).get("slots") or {}).items():
        inner = sp.get("port", sp) if isinstance(sp, Mapping) else sp
        if "DataFactoryConfig" in _port_type_set_of(inner):
            names.add(sn)
    return names


def _template_has_factory_config_input_port(t, dag):
    for n in ((dag or {}).get("nodes") or []):
        for pspec in (n.get("input_ports") or {}).values():
            if isinstance(pspec, Mapping):
                tv = pspec.get("type", pspec.get("types"))
                ts = {tv} if isinstance(tv, str) else set(tv or [])
                if "DataFactoryConfig" in ts:
                    return True
    for n in (getattr(t, "nodes", None) or []):
        if isinstance(n, Mapping):
            for pspec in (n.get("input_ports") or {}).values():
                if isinstance(pspec, Mapping):
                    tv = pspec.get("type", pspec.get("types"))
                    ts = {tv} if isinstance(tv, str) else set(tv or [])
                    if "DataFactoryConfig" in ts:
                        return True
    return False


def _model_candidates_for_slot(sname, role, models, start_ref):
    out = []
    model_info = models.get("model")
    base_info = models.get("base_model")
    teacher_info = models.get("teacher")
    teacher_slot = (sname in ("teacher", "teacher_model") or role == "teacher")
    if teacher_slot:
        if teacher_info is not None:
            out.append((teacher_info, "teacher", False))
        return out

    base_named = sname in ("base", "base_model", "base_weights")
    if base_named and base_info is not None and (model_info is None or base_info.get("ref") != model_info.get("ref")):
        out.append((base_info, role or "student", False))

    start_named = sname in ("start", "start_model", "base", "student", "model")
    if start_ref is not None and start_named and model_info is None:
        sr_info = {
            "present": True, "ref": start_ref.model_ref, "content_digest": start_ref.content_digest,
            "weight_hashes": {start_ref.content_digest} if start_ref.content_digest else set(),
            "model_id": start_ref.id, "step": start_ref.step, "checkpoint_label": start_ref.id,
            "tokenizer_digest": start_ref.tokenizer_digest, "artifact_kind": "CHECKPOINT",
        }
        out.append((sr_info, role or "student", start_ref.model_ref is None))

    if model_info is not None and model_info.get("present"):
        out.append((model_info, role or "student", False))
    if base_info is not None and (base_named or model_info is None):
        out.append((base_info, role or "student", False))
    return out


def _matched_budget_value(raw, project_id, bag, field):
    if isinstance(raw, MatchedBudgetPlan):
        return _safe_json(asdict(raw))[0]
    d = _as_mapping(raw)
    if not isinstance(d, dict):
        bag.error("BUDGET_INVALID", field, "MatchedBudgetPlan slot requires MatchedBudgetPlan object or fields")
        return None
    try:
        ns = d.get("namespace", "application")
        keys = ("common_fit_digest", "reference_manifest_digest", "teacher_manifest_digest",
                "base_digest", "tokenizer_digest", "parameters_digest")
        bm = MatchedBudgetPlan(ns, *[d[k] for k in keys])
        return _safe_json(asdict(bm))[0]
    except Exception as exc:
        bag.error("BUDGET_INVALID", field, f"invalid MatchedBudgetPlan: {exc}")
        return None


def _normalize_factory_config(raw, project_id, bag, field):
    """Validate and summarize a DataFactoryConfig binding (project/namespace/teacher/settings)."""
    if raw is None:
        return None
    d = _as_mapping(raw)
    if not isinstance(d, Mapping):
        bag.error("DATA_FACTORY_CONFIG_INVALID", field, "DataFactoryConfig requires object/fields")
        return None
    keys = ("project", "namespace", "teacher_subject", "settings_json")
    if not all(k in d for k in keys):
        bag.error("DATA_FACTORY_CONFIG_INVALID", field, "DataFactoryConfig requires project/namespace/teacher_subject/settings_json")
        return None
    try:
        cfg = DataFactoryConfig(d["project"], d["namespace"], d["teacher_subject"], d["settings_json"])
    except Exception as exc:
        bag.error("DATA_FACTORY_CONFIG_INVALID", field, f"invalid DataFactoryConfig: {exc}")
        return None
    if cfg.project != project_id:
        bag.error("CROSS_PROJECT_REFERENCE", field, f"DataFactoryConfig project {cfg.project!r} != plan project {project_id!r}")
        return None
    return {
        "type": "DataFactoryConfig",
        "schema_version": 1,
        "project": cfg.project,
        "namespace": cfg.namespace,
        "teacher_subject": cfg.teacher_subject,
        "settings_json": cfg.settings_json,
        "config_digest": record_identity(cfg),
    }


def _training_consumes_views(dag, t, slots_out):
    """Prove whether any training node consumes data/view inputs; default True on uncertainty."""
    if dag is None:
        return True
    train_ids = {n["id"] for n in (dag.get("nodes") or []) if _is_training_node(n)}
    if not train_ids:
        return False
    for n in (dag.get("nodes") or []):
        if n.get("id") not in train_ids:
            continue
        for pname, pspec in (n.get("input_ports") or {}).items():
            if not isinstance(pspec, Mapping):
                continue
            tv = pspec.get("type")
            tset = {tv} if isinstance(tv, str) else (set(tv) if isinstance(tv, list) else set())
            if tset & _VIEW_SLOT_TYPES:
                return True
    for sname, sinfo in (slots_out or {}).items():
        if not isinstance(sinfo, Mapping):
            continue
        st = sinfo.get("type")
        tset = {st} if isinstance(st, str) else (set(st) if isinstance(st, list) else set())
        if tset & _VIEW_SLOT_TYPES:
            for c in sinfo.get("consumers") or []:
                if isinstance(c, str) and c.split(".", 1)[0] in train_ids:
                    return True
    return False


_UNSET_FC = object()

_NON_SLOT_DIRECT_BINDING_KEYS = frozenset({
    "template", "objective", "views", "view", "fit", "dev", "data", "eval_views",
    "slots", "factory_config", "data_factory_config", "config", "structure", "tokenizer",
    "j", "expected_start_ref", "expected_j", "environment", "snapshot", "environment_snapshot",
    "acceptance", "protocol", "namespace", "backend", "device", "adapter", "task_type",
    "plan_id", "recipe", "sampling_budget",
})


def _bind_slots(project_id, task_type, t, dag, bindings, models, view_infos, eval_view_infos, obj_ref, obj_body,
                env_ref, snap, acceptance_summary, method_obj, method_ref, preset_obj, preset_ref,
                start_ref, tokenizer_summary, bag, namespace, view_loader, model_loader=None,
                factory_config_value=_UNSET_FC):
    explicit_slots = bindings.get("slots") if isinstance(bindings.get("slots"), Mapping) else {}
    views_by_key = {}
    for vi in view_infos:
        views_by_key.setdefault(vi["key"], []).append(vi)

    slot_consumers = {k: (v.get("consumers") or []) for k, v in (dag.get("slots") or {}).items()}
    slot_required_map = {k: v.get("required") for k, v in (dag.get("slots") or {}).items()}
    raw_slot_ports = {s.name: s for s in t.slots if hasattr(s, "name")}
    slot_names = sorted(set(slot_consumers.keys()) | set(raw_slot_ports.keys()))

    slots_out = {}
    bound_view_infos_by_slot = {}
    explicit_bound_views = []   # list of ViewRef objects (never descriptor dicts)
    bound_factory_configs = []
    bound_models_by_slot = {}   # sname -> list of resolved model info dicts actually bound into slot
    is_data_task = (task_type == "data")

    for sname in slot_names:
        consumers = sorted(set(slot_consumers.get(sname, [])))
        required = slot_required_map.get(sname, True)
        if sname in raw_slot_ports and slot_required_map.get(sname) is None:
            required = raw_slot_ports[sname].required
        p_obj = raw_slot_ports[sname].port if sname in raw_slot_ports else None
        dspec = (dag.get("slots") or {}).get(sname, {})
        if p_obj is not None:
            types, role, view_pin, slot_port = list(p_obj.types), p_obj.role, p_obj.view, p_obj
        else:
            tval = dspec.get("type", "RevisionRef")
            types = [tval] if isinstance(tval, str) else list(tval)
            role, view_pin = dspec.get("role"), dspec.get("view")
            slot_port = Port(tuple(types), role, view_pin)

        consensus = _consumer_port_consensus(dag, consumers)
        eff_role = role if role is not None else consensus["role"]
        eff_view = view_pin if view_pin is not None else consensus["view"]

        type_set = set(types)
        is_model_slot = bool(type_set & _MODEL_SLOT_TYPES)
        is_view_slot = bool(type_set & _VIEW_SLOT_TYPES) and not is_model_slot
        is_factory_config_slot = "DataFactoryConfig" in type_set
        is_proto_slot = bool(type_set & _PROTOCOL_SLOT_TYPES) and not is_view_slot and not is_model_slot
        is_env_slot = bool(type_set & _ENV_SLOT_TYPES) and not is_model_slot
        is_objective_slot = ("ObjectiveRevision" in type_set or
                             (sname in ("objective", "objective_ref", "goal") and "RevisionRef" in type_set))
        is_tokenizer_slot = "TokenizerRef" in type_set
        is_method_slot = "MethodRevision" in type_set
        is_preset_slot = "Preset" in type_set

        # Every view input consumed by a training node must be FIT ViewRef (independent of port name).
        is_training_fit_slot = is_view_slot and not is_data_task and (
            consensus["training_consumed"] or (eff_role == "FIT" and task_type in TRAINING_TASK_TYPES)
        )
        exempt = bool(is_data_task and is_model_slot and not is_factory_config_slot)

        bound = False
        value = None
        actual_port_dict = None
        bound_vi = []
        slot_model_infos = []

        def try_bind(pt, val, viol_check=True):
            nonlocal bound, value, actual_port_dict
            if pt is None:
                return False
            if viol_check and not compatible(pt, slot_port):
                return False
            bound = True
            value = val
            actual_port_dict = _port_dict(pt)
            return True

        def bind_view_candidates(vi_list, *, explicit=False):
            compat = []
            for vi in vi_list:
                pt = _candidate_view_port(vi, slot_port, is_training_fit_slot=is_training_fit_slot,
                                          eff_role=eff_role, eff_view=eff_view)
                if pt is not None and compatible(pt, slot_port):
                    compat.append(vi)
            if not compat:
                if is_training_fit_slot and vi_list:
                    if any(v.get("role") is not None and v.get("role") != "FIT" for v in vi_list):
                        bag.error("FIT_ROLE_REQUIRED", f"slots.{sname}",
                                  "training view input refuses non-FIT role views")
                    if any(v.get("view") is None for v in vi_list):
                        bag.error("FIT_VIEW_REF_REQUIRED", f"slots.{sname}",
                                  "training FIT slot requires exact 03C ViewRef (not bare DatasetManifest/dataset ref)")
                return False
            pt = _candidate_view_port(compat[0], slot_port, is_training_fit_slot=is_training_fit_slot,
                                      eff_role=eff_role, eff_view=eff_view)
            if not try_bind(pt, _materialize_view_value(compat, pt, slot_port, namespace)):
                return False
            bound_vi.extend(compat)
            if explicit:
                explicit_bound_views.extend(vi["view"] for vi in compat if vi.get("view") is not None)
            return True

        def bind_explicit(eraw):
            if eraw is None:
                return False
            if isinstance(eraw, Mapping):
                if not _check_cross_project(eraw, project_id, f"slots.{sname}", bag):
                    return False
                if isinstance(eraw.get("ref"), Mapping) and not _check_cross_project(eraw["ref"], project_id, f"slots.{sname}.ref", bag):
                    return False
            if is_factory_config_slot:
                if factory_config_value is not _UNSET_FC:
                    fc_sum = factory_config_value
                else:
                    fc_sum = _normalize_factory_config(eraw, project_id, bag, f"slots.{sname}")
                if fc_sum is None:
                    return False
                pt = Port(("DataFactoryConfig",), slot_port.role, slot_port.view)
                if try_bind(pt, fc_sum):
                    bound_factory_configs.append(fc_sum)
                    return True
                return False
            if isinstance(eraw, (ViewRef, DatasetManifest)) or (isinstance(eraw, Mapping) and (
                    {"dataset_digest", "partition_digest"} <= set(eraw) or eraw.get("kind") in ("dataset", "dataset_view"))):
                sub_bag = _Bag()
                vi = _view_info_from(eraw, project_id, sname, sub_bag, view_loader=view_loader)
                for iss in sub_bag.issues:
                    if iss["severity"] == "error":
                        bag.error(iss["code"], f"slots.{sname}", iss["reason"])
                if sub_bag.blockers() or vi is None:
                    return False
                items = vi if isinstance(vi, list) else [vi]
                return bind_view_candidates(items, explicit=True)
            if _looks_like_model_binding(eraw) or isinstance(eraw, ModelRef):
                sub_bag = _Bag()
                info = _model_info(eraw, project_id, f"slots.{sname}", sub_bag, loader=model_loader)
                for iss in sub_bag.issues:
                    if iss["severity"] == "error":
                        bag.error(iss["code"], iss["field"] if iss.get("field") else f"slots.{sname}", iss["reason"])
                if info.get("is_clue"):
                    bag.error("MODEL_NOT_WEIGHTS", f"slots.{sname}", "slot model is a code clue")
                if info.get("usable") is False:
                    bag.error("MODEL_NOT_USABLE", f"slots.{sname}", "slot model is unusable")
                if info.get("invalid_tokenizer"):
                    bag.error("INVALID_TOKENIZER_BINDING", f"slots.{sname}", "slot model tokenizer_digest is invalid")
                if sub_bag.blockers() or not info.get("ref"):
                    return False
                pt, val = _slot_actual_port_for_model(info, slot_port, slot_port.role or eff_role or "student", start_ref)
                if try_bind(pt, val):
                    slot_model_infos.append(info)
                    return True
                return False
            if isinstance(eraw, StartRef) or (isinstance(eraw, Mapping) and "step" in eraw and ("label" in eraw or "id" in eraw)):
                if "StartRef" not in types:
                    return False
                sr = _normalize_start_ref(eraw, project_id, f"slots.{sname}", bag)
                if sr is None:
                    return False
                return try_bind(Port(("StartRef",), None, None), sr.to_dict())
            if "MatchedBudgetPlan" in types:
                bv = _matched_budget_value(eraw, project_id, bag, f"slots.{sname}")
                if bv is None:
                    return False
                return try_bind(Port(("MatchedBudgetPlan",), slot_port.role, slot_port.view), bv)
            if "EnvironmentRef" in types:
                try:
                    er = EnvironmentRef.from_dict(eraw if isinstance(eraw, Mapping) else {})
                    if er.project_id != project_id:
                        bag.error("CROSS_PROJECT_REFERENCE", f"slots.{sname}", "EnvironmentRef cross-project")
                        return False
                    return try_bind(Port(("EnvironmentRef",), slot_port.role, None), er.to_dict())
                except Exception:
                    return False
            if "TokenizerRef" in types and tokenizer_summary is not None:
                return try_bind(Port(("TokenizerRef",), slot_port.role, None), dict(tokenizer_summary))
            if "RevisionRef" in types and isinstance(eraw, Mapping) and {"project_id", "kind", "id", "revision", "digest"} <= set(eraw):
                r = _norm_5ref(eraw, project_id=project_id, field=f"slots.{sname}", bag=bag)
                if r is not None:
                    return try_bind(Port(("RevisionRef",), slot_port.role, None), r)
            return False

        explicit_attempted = False
        if sname in explicit_slots:
            explicit_attempted = True
            if not bind_explicit(explicit_slots[sname]) and not bound:
                bag.error("SLOT_TYPE_MISMATCH", f"slots.{sname}",
                          f"explicit slot binding is incompatible or unverified for slot port {_port_dict(slot_port)}")

        if not bound and not explicit_attempted:
            if is_factory_config_slot:
                if factory_config_value is not _UNSET_FC:
                    fc_sum = factory_config_value
                else:
                    fc_raw = None
                    for fk in ("factory_config", "data_factory_config", "config"):
                        if fk in bindings and bindings[fk] is not None:
                            fc_raw = bindings[fk]
                            break
                    fc_sum = _normalize_factory_config(fc_raw, project_id, bag, f"bindings.{sname}") if fc_raw is not None else None
                if fc_sum is not None:
                    if try_bind(Port(("DataFactoryConfig",), slot_port.role, slot_port.view), fc_sum):
                        bound_factory_configs.append(fc_sum)
            elif is_objective_slot and obj_ref is not None:
                t_choice = "ObjectiveRevision" if "ObjectiveRevision" in types else (
                    "RevisionRef" if "RevisionRef" in types else types[0])
                try_bind(Port((t_choice,), slot_port.role, None), dict(obj_ref))
            elif is_tokenizer_slot and tokenizer_summary is not None:
                try_bind(Port(("TokenizerRef",), slot_port.role, None), dict(tokenizer_summary))
            elif is_env_slot:
                if "EnvironmentRef" in types and env_ref is not None:
                    try_bind(Port(("EnvironmentRef",), slot_port.role, None), dict(env_ref))
                elif "CapabilitySnapshot" in types and snap is not None:
                    try_bind(Port(("CapabilitySnapshot",), slot_port.role, None),
                             {"snapshot_ref": snap.ref, "state": snap.state})
            elif is_proto_slot and acceptance_summary is not None:
                t_choice = ("EvaluationProtocol" if "EvaluationProtocol" in types else
                            "ProtocolDigest" if "ProtocolDigest" in types else types[0])
                pt_role = acceptance_summary.get("role") if t_choice == "EvaluationProtocol" else slot_port.role
                try_bind(Port((t_choice,), pt_role, None), dict(acceptance_summary))
            elif is_method_slot and isinstance(method_obj, MethodRevision):
                try_bind(Port(("MethodRevision",), slot_port.role, None), method_obj.to_dict())
            elif is_preset_slot and isinstance(preset_obj, Preset):
                try_bind(Port(("Preset",), slot_port.role, None), preset_obj.to_dict())
            elif is_view_slot:
                candidates = list(views_by_key.get(sname, view_infos))
                candidates.sort(key=lambda vi: (vi.get("direction") or "", vi.get("digest") or ""))
                if sname in views_by_key:
                    bind_view_candidates(candidates)
                else:
                    pool = [vi for vi in candidates if eff_role is None or vi.get("role") in (None, eff_role)]
                    bind_view_candidates(pool)
                if not bound and is_training_fit_slot:
                    if any(vi.get("role") is not None and vi.get("role") != "FIT" for vi in candidates):
                        bag.error("FIT_ROLE_REQUIRED", f"slots.{sname}",
                                  "training FIT slot only accepts role=FIT ViewRefs")
                    if not candidates or any(vi.get("view") is None for vi in candidates):
                        bag.error("FIT_VIEW_REF_REQUIRED", f"slots.{sname}",
                                  "training FIT slot requires exact 03C ViewRef(s), not bare manifest/dataset refs")
            elif is_model_slot and not (is_data_task and models.get("model") is None):
                cands = list(_model_candidates_for_slot(sname, eff_role, models, start_ref))
                # Non-standard top-level model key named after slot (e.g. bindings["aux_model"]).
                direct_top = bindings.get(sname) if sname not in _NON_SLOT_DIRECT_BINDING_KEYS and sname not in ("model", "base_model", "teacher") else None
                if direct_top is not None and (_looks_like_model_binding(direct_top) or isinstance(direct_top, ModelRef) or
                                              (isinstance(direct_top, Mapping) and {"project_id", "id", "digest"} <= set(direct_top))):
                    dinfo = _model_info(direct_top, project_id, f"bindings.{sname}", bag, loader=model_loader)
                    if dinfo.get("ref"):
                        cands.insert(0, (dinfo, eff_role or "student", False))
                seen_cand_refs = set()
                for info, mrole, use_sr in cands:
                    ck = canonical(info.get("ref")).decode("utf-8") if info.get("ref") else ("sr", str(use_sr), str(info.get("model_id")))
                    if ck in seen_cand_refs and not use_sr:
                        continue
                    seen_cand_refs.add(ck)
                    pt, val = _slot_actual_port_for_model(info, slot_port, mrole, start_ref, use_start_ref=use_sr)
                    if pt is not None and compatible(pt, slot_port):
                        if try_bind(pt, val):
                            if not use_sr and info.get("ref"):
                                slot_model_infos.append(info)
                            break
            elif "MatchedBudgetPlan" in types and bindings.get("budget") is not None:
                bv = _matched_budget_value(bindings["budget"], project_id, bag, "bindings.budget")
                if bv is not None:
                    try_bind(Port(("MatchedBudgetPlan",), slot_port.role, None), bv)

        # Post-binding defense: any view bound into training-consumed slot must be FIT.
        if bound and consensus["training_consumed"] and is_view_slot and not is_data_task:
            if any(vi.get("role") != "FIT" or (vi.get("view") is not None and vi["view"].role != "FIT") for vi in bound_vi):
                bag.error("FIT_ROLE_REQUIRED", f"slots.{sname}", "non-FIT view input bound to training node")

        if not bound and required and not exempt:
            bag.error("SLOT_UNBOUND", f"slots.{sname}",
                      f"required template input slot '{sname}' ({types}) is unbound",
                      slot=sname, consumers=consumers, types=sorted(type_set))
        elif not bound and exempt:
            bag.warn("MODEL_SLOT_EXEMPT_FOR_DATA", f"slots.{sname}",
                     f"model-typed slot '{sname}' is exempt on data task (数据任务免模型)")

        slots_out[sname] = {
            "type": types[0] if len(types) == 1 else sorted(types),
            "role": role, "view": view_pin, "required": bool(required),
            "consumers": consumers, "label": (raw_slot_ports[sname].label if sname in raw_slot_ports else ""),
            "bound": bool(bound), "exempt": bool(exempt and not bound),
            "value": _strip_sensitive(value) if bound else None,
            "actual_port": actual_port_dict,
        }
        bound_view_infos_by_slot[sname] = bound_vi
        bound_models_by_slot[sname] = slot_model_infos

    # Deduplicate factory configs by config_digest and sort canonically.
    uniq_fc = {}
    for fc in bound_factory_configs:
        if isinstance(fc, Mapping) and fc.get("config_digest"):
            uniq_fc[fc["config_digest"]] = fc
    bound_factory_configs = [uniq_fc[k] for k in sorted(uniq_fc)]
    return slots_out, bound_view_infos_by_slot, explicit_bound_views, bound_factory_configs, bound_models_by_slot




def _looks_like_model_binding(raw):
    if isinstance(raw, ModelRef):
        return True
    if not isinstance(raw, Mapping):
        d = _as_mapping(raw)
        return isinstance(d, dict) and ("snapshot" in d or "card" in d or "record_type" in d or "artifact_kind" in d or "ref" in d and isinstance(d.get("ref"), Mapping) and d["ref"].get("kind") == "model")
    if "card" in raw and isinstance(raw["card"], Mapping):
        return True
    if raw.get("artifact_kind") in ("BASE_WEIGHTS", "ADAPTER", "MERGED", "QUANTIZED", "PRUNED", "CHECKPOINT"):
        return True
    if raw.get("kind") == "model" and "id" in raw and "digest" in raw:
        return True
    if isinstance(raw.get("ref"), Mapping) and raw["ref"].get("kind") == "model" and not raw.get("kind") in ("dataset", "template"):
        return True
    return False


# ---------------------------------------------------------------------------
# Parameters and bound graph preview
# ---------------------------------------------------------------------------

def _check_template_param_value(name, value, spec):
    t = spec.get("type")
    if t == "integer":
        if type(value) is not int:
            return f"{name} expects integer, got {type(value).__name__}", "INVALID_PARAMETER_TYPE"
    elif t == "number":
        if type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(value):
            return f"{name} expects finite number", "INVALID_PARAMETER_TYPE"
    elif t == "boolean":
        if type(value) is not bool:
            return f"{name} expects boolean", "INVALID_PARAMETER_TYPE"
    elif t == "string":
        if not isinstance(value, str):
            return f"{name} expects string", "INVALID_PARAMETER_TYPE"
    if "minimum" in spec and (not isinstance(value, (int, float)) or isinstance(value, bool) or value < spec["minimum"]):
        return f"{name} below minimum {spec['minimum']}", "PARAMETER_OUT_OF_RANGE"
    if "maximum" in spec and (not isinstance(value, (int, float)) or isinstance(value, bool) or value > spec["maximum"]):
        return f"{name} above maximum {spec['maximum']}", "PARAMETER_OUT_OF_RANGE"
    if "exclusiveMinimum" in spec and (not isinstance(value, (int, float)) or isinstance(value, bool) or value <= spec["exclusiveMinimum"]):
        return f"{name} must be > {spec['exclusiveMinimum']}", "PARAMETER_OUT_OF_RANGE"
    enum_vals = spec.get("enum", spec.get("values"))
    if enum_vals is not None and value not in enum_vals:
        return f"{name} not in enum {list(enum_vals)!r}", "PARAMETER_OUT_OF_RANGE"
    return None, None


def _resolve_template_parameters(t, overrides, preset_params, bag):
    specs = t.parameters if (t is not None and isinstance(t.parameters, dict)) else {}
    resolved = {}
    for name in sorted(specs, key=str):
        spec = specs[name]
        if not isinstance(spec, dict) or spec.get("type") not in ("integer", "number", "boolean", "string"):
            continue  # 05A reports INVALID_PARAMETER diagnostic for bad spec
        if name in overrides:
            val = overrides[name]
        elif name in preset_params:
            val = preset_params[name]
        elif "default" in spec:
            val = spec["default"]
        else:
            if spec.get("required", True) is True:
                bag.add_field_error({"field": f"parameters.{name}",
                                     "reason": "required parameter has no default, preset or override",
                                     "code": "PARAMETER_REQUIRED"}, default_field="parameters")
            # required=False without value: omit cleanly (never a false error).
            continue
        err, code = _check_template_param_value(name, val, spec)
        if err is not None:
            bag.add_field_error({"field": f"parameters.{name}", "reason": err, "code": code},
                                default_field="parameters")
            continue
        resolved[name] = val

    # Also retain backend FIELD_SPECS overrides not declared in template parameter space
    # (e.g. `seed` override on a graph whose parameter space omitted seed) so they never vanish.
    for k, v in overrides.items():
        if k not in resolved and (k in FIELD_SPECS or k in BACKEND_EXTRA_PARAMS):
            resolved[k] = v
    return resolved


def _collect_input_slot_names(expr):
    out = []
    if isinstance(expr, str) and expr.startswith("input."):
        sn = expr[6:]
        if sn and sn not in out:
            out.append(sn)
    elif isinstance(expr, (list, tuple)):
        for item in expr:
            for sn in _collect_input_slot_names(item):
                if sn not in out:
                    out.append(sn)
    elif isinstance(expr, Mapping):
        for item in expr.values():
            for sn in _collect_input_slot_names(item):
                if sn not in out:
                    out.append(sn)
    return out


def _build_bound_graph(project_id, task_type, dag, parameters, slots_out, factory_config_value=None):
    bound_nodes = []
    for n in dag.get("nodes", []):
        raw_inputs = n.get("inputs") or {}
        bound_inputs = {}
        input_bindings = {}
        unbound_slots = []
        exempt_slots = []

        def resolve_expr(expr):
            if isinstance(expr, str) and expr.startswith("input."):
                sname = expr[6:]
                st = slots_out.get(sname)
                if st is None:
                    if sname not in unbound_slots:
                        unbound_slots.append(sname)
                    return None
                if st["bound"]:
                    return _json_copy(st["value"])
                if st["exempt"]:
                    if sname not in exempt_slots:
                        exempt_slots.append(sname)
                else:
                    if sname not in unbound_slots:
                        unbound_slots.append(sname)
                return None
            if isinstance(expr, list):
                return [resolve_expr(x) for x in expr]
            if isinstance(expr, Mapping):
                return {k: resolve_expr(v) for k, v in expr.items()}
            return expr

        # Per-port slot statistics belong strictly inside this raw_inputs loop (P1-2).
        for pname, expr in raw_inputs.items():
            bound_inputs[pname] = resolve_expr(expr)
            slots_used = _collect_input_slot_names(expr)
            if slots_used:
                bound_flags = [bool(slots_out.get(sn, {}).get("bound")) for sn in slots_used]
                exempt_flags = [bool(slots_out.get(sn, {}).get("exempt")) for sn in slots_used]
                input_bindings[pname] = {
                    "slots": slots_used,
                    "slot": slots_used[0] if len(slots_used) == 1 else None,
                    "bound": all(bound_flags),
                    "exempt": all(exempt_flags) if not all(bound_flags) else False,
                }
            else:
                input_bindings[pname] = {"bound": True, "source": "literal_or_upstream", "slots": []}

        # DataFactoryConfig ports declared on input_ports (including 03D templates with inputs={})
        # are filled in an independent loop so empty raw_inputs never touch loop variables.
        if factory_config_value is not None:
            for fpname, fpspec in (n.get("input_ports") or {}).items():
                if not isinstance(fpspec, Mapping):
                    continue
                ftv = fpspec.get("type", fpspec.get("types"))
                ftset = {ftv} if isinstance(ftv, str) else set(ftv or [])
                if "DataFactoryConfig" in ftset and (fpname not in bound_inputs or bound_inputs.get(fpname) is None):
                    bound_inputs[fpname] = _json_copy(factory_config_value)
                    input_bindings[fpname] = {
                        "bound": True, "source": "DataFactoryConfig", "slots": [],
                        "config_digest": factory_config_value.get("config_digest")
                        if isinstance(factory_config_value, Mapping) else None,
                    }

        orig_params = n.get("parameters") or {}
        resolved_params = {}
        for pk, pv in orig_params.items():
            if isinstance(pv, str) and pv.startswith("param."):
                pname = pv[6:]
                if pname in parameters:
                    resolved_params[pk] = _json_copy(parameters[pname])
            elif isinstance(pv, Mapping) and set(pv) == {"param"}:
                pname = pv["param"]
                if pname in parameters:
                    resolved_params[pk] = _json_copy(parameters[pname])
            elif pk in parameters and (pk in FIELD_SPECS or pk in BACKEND_EXTRA_PARAMS):
                # Single source of truth for shared backend parameters: plan parameters win over node literals.
                resolved_params[pk] = _json_copy(parameters[pk])
            else:
                resolved_params[pk] = _json_copy(pv)

        node_out = dict(n)
        node_out["input_refs"] = _json_copy(raw_inputs)
        node_out["parameter_refs"] = _json_copy(orig_params)
        node_out["inputs"] = bound_inputs
        node_out["bound_inputs"] = bound_inputs
        node_out["input_bindings"] = input_bindings
        node_out["parameters"] = resolved_params
        node_out["unbound_slots"] = sorted(unbound_slots)
        node_out["exempt_slots"] = sorted(exempt_slots)
        node_out["bound"] = not unbound_slots
        bound_nodes.append(node_out)

    return {
        "schema": dag.get("schema"), "version": 1,
        "project_id": project_id, "task_type": task_type,
        "template_id": dag.get("template_id"), "template_revision": dag.get("revision"),
        "template_digest": dag.get("template_digest"),
        "dag_digest": dag.get("digest"), "graph_digest": dag.get("graph_digest"),
        "nodes": bound_nodes, "edges": _safe_json(dag.get("edges") or [])[0],
        "dependencies": _json_copy(dag.get("dependencies") or {}),
        "dependents": _json_copy(dag.get("dependents") or {}),
        "joins": _json_copy(dag.get("joins") or {}),
        "order": list(dag.get("order") or []), "levels": [list(lv) for lv in dag.get("levels") or []],
        "slots": slots_out, "parameters": _json_copy(parameters),
        "execution": {**_json_copy(dag.get("execution") or {}), "autostart": False, "approval": "explicit_run"},
        "runnable": False, "training_authorized": False, "autostart": False,
    }




def _build_cost_range(resource_estimate, parameters, overrides):
    est = resource_estimate or {}
    out = {
        "basis": est.get("basis") or "ANALYTIC_ESTIMATE_NOT_MEASURED",
        "estimate_not_peak_bound": True,
        "budget_parameters": {k: parameters.get(k) for k in ("max_steps", "max_length", "gradient_accumulation_steps")
                              if k in parameters},
        "paid_calls": "NONE", "training_authorized": False,
    }
    for k in ("memory_range_bytes", "memory_min_bytes", "memory_max_bytes", "time_range_seconds", "time_seconds", "fits_memory"):
        if est.get(k) is not None:
            out[k] = _safe_json(est[k])[0]
    if isinstance(overrides.get("sampling_budget"), Mapping):
        out["sampling_budget"] = _safe_json(overrides["sampling_budget"])[0]
    return out


def _is_training_node(node):
    if not isinstance(node, Mapping):
        return False
    return _cap_is_training(node.get("capability"))


def _build_binding_report(bag, reqs, bound_flags, *, model_exempt, extra_bound=None):
    field_prefixes = {
        "objective": "bindings.objective", "template": "bindings.template",
        "model": "bindings.model", "view": "bindings.views",
        "environment": "bindings.environment", "acceptance": "bindings.acceptance",
        "structure": "bindings.structure", "tokenizer": "bindings.tokenizer",
        "start_ref": "bindings.start_ref",
    }
    extra_fields = {
        "environment": ("bindings.environment", "bindings.snapshot"),
        "model": ("bindings.model", "bindings.base_model"),
        "view": ("bindings.views", "bindings.view"),
    }
    extra_bound = extra_bound or {}
    report = {}
    names = list(_MAIN_BINDING_KEYS) + ["structure", "tokenizer", "start_ref"]
    for name in names:
        req = bool(reqs.get(name, False)) if name in _MAIN_BINDING_KEYS else False
        if name == "model" and model_exempt:
            req = False
        is_bound = bool(bound_flags.get(name, extra_bound.get(name, False)))
        prefixes = extra_fields.get(name, (field_prefixes[name],))
        codes = _DOMAIN_CODES.get(name, set())
        reasons = set()
        for i in bag.issues:
            if i["severity"] == "warning":
                continue
            c = i["code"]
            f = str(i.get("field", ""))
            in_prefix = any(f == p or f.startswith(p + ".") for p in prefixes)
            hit = (c in codes) or in_prefix
            # Forged/cross-project/task-type claims only attach to their named field.
            if c in ("FORGED_CLAIM", "CROSS_PROJECT_REFERENCE", "UNKNOWN_PARAMETER", "INVALID_PARAMETER_TYPE",
                     "PARAMETER_OUT_OF_RANGE", "TASK_TYPE_CAPABILITY_MISMATCH", "NON_FINITE_PARAMETER",
                     "DIGEST_MISMATCH") and not in_prefix:
                # Specific model code list may still apply (e.g. CROSS_PROJECT on bindings.model caught by in_prefix).
                if c != "DIGEST_MISMATCH":
                    hit = False
            if c == "DIGEST_MISMATCH" and not in_prefix:
                hit = False
            if hit:
                reasons.add(c)
        ok = bool((not req or is_bound) and not reasons)
        report[name] = {"required": req, "bound": is_bound, "ok": ok, "reasons": sorted(reasons)}
    return report


def _method_objects_from_bindings_and_catalog(method_obj, catalog):
    out, seen = [], set()
    for mr in ([method_obj] if isinstance(method_obj, MethodRevision) else []) + list(_catalog_items(catalog, "methods")):
        obj = mr if isinstance(mr, MethodRevision) else None
        if obj is None and isinstance(mr, Mapping) and "dimensions" in mr:
            try:
                obj = MethodRevision.from_dict({k: v for k, v in mr.items() if k != "created_at"})
            except Exception:
                obj = None
        if isinstance(obj, MethodRevision) and obj.digest not in seen:
            seen.add(obj.digest)
            out.append(obj)
    return out


def _preset_objects_from_bindings_and_catalog(preset_obj, catalog):
    out, seen = [], set()
    for p in ([preset_obj] if isinstance(preset_obj, Preset) else []) + list(_catalog_items(catalog, "presets")):
        obj = p if isinstance(p, Preset) else None
        if obj is None and isinstance(p, Mapping) and "preset_id" in p and "parameters" in p:
            try:
                obj = Preset.from_dict({k: v for k, v in p.items() if k != "created_at"})
            except Exception:
                obj = None
        if isinstance(obj, Preset) and obj.digest not in seen:
            seen.add(obj.digest)
            out.append(obj)
    return out

# ---------------------------------------------------------------------------
# Main stateless compiler
# ---------------------------------------------------------------------------

def _build_backend_recipe_base(t, parameters, task_type, method_obj):
    if isinstance(method_obj, MethodRevision):
        return None
    base = {}
    for k, spec in ((t.parameters or {}) if t is not None else {}).items():
        if isinstance(spec, Mapping) and "default" in spec and (k in FIELD_SPECS or k in BACKEND_EXTRA_PARAMS):
            if k in parameters:
                base[k] = parameters[k]
    if task_type == "from_scratch":
        base["adaptation_method"] = "full"
        base["training_objective"] = parameters.get("training_objective") if parameters.get("training_objective") in (
            "sft", "distillation", "preference", "reward_optimization") else "sft"
    return base or None


def _model_meta_for_04b(model_info, task_type):
    if not model_info or not model_info.get("present"):
        return None
    out = {}
    if isinstance(model_info.get("parameter_count"), int) and model_info["parameter_count"] > 0:
        out["parameter_count"] = model_info["parameter_count"]
        out["num_parameters"] = model_info["parameter_count"]
    ss = model_info.get("structure_summary") or {}
    for src, dst in (("hidden_size", "hidden_size"), ("num_hidden_layers", "num_hidden_layers"),
                     ("intermediate_size", "intermediate_size")):
        if type(ss.get(src)) is int:
            out[dst] = ss[src]
    if model_info.get("content_digest") and _is_hex64(model_info.get("content_digest")):
        out["content_digest"] = model_info["content_digest"]
    if model_info.get("ref"):
        out["ref"] = model_info["ref"]
    return out or None


def _loader_map(model_detail_loader=None, environment_snapshot_loader=None, loaders=None):
    out = dict(loaders or {})
    if model_detail_loader is not None:
        out["model"] = model_detail_loader
    if environment_snapshot_loader is not None:
        out["environment_snapshot"] = environment_snapshot_loader
    return out


def compile_plan(project_id, bindings=None, overrides=None, *, task_type=None,
                 prior_plan=None, prior_preflight=None,
                 catalog=None, now=None, plan_id=None, revision=None,
                 parent_ref=None, parent_digest=None,
                 model_detail_loader=None, environment_snapshot_loader=None,
                 template_loader=None, method_loader=None, preset_loader=None,
                 objective_loader=None, protocol_loader=None, view_loader=None,
                 fit_admission_verifier=None, credential=None,
                 expected_plan_digest=None, expected_preflight_digest=None,
                 extra_capabilities=None, loaders=None) -> PlanCompilation:
    """Stateless ``bindings + overrides -> PlanRevision + Preflight`` compilation.

    Pure CPU preview/preflight computation: never grants confirmation or run
    authority, never imports torch / touches CUDA, never probes environments and
    never writes to a store. Training FIT admission requires an injected
    ``fit_admission_verifier`` (live server registry check); without it training
    plans are HOLD/BLOCKED with ``FIT_ADMISSION_UNVERIFIED`` (preview-only).
    ``PlanRevision.state`` is a non-authority display mirror; preflight state is on Preflight.
    """
    require(isinstance(project_id, str) and 0 < len(project_id) <= 128, "project_id required")
    if bindings is not None and not isinstance(bindings, Mapping):
        raise ContractError("bindings must be a mapping")
    if overrides is not None and not isinstance(overrides, Mapping):
        raise ContractError("overrides must be a mapping")
    bindings_raw = dict(bindings or {})
    raw_overrides = dict(overrides or {})
    if isinstance(raw_overrides.get("parameters"), Mapping):
        inner = dict(raw_overrides.pop("parameters"))
        for k, v in inner.items():
            if k in raw_overrides and canonical(raw_overrides[k]) != canonical(v):
                raise FieldError(k, "conflicting envelope and flat override", None, code="AMBIGUOUS_PARAMETER")
            raw_overrides[k] = v

    current_now = time.time() if now is None else float(now)
    bag = _Bag()
    catalog = catalog if isinstance(catalog, Mapping) else {}
    ldrs = _loader_map(model_detail_loader, environment_snapshot_loader, loaders)
    for key, fn in (("template", template_loader), ("method", method_loader), ("preset", preset_loader),
                    ("objective", objective_loader), ("protocol", protocol_loader), ("view", view_loader)):
        if fn is not None:
            ldrs[key] = fn

    overrides_clean, bad_paths = _safe_json(raw_overrides)
    if not isinstance(overrides_clean, dict):
        overrides_clean = {}
    if bad_paths:
        bag.add_field_error({"field": "overrides", "reason": f"non-finite or non-JSON override values rejected: {bad_paths[:5]}",
                             "code": "NON_FINITE_PARAMETER"}, default_field="overrides")

    _scan_authority(bindings_raw, overrides_clean, bag)
    # P1-3: canonicalize aliases into ONE fixed-point representation BEFORE running pipeline.
    bindings_in = _canonical_input_bindings(bindings_raw, project_id)
    _scan_authority(bindings_in, overrides_clean, bag)

    # Template & task type.
    t = _normalize_template(bindings_in.get("template"), project_id, bag, ldrs, catalog)
    try:
        eff_task_type = infer_task_type(bindings_in, t, overrides_clean, explicit=task_type)
    except FieldError as exc:
        bag.add_field_error(exc.field_dict(), default_field="task_type")
        eff_task_type = "general"
    base_reqs = binding_requirements(eff_task_type)
    is_data_task, has_training_security = _check_task_capability_consistency(eff_task_type, t, bag)

    reqs = dict(base_reqs)
    if has_training_security:
        for rk in ("objective", "template", "view", "environment", "acceptance"):
            reqs[rk] = True
        reqs["model"] = (eff_task_type == "from_scratch") is False
    model_exempt = is_data_task

    # Overrides hygiene for ALL task types.
    t_param_names = set(t.parameters.keys()) if (t is not None and isinstance(t.parameters, dict)) else set()
    allowed_override_keys = (t_param_names | set(FIELD_SPECS) | set(BACKEND_EXTRA_PARAMS) |
                             {"backend", "device", "compute_capability"} | _PLAN_CONTROL_OVERRIDE_KEYS)
    for k in sorted(overrides_clean, key=str):
        if k in _FORBIDDEN_TASK_OVERRIDE_KEYS:
            bag.add_field_error({"field": k, "code": "UNKNOWN_PARAMETER",
                                 "reason": "task_type/from_scratch must be set via task_type argument or bindings, never parameter overrides"},
                                default_field="overrides")
        elif k not in allowed_override_keys:
            bag.add_field_error({"field": k, "code": "UNKNOWN_PARAMETER",
                                 "reason": "unknown parameter override (neither template parameter nor 04B backend parameter)",
                                 "range": sorted(t_param_names)}, default_field="overrides")
    explicit_namespace = ("namespace" in overrides_clean) or ("namespace" in bindings_raw)
    namespace_val = overrides_clean.get("namespace", bindings_raw.get("namespace", bindings_in.get("namespace", "application")))
    if namespace_val not in ("application", "engineering_fixture"):
        bag.error("INVALID_NAMESPACE", "overrides.namespace", f"invalid namespace {namespace_val!r}")
        namespace_val = "application"
    if "sampling_budget" in overrides_clean and not isinstance(overrides_clean["sampling_budget"], Mapping):
        bag.add_field_error({"field": "sampling_budget", "code": "INVALID_PARAMETER",
                             "reason": "sampling_budget override must be an object"}, default_field="overrides")

    # Objective.
    obj_body, obj_dg = _normalize_objective(bindings_in.get("objective"), project_id, bag, ldrs, catalog)
    obj_ref = None
    if isinstance(obj_body, Mapping) and obj_body.get("digest"):
        obj_ref = {k: obj_body[k] for k in ("project_id", "kind", "id", "revision", "digest")}
    elif obj_dg:
        raw_ref = _norm_5ref(bindings_in.get("objective"), expected_kind="objective",
                             project_id=project_id, bag=None)
        if raw_ref is not None:
            obj_ref = raw_ref
        elif isinstance(obj_body, Mapping):
            obj_ref = {"project_id": project_id, "kind": "objective", "id": "objective",
                       "revision": 1, "digest": obj_dg}
    if reqs["objective"] and obj_ref is None:
        bag.error("OBJECTIVE_REQUIRED", "bindings.objective",
                  f"objective binding is required for task_type {eff_task_type!r}")

    # Models — canonical bindings already lifted slots.student / slots.model into model.
    model_raw_eff = bindings_in.get("model")
    catalog_models = list(_catalog_items(catalog, "model_details")) + list(_catalog_items(catalog, "models"))
    model_loader = ldrs.get("model")
    model_info = _model_info(model_raw_eff, project_id, "bindings.model", bag,
                             loader=model_loader, catalog_models=catalog_models)

    teacher_info = (_model_info(bindings_in.get("teacher"), project_id, "bindings.teacher", bag,
                                loader=model_loader, catalog_models=catalog_models)
                    if bindings_in.get("teacher") is not None else None)
    base_explicit_info = (_model_info(bindings_in.get("base_model"), project_id, "bindings.base_model", bag,
                                      loader=model_loader, catalog_models=catalog_models)
                          if bindings_in.get("base_model") is not None else None)

    for minfo, mfield in ((model_info, "bindings.model"), (teacher_info, "bindings.teacher"),
                          (base_explicit_info, "bindings.base_model")):
        if minfo is not None and minfo.get("present"):
            if minfo.get("is_clue"):
                bag.error("MODEL_NOT_WEIGHTS", mfield, "code repository clue cannot be bound as model weights")
            if minfo.get("usable") is False:
                bag.error("MODEL_NOT_USABLE", mfield, "bound model revision is marked unusable/incomplete")
            if minfo.get("invalid_tokenizer"):
                bag.error("INVALID_TOKENIZER_BINDING", mfield, "model tokenizer_digest is not sha256 hex64")

    base_model_info = base_explicit_info
    base_ref = base_explicit_info.get("ref") if base_explicit_info is not None else None
    requires_base_weights = (not is_data_task) and (
        eff_task_type in ("fine_tuning", "distillation", "compression") or
        (has_training_security and eff_task_type != "from_scratch")
    )
    model_ref = model_info.get("ref") if model_info.get("present") else None

    if requires_base_weights:
        if model_ref is None:
            if model_info.get("present") and model_info.get("checkpoint_label"):
                bag.error("MODEL_REF_REQUIRED", "bindings.model", "model checkpoint binding lacks exact ModelRevision ref")
            bag.error("MODEL_REQUIRED", "bindings.model",
                      f"task_type {eff_task_type!r} requires model/base model binding (微调缺基模)")
        elif model_info.get("present"):
            if model_info.get("is_adapter"):
                bm_info, b_ref = _check_adapter_base_evidence(
                    model_info, base_explicit_info, "bindings.base_model", bag)
                if bm_info is not None:
                    base_model_info = bm_info
                if b_ref is not None:
                    base_ref = b_ref
            else:
                if base_explicit_info is None:
                    base_ref = model_ref
                    base_model_info = model_info
                if model_info.get("weights_present") is False:
                    bag.error("BASE_MODEL_MISSING", "bindings.model", "bound model has zero weight files")

    if base_explicit_info is not None and base_explicit_info.get("present"):
        if base_explicit_info.get("is_adapter"):
            bag.error("BASE_MODEL_MISMATCH", "bindings.base_model", "base_model must be base weights, not an adapter")
        if base_explicit_info.get("weights_present") is False:
            bag.error("BASE_MODEL_MISSING", "bindings.base_model", "base_model has no weight files")
    _canon_explicit_slots = bindings_in.get("slots") if isinstance(bindings_in.get("slots"), Mapping) else {}
    for _sk in ("student", "model"):
        if _canon_explicit_slots.get(_sk) is not None and model_info.get("ref") is not None:
            _slot_minf = _model_info(_canon_explicit_slots[_sk], project_id, f"slots.{_sk}", bag,
                                     loader=model_loader, catalog_models=catalog_models)
            if _slot_minf.get("ref") and (_slot_minf["ref"] != model_info["ref"]):
                bag.error("MODEL_REF_MISMATCH", f"slots.{_sk}",
                          "explicit model slot disagrees with canonical model binding")
    if teacher_info is not None and teacher_info.get("present") and teacher_info.get("is_adapter"):
        _check_adapter_base_evidence(teacher_info, base_explicit_info, "bindings.teacher", bag)

    # Tokenizer & J.
    tok_sum, tok_dg = _normalize_tokenizer(bindings_in.get("tokenizer"), model_info, bag)
    start_raw = bindings_in.get("start_ref")
    actual_sr = _normalize_start_ref(start_raw, project_id, "bindings.start_ref", bag) if start_raw is not None else None
    expected_sr = _expected_start_from(t, bindings_in, project_id, bag)
    effective_sr = actual_sr or expected_sr
    adapter_decl = (overrides_clean.get("adapter") or bindings_in.get("adapter") or
                    (t.metadata.get("adapter") if (t is not None and isinstance(t.metadata, Mapping)) else None))

    if expected_sr is not None and actual_sr is not None:
        diff_reasons = _start_refs_differ(expected_sr, actual_sr)
        if diff_reasons:
            bag.error("WRONG_START_J", "bindings.start_ref",
                      "bound start J differs from expected J: " + "; ".join(diff_reasons), mismatch_details=diff_reasons)

    sr_to_check = actual_sr if actual_sr is not None else expected_sr
    if sr_to_check is not None:
        if model_info.get("present") and model_info.get("ref") is not None:
            # P2-2: no self_declared_adapter exemption — start_ref.adapter needs independent evidence.
            _compare_start_to_model(sr_to_check, model_info, base_model_info, tok_dg, adapter_decl, bag)
        elif expected_sr is not None and actual_sr is None:
            bag.error("START_REF_REQUIRED", "bindings.start_ref",
                      "plan pins expected start J but no start_ref/model bound to satisfy it")
        elif actual_sr is not None:
            bag.error("START_REF_REQUIRED", "bindings.start_ref",
                      "start_ref provided without bound model revision ref to verify against")

    if eff_task_type == "from_scratch":
        if not (_normalize_explicit_structure(bindings_in.get("structure"))[2] or
                (model_info.get("structure_known") and model_info.get("structure_digest") is not None)):
            bag.error("FROM_SCRATCH_STRUCTURE_REQUIRED", "bindings.structure",
                      "from-scratch training requires real model structure dimensions (hidden_size & num_hidden_layers + arch)")
        if tok_sum is None or not _is_hex64(tok_sum.get("tokenizer_digest")):
            bag.error("FROM_SCRATCH_TOKENIZER_REQUIRED", "bindings.tokenizer",
                      "from-scratch training requires a sha256 hex64 tokenizer digest binding")

    # Views (VIEW_REQUIRED judged AFTER slot binding — P2-1).
    view_infos, eval_view_infos = _normalize_views(bindings_in, project_id, bag, view_loader=ldrs.get("view"))

    # Method / preset / acceptance / environment.
    method_obj, method_ref = _normalize_method(bindings_in.get("method"), project_id, bag, ldrs, catalog)
    preset_obj, preset_ref, preset_params = _normalize_preset(bindings_in.get("preset"), project_id, bag, ldrs, catalog)
    if isinstance(method_obj, MethodRevision) and isinstance(preset_obj, Preset) and preset_obj.method_id != method_obj.method_id:
        bag.error("PRESET_METHOD_MISMATCH", "bindings.preset",
                  f"Preset method_id {preset_obj.method_id!r} != MethodRevision {method_obj.method_id!r}")

    acc_raw = bindings_in.get("acceptance")
    acceptance_summary, pd_obj, acc_role = _normalize_acceptance(
        acc_raw, project_id, eff_task_type, t, bag, ldrs, catalog)
    if (reqs["acceptance"] or acc_raw is not None) and (acceptance_summary is None or pd_obj is None):
        if acceptance_summary is None:
            bag.error("ACCEPTANCE_REQUIRED", "bindings.acceptance",
                      f"verified acceptance (evaluation protocol) binding is required for task_type {eff_task_type!r}")

    env_ref, snap, env_info, explicit_device = _normalize_environment(
        bindings_in, project_id, eff_task_type, reqs, overrides_clean, bag, ldrs, current_now)

    # 05A template compilation.
    dag = None
    graph = None
    slots_out = {}
    bound_view_infos_by_slot = {}
    explicit_bound_views = []
    bound_factory_configs = []
    bound_models_by_slot = {}
    if t is not None:
        node_method_refs, node_preset_refs = [], []
        for n in t.nodes:
            if isinstance(n, Mapping):
                if n.get("method") is not None:
                    node_method_refs.append(_as_mapping(n.get("method")) or n.get("method"))
                if n.get("preset") is not None:
                    node_preset_refs.append(_as_mapping(n.get("preset")) or n.get("preset"))
        methods_catalog = _method_objects_from_bindings_and_catalog(method_obj, catalog)
        presets_catalog = _preset_objects_from_bindings_and_catalog(preset_obj, catalog)

        def refs_covered(refs, objs):
            obj_refs = [o.ref for o in objs if isinstance(o, (MethodRevision, Preset))]
            return all(isinstance(r, Mapping) and any(or_ == r for or_ in obj_refs) for r in refs)

        methods_arg = methods_catalog if (node_method_refs and refs_covered(node_method_refs, methods_catalog)) else None
        presets_arg = presets_catalog if (node_preset_refs and refs_covered(node_preset_refs, presets_catalog)) else None
        if pd_obj is not None:
            proto_arg = {"protocol_digest": pd_obj.protocol_digest, "role": pd_obj.role}
        elif t.protocol is not None and isinstance(t.protocol, (str, Mapping)):
            proto_arg = {"protocol_digest": t.protocol} if isinstance(t.protocol, str) else dict(t.protocol)
        else:
            proto_arg = None
        try:
            compiled = compile_template(
                t, methods=methods_arg, presets=presets_arg, protocol=proto_arg,
                protocols=[pd_obj] if pd_obj is not None else None,
                capabilities=extra_capabilities if isinstance(extra_capabilities, Mapping) else None,
                strict=False,
            )
        except Exception as exc:
            bag.error("TEMPLATE_COMPILE_FAILED", "template", f"template compilation error: {exc}")
            compiled = None

        if compiled is not None:
            for d_item in compiled.diagnostics:
                row = dict(d_item)
                if row.get("severity") == "warning":
                    bag.warn(row.get("code", "TEMPLATE_WARNING"), row.get("field", "template"),
                             row.get("reason", "template warning"), node=row.get("node"))
                else:
                    bag.add_field_error({
                        "field": (f"node.{row.get('node')}." if row.get("node") else "") + str(row.get("field", "template")),
                        "reason": row.get("reason", "template invalid"),
                        "code": row.get("code", "INVALID_TEMPLATE"), "range": row.get("range"),
                    }, default_field="template")
            dag = compiled.dag

        if t.protocol is not None and pd_obj is not None:
            pin_dg = t.protocol if isinstance(t.protocol, str) else (
                t.protocol.get("protocol_digest") if isinstance(t.protocol, Mapping) else None)
            if pin_dg and pin_dg != pd_obj.protocol_digest:
                bag.error("ACCEPTANCE_PROTOCOL_MISMATCH", "bindings.acceptance",
                          f"acceptance protocol {pd_obj.protocol_digest[:12]}… != template pin {pin_dg[:12]}…")

        if isinstance(method_obj, MethodRevision):
            seen_mids = set()
            for n in t.nodes:
                if isinstance(n, Mapping) and isinstance(n.get("method"), Mapping):
                    mref = n["method"]
                    seen_mids.add(mref.get("id"))
                    if (mref.get("id") == method_obj.method_id and
                            (mref.get("revision") != method_obj.revision or mref.get("digest") != method_obj.digest)):
                        bag.error("METHOD_REF_MISMATCH", "bindings.method",
                                  "bound MethodRevision revision/digest differs from node method pin")
            if len(seen_mids) == 1 and method_obj.method_id not in seen_mids:
                bag.error("METHOD_REF_MISMATCH", "bindings.method",
                          "bound MethodRevision method_id differs from single method_ref pinned by template")

    parameters = _resolve_template_parameters(t, overrides_clean, preset_params, bag)

    # P2-3: unified DataFactoryConfig namespace/config_digest consistency across ALL sources.
    raw_slots_all = bindings_raw.get("slots") if isinstance(bindings_raw.get("slots"), Mapping) else {}
    fc_sources = []
    for fk in ("factory_config", "data_factory_config", "config"):
        if bindings_raw.get(fk) is not None:
            fc_sources.append((f"bindings.{fk}", bindings_raw[fk]))
    if raw_slots_all.get("config") is not None:
        fc_sources.append(("slots.config", raw_slots_all["config"]))
    fc_decl_slot_names = _declared_data_factory_slot_names(t, dag)
    for dsn in sorted(fc_decl_slot_names - {"config"}):
        if raw_slots_all.get(dsn) is not None:
            fc_sources.append((f"slots.{dsn}", raw_slots_all[dsn]))

    fc_by_digest = {}
    fc_ns_set = set()
    for flabel, fraw in fc_sources:
        sub_fc_bag = _Bag()
        fs = _normalize_factory_config(fraw, project_id, sub_fc_bag, flabel)
        for iss in sub_fc_bag.issues:
            if iss.get("severity") == "error":
                bag.error(iss["code"], iss.get("field") or flabel, iss.get("reason") or iss["code"])
        if fs is not None and not sub_fc_bag.blockers():
            fc_by_digest[fs["config_digest"]] = fs
            fc_ns_set.add(fs["namespace"])

    if len(fc_ns_set) > 1:
        bag.error("AMBIGUOUS_FACTORY_CONFIG", "bindings.factory_config",
                  "AMBIGUOUS: conflicting DataFactoryConfig namespace values across sources")
        bag.error("NAMESPACE_MISMATCH", "namespace", "DataFactoryConfig namespaces disagree across sources")
    if len(fc_by_digest) > 1:
        bag.error("AMBIGUOUS_FACTORY_CONFIG", "bindings.factory_config",
                  "AMBIGUOUS: conflicting DataFactoryConfig config_digest values across sources")

    fc_plan_sum = fc_by_digest[sorted(fc_by_digest)[0]] if fc_by_digest else None
    sorted_fc = [fc_plan_sum] if fc_plan_sum is not None else []
    if fc_plan_sum is not None:
        if explicit_namespace and namespace_val != fc_plan_sum["namespace"]:
            bag.error("AMBIGUOUS_FACTORY_CONFIG", "namespace",
                      f"AMBIGUOUS: explicit plan namespace {namespace_val!r} != DataFactoryConfig namespace {fc_plan_sum['namespace']!r}")
            bag.error("NAMESPACE_MISMATCH", "namespace",
                      f"explicit plan namespace {namespace_val!r} differs from DataFactoryConfig namespace {fc_plan_sum['namespace']!r}")
        elif not explicit_namespace:
            namespace_val = fc_plan_sum["namespace"]

    # P2-4: undeclared explicit slot keys -> UNKNOWN_SLOT; documented 03D bridge is ONLY
    # `config` on templates that declare DataFactoryConfig on a node input_port (and no config slot).
    declared_slot_names = set((dag.get("slots") or {}).keys()) if dag is not None else set()
    if t is not None:
        for _s in (t.slots or []):
            _sn = _s.get("name") if isinstance(_s, Mapping) else getattr(_s, "name", None)
            if _sn:
                declared_slot_names.add(_sn)
    has_fc_input_port = _template_has_factory_config_input_port(t, dag)
    # Check canonical remaining slots plus absorbed config bridge (absorbed model aliases are
    # canonical model bindings and never UNKNOWN_SLOT; conflicting unabsorbed keys remain in _nb_slots).
    _nb_slots = bindings_in.get("slots") if isinstance(bindings_in.get("slots"), Mapping) else {}
    for k in sorted(_nb_slots.keys(), key=lambda x: str(x)):
        ks = str(k)
        if ks in declared_slot_names:
            continue
        if ks == "config" and has_fc_input_port:
            continue  # documented 03D DataFactoryConfig input_port bridge (validated via fc_sources)
        bag.error("UNKNOWN_SLOT", f"slots.{ks}",
                  f"unknown template slot '{ks}' (not declared in template slots and not an allowed DataFactoryConfig bridge)")
    if ("config" in raw_slots_all and "config" not in _nb_slots
            and "config" not in declared_slot_names and not has_fc_input_port):
        bag.error("UNKNOWN_SLOT", "slots.config",
                  "slots.config is not a declared config slot and template has no DataFactoryConfig input_port bridge")

    if dag is not None and t is not None:
        base_for_slots = base_model_info if (base_model_info is not None and not base_model_info.get("is_adapter")) else None
        models_for_slots = {
            "model": model_info if model_info.get("present") else None,
            "base_model": base_for_slots,
            "teacher": teacher_info if teacher_info is not None and teacher_info.get("present") else None,
        }
        slots_out, bound_view_infos_by_slot, explicit_bound_views, bound_factory_configs, bound_models_by_slot = _bind_slots(
            project_id, eff_task_type, t, dag, bindings_in, models_for_slots, view_infos, eval_view_infos,
            obj_ref, obj_body, env_ref, snap, acceptance_summary, method_obj, method_ref, preset_obj, preset_ref,
            effective_sr, tok_sum, bag, namespace_val, ldrs.get("view"), model_loader=model_loader,
            factory_config_value=fc_plan_sum,
        )

    # P1-1: uniform weight/adapter base/role/ref checks across EVERY bound model slot (no name exemption).
    for sname in sorted(bound_models_by_slot):
        for minfo in bound_models_by_slot[sname]:
            _check_slot_model_info(sname, minfo, slots_out.get(sname, {}).get("consumers", []),
                                   slots_out.get(sname, {}), base_explicit_info, bag, dag)

    # P2-1: VIEW_REQUIRED judged after slot binding over pool + slot-bound views union.
    union_view_map = {}

    def absorb_bound_vi(vi):
        if not isinstance(vi, Mapping):
            return
        if vi.get("view") is not None:
            v = vi["view"]
            union_view_map[("v", v.digest)] = v.to_dict()
            directions_set.add(v.direction)
        elif vi.get("kind") == "dataset_manifest" and callable(vi.get("to_dict")):
            entry = vi["to_dict"]()
            union_view_map[("m", canonical(entry).decode("utf-8"))] = _strip_sensitive(entry)
        else:
            entry = {"ref": vi.get("dataset_ref") or vi.get("ref"), "role": vi.get("role"),
                     "direction": vi.get("direction"), "digest": vi.get("digest")}
            directions_set.add(vi["direction"]) if vi.get("direction") else None
            union_view_map[("d", canonical(_strip_sensitive(entry)).decode("utf-8"))] = _strip_sensitive(entry)

    directions_set = set()
    for vi in view_infos:
        absorb_bound_vi(vi)
    for vis in bound_view_infos_by_slot.values():
        for vi in vis:
            absorb_bound_vi(vi)
    for v in explicit_bound_views:
        if isinstance(v, ViewRef):
            union_view_map[("v", v.digest)] = v.to_dict()
            directions_set.add(v.direction)

    views_list = [union_view_map[k] for k in sorted(union_view_map, key=lambda item: (item[0], str(item[1])))]
    bound_any_view_slot = any(bool(bound_view_infos_by_slot.get(k)) for k in bound_view_infos_by_slot)
    view_bound_flag = bool(views_list) or bound_any_view_slot
    if reqs["view"]:
        view_bound_flag = view_bound_flag and not any(
            k in ("fit", "dev", "data", "view") and slots_out[k]["required"] and not slots_out[k]["bound"]
            for k in slots_out)
        if not (bool(view_infos) or view_bound_flag or explicit_bound_views):
            bag.error("VIEW_REQUIRED", "bindings.views", f"view binding is required for task_type {eff_task_type!r}")

    # Live FIT admission verification — fail closed outside per-view loop as well.
    need_fit_admission = has_training_security and _training_consumes_views(dag, t, slots_out)
    fit_admission_summary = {}
    fit_views_to_verify = {}
    if need_fit_admission:
        for vi in view_infos:
            v = vi.get("view")
            if v is not None and v.role == "FIT":
                fit_views_to_verify[v.digest] = v
        for sname, vis in bound_view_infos_by_slot.items():
            for vi in vis:
                v = vi.get("view")
                if v is not None and v.role == "FIT":
                    fit_views_to_verify[v.digest] = v
        for v in explicit_bound_views:
            if isinstance(v, ViewRef) and v.role == "FIT":
                fit_views_to_verify[v.digest] = v

        if not fit_views_to_verify:
            bag.error("FIT_VIEW_REQUIRED", "bindings.views",
                      "training plan consuming training data has no bound FIT ViewRef")
        if fit_admission_verifier is None:
            # Added unconditionally outside the per-view loop (empty view map never bypasses this).
            bag.error("FIT_ADMISSION_UNVERIFIED", "bindings.views",
                      "training FIT admission requires a live server fit_admission_verifier; static Admission receipts are not accepted as proof")
            for vdg, view in sorted(fit_views_to_verify.items()):
                fit_admission_summary[vdg] = {
                    "view_digest": vdg, "direction": view.direction, "role": "FIT",
                    "admitted": False, "decision": "HOLD_NO_VERIFIER", "reasons": ["FIT_ADMISSION_UNVERIFIED"],
                }
        else:
            for vdg, view in sorted(fit_views_to_verify.items()):
                try:
                    res = _call_fit_verifier(fit_admission_verifier, project_id, view.to_dict(), credential)
                    adm = _coerce_admission(res)
                except Exception as exc:
                    exc_adm = getattr(exc, "admission", None)
                    adm = None
                    if exc_adm is not None:
                        try:
                            adm = _coerce_admission(exc_adm)
                        except Exception:
                            adm = None
                    if adm is None:
                        bag.error("FIT_ADMISSION_CHECK_FAILED", "bindings.views",
                                  f"live FIT admission verification error: {type(exc).__name__}: {exc}", view_digest=vdg)
                        fit_admission_summary[vdg] = {
                            "view_digest": vdg, "direction": view.direction, "role": "FIT",
                            "admitted": False, "decision": "ERROR", "reasons": ["FIT_ADMISSION_CHECK_FAILED"],
                        }
                        continue
                if adm.project_id != project_id:
                    bag.error("CROSS_PROJECT_REFERENCE", "bindings.views", "Admission receipt cross-project", view_digest=vdg)
                    continue
                mismatch = []
                if adm.role != "FIT":
                    mismatch.append("Admission role != FIT")
                if adm.dataset_digest != view.dataset_digest:
                    mismatch.append("dataset_digest mismatch")
                if vdg not in adm.view_digests:
                    mismatch.append("view_digests does not include ViewRef digest")
                if view.direction not in adm.directions:
                    mismatch.append("direction not covered by Admission")
                if mismatch:
                    bag.error("FIT_ADMISSION_MISMATCH", "bindings.views",
                              "live Admission receipt does not match ViewRef: " + "; ".join(mismatch),
                              view_digest=vdg, admission_reasons=list(adm.reasons))
                    fit_admission_summary[vdg] = {
                        "view_digest": vdg, "direction": view.direction, "role": adm.role,
                        "admitted": False, "decision": adm.decision, "receipt_digest": adm.digest,
                        "reasons": ["FIT_ADMISSION_MISMATCH"],
                    }
                    continue
                ok_adm = bool(adm.admitted is True and adm.data_admission == "ADMITTED")
                fit_admission_summary[vdg] = {
                    "view_digest": vdg, "direction": view.direction, "role": "FIT",
                    "admitted": ok_adm, "decision": adm.decision, "receipt_digest": adm.digest,
                    "reasons": [] if ok_adm else list(adm.reasons), "verification": "LIVE_REGISTRY",
                }
                if not ok_adm:
                    bag.error("FIT_ADMISSION_REJECTED", "bindings.views",
                              f"live FIT admission refused for view {view.id}: {', '.join(adm.reasons) or adm.decision}",
                              view_digest=vdg, admission_reasons=list(adm.reasons) or [adm.decision])

    all_view_infos_for_meta = list(view_infos) + list(eval_view_infos)
    for sname, vis in bound_view_infos_by_slot.items():
        all_view_infos_for_meta.extend(vis)
    seen_meta_v = set()
    for vi in all_view_infos_for_meta:
        v = vi.get("view") if isinstance(vi, Mapping) else None
        if v is not None and v.digest not in seen_meta_v:
            seen_meta_v.add(v.digest)
            if v.digest not in fit_admission_summary and v.role != "FIT":
                fit_admission_summary[v.digest] = {
                    "view_digest": v.digest, "direction": v.direction, "role": v.role,
                    "admitted": None, "decision": "METADATA_ONLY_NO_BODY_READ", "reasons": [],
                }

    pins = (pd_obj.specification.get("views") or []) if pd_obj is not None else []
    if pins:
        bound_for_role = [vi for vi in (view_infos + eval_view_infos) if vi.get("role") == pd_obj.role and vi.get("view") is not None]
        if not bound_for_role:
            bound_for_role = [vi for vi in (view_infos + eval_view_infos) if vi.get("view") is not None]
        by_dir = {}
        for vi in bound_for_role:
            if vi.get("direction") is not None:
                by_dir.setdefault(vi["direction"], []).append(vi["view"])
        for pin in pins:
            pdirection, pview_dg = pin.get("direction"), pin.get("view_digest")
            matches_dir = by_dir.get(pdirection) or []
            if eff_task_type == "evaluation" and not matches_dir:
                bag.error("ACCEPTANCE_VIEW_REQUIRED", "bindings.views",
                          f"acceptance protocol pins direction {pdirection} but no matching evaluation view bound")
            for bv in matches_dir:
                if bv.digest != pview_dg:
                    bag.error("ACCEPTANCE_VIEW_MISMATCH", "bindings.views",
                              f"bound {bv.role} view for {pdirection} digest != acceptance protocol pinned view_digest",
                              direction=pdirection)

    # 04B EffectiveConfig (never for genuine data tasks).
    compile_eff = (not is_data_task) and (
        has_training_security or eff_task_type in TRAINING_TASK_TYPES or
        method_obj is not None or bindings_in.get("recipe") is not None
    )
    effective_config = None
    eff_obj = None
    resource_estimate = {}
    parameter_preview = {}
    non_training_params = {}

    if compile_eff:
        recipe_base = _build_backend_recipe_base(t, parameters, eff_task_type, method_obj)
        b_from_b = bindings_in.get("backend")
        b_from_o = overrides_clean.get("backend")
        backend_kwarg = b_from_b if b_from_b is not None else b_from_o
        if b_from_b is not None and b_from_o is not None and b_from_b != b_from_o:
            bag.error("AMBIGUOUS_PARAMETER", "overrides.backend",
                      f"conflicting backend in bindings ({b_from_b!r}) and overrides ({b_from_o!r})")

        eff_overrides = {}
        for k, v in overrides_clean.items():
            if k in ("backend", "device", "compute_capability") or k in _PLAN_CONTROL_OVERRIDE_KEYS or k in _FORBIDDEN_TASK_OVERRIDE_KEYS:
                continue
            if k in FIELD_SPECS or k in BACKEND_EXTRA_PARAMS:
                eff_overrides[k] = v

        base_defaults_for_eff = {k: v for k, v in parameters.items() if k in FIELD_SPECS and k not in eff_overrides}
        recipe_input = recipe_base
        if recipe_input is None:
            recipe_input = dict(base_defaults_for_eff)
        else:
            for k, v in base_defaults_for_eff.items():
                recipe_input.setdefault(k, v)

        device_arg = explicit_device if explicit_device is not None else "cpu"
        env_arg = None
        if snap is not None and explicit_device is None:
            device_arg = snap.to_dict()
        elif snap is not None and explicit_device is not None:
            env_arg = snap.to_dict()
        eff_recipe_arg = method_obj if isinstance(method_obj, MethodRevision) else (recipe_input or {})
        preset_for_eff = {k: _json_copy(v) for k, v in preset_params.items()
                          if k in FIELD_SPECS or k in BACKEND_EXTRA_PARAMS or k == "backend"} or None

        try:
            eff_obj = compile_effective_config(
                eff_recipe_arg, device_arg, preset=preset_for_eff, overrides=eff_overrides,
                backend=backend_kwarg, environment=env_arg, model=_model_meta_for_04b(model_info, eff_task_type),
                project_id=project_id, data_role="FIT", context={}, now=current_now,
            )
        except ContractError as exc:
            bag.add_field_exception(exc, default_field="overrides")
        except Exception as exc:
            bag.error("EFFECTIVE_CONFIG_ERROR", "overrides", f"backend config compilation failed: {exc}")

        if eff_obj is not None:
            effective_config = eff_obj.to_dict()
            resource_estimate = _json_copy(eff_obj.resource_estimate)
            parameter_preview = dict(effective_config.get("mapped_parameters") or {})
            for code in eff_obj.blockers:
                if code not in _NON_BLOCKING_EFF_FLOW_CODES:
                    bag.error(code, "effective_config", f"04B EffectiveConfig blocker: {code}")
            for wcode in eff_obj.warnings:
                bag.warn(wcode, "method", f"method config warning: {wcode}")
            parameters = {**parameters, **eff_obj.parameters}
            for k, v in eff_obj.non_training_parameters.items():
                parameters[k] = v
            non_training_params = _json_copy(eff_obj.non_training_parameters)

    if dag is not None:
        graph = _build_bound_graph(project_id, eff_task_type, dag, parameters, slots_out,
                                   factory_config_value=fc_plan_sum)

    # Post-build node/plan/eff parameter consistency verification.
    if graph is not None and eff_obj is not None:
        eff_params = eff_obj.parameters
        for n in graph["nodes"]:
            for pk, pv in (n.get("parameters") or {}).items():
                if pk in eff_params and canonical(pv) != canonical(eff_params[pk]):
                    bag.error("EFFECTIVE_PARAMETER_MISMATCH", f"graph.nodes.{n['id']}.{pk}",
                              f"node parameter {pk} disagrees with EffectiveConfig actual parameter")

    if t is not None and isinstance(t.parameters, Mapping):
        for name in sorted(parameters, key=str):
            if name not in parameter_preview:
                spec = t.parameters.get(name) if isinstance(t.parameters.get(name), Mapping) else {}
                dflt = spec.get("default")
                is_ov = name in overrides_clean
                is_pr = name in preset_params
                parameter_preview[name] = {
                    "source": "override" if is_ov else "preset" if is_pr else "default",
                    "value": parameters[name], "actual": parameters[name],
                    "default": dflt, "preset": preset_params.get(name) if is_pr else None,
                    "override": overrides_clean.get(name) if is_ov else None,
                    "targets": [], "target_values": {}, "non_training_or_graph_param": True,
                    "mapping_verified": True, "runtime_consumed": False,
                }

    if not compile_eff:
        non_training_params = {k: _json_copy(v) for k, v in parameters.items()
                               if k not in FIELD_SPECS or k == "max_new_tokens"}
        if isinstance(overrides_clean.get("sampling_budget"), Mapping):
            non_training_params["sampling_budget"] = _json_copy(overrides_clean["sampling_budget"])

    cost_range = _build_cost_range(resource_estimate, parameters, overrides_clean)

    model_summary = model_ref if model_ref else None
    s_sum, s_dg, s_ok = _normalize_explicit_structure(bindings_in.get("structure"))
    struct_summary_for_plan = s_sum if (s_ok and s_sum is not None) else (
        model_info.get("structure_summary") if model_info.get("structure_known") else None)
    struct_digest_for_plan = s_dg if (s_ok and s_dg is not None) else (
        model_info.get("structure_digest") if model_info.get("structure_known") else None)

    start_adapter_eff = adapter_decl
    plan_bindings = {
        "namespace": namespace_val,
        "objective": obj_ref,
        "objective_value": _to_storable(obj_body.get("objective")) if isinstance(obj_body, Mapping) and obj_body.get("objective") else None,
        "template": t.ref if t is not None else None,
        "model": model_summary,
        "model_identity": {
            "artifact_kind": model_info.get("artifact_kind"),
            "content_digest": model_info.get("content_digest"),
            "manifest_digest": model_info.get("manifest_digest"),
            "config_digest": model_info.get("config_digest"),
            "tokenizer_digest": model_info.get("tokenizer_digest") if _is_hex64(model_info.get("tokenizer_digest")) else None,
        } if model_summary is not None else None,
        "base_model": base_ref,
        "teacher": teacher_info.get("ref") if teacher_info is not None else None,
        "start_ref": effective_sr.to_dict() if effective_sr is not None else None,
        "start": {
            "start_ref": effective_sr.to_dict() if effective_sr is not None else None,
            "model_ref": model_summary, "adapter": start_adapter_eff,
        } if (effective_sr is not None or model_summary is not None) else None,
        "structure": struct_summary_for_plan,
        "structure_digest": struct_digest_for_plan,
        "tokenizer": tok_sum,
        "views": views_list,
        "view_directions": sorted(directions_set),
        "environment": env_ref,
        "environment_capability_digest": env_info.get("capability_digest"),
        "environment_capability_key": env_info.get("capability_key"),
        "acceptance": acceptance_summary if pd_obj is not None else None,
        "method": method_ref,
        "preset": preset_ref,
        "factory_configs": [_json_copy(fc) for fc in sorted_fc],
        "factory_config": _json_copy(fc_plan_sum) if fc_plan_sum is not None else None,
        "slot_bindings": {
            k: {"bound": v["bound"], "value_digest": digest(v["value"]) if v["bound"] else None}
            for k, v in sorted(slots_out.items())
        },
    }

    bound_flags = {
        "objective": obj_ref is not None, "template": t is not None,
        "model": model_summary is not None, "view": view_bound_flag,
        "environment": env_ref is not None or snap is not None,
        "acceptance": acceptance_summary is not None and pd_obj is not None,
    }
    extra_bound = {
        "structure": struct_digest_for_plan is not None,
        "tokenizer": tok_sum is not None and _is_hex64(tok_sum.get("tokenizer_digest")),
        "start_ref": effective_sr is not None,
    }
    binding_report = _build_binding_report(bag, reqs, bound_flags, model_exempt=model_exempt, extra_bound=extra_bound)
    for k, row in binding_report.items():
        if row["required"] and (not row["ok"] or not row["bound"]) and not bag.blockers():
            bag.error("BINDING_NOT_READY", f"bindings.{k}", f"required binding {k} is not bound/ok", binding=k)
            break

    prior_p, prior_digest = None, None
    if prior_plan is not None:
        try:
            prior_p = PlanRevision.from_dict(prior_plan)
            prior_digest = prior_p.digest
        except Exception as exc:
            bag.warn("PRIOR_PLAN_UNVERIFIED", "prior_plan", f"ignored unverified prior_plan: {exc}")
            prior_p = None
    prior_pf, prior_pf_digest = None, None
    if prior_preflight is not None:
        try:
            prior_pf = Preflight.from_dict(prior_preflight)
            prior_pf_digest = prior_pf.preflight_digest
        except Exception as exc:
            bag.warn("PRIOR_PREFLIGHT_UNVERIFIED", "prior_preflight", f"ignored unverified prior_preflight: {exc}")
            prior_pf = None

    diff, changes = {}, []
    if prior_p is not None:
        p_diff = parameter_diff(prior_p.parameters, parameters)
        o_diff = parameter_diff(prior_p.overrides, overrides_clean)
        b_diff = parameter_diff(prior_p.bindings, plan_bindings)
        diff = {"prior_plan_digest": prior_p.digest, "parameters": p_diff, "overrides": o_diff, "bindings": b_diff}
        for sec_name, dd in (("parameters", p_diff), ("overrides", o_diff), ("bindings", b_diff)):
            for ch in dd["changes"]:
                changes.append({"field": f"{sec_name}.{ch['field']}", "key": ch["field"],
                                "section": sec_name, "before": ch["before"], "after": ch["after"]})
    elif prior_pf is not None:
        p_diff = parameter_diff(prior_pf.parameters, parameters)
        diff = {"prior_preflight_digest": prior_pf.preflight_digest, "parameters": p_diff}
        for ch in p_diff["changes"]:
            changes.append({"field": f"parameters.{ch['field']}", "key": ch["field"],
                            "section": "parameters", "before": ch["before"], "after": ch["after"]})

    if plan_id is None:
        plan_id = bindings_in.get("plan_id")
    if plan_id is None:
        plan_id = prior_p.plan_id if prior_p is not None else (
            "plan-" + digest({"bindings": plan_bindings, "overrides": overrides_clean, "task_type": eff_task_type})[:20])
    if not isinstance(plan_id, str) or _PLAN_ID_RE.fullmatch(plan_id) is None:
        bag.error("INVALID_PLAN_ID", "plan_id", "plan_id must match [A-Za-z][A-Za-z0-9_-]{0,63}")
        plan_id = "plan-" + digest(str(plan_id))[:20]

    eff_identity_for_sem = eff_obj.identity if eff_obj is not None else None
    if parent_ref is not None:
        rev_eff = revision if type(revision) is int and revision >= 1 else (parent_ref.get("revision", 0) + 1)
        p_ref, p_dg = parent_ref, parent_digest
    elif prior_p is not None and prior_p.plan_id == plan_id:
        semantic_same = (
            prior_p.task_type == eff_task_type and prior_p.bindings == plan_bindings and
            prior_p.overrides == overrides_clean and prior_p.parameters == parameters and
            (prior_p.effective_config.get("identity") if isinstance(prior_p.effective_config, Mapping) else None) == eff_identity_for_sem and
            prior_p.non_training_parameters == non_training_params
        )
        if semantic_same:
            rev_eff = prior_p.revision
            p_ref, p_dg = prior_p.parent, prior_p.parent_digest
        else:
            rev_eff = revision if type(revision) is int and revision >= 1 else (prior_p.revision + 1)
            p_ref, p_dg = prior_p.ref, prior_p.digest
    else:
        rev_eff = revision if type(revision) is int and revision >= 1 else 1
        p_ref, p_dg = None, None

    # P1-3: input_context.bindings is a fixed-point canonical form (canonical keys only),
    # with resolved self-verifying bodies substituted ONLY at fixed-point canonical keys.
    ctx_b = _to_storable(dict(bindings_in))
    if not isinstance(ctx_b, dict):
        ctx_b = {}
    ctx_b["task_type"] = eff_task_type
    if t is not None:
        t_st = _to_storable(t)
        if isinstance(t_st, dict):
            t_st.pop("created_at", None)
        ctx_b["template"] = t_st
    if obj_body is not None:
        ctx_b["objective"] = _to_storable(obj_body)
    if model_info.get("source_body") is not None:
        ctx_b["model"] = _to_storable(model_info["source_body"])
    if base_explicit_info is not None and base_explicit_info.get("source_body") is not None:
        ctx_b["base_model"] = _to_storable(base_explicit_info["source_body"])
    if teacher_info is not None and teacher_info.get("source_body") is not None:
        ctx_b["teacher"] = _to_storable(teacher_info["source_body"])
    if pd_obj is not None:
        ctx_b["acceptance"] = pd_obj.to_dict()
    if isinstance(method_obj, MethodRevision):
        ctx_b["method"] = method_obj.to_dict()
    if isinstance(preset_obj, Preset):
        ctx_b["preset"] = preset_obj.to_dict()
    elif preset_params and preset_ref is None:
        ctx_b["preset"] = {"preset_parameters": _safe_json(preset_params)[0]}
    if env_ref is not None:
        ctx_b["environment"] = dict(env_ref)
    if snap is not None:
        ctx_b["snapshot"] = snap.to_dict()
    if tok_sum is not None and _is_hex64(tok_sum.get("tokenizer_digest")):
        ctx_b["tokenizer"] = {"tokenizer_digest": tok_sum["tokenizer_digest"]}
    if isinstance(ctx_b.get("slots"), dict) and bound_models_by_slot:
        new_ctx_slots = dict(ctx_b["slots"])
        for sname in sorted(list(new_ctx_slots.keys())):
            minfos = bound_models_by_slot.get(sname) or []
            if minfos and minfos[0].get("source_body") is not None and new_ctx_slots.get(sname) is not None:
                new_ctx_slots[sname] = _to_storable(minfos[0]["source_body"])
        ctx_b["slots"] = new_ctx_slots

    # Defensive fixed-point assertion by construction (pure, never raises): normalize ctx_b once
    # more only to prove canonicalization stability in tests via public helper-free recompute.
    input_context = {
        "bindings": ctx_b, "overrides": _json_copy(overrides_clean), "task_type": eff_task_type,
        "plan_id": plan_id, "revision": rev_eff,
        "parent": _json_copy(p_ref) if p_ref is not None else None,
        "parent_digest": p_dg,
    }

    def make_plan(state_val):
        return PlanRevision(
            project_id=project_id, plan_id=plan_id, revision=rev_eff, task_type=eff_task_type, state=state_val,
            bindings=plan_bindings, overrides=overrides_clean, parameters=parameters, graph=graph,
            effective_config=effective_config, non_training_parameters=non_training_params,
            resource_estimate=resource_estimate, cost_range=cost_range, diff=diff,
            parent=p_ref, parent_digest=p_dg, notes=(),
        )

    def make_pf(plan_obj):
        reqs_ok_now = all(not (r["required"] and (not r["ok"] or not r["bound"])) for r in binding_report.values())
        st = "BLOCKED" if (bag.blockers() or not reqs_ok_now) else "READY"
        bl = sorted(set(bag.blockers())) if st == "BLOCKED" else []
        if st == "BLOCKED" and not bl:
            bl = ["BINDING_NOT_READY"]
        return Preflight(
            project_id=project_id, plan_id=plan_obj.plan_id, plan_revision=plan_obj.revision,
            plan_digest=plan_obj.digest, task_type=eff_task_type, state=st,
            blockers=tuple(bl), issues=tuple(bag.issues), field_errors=tuple(bag.field_errors),
            warnings=tuple(bag.warnings()), binding_report=binding_report, model_exempt=model_exempt,
            parameters=parameters, parameter_preview=parameter_preview,
            effective_config_digest=effective_config.get("identity") if isinstance(effective_config, dict) else None,
            graph_digest=(plan_obj.graph or {}).get("bound_digest") if isinstance(plan_obj.graph, dict) else None,
            resource_estimate=resource_estimate, cost_range=cost_range, environment=env_info,
            fit_admission=fit_admission_summary, confirmation_required=True,
            requires_recompute=False,
            prior_plan_digest=prior_digest, prior_preflight_digest=prior_pf_digest,
            changes=tuple(changes), diff=diff, input_context=input_context, evaluated_at=current_now,
        )

    final_state = "BLOCKED" if (bag.blockers() or any(r["required"] and not r["ok"] for r in binding_report.values())) else "READY"
    plan_obj = make_plan(final_state)
    if expected_plan_digest is not None and expected_plan_digest != plan_obj.digest:
        bag.error("PLAN_DIGEST_MISMATCH", "plan_digest",
                  f"plan digest mismatch: expected {expected_plan_digest}, computed {plan_obj.digest}",
                  expected_plan_digest=expected_plan_digest, observed_plan_digest=plan_obj.digest)
    pf_pre = make_pf(plan_obj)
    if expected_preflight_digest is not None and expected_preflight_digest != pf_pre.preflight_digest:
        bag.error("PREFLIGHT_DIGEST_MISMATCH", "preflight_digest",
                  "computed preflight digest differs from expected_preflight_digest",
                  expected_preflight_digest=expected_preflight_digest, observed_preflight_digest=pf_pre.preflight_digest)

    final_state = "BLOCKED" if (bag.blockers() or any(r["required"] and not r["ok"] for r in binding_report.values())) else "READY"
    plan_obj = make_plan(final_state)
    pf_mid = make_pf(plan_obj)
    needs_recompute = bool(
        final_state == "BLOCKED" or
        (prior_p is not None and prior_p.digest != plan_obj.digest) or
        (prior_pf is not None and (prior_pf.plan_digest != plan_obj.digest or
                                  prior_pf.preflight_digest != pf_mid.preflight_digest))
    )
    pf = dc_replace(pf_mid, requires_recompute=needs_recompute)

    return PlanCompilation(
        plan=plan_obj, preflight=pf, confirmation=None, confirmation_verified=False,
        confirmation_reasons=(), requires_recompute=needs_recompute, diff=diff, changes=tuple(changes),
    )




def preview_plan(*args, **kwargs):
    return compile_plan(*args, **kwargs)

# ---------------------------------------------------------------------------
# Trusted store backend (native PlanAuthorityStore interface + callback overrides)
# ---------------------------------------------------------------------------

def _call_with_kwargs(fn, args, kwargs):
    """Call fn(*args, **accepted_kwargs) filtering kwargs by inspectable signature."""
    kw = {k: v for k, v in kwargs.items() if v is not None}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kw)
    params = sig.parameters
    has_var_kw = any(p.kind == p.VAR_KEYWORD for p in params.values())
    if not has_var_kw:
        kw = {k: v for k, v in kw.items() if k in params}
    return fn(*args, **kw)


class _StoreBackend:
    """Reads authoritative records by digest from a trusted store / explicit loaders.

    All store errors (including `StateConflict`, `ContractError`, sqlite errors)
    are converted into non-success error codes so `verify_*` functions return
    structured mismatch results instead of raising (HTTP 500). KeyError maps to
    not-found codes.
    """

    def __init__(self, store=None, *, plan_loader=None, preflight_loader=None, confirmation_loader=None):
        self.store = store
        self.plan_loader = plan_loader
        self.preflight_loader = preflight_loader
        self.confirmation_loader = confirmation_loader

    def can_read_plan(self):
        return self.plan_loader is not None or (self.store is not None and any(
            callable(getattr(self.store, n, None)) for n in ("get_plan", "get_plan_by_digest", "load_plan")))

    def can_read_preflight(self):
        return self.preflight_loader is not None or (self.store is not None and any(
            callable(getattr(self.store, n, None)) for n in ("get_preflight", "get_preflight_by_digest", "load_preflight")))

    def can_read_confirmation(self):
        return self.confirmation_loader is not None or (self.store is not None and any(
            callable(getattr(self.store, n, None)) for n in ("find_confirmation", "get_confirmation", "require_confirmation")))

    def can_read_all(self):
        return self.can_read_plan() and self.can_read_preflight() and self.can_read_confirmation()

    def can_issue_confirmation(self):
        return self.store is not None and any(
            callable(getattr(self.store, n, None)) for n in ("issue_confirmation", "confirm", "issue_plan_confirmation"))

    def can_save_compiled(self):
        return self.store is not None and any(callable(getattr(self.store, n, None)) for n in ("save_plan", "put_plan")) and any(
            callable(getattr(self.store, n, None)) for n in ("save_preflight", "put_preflight"))

    def load_plan(self, project_id, plan_digest):
        try:
            if self.plan_loader is not None:
                raw = _call_flexible(self.plan_loader, [(project_id, plan_digest), (plan_digest,)])
            else:
                fn = None
                for n in ("get_plan", "get_plan_by_digest", "load_plan"):
                    cand = getattr(self.store, n, None)
                    if callable(cand):
                        fn = cand
                        break
                if fn is None:
                    return None, "TRUSTED_AUTHORITY_REQUIRED"
                raw = _call_flexible(fn, [(project_id, plan_digest), (plan_digest,)])
        except KeyError:
            return None, "PLAN_NOT_FOUND_IN_STORE"
        except Exception:
            return None, "PLAN_STORE_INTEGRITY_OR_MISMATCH"
        if raw is None:
            return None, "PLAN_NOT_FOUND_IN_STORE"
        if isinstance(raw, Mapping) and "body" in raw and isinstance(raw["body"], Mapping) and "bindings" not in raw:
            raw = raw["body"]
        try:
            plan = PlanRevision.from_dict(raw)
        except Exception:
            return None, "PLAN_INVALID_OR_DIGEST_MISMATCH"
        if plan.digest != plan_digest or plan.project_id != project_id:
            return None, "PLAN_DIGEST_MISMATCH"
        return plan, None

    def load_preflight(self, project_id, preflight_digest, expected_plan_digest):
        try:
            meta_state = None
            meta_blockers = None
            if self.preflight_loader is None and self.store is not None and callable(getattr(self.store, "get_preflight_record", None)):
                rec = _call_with_kwargs(self.store.get_preflight_record, (project_id, preflight_digest),
                                        {"expected_plan_digest": expected_plan_digest})
                raw = rec["body"] if isinstance(rec, Mapping) and "body" in rec else rec
                if isinstance(rec, Mapping):
                    meta_state = rec.get("state")
                    meta_blockers = rec.get("blockers")
            else:
                if self.preflight_loader is not None:
                    raw = _call_flexible(self.preflight_loader, [(project_id, preflight_digest), (preflight_digest,)])
                else:
                    fn = None
                    for n in ("get_preflight", "get_preflight_by_digest", "load_preflight"):
                        cand = getattr(self.store, n, None)
                        if callable(cand):
                            fn = cand
                            break
                    if fn is None:
                        return None, "TRUSTED_AUTHORITY_REQUIRED"
                    raw = _call_flexible(fn, [(project_id, preflight_digest), (preflight_digest,)])
        except KeyError:
            return None, "PREFLIGHT_NOT_FOUND_IN_STORE"
        except Exception:
            return None, "PREFLIGHT_PLAN_MISMATCH_OR_STORE_INTEGRITY"
        if raw is None:
            return None, "PREFLIGHT_NOT_FOUND_IN_STORE"
        try:
            pf = Preflight.from_dict(raw)
        except Exception:
            return None, "PREFLIGHT_INVALID_OR_DIGEST_MISMATCH"
        if pf.preflight_digest != preflight_digest:
            return None, "PREFLIGHT_DIGEST_MISMATCH"
        if expected_plan_digest is not None and pf.plan_digest != expected_plan_digest:
            return None, "PLAN_DIGEST_MISMATCH"
        if meta_state is not None and pf.state != meta_state:
            return None, "PREFLIGHT_STATE_METADATA_MISMATCH"
        if meta_blockers is not None and set(pf.blockers) != set(meta_blockers):
            return None, "PREFLIGHT_BLOCKERS_METADATA_MISMATCH"
        return pf, None

    def load_confirmation(self, project_id, plan_digest, preflight_digest, *, now, client_hint=None):
        hint_cid = None
        if isinstance(client_hint, Mapping):
            if client_hint.get("confirmation_id") is not None:
                hint_cid = client_hint.get("confirmation_id")
            if client_hint.get("plan_digest") is not None and client_hint["plan_digest"] != plan_digest:
                return None, "CONFIRMATION_MISMATCH"
            if client_hint.get("preflight_digest") is not None and client_hint["preflight_digest"] != preflight_digest:
                return None, "CONFIRMATION_MISMATCH"
        elif isinstance(client_hint, str) and client_hint.strip():
            hint_cid = client_hint.strip()

        try:
            receipt = None
            if self.confirmation_loader is not None:
                raw = _call_flexible(self.confirmation_loader, [
                    (project_id, plan_digest, preflight_digest), (project_id, preflight_digest),
                ])
                if raw is not None and hint_cid is not None and isinstance(raw, Mapping) and raw.get("confirmation_id") != hint_cid:
                    return None, "CONFIRMATION_MISMATCH"
                receipt = raw
            elif self.store is not None:
                find_fn = getattr(self.store, "find_confirmation", None)
                get_fn = getattr(self.store, "get_confirmation", None) or getattr(self.store, "require_confirmation", None)
                kwargs = {
                    "plan_digest": plan_digest, "preflight_digest": preflight_digest,
                    "expected_plan_digest": plan_digest, "expected_preflight_digest": preflight_digest,
                    "now": now,
                }
                if hint_cid is not None:
                    kwargs["confirmation_id"] = hint_cid
                if callable(find_fn):
                    try:
                        receipt = _call_with_kwargs(find_fn, (project_id,), kwargs)
                    except KeyError:
                        receipt = None
                elif callable(get_fn):
                    try:
                        receipt = _call_with_kwargs(get_fn, (project_id,), kwargs)
                    except KeyError:
                        receipt = None
        except KeyError:
            receipt = None
        except Exception:
            return None, "CONFIRMATION_STORE_INTEGRITY_ERROR"

        if receipt is None:
            return None, "CONFIRMATION_REQUIRED"
        if isinstance(receipt, PlanConfirmation):
            receipt = receipt.to_dict()
        if not isinstance(receipt, Mapping):
            return None, "CONFIRMATION_STORE_RECORD_INVALID"
        r = dict(receipt)
        if r.get("project_id") != project_id or r.get("plan_digest") != plan_digest or r.get("preflight_digest") != preflight_digest:
            return None, "CONFIRMATION_SCOPE_MISMATCH"
        if r.get("confirmed") is not True or r.get("revoked") is True:
            return None, "CONFIRMATION_NOT_VALID"
        for flag in ("runnable", "training_authorized", "autostart"):
            if r.get(flag) is True:
                return None, "FORGED_CLAIM"
        now_val = time.time() if now is None else float(now)
        exp = r.get("expires_at")
        if exp is not None:
            if not isinstance(exp, (int, float)) or isinstance(exp, bool) or float(exp) <= now_val:
                return None, "CONFIRMATION_EXPIRED"
        iss = r.get("issued_at")
        if iss is not None and isinstance(iss, (int, float)) and float(iss) > now_val:
            return None, "CONFIRMATION_NOT_YET_VALID"
        if hint_cid is not None and r.get("confirmation_id") is not None and r.get("confirmation_id") != hint_cid:
            return None, "CONFIRMATION_MISMATCH"
        return r, None

    def save_compiled(self, project_id, plan, preflight):
        if not self.can_save_compiled():
            raise ContractError("TRUSTED_AUTHORITY_REQUIRED: writable authority store required")
        plan_fn = getattr(self.store, "save_plan", None) or getattr(self.store, "put_plan")
        _call_with_kwargs(plan_fn, (project_id, plan.to_storage_dict()), {
            "plan_digest": plan.digest, "expected_plan_digest": None,
        })
        pf_fn = getattr(self.store, "save_preflight", None) or getattr(self.store, "put_preflight")
        _call_with_kwargs(pf_fn, (project_id, preflight.to_storage_dict()), {
            "preflight_digest": preflight.preflight_digest, "plan_digest": preflight.plan_digest,
            "state": preflight.state, "blockers": list(preflight.blockers),
            "verifier_evidence": {
                "fit_admission": {
                    k: {"admitted": v.get("admitted"), "receipt_digest": v.get("receipt_digest")}
                    for k, v in preflight.fit_admission.items() if isinstance(v, Mapping)
                }
            },
        })

    def issue_confirmation(self, project_id, plan_digest, preflight_digest, *, actor, now, ttl_seconds=None, request_key=None):
        fn = None
        for n in ("issue_confirmation", "confirm", "issue_plan_confirmation"):
            cand = getattr(self.store, n, None) if self.store is not None else None
            if callable(cand):
                fn = cand
                break
        if fn is None:
            raise ContractError("TRUSTED_AUTHORITY_REQUIRED: store cannot issue confirmations")
        try:
            return _call_with_kwargs(fn, (project_id, plan_digest, preflight_digest), {
                "actor": actor, "now": now, "ttl_seconds": ttl_seconds,
                "expected_plan_digest": plan_digest, "expected_preflight_digest": preflight_digest,
                "request_key": request_key,
            })
        except FieldError:
            raise
        except ContractError as exc:
            raise FieldError("confirmation", str(exc), None, code="CONFIRMATION_STORE_CONFLICT") from exc
        except Exception as exc:
            raise FieldError("confirmation", f"confirmation issuance failed: {exc}", None,
                             code="CONFIRMATION_STORE_CONFLICT") from exc




def _live_revalidate(project_id, plan, pf, *, now, loaders=None, fit_admission_verifier=None,
                     catalog=None, bindings=None, overrides=None, credential=None, credential_for_fit=None):
    """Live freshness + FIT re-verification + input_context recompute equality check."""
    reasons = []
    current_now = time.time() if now is None else float(now)
    if plan.project_id != project_id or pf.project_id != project_id:
        reasons.append("CROSS_PROJECT_REFERENCE")
    if pf.plan_digest != plan.digest or pf.plan_id != plan.plan_id:
        reasons.append("PLAN_DIGEST_MISMATCH")
    if pf.state != "READY" or not pf.plannable:
        reasons.append("PREFLIGHT_NOT_READY")
        reasons.extend(pf.blockers)
    reasons.extend(_environment_stale_reasons(pf.environment, current_now))

    ctx = pf.input_context if isinstance(pf.input_context, Mapping) else {}
    ctx_overrides = ctx.get("overrides", plan.overrides)
    if overrides is not None:
        clean_ov, bad_ov = _safe_json(overrides)
        if bad_ov or canonical(clean_ov) != canonical(ctx_overrides):
            reasons.extend(["OVERRIDES_CHANGED", "PLAN_DIGEST_MISMATCH"])

    if ctx and isinstance(ctx.get("bindings"), Mapping):
        eff_bindings = bindings if bindings is not None else ctx["bindings"]
        eff_overrides = overrides if overrides is not None else ctx_overrides
        # Pass plan/preflight loaders for ref cross-checks when given; recompute works with resolved bodies without them.
        eff_ldrs = dict(loaders or {})
        # Avoid re-querying external loaders on resolved storable bodies when none explicitly supplied:
        recomp = compile_plan(
            project_id, eff_bindings, eff_overrides, task_type=ctx.get("task_type", plan.task_type),
            now=current_now, plan_id=plan.plan_id, revision=plan.revision,
            parent_ref=plan.parent, parent_digest=plan.parent_digest,
            catalog=catalog, loaders=eff_ldrs, fit_admission_verifier=fit_admission_verifier,
            credential=credential,
        )
        live_reasons = list(recomp.preflight.blockers)
        mismatch = False
        if recomp.plan.digest != plan.digest:
            reasons.append("PLAN_DIGEST_MISMATCH")
            mismatch = True
        if not recomp.preflight.plannable:
            reasons.append("PREFLIGHT_NOT_READY")
            mismatch = True
        if recomp.preflight.preflight_digest != pf.preflight_digest:
            reasons.append("PREFLIGHT_DIGEST_MISMATCH")
            mismatch = True
        # Surface exact live causes (SNAPSHOT_STALE, FIT_*, environment blockers) first.
        specific_live = [c for c in live_reasons if c not in ("PREFLIGHT_NOT_READY",)]
        combined = list(dict.fromkeys(specific_live + reasons + (live_reasons if mismatch else [])))
        ok = not combined and recomp.plan.digest == plan.digest and recomp.preflight.plannable and recomp.preflight.preflight_digest == pf.preflight_digest
        return ok, combined if not ok else []

    # Fallback when preflight stored without input_context: env freshness + live FIT over plan.bindings views.
    fit_views = []
    if isinstance(plan.bindings.get("views"), list):
        for vd in plan.bindings["views"]:
            if isinstance(vd, Mapping) and vd.get("role") == "FIT" and "dataset_digest" in vd:
                try:
                    fit_views.append(_coerce_view_ref(vd))
                except Exception:
                    pass
    training_plan = plan.task_type in TRAINING_TASK_TYPES
    if training_plan:
        if fit_admission_verifier is None:
            reasons.append("FIT_ADMISSION_UNVERIFIED")
        else:
            for v in fit_views:
                try:
                    eff_cred = credential if credential_for_fit is None else credential_for_fit
                    adm = _coerce_admission(_call_fit_verifier(fit_admission_verifier, project_id, v.to_dict(), eff_cred))
                    if not (adm.admitted and adm.data_admission == "ADMITTED" and v.digest in adm.view_digests):
                        reasons.append("FIT_ADMISSION_REJECTED")
                except Exception:
                    reasons.append("FIT_ADMISSION_CHECK_FAILED")
    dedup = list(dict.fromkeys(reasons))
    return (not dedup), dedup


def _resolve_lookup_digest(value, explicit_digest, kind):
    if explicit_digest is not None:
        if not _is_hex64(explicit_digest):
            raise FieldError(kind, f"invalid {kind} digest", None, code=f"INVALID_{kind.upper()}_DIGEST")
        return explicit_digest
    if isinstance(value, str):
        if not _is_hex64(value):
            raise FieldError(kind, f"invalid {kind} digest string", None, code=f"INVALID_{kind.upper()}_DIGEST")
        return value
    if isinstance(value, PlanRevision):
        return value.digest
    if isinstance(value, Preflight):
        return value.preflight_digest
    if isinstance(value, Mapping):
        if kind == "plan":
            return PlanRevision.from_dict(value).digest
        return Preflight.from_dict(value).preflight_digest
    if kind == "plan" and hasattr(value, "digest"):
        return PlanRevision.from_dict(value.to_dict()).digest
    if kind == "preflight" and hasattr(value, "preflight_digest"):
        return Preflight.from_dict(value.to_dict()).preflight_digest
    return None


def verify_preflight(preflight, *, now=None, expected_plan_digest=None, expected_preflight_digest=None):
    """Pure integrity & environment freshness check of a Preflight receipt (never run auth)."""
    current_now = time.time() if now is None else float(now)
    try:
        pf = Preflight.from_dict(preflight)
    except Exception:
        return {
            "fresh": False, "plannable": False, "state": "BLOCKED",
            "requires_recompute": True, "requires_confirmation": True,
            "reasons": ["PREFLIGHT_INVALID_OR_DIGEST_MISMATCH", "PREFLIGHT_DIGEST_MISMATCH"],
            "plan_digest": preflight.get("plan_digest") if isinstance(preflight, Mapping) else None,
            "preflight_digest": preflight.get("preflight_digest") if isinstance(preflight, Mapping) else None,
            "training_authorized": False, "runnable": False, "autostart": False,
        }
    reasons = []
    if expected_plan_digest is not None and pf.plan_digest != expected_plan_digest:
        reasons.append("PLAN_DIGEST_MISMATCH")
    if expected_preflight_digest is not None and pf.preflight_digest != expected_preflight_digest:
        reasons.append("PREFLIGHT_DIGEST_MISMATCH")
    if not pf.plannable:
        reasons.extend(pf.blockers)
        reasons.append("PREFLIGHT_NOT_READY")
    stale_r = _environment_stale_reasons(pf.environment, current_now)
    reasons.extend(stale_r)
    dedup = list(dict.fromkeys(reasons))
    return {
        "fresh": bool(not stale_r and not reasons and pf.plannable),
        "snapshot_fresh": not bool(stale_r), "plannable": pf.plannable, "state": pf.state,
        "requires_recompute": bool(dedup), "requires_confirmation": True,
        "reasons": dedup, "plan_digest": pf.plan_digest, "preflight_digest": pf.preflight_digest,
        "training_authorized": False, "runnable": False, "autostart": False,
    }


def verify_confirmation(plan=None, preflight=None, confirmation=None, *, project_id=None,
                        plan_digest=None, preflight_digest=None,
                        store=None, authority=None, now=None, loaders=None,
                        fit_admission_verifier=None, plan_loader=None, preflight_loader=None,
                        confirmation_loader=None, catalog=None, credential=None,
                        bindings=None, overrides=None):
    """Verify confirmation strictly from a trusted store record + live checks.

    Never trusts client `confirmation` / `plan` / `preflight` bodies as authority:
    they only supply lookup hints. Without a trusted confirmation store/loader
    returns `valid=False` (`TRUSTED_AUTHORITY_REQUIRED`).
    """
    current_now = time.time() if now is None else float(now)
    src = _StoreBackend(store or authority, plan_loader=plan_loader,
                        preflight_loader=preflight_loader, confirmation_loader=confirmation_loader)
    reasons = []
    pdg = pfdg = None
    receipt = None

    try:
        pdg = _resolve_lookup_digest(plan, plan_digest, "plan")
        pfdg = _resolve_lookup_digest(preflight, preflight_digest, "preflight")
    except FieldError:
        reasons.append("INVALID_DIGEST_ARGUMENT")

    pid = project_id
    if pid is None:
        if isinstance(plan, Mapping):
            pid = plan.get("project_id")
        elif isinstance(plan, PlanRevision):
            pid = plan.project_id
    if pid is None and pdg is not None and src.can_read_plan():
        # Do not scan store; require project_id when not inferable from hint.
        reasons.append("PROJECT_ID_REQUIRED")

    if not src.can_read_all():
        reasons.append("TRUSTED_AUTHORITY_REQUIRED")

    if not reasons:
        plan_obj, lerr = src.load_plan(pid, pdg)
        pf_obj, pferr = src.load_preflight(pid, pfdg, pdg) if pfdg is not None else (None, "PREFLIGHT_REQUIRED")
        if plan_obj is None:
            reasons.append(lerr or "PLAN_NOT_FOUND")
        if pf_obj is None:
            reasons.append(pferr or "PREFLIGHT_NOT_FOUND")
        if plan_obj is not None and pf_obj is not None:
            eff_ldrs = loaders if loaders is not None else getattr(store or authority, "loaders", None)
            eff_ver = fit_admission_verifier if fit_admission_verifier is not None else getattr(store or authority, "fit_admission_verifier", None)
            ok_live, live_reasons = _live_revalidate(
                pid, plan_obj, pf_obj, now=current_now, loaders=eff_ldrs,
                fit_admission_verifier=eff_ver, catalog=catalog, bindings=bindings,
                overrides=overrides, credential=credential,
            )
            if not ok_live:
                reasons.extend(live_reasons)
        if pdg is not None and pfdg is not None:
            rec, cerr = src.load_confirmation(pid, pdg, pfdg, now=current_now, client_hint=confirmation)
            if rec is None:
                reasons.append(cerr or "CONFIRMATION_REQUIRED")
            else:
                receipt = rec

    dedup = list(dict.fromkeys(reasons))
    return {
        "valid": not dedup, "confirmed": not dedup, "reasons": dedup,
        "confirmation": receipt if not dedup else None,
        "plan_digest": pdg, "preflight_digest": pfdg,
        "training_authorized": False, "runnable": False, "autostart": False,
    }


def confirm_plan(project_id, plan=None, preflight=None, *, confirmed=False, actor=None,
                 store=None, authority=None, now=None, ttl_seconds=None,
                 plan_digest=None, preflight_digest=None, loaders=None,
                 fit_admission_verifier=None, catalog=None, credential=None,
                 bindings=None, overrides=None, request_key=None,
                 plan_loader=None, preflight_loader=None, confirmation_loader=None):
    """Issue a server confirmation receipt into the trusted store after live checks.

    Defaults fail closed: `confirmed=False` and `actor=None` by default — callers
    (service layer) MUST explicitly pass `confirmed=True` and a trusted server
    `actor`. Returns the store's authoritative confirmation receipt dict. Never
    trusts client-supplied plan/preflight bodies and never bypasses live checks.
    """
    if confirmed is not True:
        raise FieldError("confirmed", "explicit confirmed=True is required to confirm a plan",
                         None, code="CONFIRMATION_REQUIRED")
    if not isinstance(actor, str) or not actor.strip():
        raise FieldError("actor", "trusted server actor is required", None, code="ACTOR_REQUIRED")

    current_now = time.time() if now is None else float(now)
    store_obj = store or authority
    src = _StoreBackend(store_obj, plan_loader=plan_loader,
                        preflight_loader=preflight_loader, confirmation_loader=confirmation_loader)
    if not src.can_issue_confirmation() or not (src.can_read_plan() and src.can_read_preflight()):
        raise FieldError("store", "trusted authority store with issue_confirmation is required",
                         None, code="TRUSTED_AUTHORITY_REQUIRED")

    pdg = _resolve_lookup_digest(plan, plan_digest, "plan")
    pfdg = _resolve_lookup_digest(preflight, preflight_digest, "preflight")
    if pdg is None or pfdg is None:
        raise FieldError("plan_digest", "plan and preflight digests are required", None, code="DIGEST_REQUIRED")

    plan_obj, lerr = src.load_plan(project_id, pdg)
    pf_obj, pferr = src.load_preflight(project_id, pfdg, pdg)
    if plan_obj is None:
        raise FieldError("plan", "authoritative plan not found in store or digest mismatch", None, code=lerr or "PLAN_NOT_FOUND_IN_STORE")
    if pf_obj is None:
        raise FieldError("preflight", "authoritative preflight not found in store or digest mismatch", None, code=pferr or "PREFLIGHT_NOT_FOUND_IN_STORE")

    if pf_obj.state != "READY" or not pf_obj.plannable:
        code = pf_obj.blockers[0] if pf_obj.blockers else "PREFLIGHT_NOT_READY"
        raise FieldError("preflight", "cannot confirm a BLOCKED preflight: " + ", ".join(pf_obj.blockers), None, code=code)

    eff_ldrs = loaders if loaders is not None else getattr(store_obj, "loaders", None)
    eff_ver = fit_admission_verifier if fit_admission_verifier is not None else getattr(store_obj, "fit_admission_verifier", None)
    ok_live, live_reasons = _live_revalidate(
        project_id, plan_obj, pf_obj, now=current_now, loaders=eff_ldrs,
        fit_admission_verifier=eff_ver, catalog=catalog, bindings=bindings,
        overrides=overrides, credential=credential,
    )
    if not ok_live:
        code = _priority_reason_code(live_reasons)
        raise FieldError("preflight", "live preflight revalidation failed: " + ", ".join(live_reasons), None, code=code)

    return src.issue_confirmation(
        project_id, plan_obj.digest, pf_obj.preflight_digest, actor=actor,
        now=current_now, ttl_seconds=ttl_seconds, request_key=request_key,
    )




def _priority_reason_code(reasons):
    for preferred in (
        "SNAPSHOT_STALE", "ENVIRONMENT_CAPABILITY_HOLD", "ENVIRONMENT_SNAPSHOT_MISSING",
        "ENVIRONMENT_REQUIRED", "FIT_ADMISSION_REJECTED", "FIT_ADMISSION_UNVERIFIED",
        "FIT_ADMISSION_MISMATCH", "FIT_ADMISSION_CHECK_FAILED", "OVERRIDES_CHANGED",
        "PLAN_DIGEST_MISMATCH", "PREFLIGHT_DIGEST_MISMATCH", "PREFLIGHT_NOT_READY",
    ):
        if preferred in reasons:
            return preferred
    return reasons[0] if reasons else "PREFLIGHT_NOT_READY"


def verify_run_submission(project_id, plan=None, preflight=None, *, plan_digest=None, preflight_digest=None,
                          confirmed=False, confirmation=None, confirmation_id=None,
                          store=None, authority=None, now=None, loaders=None,
                          fit_admission_verifier=None, catalog=None, credential=None,
                          bindings=None, overrides=None, plan_loader=None, preflight_loader=None,
                          confirmation_loader=None):
    """L2 `POST plans/{id}/runs` authority gate — fail-closed and store-anchored.

    NEVER authorizes from client-supplied plan/preflight/confirmation bodies or from
    `confirmed=True` alone. Requires trusted store/loader records for plan,
    preflight AND confirmation, plus live environment freshness and input_context
    recompute with live FIT admission verification. `training_authorized` remains
    False (registries, data admission and device leases are re-checked by executor).
    """
    current_now = time.time() if now is None else float(now)
    store_obj = store or authority
    src = _StoreBackend(store_obj, plan_loader=plan_loader,
                        preflight_loader=preflight_loader, confirmation_loader=confirmation_loader)

    pdg = pfdg = None
    resolve_err = None
    try:
        pdg = _resolve_lookup_digest(plan, plan_digest, "plan")
        pfdg = _resolve_lookup_digest(preflight, preflight_digest, "preflight")
    except Exception:
        resolve_err = "INVALID_OR_TAMPERED_LOOKUP_DIGEST"

    # Also verify caller hints if provided alongside explicit digests disagree (mix-and-match guard).
    hint_err = None
    if plan is not None and plan_digest is not None and not isinstance(plan, str):
        try:
            hd = PlanRevision.from_dict(plan).digest
            if hd != plan_digest:
                hint_err = "PLAN_DIGEST_MISMATCH"
        except Exception:
            hint_err = "PLAN_INVALID_OR_DIGEST_MISMATCH"
    if preflight is not None and preflight_digest is not None and not isinstance(preflight, str):
        try:
            hd = Preflight.from_dict(preflight).preflight_digest
            if hd != preflight_digest:
                hint_err = hint_err or "PREFLIGHT_DIGEST_MISMATCH"
        except Exception:
            hint_err = hint_err or "PREFLIGHT_INVALID_OR_DIGEST_MISMATCH"

    reasons = []
    receipt = None
    if resolve_err:
        reasons.append(resolve_err)
    if hint_err:
        reasons.append(hint_err)
    if confirmed is not True:
        reasons.append("CONFIRMATION_REQUIRED")

    if not src.can_read_all():
        # Fail closed without trusted store records for all three artifacts.
        reasons.append("TRUSTED_AUTHORITY_REQUIRED")
        dedup = list(dict.fromkeys(reasons))
        return {
            "ok": False, "accepted_for_dispatch": False, "reasons": dedup,
            "confirmation": None, "plan_digest": pdg, "preflight_digest": pfdg,
            "training_authorized": False, "runnable": False, "autostart": False,
        }

    if pdg is None:
        reasons.append("PLAN_DIGEST_REQUIRED")
    if pfdg is None:
        reasons.append("PREFLIGHT_DIGEST_REQUIRED")

    if pdg is not None and pfdg is not None and not resolve_err and not hint_err:
        plan_obj, lerr = src.load_plan(project_id, pdg)
        pf_obj, pferr = src.load_preflight(project_id, pfdg, pdg)
        if plan_obj is None:
            reasons.append(lerr or "PLAN_NOT_FOUND")
        if pf_obj is None:
            reasons.append(pferr or "PREFLIGHT_NOT_FOUND")
        if plan_obj is not None and pf_obj is not None:
            eff_ldrs = loaders if loaders is not None else getattr(store_obj, "loaders", None)
            eff_ver = fit_admission_verifier if fit_admission_verifier is not None else getattr(store_obj, "fit_admission_verifier", None)
            ok_live, live_reasons = _live_revalidate(
                project_id, plan_obj, pf_obj, now=current_now, loaders=eff_ldrs,
                fit_admission_verifier=eff_ver, catalog=catalog, bindings=bindings,
                overrides=overrides, credential=credential,
            )
            if not ok_live:
                reasons.extend(live_reasons)
        hint = confirmation if confirmation is not None else ({"confirmation_id": confirmation_id} if confirmation_id else None)
        rec, cerr = src.load_confirmation(project_id, pdg, pfdg, now=current_now, client_hint=hint)
        if rec is None:
            reasons.append(cerr or "CONFIRMATION_REQUIRED")
        else:
            receipt = rec

    dedup = list(dict.fromkeys(reasons))
    ok = not dedup and confirmed is True
    return {
        "ok": ok, "accepted_for_dispatch": ok, "reasons": dedup,
        "confirmation": receipt if ok else None, "plan_digest": pdg, "preflight_digest": pfdg,
        "training_authorized": False, "runnable": False, "autostart": False,
    }


# ---------------------------------------------------------------------------
# In-memory reference trusted store (same public surface as PlanAuthorityStore)
# ---------------------------------------------------------------------------

class InMemoryTrustedPlanStore:
    """Append-only in-memory reference implementation of PlanAuthorityStore's surface.

    For tests and in-process `PlanCompiler` defaults. Production service can pass
    `workflow.plan_authority.PlanAuthorityStore` interchangeably (same method names).
    """

    def __init__(self, *, clock=time.time, confirmation_ttl=300.0, loaders=None, fit_admission_verifier=None):
        self.clock = clock if callable(clock) else time.time
        self.confirmation_ttl = float(confirmation_ttl)
        self.loaders = loaders
        self.fit_admission_verifier = fit_admission_verifier
        self._lock = threading.RLock()
        self._plans = {}          # (pid, plan_digest) -> body dict
        self._plan_heads = {}     # (pid, plan_id, revision) -> plan_digest
        self._pfs = {}           # (pid, preflight_digest) -> (body, meta)
        self._confs = {}         # cid -> receipt dict
        self._revocations = {}   # cid -> revocation dict

    def close(self):
        return None

    def save_plan(self, project_id, plan, *, plan_digest=None, expected_digest=None, expected_plan_digest=None, request_key=None):
        plan_obj = PlanRevision.from_dict(plan)
        pdg = plan_digest or plan_obj.digest
        body = copy.deepcopy(plan.to_dict()) if isinstance(plan, PlanRevision) else copy.deepcopy(dict(plan))
        with self._lock:
            require(pdg == plan_obj.digest and project_id == plan_obj.project_id, "plan digest/project mismatch")
            require(body.get("plan_digest", body.get("digest")) == pdg, "plan body plan_digest mismatch")
            key = (project_id, pdg)
            head_key = (project_id, plan_obj.plan_id, plan_obj.revision)
            if key in self._plans:
                existing = self._plans[key]
                if canonical(existing) != canonical(body):
                    raise PlanRevisionConflict("same plan_digest stored with different body")
                return copy.deepcopy(existing)
            if head_key in self._plan_heads and self._plan_heads[head_key] != pdg:
                raise PlanRevisionConflict("plan_id+revision already exists with different plan_digest")
            self._plans[key] = copy.deepcopy(body)
            self._plan_heads[head_key] = pdg
            return copy.deepcopy(body)

    put_plan = save_plan

    def get_plan(self, project_id, plan_digest, *, expected_digest=None):
        with self._lock:
            if (project_id, plan_digest) not in self._plans:
                raise KeyError("plan record not found")
            body = copy.deepcopy(self._plans[(project_id, plan_digest)])
        if expected_digest is not None and expected_digest != plan_digest:
            raise PlanRevisionConflict("expected plan digest mismatch")
        return body

    load_plan = get_plan

    def save_preflight(self, project_id, preflight, *, preflight_digest=None, plan_digest=None,
                       state=None, blockers=None, verifier_evidence=None, **kwargs):
        pf = Preflight.from_dict(preflight)
        body = copy.deepcopy(preflight.to_dict()) if isinstance(preflight, Preflight) else copy.deepcopy(dict(preflight))
        with self._lock:
            require(project_id == pf.project_id, "cross-project preflight save")
            if preflight_digest is not None:
                require(preflight_digest == pf.preflight_digest, "preflight_digest mismatch")
            if plan_digest is not None:
                require(plan_digest == pf.plan_digest, "plan_digest mismatch")
            if state is not None:
                require(state == pf.state, "explicit preflight state mismatch")
            if blockers is not None:
                require(set(blockers) == set(pf.blockers), "explicit preflight blockers mismatch")
            if (project_id, pf.plan_digest) not in self._plans:
                raise PlanRevisionConflict("plan must be saved before preflight")
            key = (project_id, pf.preflight_digest)
            meta = {
                "project_id": project_id, "preflight_digest": pf.preflight_digest,
                "plan_digest": pf.plan_digest, "plan_id": pf.plan_id, "state": pf.state,
                "blockers": list(pf.blockers),
                "verifier_evidence": copy.deepcopy(verifier_evidence or {}),
            }
            if key in self._pfs:
                old_b, old_m = self._pfs[key]
                if canonical(old_b) != canonical(body) or canonical(old_m) != canonical(meta):
                    raise PlanRevisionConflict("preflight_digest stored with different body/state/blockers")
                return copy.deepcopy(old_b)
            self._pfs[key] = (copy.deepcopy(body), meta)
            return copy.deepcopy(body)

    put_preflight = save_preflight

    def get_preflight(self, project_id, preflight_digest, *, expected_plan_digest=None):
        with self._lock:
            if (project_id, preflight_digest) not in self._pfs:
                raise KeyError("preflight record not found")
            body, _ = self._pfs[(project_id, preflight_digest)]
            body = copy.deepcopy(body)
        if expected_plan_digest is not None and body["plan_digest"] != expected_plan_digest:
            raise PlanRevisionConflict("expected_plan_digest mismatch")
        return body

    load_preflight = get_preflight

    def get_preflight_record(self, project_id, preflight_digest, *, expected_plan_digest=None):
        with self._lock:
            if (project_id, preflight_digest) not in self._pfs:
                raise KeyError("preflight record not found")
            body, meta = self._pfs[(project_id, preflight_digest)]
            if expected_plan_digest is not None and meta["plan_digest"] != expected_plan_digest:
                raise PlanRevisionConflict("expected_plan_digest mismatch")
            out = copy.deepcopy(meta)
            out["body"] = copy.deepcopy(body)
            return out

    def issue_confirmation(self, project_id, plan_digest, preflight_digest, *, actor,
                           ttl_seconds=None, expires_at=None, expected_plan_digest=None,
                           expected_preflight_digest=None, request_key=None, now=None):
        require(isinstance(actor, str) and bool(actor.strip()), "trusted actor required")
        now_val = float(self.clock() if now is None else now)
        ttl = self.confirmation_ttl if ttl_seconds is None else float(ttl_seconds)
        with self._lock:
            if (project_id, plan_digest) not in self._plans or (project_id, preflight_digest) not in self._pfs:
                raise KeyError("plan/preflight record not found for confirmation")
            body, meta = self._pfs[(project_id, preflight_digest)]
            if meta["plan_digest"] != plan_digest:
                raise PlanRevisionConflict("preflight is not bound to plan_digest")
            if meta["state"] != "READY" or meta["blockers"]:
                raise PlanRevisionConflict("cannot confirm non-READY or blocked preflight")
            for c in self._confs.values():
                if (c["project_id"] == project_id and c["plan_digest"] == plan_digest and
                        c["preflight_digest"] == preflight_digest and c["actor"] == actor and
                        c["confirmation_id"] not in self._revocations and
                        c["issued_at"] <= now_val < c["expires_at"]):
                    return copy.deepcopy(c)
            exp = float(expires_at) if expires_at is not None else (now_val + ttl)
            cid = digest({"pid": project_id, "pdg": plan_digest, "pfdg": preflight_digest,
                          "actor": actor, "iat": now_val})[:32]
            receipt = {
                "schema": "xmodel.r6.stored-plan-confirmation.v1",
                "confirmation_id": cid, "project_id": project_id,
                "plan_id": body.get("plan_id"), "plan_digest": plan_digest,
                "preflight_digest": preflight_digest, "actor": actor,
                "issued_at": now_val, "expires_at": exp,
                "confirmed": True, "revoked": False,
                "runnable": False, "training_authorized": False, "autostart": False,
            }
            self._confs[cid] = receipt
            return copy.deepcopy(receipt)

    confirm = issue_confirmation

    def get_confirmation(self, project_id, confirmation_id=None, *, plan_digest=None,
                         preflight_digest=None, actor=None, expected_plan_digest=None,
                         expected_preflight_digest=None, now=None):
        now_val = float(self.clock() if now is None else now)
        with self._lock:
            cands = []
            for c in self._confs.values():
                if c["project_id"] != project_id:
                    continue
                if confirmation_id is not None and c["confirmation_id"] != confirmation_id:
                    continue
                if plan_digest is not None and c["plan_digest"] != plan_digest:
                    continue
                if preflight_digest is not None and c["preflight_digest"] != preflight_digest:
                    continue
                if expected_plan_digest is not None and c["plan_digest"] != expected_plan_digest:
                    continue
                if expected_preflight_digest is not None and c["preflight_digest"] != expected_preflight_digest:
                    continue
                if actor is not None and c["actor"] != actor:
                    continue
                if c["confirmation_id"] in self._revocations:
                    continue
                if not (c["issued_at"] <= now_val < c["expires_at"]):
                    continue
                pf_key = (project_id, c["preflight_digest"])
                if pf_key not in self._pfs or self._pfs[pf_key][1]["state"] != "READY" or self._pfs[pf_key][1]["blockers"]:
                    continue
                cands.append(c)
            if not cands:
                raise KeyError("valid confirmation not found")
            cands.sort(key=lambda c: (c["issued_at"], c["confirmation_id"]), reverse=True)
            return copy.deepcopy(cands[0])

    def find_confirmation(self, project_id, confirmation_id=None, **kwargs):
        try:
            return self.get_confirmation(project_id, confirmation_id, **kwargs)
        except KeyError:
            return None

    def revoke_confirmation(self, project_id, confirmation_id, *, actor="SERVICE", reason="", request_key=None, now=None):
        now_val = float(self.clock() if now is None else now)
        with self._lock:
            if (confirmation_id not in self._confs or
                    self._confs[confirmation_id]["project_id"] != project_id):
                raise KeyError("confirmation not found")
            if confirmation_id not in self._revocations:
                self._revocations[confirmation_id] = {
                    "confirmation_id": confirmation_id, "revoked": True,
                    "revoked_at": now_val, "actor": actor, "reason": reason,
                }
            return copy.deepcopy(self._revocations[confirmation_id])


# ---------------------------------------------------------------------------
# PlanCompiler stateful facade (bound store + loaders + live verifier context)
# ---------------------------------------------------------------------------

class PlanCompiler:
    """PlanCompiler bound to one trusted store and compiler context.

    - `.preview(...)` runs stateless `compile_plan` and persists resulting
      plan/preflight records into `store`.
    - `.confirm(...)` requires explicit `confirmed=True` and non-empty `actor`, and
      always reads from `store` by digest and live-revalidates with full context.
    """

    def __init__(self, project_id=None, *, store=None, catalog=None, loaders=None,
                 model_detail_loader=None, environment_snapshot_loader=None,
                 template_loader=None, method_loader=None, preset_loader=None,
                 objective_loader=None, protocol_loader=None, view_loader=None,
                 fit_admission_verifier=None, credential=None, clock=None, confirmation_ttl=300.0):
        self.project_id = project_id
        self.catalog = dict(catalog or {})
        self.credential = credential
        self.clock = clock if callable(clock) else time.time
        ldrs = dict(loaders or {})
        for key, fn in (("model", model_detail_loader), ("environment_snapshot", environment_snapshot_loader),
                        ("template", template_loader), ("method", method_loader), ("preset", preset_loader),
                        ("objective", objective_loader), ("protocol", protocol_loader), ("view", view_loader)):
            if fn is not None:
                ldrs[key] = fn
        self.loaders = ldrs
        self.fit_admission_verifier = fit_admission_verifier
        self.store = store or InMemoryTrustedPlanStore(
            clock=self.clock, confirmation_ttl=confirmation_ttl,
            loaders=self.loaders, fit_admission_verifier=fit_admission_verifier,
        )
        if isinstance(self.store, InMemoryTrustedPlanStore):
            self.store.loaders = self.loaders
            self.store.fit_admission_verifier = self.fit_admission_verifier
        self._pid_by_pdg = {}

    def _now(self, now):
        return float(self.clock() if now is None else now)

    def _resolve_pid(self, project_id, plan, plan_digest=None):
        cand = (plan.get("project_id") if isinstance(plan, Mapping) else (
            plan.project_id if isinstance(plan, PlanRevision) else None))
        pdg_hint = plan_digest if plan_digest is not None else (plan if isinstance(plan, str) and _is_hex64(plan) else None)
        return project_id or cand or self.project_id or (self._pid_by_pdg.get(pdg_hint) if pdg_hint else None)

    def preview(self, bindings=None, overrides=None, *, project_id=None, now=None,
                catalog=None, task_type=None, prior_plan=None, prior_preflight=None,
                plan_id=None, revision=None, **kw):
        pid = project_id if project_id is not None else self.project_id
        require(isinstance(pid, str) and bool(pid), "project_id required for PlanCompiler.preview")
        merged_cat = dict(self.catalog)
        if catalog:
            merged_cat.update(catalog)
        comp = compile_plan(
            pid, bindings, overrides, task_type=task_type, now=self._now(now),
            catalog=merged_cat, prior_plan=prior_plan, prior_preflight=prior_preflight,
            plan_id=plan_id, revision=revision, loaders=self.loaders,
            fit_admission_verifier=self.fit_admission_verifier, credential=self.credential, **kw,
        )
        src = _StoreBackend(self.store)
        src.save_compiled(pid, comp.plan, comp.preflight)
        self._pid_by_pdg[comp.plan.digest] = pid
        return comp

    def compile(self, bindings=None, overrides=None, **kwargs):
        return self.preview(bindings, overrides, **kwargs)

    def confirm(self, plan=None, preflight=None, *, confirmed=False, actor=None, now=None,
                project_id=None, bindings=None, overrides=None, ttl_seconds=None,
                plan_digest=None, preflight_digest=None, request_key=None):
        pid = self._resolve_pid(project_id, plan, plan_digest)
        if not isinstance(pid, str) or not pid:
            raise FieldError("project_id", "project_id required for PlanCompiler.confirm", None, code="PROJECT_ID_REQUIRED")
        return confirm_plan(
            pid, plan, preflight, confirmed=confirmed, actor=actor, store=self.store,
            now=self._now(now), ttl_seconds=ttl_seconds, plan_digest=plan_digest,
            preflight_digest=preflight_digest, loaders=self.loaders,
            fit_admission_verifier=self.fit_admission_verifier, catalog=self.catalog,
            credential=self.credential, bindings=bindings, overrides=overrides, request_key=request_key,
        )

    def verify_confirmation(self, plan=None, preflight=None, confirmation=None, *, now=None,
                            project_id=None, plan_digest=None, preflight_digest=None, **kw):
        pid = self._resolve_pid(project_id, plan, plan_digest)
        kw.setdefault("loaders", self.loaders)
        kw.setdefault("fit_admission_verifier", self.fit_admission_verifier)
        kw.setdefault("catalog", self.catalog)
        kw.setdefault("credential", self.credential)
        return verify_confirmation(
            plan, preflight, confirmation, project_id=pid, store=self.store,
            now=self._now(now), plan_digest=plan_digest, preflight_digest=preflight_digest, **kw,
        )

    def verify_preflight(self, preflight, *, now=None, **kwargs):
        return verify_preflight(preflight, now=self._now(now), **kwargs)

    def verify_run_submission(self, project_id=None, plan=None, preflight=None, *, now=None, **kwargs):
        pid = self._resolve_pid(project_id, plan, kwargs.get("plan_digest"))
        kwargs.setdefault("loaders", self.loaders)
        kwargs.setdefault("fit_admission_verifier", self.fit_admission_verifier)
        kwargs.setdefault("catalog", self.catalog)
        kwargs.setdefault("credential", self.credential)
        return verify_run_submission(
            pid, plan, preflight, store=self.store, now=self._now(now), **kwargs,
        )




def compiler_for_service(service, *, store=None, credential=None, clock=None) -> PlanCompiler:
    """Build a PlanCompiler wired to ApplicationService's existing read-only methods.

    Never calls `environment_probe` or legacy model-loading preflight; only reads
    stored snapshots, stored model details/templates/methods/presets/objectives,
    stored evaluation protocols and `service.multilingual_admission` (03C
    `verify_multilingual_training_admission` live FIT re-verification).
    """
    def load_model(ref, now=None):
        return service.model_revision(ref["project_id"], ref["id"], ref.get("revision"), ref.get("digest"))

    def load_template(ref, now=None):
        return service.template_get(ref["project_id"], ref["id"], ref.get("revision"))

    def load_method(ref, now=None):
        return service.method_get(ref["project_id"], ref["id"], ref.get("revision"))

    def load_preset(ref, now=None):
        return service.preset_get(ref["project_id"], ref["id"], ref.get("revision"))

    def load_objective(ref, now=None):
        return service.store.objective(ref["project_id"], ref["id"], revision=ref.get("revision"))

    def load_snapshot(ref, now=None):
        return service.environments.get_snapshot_by_id(
            ref["project_id"], ref["id"], revision=ref.get("revision"), now=now).to_dict()

    def load_protocol(project_id, protocol_digest):
        rows = service._evaluation_store().find_protocol_versions(
            project_id, protocol_digest_value=protocol_digest, limit=5)
        if not rows:
            raise KeyError("protocol digest not found")
        b = rows[0]
        pd = ProtocolDigest(b["protocol_digest"], b["role"], b["specification"])
        if pd.protocol_digest != protocol_digest:
            raise ContractError("stored protocol digest mismatch")
        return pd.to_dict()

    def verify_fit(project_id, view_ref, credential=None):
        # Request-scoped credential (single signed dict or per-view selector map);
        # resolved in memory for this exact view and never stored on service/store.
        resolved = _resolve_view_fit_credential(view_ref, credential)
        opts = {"credential": resolved} if resolved is not None else {}
        return service.multilingual_admission(project_id, view_ref, **opts)

    ldrs = {
        "model": load_model, "template": load_template, "method": load_method, "preset": load_preset,
        "objective": load_objective, "environment_snapshot": load_snapshot, "protocol": load_protocol,
    }
    eff_clock = clock if callable(clock) else time.time
    shared_store = store
    if shared_store is None:
        key = "_r6_05c_shared_trusted_store"
        shared_store = service.__dict__.get(key)
        if shared_store is None:
            shared_store = InMemoryTrustedPlanStore(clock=eff_clock)
            try:
                service.__dict__[key] = shared_store
            except Exception:
                pass
    return PlanCompiler(
        store=shared_store, loaders=ldrs, fit_admission_verifier=verify_fit,
        credential=credential, clock=clock,
    )
