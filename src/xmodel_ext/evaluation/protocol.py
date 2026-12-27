"""R6 04C evaluation methods and selection policies -> ProtocolDigest.

Pure CPU contracts and policy evaluation. Chat drafts are sourced, append-only and
non-executing (Chat intent ``"evaluation"``); confirming or saving an evaluation
version never grants training, execution or model-adoption authority.

Core contract:
    ``EvalMethod + SelectionPolicy -> ProtocolDigest``

``protocol_digest`` is a content digest over the canonical semantic protocol spec
(metrics + versions/params, reference identity/normalization/missing-reference
policy, decoding controls, domains, required language directions + direction-set
contract/view pins, hard constraints, ranking and fallback). Display titles,
version-row numbers, timestamps, credentials and source prose are excluded from
``protocol_digest`` (L2: exclude display names/timestamps) but recorded on the
independent append-only ``EvalMethod``/``SelectionPolicy``/protocol version rows.

Missing directions, same-name protocol differences, denominator changes, missing
metric values (e.g. COMET or partial latency) and unreviewed semantics never
zero-fill and never auto-promote. Metric recommendations are separate from human
adoption (``human_adoption_decision`` emits its own receipt and never mutates
comparison records or replaces a model).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
import re
import sqlite3
import threading

from ..contracts import DIRECTIONS, EvaluationProtocol, canonical, digest, loads, require, ContractError
from ..contracts.directional import DirectionSetContract, six_directions
from ..contracts.identity import sha256
from ..contracts.recipe import FieldError
from ..data.processing.multilingual import (
    Admission, ProjectionSpec, ViewRef, coerce_projection_spec, valid_pair_code)
from ..workflow.state import StateConflict
from .directional import PINNED_SACREBLEU_VERSION, protocol_for, reference_complete

PROTOCOL_SCHEMA = "xmodel.r6.evaluation-protocol.v1"
PROTOCOL_SCHEMA_VERSION = 1
EM_SCHEMA_VERSION = 1
POLICY_SCHEMA_VERSION = 1
DRAFT_SCHEMA = "xmodel.r6.eval-draft.v1"
CHAT_INTENT = "evaluation"
STORE_SCHEMA_VERSION = 1

EVAL_ROLES = frozenset({"DEV_SELECTION", "INDEPENDENT_EVAL", "RETENTION"})
SEMANTIC_REVIEWED = "REVIEWED"
OUTCOME_STATES = frozenset({
    "IMPROVED", "PARTIAL_IMPROVEMENT", "NO_GAIN", "REGRESSED", "HARD_CONSTRAINT_FAILED",
    "PENDING_REVIEW", "MISSING_DIRECTION", "MISSING_DOMAIN", "MISSING_REFERENCE",
    "MISSING_METRIC", "INCOMPARABLE",
})
DECISION_STATES = frozenset({"RECOMMEND_CANDIDATE", "RETAIN_BASELINE", "HOLD"})

CHAT_REF_KINDS = frozenset({"objective", "model", "dataset", "template", "plan", "environment", "run"})
SOURCE_KINDS = frozenset({"paper", "github", "name", "manual", "catalog", "chat"})

# Same set enforced by 01D ChatStore; proposals must never carry these keys.
_FORBIDDEN_PROPOSAL_KEYS = frozenset(
    {"execute", "autostart", "training_authorized", "runnable", "run_id", "command", "shell"})
_FORBIDDEN_POLICY_KEYS = frozenset(
    {"auto_promote", "auto_adopt", "auto_replace", "autopromote", "autoapply", "replace_baseline"})
_SECRET_KEYS = frozenset({
    "api_key", "apikey", "password", "passwd", "secret", "access_token", "refresh_token",
    "auth_token", "private_key", "credentials", "credential", "authorization",
})

_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_PARAM_KEY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
_PROJECT_RE = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")

_CHRF_DEFAULT_WORD_ORDER = {"chrfpp": 2, "chrfpp_raw": 2, "chrfpp_sentence_mean": 2, "chrf": 0}
_CHRF_NAMES = frozenset(_CHRF_DEFAULT_WORD_ORDER)

# Known metric catalog. ``direction`` is the optimization direction (higher/lower is
# better); custom metrics outside this catalog must declare direction explicitly
# before use in ranking or signed DELTA constraints.
METRIC_CATALOG = {
    "chrfpp": {"direction": "higher", "native": True, "kind": "chrf",
               "label": "严格分母语料级 chrF++ (sacrebleu 2.6.0, char_order=6, word_order=2, beta=2)"},
    "chrfpp_raw": {"direction": "higher", "native": True, "kind": "chrf_raw",
                   "label": "未截断原始输出语料级 chrF++ (仅补充对照)"},
    "chrfpp_sentence_mean": {"direction": "higher", "native": True, "kind": "chrf_sentence",
                             "label": "句均 chrF++ (固定行分母)"},
    "chrf": {"direction": "higher", "native": True, "kind": "chrf",
             "label": "纯字符 chrF (word_order=0, 中文/缅甸语补充指标)"},
    "comet": {"direction": "higher", "native": False, "kind": "external",
              "label": "本地 COMET（仅本地已校准资产，绝不自动下载；未测量为 null）"},
    "bleu": {"direction": "higher", "native": False, "kind": "external",
             "label": "外部 BLEU 测量（非原生计算时保持 null）"},
    "severe_rate": {"direction": "lower", "native": True, "kind": "rate",
                    "label": "严重错误率（未完成盲审为 null，绝不补零）"},
    "disputed_rate": {"direction": "lower", "native": True, "kind": "rate",
                      "label": "争议率（未完成评审为 null）"},
    "completion_rate": {"direction": "higher", "native": True, "kind": "rate",
                        "label": "有效完成率（固定行分母）"},
    "length_cap_rate": {"direction": "lower", "native": True, "kind": "rate",
                        "label": "长度截断率"},
    "latency_ms_mean": {"direction": "lower", "native": True, "kind": "resource",
                        "label": "平均延迟 ms（仅全分母观测有效，否则 null）"},
    "generated_tokens_mean": {"direction": "lower", "native": True, "kind": "resource",
                              "label": "平均生成 token 数（仅全分母观测有效）"},
    "peak_vram_bytes": {"direction": "lower", "native": True, "kind": "resource",
                        "label": "峰值显存 bytes（仅全分母观测有效）"},
}

_RATE_METRICS = frozenset({"completion_rate", "severe_rate", "length_cap_rate", "disputed_rate"})
_NATIVE_MEASURED_METRICS = frozenset(
    name for name, info in METRIC_CATALOG.items() if info["native"]
)
_NON_COMPENSABLE_FIELDS = (
    "require_reviewed_semantics", "require_reference_complete",
    "require_direction_coverage", "allow_direction_regression",
)

_DECODING_DEFAULTS = {
    "max_new_tokens": 128, "do_sample": False, "temperature": None, "top_p": None,
    "top_k": None, "num_beams": 1, "batch_size": 1, "seed": None, "eos_token_id": None,
    "repetition_penalty": 1.0, "length_penalty": 1.0,
}
_DECODING_INT_FIELDS = frozenset({"max_new_tokens", "top_k", "num_beams", "batch_size", "seed"})
_REFERENCE_KEYS = frozenset({
    "manifest_digest", "source_digest", "dataset_digest", "view_digest",
    "projection_digest", "admission_digest", "view_name", "normalization",
    "zawgyi_conversion", "missing_reference_policy", "min_reference_count",
    "reference_version", "route_digest",
})
_REFERENCE_HEX_KEYS = frozenset({
    "manifest_digest", "source_digest", "dataset_digest", "view_digest",
    "projection_digest", "admission_digest", "route_digest",
})
_NORMALIZATIONS = frozenset({"NFC", "NFKC", "NONE"})
_CONSTRAINT_OPS = (">=", "<=", ">", "<", "==")
_CONSTRAINT_SHORTHANDS = {
    "min_completion_rate": ("completion_rate", "ABSOLUTE", ">=", False),
    "max_severe_rate": ("severe_rate", "ABSOLUTE", "<=", False),
    "max_length_cap_rate": ("length_cap_rate", "ABSOLUTE", "<=", False),
    "max_disputed_rate": ("disputed_rate", "ABSOLUTE", "<=", False),
    "min_chrfpp": ("chrfpp", "ABSOLUTE", ">=", False),
    "min_comet": ("comet", "ABSOLUTE", ">=", False),
    "max_latency_ms_mean": ("latency_ms_mean", "ABSOLUTE", "<=", False),
    "max_peak_vram_bytes": ("peak_vram_bytes", "ABSOLUTE", "<=", False),
    "min_margin": ("chrfpp", "DELTA", ">=", False),
    "min_chrfpp_gain": ("chrfpp", "DELTA", ">=", False),
    "no_severe_increase": ("severe_rate", "DELTA", ">=", True),
    "no_chrfpp_regression": ("chrfpp", "DELTA", ">=", True),
}
_SCOPE_ALIASES = {"direction": "direction", "domain": "domain", "direction_domain": "domain"}

_FALLBACK_NON_PROMOTING = ("RETAIN_BASELINE", "HOLD")
_FALLBACK_DEFAULTS = {
    "on_no_gain": "RETAIN_BASELINE",
    "on_gate_failure": "RETAIN_BASELINE",
    "on_incomparable": "RETAIN_BASELINE",
    "on_missing_metric": "RETAIN_BASELINE",
    "on_missing_direction": "RETAIN_BASELINE",
    "on_batch_anomaly": "REDUCE_BATCH_TO_1",
    "batch_size_fallback": 1,
}
_FALLBACK_FIXED = {
    "on_no_gain": ("RETAIN_BASELINE",),
    "on_gate_failure": ("RETAIN_BASELINE",),
    "on_incomparable": _FALLBACK_NON_PROMOTING,
    "on_missing_metric": _FALLBACK_NON_PROMOTING,
    "on_missing_direction": ("RETAIN_BASELINE",),
    "on_batch_anomaly": ("REDUCE_BATCH_TO_1",),
}
_FALLBACK_HOLD_ALLOWED = frozenset({"on_incomparable", "on_missing_metric"})

_UNSET = object()


# ---------------------------------------------------------------------------
# Generic validation and canonical JSON helpers.
# ---------------------------------------------------------------------------

def _is_num(value):
    return type(value) in (int, float) and not isinstance(value, bool) and isfinite(value)


def _num(value, label):
    if not _is_num(value):
        raise FieldError(label, "finite number required", None, code="INVALID_NUMBER")
    return value


def _is_hex64(value):
    return type(value) is str and _HEX64_RE.fullmatch(value) is not None


def _check_json(value, label="value", depth=0):
    require(depth <= 24, label + ": nesting too deep")
    if value is None or type(value) in (bool, int, str):
        if type(value) is str:
            require(len(value) <= 20000, label + ": string too long")
        return
    if type(value) is float:
        require(isfinite(value), label + ": non-finite float rejected")
        return
    if type(value) in (list, tuple):
        require(len(value) <= 256, label + ": list too long")
        for item in value:
            _check_json(item, label, depth + 1)
        return
    if type(value) is dict:
        require(len(value) <= 256, label + ": dict too large")
        for k, v in value.items():
            require(type(k) is str and 0 < len(k) <= 128, label + ": invalid dict key")
            _check_json(v, label, depth + 1)
        return
    raise ContractError(label + ": unsupported non-JSON value type")


def _copy(value, label="value"):
    _check_json(value, label)
    try:
        raw = canonical(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(label + ": value must be canonical finite JSON") from exc
    require(len(raw) <= 2 * 1024 * 1024, label + ": payload too large")
    return loads(raw.decode("utf-8"))


def _check_no_authority(value, label="proposal", *, policy=False):
    forbidden = _FORBIDDEN_PROPOSAL_KEYS | (_FORBIDDEN_POLICY_KEYS if policy else frozenset())
    if type(value) is dict:
        bad = sorted(set(value).intersection(forbidden))
        if bad:
            code = "AUTO_PROMOTION_FORBIDDEN" if bad[0] in _FORBIDDEN_POLICY_KEYS else "FORBIDDEN_AUTHORITY_KEY"
            raise FieldError(label + "." + bad[0], "authority or auto-promotion field is forbidden",
                             None, code=code)
        secret = sorted(set(value).intersection(_SECRET_KEYS))
        if secret:
            raise FieldError(label + "." + secret[0], "credentials must never enter protocol specs",
                             None, code="SECRET_FIELD_FORBIDDEN")
        for k, v in value.items():
            _check_no_authority(v, label + "." + str(k), policy=policy)
    elif type(value) in (list, tuple):
        for i, item in enumerate(value):
            _check_no_authority(item, f"{label}[{i}]", policy=policy)


def _project_id(value):
    if not (type(value) is str and _PROJECT_RE.fullmatch(value) is not None and value not in {".", ".."}):
        raise FieldError("project_id", "invalid project_id", None, code="INVALID_PROJECT_ID")
    return value


def _identifier(value, label="identifier"):
    if not (type(value) is str and _ID_RE.fullmatch(value) is not None):
        raise FieldError(label, "identifier must match [A-Za-z][A-Za-z0-9_-]{0,63}", None,
                         code="INVALID_IDENTIFIER")
    return value


def _hex64_opt(value, label):
    if value is None:
        return None
    if not _is_hex64(value):
        raise FieldError(label, "must be 64-char lowercase sha256 hex", None, code="INVALID_DIGEST")
    return value


def _int(value, label, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise FieldError(label, f"integer >= {minimum} required", None, code="INVALID_INTEGER")
    return value


def _metric_direction(value, field="direction"):
    aliases = {"higher": "higher", "lower": "lower", "maximize": "higher", "minimize": "lower"}
    if type(value) is str and value.lower() in aliases:
        return aliases[value.lower()]
    raise FieldError(field, "metric optimization direction must be 'higher' or 'lower'", None,
                     code="METRIC_DIRECTION_MISSING", allowed=["higher", "lower"])


def _json_equal(a, b):
    return canonical(a) == canonical(b)


# ---------------------------------------------------------------------------
# Section normalizers (metrics / references / decoding / domains / directions).
# ---------------------------------------------------------------------------

def _normalize_chrf_params(name, raw):
    raw = raw or {}
    if type(raw) is not dict:
        raise FieldError("metrics.params", "chrf params must be an object", None)
    unknown = set(raw) - {"char_order", "word_order", "beta", "lowercase", "version"}
    if unknown:
        raise FieldError("metrics.params." + sorted(unknown)[0], "unknown chrF parameter",
                         None, code="UNKNOWN_METRIC_PARAMETER")
    char_order = _int(raw.get("char_order", 6), "char_order", minimum=1)
    require(char_order <= 10, "char_order must be <= 10")
    word_order = _int(raw.get("word_order", _CHRF_DEFAULT_WORD_ORDER.get(name, 0)), "word_order", minimum=0)
    require(word_order <= 5, "word_order must be <= 5")
    beta = float(_num(raw.get("beta", 2.0), "beta"))
    require(beta > 0, "beta must be positive")
    lowercase = raw.get("lowercase", False)
    require(type(lowercase) is bool, "lowercase must be bool")
    version = raw.get("version", PINNED_SACREBLEU_VERSION)
    if version != PINNED_SACREBLEU_VERSION:
        raise FieldError("metrics.params.version", "native chrF evaluator is pinned to sacrebleu "
                         + PINNED_SACREBLEU_VERSION, None, code="METRIC_VERSION_UNSUPPORTED")
    return {"char_order": char_order, "word_order": word_order, "beta": beta,
            "lowercase": lowercase, "version": version}


def _normalize_custom_params(raw):
    raw = raw or {}
    require(type(raw) is dict, "metric params must be an object")
    out = {}
    for k, v in sorted(raw.items()):
        if not (type(k) is str and _PARAM_KEY_RE.fullmatch(k)):
            raise FieldError("metrics.params", "invalid metric parameter key: " + str(k), None,
                             code="UNKNOWN_METRIC_PARAMETER")
        require(v is None or type(v) in (str, bool, int, float), "metric params must be scalar values")
        if type(v) is float:
            require(isfinite(v), "non-finite metric parameter")
        if type(v) is str:
            require(len(v) <= 512, "metric parameter string too long")
        out[k] = float(v) if type(v) is float else v
    return out


def _normalize_one_metric(raw, params_override=None):
    if type(raw) is str:
        name, params, direction = raw.strip(), {}, None
    elif type(raw) is dict:
        _check_no_authority(raw, "metric")
        name = raw.get("name") or raw.get("metric") or raw.get("id")
        require(type(name) is str and bool(name.strip()), "metric name required")
        name = name.strip()
        params = raw.get("params")
        if params is None:
            known_pkeys = {"char_order", "word_order", "beta", "lowercase", "version", "model", "asset_digest"}
            params = {k: v for k, v in raw.items() if k in known_pkeys}
        direction = raw.get("direction")
        for k, v in raw.items():
            if k not in ({"name", "metric", "id", "params", "direction"} | {"char_order", "word_order",
                        "beta", "lowercase", "version", "model", "asset_digest"}):
                raise FieldError("metrics." + str(k), "unsupported metric field", None,
                                 code="UNKNOWN_METRIC_FIELD")
    else:
        raise ContractError("metric entries must be strings or objects")
    require(bool(name) and len(name) <= 80 and _PARAM_KEY_RE.fullmatch(name.replace(":", "_")) is not None,
            "invalid metric name: " + str(name))
    if direction is not None:
        direction = _metric_direction(direction, "metric.direction")
    info = METRIC_CATALOG.get(name)
    if direction is None and info is not None:
        direction = info["direction"]
    if params_override is not None:
        require(type(params_override) is dict, "metric params override must be an object")
        params = {**(params or {}), **params_override}
    if info is not None and info["kind"] in ("chrf", "chrf_raw", "chrf_sentence"):
        norm_params = _normalize_chrf_params("chrf" if name == "chrf" else "chrfpp", params)
        if name == "chrf" and params and "word_order" not in params:
            norm_params["word_order"] = 0
    elif name == "comet":
        require(type(params or {}) is dict, "comet params must be object")
        unknown = set(params or {}) - {"model", "asset_digest", "version"}
        if unknown:
            raise FieldError("metrics.params." + sorted(unknown)[0], "unknown comet parameter", None,
                             code="UNKNOWN_METRIC_PARAMETER")
        model = (params or {}).get("model")
        require(model is None or (type(model) is str and 0 < len(model) <= 200),
                "invalid comet model identifier")
        asset_digest = _hex64_opt((params or {}).get("asset_digest"), "comet.asset_digest")
        version = (params or {}).get("version")
        require(version is None or (type(version) is str and len(version) <= 64), "invalid comet version")
        norm_params = {"asset_digest": asset_digest, "model": model, "version": version}
    else:
        norm_params = _normalize_custom_params(params)
    return {"name": name, "direction": direction, "params": norm_params}


def _normalize_metrics(raw):
    if raw is None:
        raw = ["chrfpp"]
    items = []
    if type(raw) is dict:
        if "name" in raw or "metric" in raw:
            items = [raw]
        else:
            for k, v in raw.items():
                if v is None:
                    items.append({"name": k})
                elif type(v) is dict and ("direction" in v or "params" in v):
                    items.append({"name": k, **v})
                elif type(v) is dict:
                    items.append({"name": k, "params": v})
                else:
                    raise ContractError("metric mapping values must be param objects")
    elif type(raw) in (list, tuple):
        items = list(raw)
    else:
        raise ContractError("metrics must be a list, tuple or mapping")
    require(bool(items), "evaluation method must declare at least one metric")
    out = [_normalize_one_metric(item) for item in items]
    names = [m["name"] for m in out]
    require(len(set(names)) == len(names), "duplicate metric name in EvalMethod.metrics")
    return tuple(sorted(out, key=lambda m: m["name"]))


def _normalize_references(raw):
    raw = {} if raw is None else raw
    require(type(raw) is dict, "references must be an object")
    unknown = set(raw) - _REFERENCE_KEYS
    if unknown:
        raise FieldError("references." + sorted(unknown)[0], "unknown reference field", None,
                         code="UNKNOWN_REFERENCE_FIELD")
    _check_no_authority(raw, "references")
    out = {k: None for k in _REFERENCE_KEYS}
    for k in _REFERENCE_HEX_KEYS:
        out[k] = _hex64_opt(raw.get(k), "references." + k)
    out["normalization"] = raw.get("normalization", "NFC")
    if out["normalization"] not in _NORMALIZATIONS:
        raise FieldError("references.normalization", "unsupported reference normalization", None,
                         code="INVALID_NORMALIZATION", allowed=sorted(_NORMALIZATIONS))
    if raw.get("zawgyi_conversion") not in (None, False):
        raise FieldError("references.zawgyi_conversion", "silent Zawgyi conversion is forbidden",
                         None, code="ZAWGYI_CONVERSION_FORBIDDEN")
    out["zawgyi_conversion"] = False
    mrp = raw.get("missing_reference_policy", "FAIL_CLOSED")
    if mrp != "FAIL_CLOSED":
        raise FieldError("references.missing_reference_policy",
                         "missing references must fail closed, never be skipped or imputed", None,
                         code="MISSING_REFERENCE_POLICY_INVALID", allowed=["FAIL_CLOSED"])
    out["missing_reference_policy"] = "FAIL_CLOSED"
    out["min_reference_count"] = (None if raw.get("min_reference_count") is None
                                  else _int(raw["min_reference_count"], "min_reference_count", minimum=1))
    rv = raw.get("reference_version", "1")
    require(type(rv) is str and 0 < len(rv) <= 64, "reference_version must be non-empty bounded string")
    out["reference_version"] = rv
    vn = raw.get("view_name")
    require(vn is None or (type(vn) is str and 0 < len(vn) <= 64), "invalid view_name")
    out["view_name"] = vn
    return out


def _normalize_decoding(raw):
    raw = {} if raw is None else raw
    require(type(raw) is dict, "decoding must be an object")
    unknown = set(raw) - set(_DECODING_DEFAULTS)
    if unknown:
        raise FieldError("decoding." + sorted(unknown)[0], "unknown decoding parameter", None,
                         code="UNKNOWN_DECODING_PARAMETER", allowed=sorted(_DECODING_DEFAULTS))
    out = dict(_DECODING_DEFAULTS)
    out["max_new_tokens"] = _int(raw.get("max_new_tokens", 128), "max_new_tokens", minimum=1)
    do_sample = raw.get("do_sample", False)
    require(type(do_sample) is bool, "do_sample must be bool")
    out["do_sample"] = do_sample
    if not do_sample:
        for k in ("temperature", "top_p", "top_k"):
            if k in raw and raw[k] is not None:
                raise FieldError("decoding." + k, "sampling parameters require do_sample=True (greedy "
                                 "decoding cannot silently carry sampling settings)", None,
                                 code="SAMPLING_PARAM_WITH_GREEDY")
    else:
        temp = _num(raw.get("temperature", 1.0), "temperature")
        require(0 < temp <= 2, "temperature must be in (0, 2]")
        out["temperature"] = float(temp)
        if raw.get("top_p") is not None:
            tp = _num(raw["top_p"], "top_p")
            require(0 < tp <= 1, "top_p must be in (0, 1]")
            out["top_p"] = float(tp)
        if raw.get("top_k") is not None:
            out["top_k"] = _int(raw["top_k"], "top_k", minimum=0)
    out["num_beams"] = _int(raw.get("num_beams", 1), "num_beams", minimum=1)
    out["batch_size"] = _int(raw.get("batch_size", 1), "batch_size", minimum=1)
    if raw.get("seed") is not None:
        out["seed"] = _int(raw["seed"], "seed", minimum=0)
    if raw.get("eos_token_id") is not None:
        eos = raw["eos_token_id"]
        if type(eos) is list or type(eos) is tuple:
            vals = [_int(x, "eos_token_id", minimum=0) for x in eos]
            out["eos_token_id"] = sorted(set(vals))
        else:
            out["eos_token_id"] = _int(eos, "eos_token_id", minimum=0)
    out["repetition_penalty"] = float(_num(raw.get("repetition_penalty", 1.0), "repetition_penalty"))
    require(out["repetition_penalty"] > 0, "repetition_penalty must be positive")
    out["length_penalty"] = float(_num(raw.get("length_penalty", 1.0), "length_penalty"))
    return out


def _normalize_domains(raw, default=None):
    if raw is None:
        raw = default if default is not None else ("*",)
    require(type(raw) in (list, tuple, set) and bool(raw), "domains must be a non-empty list")
    vals = []
    for d in raw:
        require(type(d) is str and 0 < len(d.strip()) <= 120, "invalid domain label")
        vals.append(d.strip())
    out = tuple(sorted(set(vals)))
    if "*" in out and len(out) > 1:
        raise FieldError("domains", "'*' wildcard cannot be mixed with concrete domains", None,
                         code="AMBIGUOUS_DOMAINS")
    return out


def _normalize_directions(raw):
    require(type(raw) in (list, tuple, set) and bool(raw), "directions must be a non-empty list")
    vals = []
    for d in raw:
        if not valid_pair_code(d):
            raise FieldError("directions", "invalid direction code: " + str(d), None,
                             code="INVALID_DIRECTION")
        vals.append(d)
    out = tuple(sorted(set(vals)))
    require(len(out) == len(vals), "duplicate direction in directions")
    return out


def _normalize_view_pin(item, *, project_id, role):
    if isinstance(item, ViewRef):
        v = item
    elif type(item) is dict and "view_digest" in item and "view_revision" in item:
        # Already a compact pin; verify by reconstructing? Pins are only produced here.
        return _copy(item, "view_pin")
    else:
        if type(item) is dict:
            v = ViewRef.from_dict(item)
        elif isinstance(item, ViewRef):
            v = item
        else:
            raise ContractError("views entries must be ViewRef or ViewRef dicts")
    require(v.project_id == project_id, "cross-project ViewRef cannot bind to EvalMethod")
    require(v.role == role, "ViewRef role must match evaluation role (FIT views are never eval refs)")
    return {
        "dataset_digest": v.dataset_digest, "dataset_id": v.dataset_id,
        "dataset_revision": v.dataset_revision, "domain": v.domain,
        "direction": v.direction, "mapping_digest": v.mapping_digest,
        "partition": v.partition, "partition_digest": v.partition_digest,
        "sampling_digest": v.sampling_digest, "view_digest": v.digest,
        "view_id": v.id, "view_revision": v.revision,
    }


def _normalize_views(raw, *, project_id, role):
    if raw is None:
        return ()
    if hasattr(raw, "view_refs") and isinstance(getattr(raw, "view_refs"), dict):
        raw = list(raw.view_refs.values())
    elif type(raw) is dict:
        vals = []
        for k, v in raw.items():
            if isinstance(v, ViewRef):
                require(v.direction == k, "view_refs key must match ViewRef direction")
            vals.append(v)
        raw = vals
    require(type(raw) in (list, tuple), "views must be a list or direction->ViewRef mapping")
    pins = [_normalize_view_pin(x, project_id=project_id, role=role) for x in raw]
    dirs = [p["direction"] for p in pins]
    require(len(set(dirs)) == len(dirs), "duplicate ViewRef direction binding")
    return tuple(sorted(pins, key=lambda p: p["direction"]))


# ---------------------------------------------------------------------------
# Hard constraints, ranking and fallback normalization.
# ---------------------------------------------------------------------------

def _normalize_one_constraint(item, *, default_direction=None):
    require(type(item) is dict, "hard constraint entries must be objects")
    _check_no_authority(item, "hard_constraint", policy=True)
    allowed_keys = {"name", "id", "metric", "mode", "op", "operator", "value", "threshold",
                    "scope", "direction", "require_reviewed_semantics"}
    unknown = set(item) - allowed_keys
    if unknown:
        raise FieldError("hard_constraints." + sorted(unknown)[0], "unknown constraint field", None,
                         code="UNKNOWN_CONSTRAINT_FIELD")
    metric = item.get("metric")
    require(type(metric) is str and bool(metric.strip()), "hard constraint metric required")
    metric = metric.strip()
    mode = str(item.get("mode", "ABSOLUTE")).upper()
    if mode not in ("ABSOLUTE", "DELTA"):
        raise FieldError("hard_constraints.mode", "mode must be ABSOLUTE or DELTA", None,
                         code="INVALID_CONSTRAINT_MODE")
    direction = item.get("direction")
    if direction is not None:
        direction = _metric_direction(direction, "hard_constraints.direction")
    mdir = direction or default_direction or METRIC_CATALOG.get(metric, {}).get("direction")
    if mode == "DELTA" and mdir is None:
        raise FieldError("hard_constraints.direction",
                         "DELTA hard constraint needs explicit metric direction (higher/lower)",
                         None, code="METRIC_DIRECTION_MISSING", allowed=["higher", "lower"])
    val_raw = item.get("value", item.get("threshold"))
    val = float(_num(val_raw, "hard_constraints.value"))
    if metric in _RATE_METRICS and mode == "ABSOLUTE":
        require(0.0 <= val <= 1.0, "rate hard constraint threshold must be in [0, 1]")
    if mode == "ABSOLUTE":
        op = item.get("op", item.get("operator"))
        if op is None:
            if mdir is None:
                raise FieldError("hard_constraints.direction", "op or metric direction required", None,
                                 code="METRIC_DIRECTION_MISSING", allowed=["higher", "lower"])
            op = ">=" if mdir == "higher" else "<="
        if op not in _CONSTRAINT_OPS:
            raise FieldError("hard_constraints.op", "invalid comparison operator", None,
                             code="INVALID_CONSTRAINT_OP", allowed=list(_CONSTRAINT_OPS))
    else:
        op_raw = item.get("op", item.get("operator", ">="))
        if op_raw != ">=":
            raise FieldError("hard_constraints.op", "DELTA constraint always uses op '>=' on signed "
                             "improvement (candidate minus baseline in metric's favor)", None,
                             code="INVALID_CONSTRAINT_OP", allowed=[">="])
        op = ">="
    scope_raw = item.get("scope", "direction")
    scope = _SCOPE_ALIASES.get(scope_raw)
    if scope is None:
        raise FieldError("hard_constraints.scope", "scope must be 'direction' or 'domain' (never averaged "
                         "away across directions/domains)", None, code="INVALID_CONSTRAINT_SCOPE",
                         allowed=["direction", "domain"])
    name = item.get("name", item.get("id"))
    if name is None:
        name = f"{metric}:{mode}:{op}:{val:g}:{scope}"
    require(type(name) is str and 0 < len(name) <= 96, "invalid constraint name")
    return {"name": name, "metric": metric, "mode": mode, "op": op, "value": val, "scope": scope}


def _normalize_hard_constraints(raw):
    if raw is None:
        return ()
    if type(raw) is dict and ("metric" in raw
                             or ("require_reviewed_semantics" in raw
                                 and set(raw) <= {"require_reviewed_semantics"})):
        if "metric" in raw:
            raw = [raw]
        else:
            if raw.get("require_reviewed_semantics") is False:
                raise FieldError("hard_constraints.require_reviewed_semantics",
                                 "unreviewed semantics can never auto-promote", None,
                                 code="SEMANTIC_REVIEW_REQUIRED")
            return ()
    if type(raw) is dict:
        items = []
        for k, v in raw.items():
            if k == "require_reviewed_semantics":
                if v is not True:
                    raise FieldError("hard_constraints.require_reviewed_semantics",
                                     "unreviewed semantics can never auto-promote", None,
                                     code="SEMANTIC_REVIEW_REQUIRED")
                continue
            spec = _CONSTRAINT_SHORTHANDS.get(k)
            if spec is None:
                raise FieldError("hard_constraints." + str(k), "unknown hard constraint shorthand",
                                 None, code="UNKNOWN_HARD_CONSTRAINT",
                                 allowed=sorted(_CONSTRAINT_SHORTHANDS))
            metric, mode, op, is_bool = spec
            if is_bool:
                if type(v) is not bool:
                    raise FieldError("hard_constraints." + k, "boolean flag required", None)
                if v:
                    items.append({"name": k, "metric": metric, "mode": mode, "op": op,
                                  "value": 0.0, "scope": "direction"})
                continue
            val = float(_num(v, "hard_constraints." + k))
            if metric in _RATE_METRICS and not (0.0 <= val <= 1.0):
                raise FieldError("hard_constraints." + k, "rate threshold must be in [0, 1]", None,
                                 code="VALUE_OUT_OF_RANGE")
            items.append({"name": k, "metric": metric, "mode": mode, "op": op,
                          "value": val, "scope": "direction"})
        raw = items
    require(type(raw) in (list, tuple), "hard_constraints must be a list or shorthand object")
    normalized = [_normalize_one_constraint(item) for item in raw]
    by_name = {}
    for c in normalized:
        if c["name"] in by_name and not _json_equal(by_name[c["name"]], c):
            raise FieldError("hard_constraints.name", "conflicting constraints share name "
                             + c["name"], None, code="DUPLICATE_CONSTRAINT_NAME")
        by_name[c["name"]] = c
    return tuple(by_name[k] for k in sorted(by_name))


def _normalize_ranking(raw):
    if raw is None:
        return {"mode": "LEXICOGRAPHIC", "criteria": None}
    if type(raw) in (list, tuple):
        raw = {"mode": "LEXICOGRAPHIC", "criteria": list(raw)}
    require(type(raw) is dict, "ranking must be an object or criteria list")
    _check_no_authority(raw, "ranking", policy=True)
    unknown = set(raw) - {"mode", "criteria", "tie_break"}
    if unknown:
        raise FieldError("ranking." + sorted(unknown)[0], "unknown ranking field", None,
                         code="UNKNOWN_RANKING_FIELD")
    mode = raw.get("mode", "LEXICOGRAPHIC")
    if mode != "LEXICOGRAPHIC":
        raise FieldError("ranking.mode", "ranking mode must be LEXICOGRAPHIC (hard gates first; "
                         "tie-breaks never compensate hard gates)", None, code="INVALID_RANKING_MODE")
    tb = raw.get("tie_break", "model_digest")
    if tb != "model_digest":
        raise FieldError("ranking.tie_break", "deterministic tie_break is 'model_digest'", None,
                         code="INVALID_TIE_BREAK")
    raw_c = raw.get("criteria")
    if raw_c is None:
        return {"mode": mode, "criteria": None}
    require(type(raw_c) in (list, tuple) and bool(raw_c), "ranking.criteria must be non-empty")
    criteria = []
    seen = set()
    for item in raw_c:
        if type(item) is str:
            item = {"metric": item}
        require(type(item) is dict, "ranking criterion must be object or metric name")
        unknown = set(item) - {"metric", "direction", "min_delta"}
        if unknown:
            raise FieldError("ranking.criteria." + sorted(unknown)[0], "unknown criterion field",
                             None, code="UNKNOWN_CRITERION_FIELD")
        metric = item.get("metric")
        require(type(metric) is str and bool(metric.strip()), "ranking criterion metric required")
        metric = metric.strip()
        info = METRIC_CATALOG.get(metric)
        direction = item.get("direction")
        if direction is None:
            if info is None:
                raise FieldError("ranking.criteria.direction",
                                 "metric '" + metric + "' has no default direction; declare direction",
                                 None, code="METRIC_DIRECTION_MISSING", allowed=["higher", "lower"])
            direction = info["direction"]
        else:
            direction = _metric_direction(direction, "ranking.criteria.direction")
        md = float(_num(item.get("min_delta", 0.0), "min_delta"))
        require(md >= 0.0, "ranking min_delta must be >= 0")
        key = (metric, direction)
        require(key not in seen, "duplicate ranking criterion for metric: " + metric)
        seen.add(key)
        criteria.append({"metric": metric, "direction": direction, "min_delta": md})
    return {"mode": mode, "criteria": tuple(criteria)}


def _normalize_fallback(raw):
    raw = {} if raw is None else raw
    require(type(raw) is dict, "fallback must be an object")
    _check_no_authority(raw, "fallback", policy=True)
    unknown = set(raw) - set(_FALLBACK_DEFAULTS)
    if unknown:
        raise FieldError("fallback." + sorted(unknown)[0], "unknown fallback field", None,
                         code="UNKNOWN_FALLBACK_FIELD")
    out = dict(_FALLBACK_DEFAULTS)
    for k, allowed in _FALLBACK_FIXED.items():
        v = raw.get(k, out[k])
        if v not in allowed:
            raise FieldError("fallback." + k,
                             "fallback must be non-promoting and never auto-replace baseline",
                             None, code="AUTO_PROMOTION_FORBIDDEN" if k != "on_batch_anomaly"
                             else "INVALID_BATCH_FALLBACK", allowed=list(allowed))
        out[k] = v
    b = raw.get("batch_size_fallback", 1)
    if type(b) is not int or b != 1:
        raise FieldError("fallback.batch_size_fallback",
                         "batch anomaly fallback must reduce batch size to 1", None,
                         code="INVALID_BATCH_FALLBACK")
    out["batch_size_fallback"] = 1
    return out


# ---------------------------------------------------------------------------
# Sources and Chat reference helpers.
# ---------------------------------------------------------------------------

def _normalize_sources(raw, *, method_id, title):
    items = list(raw) if raw else []
    require(len(items) <= 32, "too many sources")
    out = []
    for s in items:
        require(type(s) is dict, "source entries must be objects")
        kind = s.get("kind", "manual")
        require(kind in SOURCE_KINDS, "unsupported source kind: " + str(kind))
        locator = s.get("locator") or s.get("url") or s.get("value")
        require(type(locator) is str and 0 < len(locator.strip()) <= 500, "source locator required")
        stitle = s.get("title") or locator[:80]
        notes = s.get("notes") or ""
        require(type(notes) is str and len(notes) <= 1000, "source notes too long")
        body = {"kind": kind, "locator": locator.strip(), "title": str(stitle)[:200],
                "notes": notes, "retrieved": False, "verified": False,
                "content_verified": False}
        out.append({**body, "digest": digest(body)})
    if not out:
        body = {"kind": "manual", "locator": "eval_method:" + method_id, "title": title or method_id,
                "notes": "手工声明评测方式来源；来源引用不等于执行或采纳授权",
                "retrieved": False, "verified": False, "content_verified": False}
        out = [{**body, "digest": digest(body)}]
    return tuple(out)


def _validate_chat_refs(refs, project_id):
    require(type(refs) in (list, tuple) and len(refs) <= 32, "chat refs must be a bounded list")
    out = []
    for ref in refs:
        require(type(ref) is dict and set(ref) == {"project_id", "kind", "id", "revision", "digest"},
                "invalid chat reference")
        require(ref["project_id"] == project_id, "cross-project chat reference")
        require(ref["kind"] in CHAT_REF_KINDS, "unsupported chat reference kind")
        require(type(ref["id"]) is str and _ID_RE.fullmatch(ref["id"]) is not None, "invalid chat ref id")
        require(type(ref["revision"]) is int and ref["revision"] >= 1, "invalid chat ref revision")
        require(_is_hex64(ref["digest"]), "invalid chat ref digest")
        out.append(_copy(ref, "ref"))
    return out


def _assert_proposal_safe(proposal):
    require(type(proposal) is dict, "proposal must be an object")
    _check_no_authority(proposal, "proposal", policy=True)
    raw = canonical(proposal)
    require(len(raw) <= 262144, "chat proposal too large for ChatStore")


# ---------------------------------------------------------------------------
# Immutable EvalMethod, SelectionPolicy and ProtocolDigest value objects.
# ---------------------------------------------------------------------------

_EM_FIELDS = (
    "project_id", "method_id", "revision", "title", "role", "metrics", "references",
    "decoding", "domains", "directions", "direction_contract_digest", "views",
    "sources", "parent_digest", "origin", "imported_from", "field_sources",
)
_SP_FIELDS = (
    "project_id", "policy_id", "revision", "title", "hard_constraints", "ranking",
    "fallback", "sources", "parent_digest", "origin", "imported_from", "field_sources",
)


def _origin_fields(origin, imported_from, field_sources, label):
    for v in (origin, imported_from, field_sources):
        if v is not None:
            require(type(v) is dict, label + " auxiliary fields must be objects or None")
    origin_c = _copy(origin, "origin") if origin is not None else None
    if origin_c is not None:
        _check_no_authority(origin_c, "origin")
    imported_c = _copy(imported_from, "imported_from") if imported_from is not None else None
    fs_c = _copy(field_sources or {}, "field_sources")
    return origin_c, imported_c, fs_c


@dataclass(frozen=True, slots=True)
class EvalMethod:
    """Versioned evaluation method: metrics, references, decoding, domains, directions."""

    project_id: str = "default"
    method_id: str = "default-eval"
    revision: int = 1
    title: str = ""
    role: str = "DEV_SELECTION"
    metrics: object = None
    references: dict | None = None
    decoding: dict | None = None
    domains: object = None
    directions: object = None
    direction_contract_digest: str | None = None
    views: object = None
    sources: tuple = ()
    parent_digest: str | None = None
    origin: dict | None = None
    imported_from: dict | None = None
    field_sources: dict | None = None

    def __post_init__(self):
        _project_id(self.project_id)
        _identifier(self.method_id, "method_id")
        _int(self.revision, "revision", minimum=1)
        if self.role not in EVAL_ROLES:
            raise FieldError("role", "evaluation role must be DEV_SELECTION, INDEPENDENT_EVAL or RETENTION",
                             None, code="INVALID_EVAL_ROLE", allowed=sorted(EVAL_ROLES))
        title = self.title.strip() if type(self.title) is str else ""
        require(len(title) <= 200, "title too long")
        object.__setattr__(self, "title", title or self.method_id)
        object.__setattr__(self, "direction_contract_digest",
                          _hex64_opt(self.direction_contract_digest, "direction_contract_digest"))

        views = _normalize_views(self.views, project_id=self.project_id, role=self.role)
        object.__setattr__(self, "views", views)
        if self.directions is None:
            dirs = tuple(sorted({p["direction"] for p in views})) if views else tuple(sorted(DIRECTIONS))
        else:
            dirs = _normalize_directions(self.directions)
        object.__setattr__(self, "directions", dirs)
        for p in views:
            require(p["direction"] in dirs,
                    "bound ViewRef direction %s not in declared directions" % p["direction"])

        default_domain = None
        vdomains = {p["domain"] for p in views}
        if len(vdomains) == 1 and next(iter(vdomains)) != "*":
            default_domain = tuple(vdomains)
        domains = _normalize_domains(self.domains, default=default_domain)
        if domains != ("*",):
            for p in views:
                if p["domain"] != "*":
                    require(p["domain"] in domains,
                            "bound ViewRef domain %s not in declared domains %s" % (p["domain"], domains))
        object.__setattr__(self, "domains", domains)

        refs = _normalize_references(self.references)
        if views:
            dset = {p["dataset_digest"] for p in views}
            require(len(dset) == 1, "bound ViewRefs must come from one dataset_digest")
            dd = next(iter(dset))
            if refs["dataset_digest"] is not None:
                require(refs["dataset_digest"] == dd, "references.dataset_digest differs from ViewRef")
            refs["dataset_digest"] = dd
            vds = {p["view_digest"] for p in views}
            if refs["view_digest"] is not None:
                require(refs["view_digest"] in vds, "references.view_digest not among bound ViewRefs")
            if len(vds) == 1 and refs["view_digest"] is None:
                refs["view_digest"] = next(iter(vds))
        object.__setattr__(self, "references", refs)
        object.__setattr__(self, "metrics", _normalize_metrics(self.metrics))
        decoding = _normalize_decoding(self.decoding)
        _check_no_authority(decoding, "decoding")
        object.__setattr__(self, "decoding", decoding)
        _check_no_authority(list(self.metrics), "metrics")

        if self.parent_digest is not None:
            require(_is_hex64(self.parent_digest), "invalid parent_digest")
        object.__setattr__(self, "sources",
                          _normalize_sources(self.sources, method_id=self.method_id, title=self.title))
        origin, imported, fs = _origin_fields(self.origin, self.imported_from,
                                             self.field_sources, "EvalMethod")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "imported_from", imported)
        object.__setattr__(self, "field_sources", fs)

    @property
    def id(self):
        return self.method_id

    @property
    def name(self):
        return self.title

    @property
    def controls(self):
        return _copy(self.decoding, "decoding")

    @property
    def controls_digest(self):
        return digest(self.decoding)

    @property
    def metric_directions(self):
        return {m["name"]: m["direction"] for m in self.metrics}

    @property
    def identity(self):
        return self.digest

    def _identity_body(self):
        return {
            "schema_version": EM_SCHEMA_VERSION, "kind": "eval_method",
            "project_id": self.project_id, "id": self.method_id, "revision": self.revision,
            "title": self.title, "role": self.role,
            "metrics": [dict(m) for m in self.metrics], "references": dict(self.references),
            "decoding": dict(self.decoding), "domains": list(self.domains),
            "directions": list(self.directions),
            "direction_contract_digest": self.direction_contract_digest,
            "views": [dict(v) for v in self.views], "sources": list(self.sources),
            "parent_digest": self.parent_digest, "origin": self.origin,
            "imported_from": self.imported_from, "field_sources": self.field_sources,
        }

    @property
    def digest(self):
        return digest(self._identity_body())

    @property
    def ref(self):
        return {"project_id": self.project_id, "kind": "eval_method", "id": self.method_id,
                "revision": self.revision, "digest": self.digest}

    def semantic_body(self):
        return {
            "schema": PROTOCOL_SCHEMA, "schema_version": PROTOCOL_SCHEMA_VERSION,
            "role": self.role, "metrics": [dict(m) for m in self.metrics],
            "references": dict(self.references), "decoding": dict(self.decoding),
            "domains": list(self.domains), "directions": list(self.directions),
            "direction_contract_digest": self.direction_contract_digest,
            "views": [dict(v) for v in self.views],
        }

    def to_dict(self):
        body = _copy(self._identity_body(), "EvalMethod")
        body.update({"method_id": self.method_id, "digest": self.digest, "ref": self.ref,
                     "runnable": False, "training_authorized": False, "auto_promote": False})
        return body

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "EvalMethod dict required")
        for k in ("runnable", "training_authorized", "auto_promote"):
            if k in value:
                require(value[k] is False, "EvalMethod cannot claim execution or auto-promotion")
        unknown = set(value) - set(_EM_FIELDS) - {
            "id", "method_id", "kind", "schema_version", "digest", "ref",
            "runnable", "training_authorized", "auto_promote"}
        require(not unknown, "unknown EvalMethod fields: " + ", ".join(sorted(unknown)))
        kw = {k: value[k] for k in _EM_FIELDS if k in value}
        if "method_id" not in kw and "id" in value:
            kw["method_id"] = value["id"]
        if "method_id" in value and "id" in value:
            require(value["method_id"] == value["id"], "conflicting method_id and id")
        obj = cls(**kw)
        if value.get("digest") is not None:
            require(value["digest"] == obj.digest, "EvalMethod digest mismatch")
        if value.get("ref") is not None:
            require(value["ref"] == obj.ref, "EvalMethod ref mismatch")
        return obj

    def derive(self, *, title=None, role=None, metrics=None, references=None, decoding=None,
               domains=None, directions=None, direction_contract_digest=_UNSET, views=None,
               sources=None, field_sources=None):
        return EvalMethod(
            project_id=self.project_id, method_id=self.method_id, revision=self.revision + 1,
            title=self.title if title is None else title,
            role=self.role if role is None else role,
            metrics=self.metrics if metrics is None else metrics,
            references={**self.references, **(references or {})},
            decoding={**self.decoding, **(decoding or {})},
            domains=self.domains if domains is None else domains,
            directions=self.directions if directions is None else directions,
            direction_contract_digest=(self.direction_contract_digest
                                       if direction_contract_digest is _UNSET
                                       else direction_contract_digest),
            views=self.views if views is None else views,
            sources=self.sources if sources is None else sources,
            parent_digest=self.digest, origin=self.origin, imported_from=self.imported_from,
            field_sources=self.field_sources if field_sources is None else field_sources,
        )

    def to_proposal(self, selection_policy=None):
        proposal = {
            "proposal_type": "eval_method", "method_id": self.method_id, "title": self.title,
            "role": self.role, "metrics": [dict(m) for m in self.metrics],
            "references": dict(self.references), "decoding": dict(self.decoding),
            "domains": list(self.domains), "directions": list(self.directions),
            "direction_contract_digest": self.direction_contract_digest,
            "views": [dict(v) for v in self.views], "sources": [dict(s) for s in self.sources],
            "field_sources": _copy(self.field_sources, "field_sources"),
            "execution_policy": "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
        }
        if selection_policy is not None:
            sp = selection_policy if isinstance(selection_policy, SelectionPolicy) else _coerce_policy(selection_policy)
            proposal["selection_policy"] = sp.policy_body()
        _assert_proposal_safe(proposal)
        return _copy(proposal, "proposal")


@dataclass(frozen=True, slots=True)
class SelectionPolicy:
    """Versioned selection policy: hard constraints, ranking and fallback.

    Metric gates never auto-promote a candidate and never replace a baseline.
    Reviewed semantics, complete required directions and complete references are
    non-compensable platform gates and cannot be disabled here.
    """

    project_id: str = "default"
    policy_id: str = "selection-policy"
    revision: int = 1
    title: str = ""
    hard_constraints: object = None
    ranking: object = None
    fallback: dict | None = None
    sources: tuple = ()
    parent_digest: str | None = None
    origin: dict | None = None
    imported_from: dict | None = None
    field_sources: dict | None = None

    def __post_init__(self):
        _project_id(self.project_id)
        _identifier(self.policy_id, "policy_id")
        _int(self.revision, "revision", minimum=1)
        title = self.title.strip() if type(self.title) is str else ""
        require(len(title) <= 200, "title too long")
        object.__setattr__(self, "title", title or self.policy_id)
        hc = _normalize_hard_constraints(self.hard_constraints)
        _check_no_authority(list(hc), "hard_constraints", policy=True)
        object.__setattr__(self, "hard_constraints", hc)
        rk = _normalize_ranking(self.ranking)
        object.__setattr__(self, "ranking", rk)
        fb = _normalize_fallback(self.fallback)
        object.__setattr__(self, "fallback", fb)
        if self.parent_digest is not None:
            require(_is_hex64(self.parent_digest), "invalid parent_digest")
        object.__setattr__(self, "sources",
                          _normalize_sources(self.sources, method_id=self.policy_id, title=self.title))
        origin, imported, fs = _origin_fields(self.origin, self.imported_from,
                                             self.field_sources, "SelectionPolicy")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "imported_from", imported)
        object.__setattr__(self, "field_sources", fs)

    @property
    def id(self):
        return self.policy_id

    @property
    def identity(self):
        return self.digest

    def _identity_body(self):
        rk = {"mode": self.ranking["mode"],
              "criteria": (None if self.ranking["criteria"] is None
                           else [dict(c) for c in self.ranking["criteria"]])}
        return {
            "schema_version": POLICY_SCHEMA_VERSION, "kind": "selection_policy",
            "project_id": self.project_id, "id": self.policy_id, "revision": self.revision,
            "title": self.title, "hard_constraints": [dict(c) for c in self.hard_constraints],
            "ranking": rk, "fallback": dict(self.fallback),
            "sources": list(self.sources), "parent_digest": self.parent_digest,
            "origin": self.origin, "imported_from": self.imported_from,
            "field_sources": self.field_sources,
        }

    @property
    def digest(self):
        return digest(self._identity_body())

    @property
    def ref(self):
        return {"project_id": self.project_id, "kind": "selection_policy", "id": self.policy_id,
                "revision": self.revision, "digest": self.digest}

    def policy_body(self):
        rk = {"mode": self.ranking["mode"],
              "criteria": (None if self.ranking["criteria"] is None
                           else [dict(c) for c in self.ranking["criteria"]])}
        return {"policy_id": self.policy_id, "hard_constraints": [dict(c) for c in self.hard_constraints],
                "ranking": rk, "fallback": dict(self.fallback)}

    def to_dict(self):
        body = _copy(self._identity_body(), "SelectionPolicy")
        body.update({"policy_id": self.policy_id, "digest": self.digest, "ref": self.ref,
                     "auto_promote": False, "adoption": "NOT_DETERMINED",
                     "runnable": False, "training_authorized": False})
        return body

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "SelectionPolicy dict required")
        for k in ("runnable", "training_authorized", "auto_promote"):
            if k in value:
                require(value[k] is False, "SelectionPolicy cannot claim execution or auto-promotion")
        unknown = set(value) - set(_SP_FIELDS) - {
            "id", "policy_id", "kind", "schema_version", "digest", "ref", "auto_promote", "adoption",
            "runnable", "training_authorized"}
        require(not unknown, "unknown SelectionPolicy fields: " + ", ".join(sorted(unknown)))
        kw = {k: value[k] for k in _SP_FIELDS if k in value}
        if "policy_id" not in kw and "id" in value:
            kw["policy_id"] = value["id"]
        obj = cls(**kw)
        if value.get("digest") is not None:
            require(value["digest"] == obj.digest, "SelectionPolicy digest mismatch")
        return obj

    def derive(self, *, title=None, hard_constraints=None, ranking=None, fallback=None, sources=None):
        return SelectionPolicy(
            project_id=self.project_id, policy_id=self.policy_id, revision=self.revision + 1,
            title=self.title if title is None else title,
            hard_constraints=self.hard_constraints if hard_constraints is None else hard_constraints,
            ranking=self.ranking if ranking is None else ranking,
            fallback={**self.fallback, **(fallback or {})},
            sources=self.sources if sources is None else sources,
            parent_digest=self.digest, origin=self.origin, imported_from=self.imported_from,
            field_sources=self.field_sources,
        )

    def to_proposal(self):
        proposal = {
            "proposal_type": "selection_policy", "title": self.title,
            **self.policy_body(), "sources": [dict(s) for s in self.sources],
            "execution_policy": "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
        }
        _assert_proposal_safe(proposal)
        return _copy(proposal, "proposal")


def new_eval_method(project_id="default", method_id=None, revision=1, *, id=None, name=None,
                    title=None, role="DEV_SELECTION", metrics=None, references=None, decoding=None,
                    domains=None, directions=None, direction_contract=None, projection=None,
                    view_refs=None, admission=None, sources=None, parent_digest=None, origin=None,
                    imported_from=None, field_sources=None):
    """Convenience factory binding 03C projection/view/admission and direction contracts."""
    mid = _identifier(method_id or id or "default-eval", "method_id")
    refs = dict(references or {})
    directions_in = directions
    direction_contract_digest = None
    views_in = view_refs
    domains_in = domains
    if projection is not None:
        if isinstance(projection, ProjectionSpec):
            spec = projection
            require(role in spec.role_splits if spec.role_splits is not None else True,
                    "projection role_splits does not include evaluation role")
        else:
            spec = coerce_projection_spec(projection, role=role)
        if directions_in is None:
            directions_in = spec.directions
        else:
            require(set(_normalize_directions(directions_in)) == set(spec.directions),
                    "explicit directions differ from projection directions")
        if domains_in is None and spec.domain != "*":
            domains_in = (spec.domain,)
        if refs.get("projection_digest") is not None and spec.spec_digest is not None:
            require(refs["projection_digest"] == spec.spec_digest,
                    "references.projection_digest differs from projection")
        refs["projection_digest"] = spec.spec_digest
        vn = spec.view_name or {"DEV_SELECTION": "DEV_SELECTION_EVAL_ONLY",
                                "INDEPENDENT_EVAL": "INDEPENDENT_EVAL_ONLY",
                                "RETENTION": "RETENTION_ONLY"}[role]
        if refs.get("view_name") is not None:
            require(refs["view_name"] == vn, "references.view_name differs from projection")
        refs["view_name"] = vn
        direction_contract_digest = spec.contract_digest
    if direction_contract is not None:
        require(isinstance(direction_contract, DirectionSetContract), "DirectionSetContract required")
        if directions_in is None:
            directions_in = direction_contract.directions
        else:
            require(set(_normalize_directions(directions_in)) == set(direction_contract.directions),
                    "explicit directions differ from direction contract direction set")
        direction_contract_digest = direction_contract.contract_digest
    if admission is not None:
        adm = admission if isinstance(admission, Admission) else Admission.from_dict(admission)
        require(adm.role == role, "Admission role must match evaluation role")
        require(adm.admitted, "Admission must be verified/admitted before binding to protocol")
        refs["admission_digest"] = adm.digest
        refs["dataset_digest"] = adm.dataset_digest
    views = None
    if views_in is not None:
        if isinstance(views_in, ViewRef):
            views_in = [views_in]
        views = _normalize_views(views_in, project_id=project_id, role=role)
        if directions_in is None and views:
            directions_in = tuple(p["direction"] for p in views)
    return EvalMethod(
        project_id=project_id, method_id=mid, revision=revision,
        title=title if title is not None else (name or mid), role=role,
        metrics=metrics, references=refs, decoding=decoding, domains=domains_in,
        directions=directions_in, direction_contract_digest=direction_contract_digest,
        views=views, sources=tuple(sources or ()), parent_digest=parent_digest, origin=origin,
        imported_from=imported_from, field_sources=field_sources)


def new_selection_policy(project_id="default", policy_id=None, revision=1, *, title=None,
                         hard_constraints=None, ranking=None, fallback=None, sources=None,
                         parent_digest=None, origin=None, imported_from=None, field_sources=None,
                         **extra):
    if "auto_promote" in extra and extra.pop("auto_promote") is not False:
        raise FieldError("auto_promote", "automatic promotion from metrics is forbidden", None,
                         code="AUTO_PROMOTION_FORBIDDEN")
    if extra:
        raise FieldError(sorted(extra)[0], "unknown SelectionPolicy field", None,
                         code="UNKNOWN_POLICY_FIELD")
    return SelectionPolicy(
        project_id=project_id, policy_id=policy_id or "selection-policy", revision=revision,
        title=title or "", hard_constraints=hard_constraints, ranking=ranking, fallback=fallback,
        sources=tuple(sources or ()), parent_digest=parent_digest, origin=origin,
        imported_from=imported_from, field_sources=field_sources)


@dataclass(frozen=True, slots=True)
class ProtocolDigest:
    """Semantic evaluation protocol identity produced from EvalMethod + SelectionPolicy."""

    protocol_digest: str
    role: str
    specification: dict

    def __post_init__(self):
        require(_is_hex64(self.protocol_digest), "protocol_digest must be sha256 hex64")
        require(self.role in EVAL_ROLES, "invalid protocol role")
        require(type(self.specification) is dict, "protocol specification must be an object")
        spec = _copy(self.specification, "specification")
        require(spec.get("schema") == PROTOCOL_SCHEMA and spec.get("role") == self.role,
                "protocol specification schema/role mismatch")
        require(digest({"role": self.role, "specification": spec}) == self.protocol_digest,
                "protocol_digest does not match specification")
        object.__setattr__(self, "specification", spec)

    @property
    def digest(self):
        return self.protocol_digest

    @property
    def identity(self):
        return self.protocol_digest

    @property
    def evaluation_protocol(self):
        return EvaluationProtocol(self.protocol_digest, self.role)

    @property
    def protocol(self):
        return self.evaluation_protocol

    @property
    def controls(self):
        return _copy(self.specification["decoding"], "decoding")

    @property
    def controls_digest(self):
        return digest(self.specification["decoding"])

    @property
    def metrics(self):
        return [dict(m) for m in self.specification["metrics"]]

    @property
    def metric_directions(self):
        return {m["name"]: m["direction"] for m in self.specification["metrics"]}

    @property
    def references(self):
        return _copy(self.specification["references"], "references")

    @property
    def decoding(self):
        return self.controls

    @property
    def domains(self):
        return tuple(self.specification["domains"])

    @property
    def directions(self):
        return tuple(self.specification["directions"])

    @property
    def direction_contract_digest(self):
        return self.specification["direction_contract_digest"]

    @property
    def hard_constraints(self):
        return [dict(c) for c in self.specification["hard_constraints"]]

    @property
    def ranking(self):
        return _copy(self.specification["ranking"], "ranking")

    @property
    def fallback(self):
        return dict(self.specification["fallback"])

    def to_dict(self):
        return {"protocol_digest": self.protocol_digest, "role": self.role,
                "specification": _copy(self.specification, "specification")}

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "ProtocolDigest dict required")
        require(set(value) <= {"protocol_digest", "digest", "role", "specification"},
                "unknown ProtocolDigest fields")
        dg = value.get("protocol_digest", value.get("digest"))
        if "protocol_digest" in value and "digest" in value:
            require(value["protocol_digest"] == value["digest"], "conflicting protocol digests")
        return cls(dg, value.get("role"), value.get("specification"))

    def __str__(self):
        return self.protocol_digest

    def __hash__(self):
        return hash(self.protocol_digest)


def _coerce_method(value, *, project_id=None):
    if isinstance(value, EvalMethod):
        em = value
    elif type(value) is dict:
        if "proposal" in value or "draft" in value:
            em = eval_method_from_draft(value, project_id=project_id)
        elif "digest" in value and ("kind" in value or "field_sources" in value or "ref" in value):
            em = EvalMethod.from_dict(value)
        else:
            kw = dict(value)
            if "name" in kw and "method_id" not in kw and "id" not in kw:
                kw["method_id"] = kw.pop("name")
            elif "name" in kw:
                kw.pop("name")
            if "view_refs" in kw and "views" not in kw:
                kw["views"] = kw.pop("view_refs")
            if "id" in kw and "method_id" not in kw:
                kw["method_id"] = kw.pop("id")
            unknown = set(kw) - set(_EM_FIELDS)
            if unknown:
                raise FieldError(sorted(unknown)[0], "unknown EvalMethod field", None,
                                 code="UNKNOWN_EVAL_METHOD_FIELD")
            em = EvalMethod(**kw)
    else:
        raise ContractError("eval_method must be EvalMethod, dict or evaluation Chat draft")
    if project_id is not None:
        _project_id(project_id)
        require(em.project_id == project_id, "cross-project EvalMethod access")
    return em


def _coerce_policy(value, *, project_id=None):
    if isinstance(value, SelectionPolicy):
        sp = value
    elif type(value) is dict:
        if "proposal" in value or "draft" in value:
            sp = selection_policy_from_draft(value, project_id=project_id)
        elif "digest" in value and ("kind" in value or "field_sources" in value or "ref" in value):
            sp = SelectionPolicy.from_dict(value)
        else:
            kw = dict(value)
            if kw.get("title") is None:
                kw.pop("title", None)
            if "id" in kw and "policy_id" not in kw:
                kw["policy_id"] = kw.pop("id")
            unknown = set(kw) - set(_SP_FIELDS)
            if unknown:
                # Explicit auto-promotion flags always fail closed with a specific code.
                if unknown & _FORBIDDEN_POLICY_KEYS:
                    raise FieldError(sorted(unknown & _FORBIDDEN_POLICY_KEYS)[0],
                                     "automatic promotion is forbidden", None,
                                     code="AUTO_PROMOTION_FORBIDDEN")
                raise FieldError(sorted(unknown)[0], "unknown SelectionPolicy field", None,
                                 code="UNKNOWN_POLICY_FIELD")
            sp = SelectionPolicy(**kw)
    else:
        raise ContractError("selection_policy must be SelectionPolicy or dict")
    if project_id is not None:
        _project_id(project_id)
        require(sp.project_id == project_id, "cross-project SelectionPolicy access")
    return sp


def compile_protocol(eval_method, selection_policy=None, *, project_id=None):
    """Compile ``EvalMethod + SelectionPolicy`` into a tamper-verifying ``ProtocolDigest``."""
    em = _coerce_method(eval_method, project_id=project_id)
    sp = (_coerce_policy(selection_policy, project_id=em.project_id) if selection_policy is not None
          else SelectionPolicy(project_id=em.project_id))
    if em.project_id != sp.project_id:
        raise FieldError("selection_policy.project_id",
                         "EvalMethod and SelectionPolicy must belong to the same project; "
                         "cross-project reuse requires explicit import", None,
                         code="CROSS_PROJECT_PROTOCOL")

    mdirs = em.metric_directions
    metric_by_name = {m["name"]: m for m in em.metrics}
    declared_names = set(mdirs)
    for c in sp.hard_constraints:
        if c["metric"] not in METRIC_CATALOG and c["metric"] not in declared_names:
            raise FieldError("hard_constraints.metric", "custom metric not declared in EvalMethod.metrics: "
                             + c["metric"], None, code="UNDECLARED_METRIC")
        if c["mode"] == "DELTA" and (mdirs.get(c["metric"]) is None
                                    and METRIC_CATALOG.get(c["metric"], {}).get("direction") is None):
            raise FieldError("hard_constraints.metric", "metric direction missing for DELTA constraint",
                             None, code="METRIC_DIRECTION_MISSING")
    if sp.ranking["criteria"] is not None:
        for c in sp.ranking["criteria"]:
            if c["metric"] not in METRIC_CATALOG and c["metric"] not in declared_names:
                raise FieldError("ranking.criteria.metric", "custom metric not declared in "
                                 "EvalMethod.metrics: " + c["metric"], None, code="UNDECLARED_METRIC")

    # Union in known metrics referenced by policy so every policy-gated metric is pinned.
    needed = {c["metric"] for c in sp.hard_constraints}
    if sp.ranking["criteria"] is not None:
        needed.update(c["metric"] for c in sp.ranking["criteria"])
    merged_metrics = {m["name"]: dict(m) for m in em.metrics}
    for name in sorted(needed):
        if name not in merged_metrics and name in METRIC_CATALOG:
            merged_metrics[name] = _normalize_one_metric(name)
    mdirs = {m["name"]: m["direction"] for m in merged_metrics.values()}

    if sp.ranking["criteria"] is None:
        default_name = ("chrfpp" if "chrfpp" in mdirs and mdirs["chrfpp"] is not None
                        else next((m["name"] for m in sorted(merged_metrics.values(), key=lambda x: x["name"])
                                   if m["direction"] is not None), None))
        if default_name is None:
            raise FieldError("ranking.criteria", "no metric with known direction for default ranking",
                             None, code="METRIC_DIRECTION_MISSING")
        resolved_criteria = [{"metric": default_name, "direction": mdirs[default_name], "min_delta": 0.0}]
    else:
        resolved_criteria = []
        for c in sp.ranking["criteria"]:
            d = c["direction"] or mdirs.get(c["metric"])
            if d is None:
                raise FieldError("ranking.criteria.direction", "metric direction missing for ranking",
                                 None, code="METRIC_DIRECTION_MISSING")
            resolved_criteria.append({"metric": c["metric"], "direction": d,
                                      "min_delta": float(c["min_delta"])})

    body = em.semantic_body()
    body.update({
        "metrics": [dict(merged_metrics[k]) for k in sorted(merged_metrics)],
        "hard_constraints": [dict(c) for c in sp.hard_constraints],
        "ranking": {"mode": "LEXICOGRAPHIC", "criteria": resolved_criteria},
        "fallback": dict(sp.fallback),
        "semantic_policy": {k: (False if k == "allow_direction_regression" else True)
                            for k in _NON_COMPENSABLE_FIELDS},
        "adoption_policy": "HUMAN_DECISION_ONLY",
    })
    body = _copy(body, "protocol specification")
    ep = protocol_for(em.role, body)
    return ProtocolDigest(ep.protocol_digest, em.role, body)


def protocol_digest(eval_method, selection_policy=None, *, project_id=None):
    """Return the hex64 protocol digest for ``EvalMethod + SelectionPolicy``."""
    return compile_protocol(eval_method, selection_policy, project_id=project_id).protocol_digest


def evaluation_protocol(eval_method, selection_policy=None, *, project_id=None):
    """Return an ``EvaluationProtocol`` usable directly in ``directional.score``."""
    return compile_protocol(eval_method, selection_policy, project_id=project_id).evaluation_protocol


def import_eval_method(project_id, method, *, method_id=None):
    """Explicit cross-project import -> new project-scoped reference (revision 1)."""
    _project_id(project_id)
    src = method if isinstance(method, EvalMethod) else EvalMethod.from_dict(method)
    mid = method_id or src.method_id
    _identifier(mid, "method_id")
    imp_source = {"kind": "manual", "locator": "import:eval_method:" + src.method_id,
                  "title": "Imported EvalMethod " + src.method_id,
                  "notes": "跨项目显式导入，原引用 " + src.project_id + ":" + src.digest}
    imp_refs = {**src.references, "view_digest": None}
    return EvalMethod(
        project_id=project_id, method_id=mid, revision=1, title=src.title, role=src.role,
        metrics=src.metrics, references=imp_refs, decoding=src.decoding,
        domains=src.domains, directions=src.directions,
        direction_contract_digest=src.direction_contract_digest, views=(), sources=(*src.sources, imp_source),
        origin=None, imported_from=src.ref, field_sources=src.field_sources)


def import_selection_policy(project_id, policy, *, policy_id=None):
    _project_id(project_id)
    src = policy if isinstance(policy, SelectionPolicy) else SelectionPolicy.from_dict(policy)
    pid = policy_id or src.policy_id
    _identifier(pid, "policy_id")
    imp_source = {"kind": "manual", "locator": "import:selection_policy:" + src.policy_id,
                  "title": "Imported SelectionPolicy " + src.policy_id,
                  "notes": "跨项目显式导入，原引用 " + src.project_id + ":" + src.digest}
    return SelectionPolicy(
        project_id=project_id, policy_id=pid, revision=1, title=src.title,
        hard_constraints=src.hard_constraints, ranking=src.ranking, fallback=src.fallback,
        sources=(*src.sources, imp_source), origin=None, imported_from=src.ref,
        field_sources=src.field_sources)


# ---------------------------------------------------------------------------
# Metric extraction and policy evaluation (never zero-fill, never auto-promote).
# ---------------------------------------------------------------------------

def _finite_or_none(value):
    return float(value) if _is_num(value) else None


def metric_value(summary, name):
    """Extract a metric value from a direction/domain summary; missing -> ``None``.

    Never substitutes 0 for missing/unmeasured values (COMET, severe_rate before
    adjudication, latency observed on a subset of rows).
    """
    if type(summary) is not dict:
        return None
    mv = summary.get("metric_values")
    if type(mv) is dict and name in mv:
        return _finite_or_none(mv[name])
    key_map = {
        "chrfpp": "strict_chrfpp", "chrfpp_raw": "raw_chrfpp",
        "chrfpp_sentence_mean": "strict_chrfpp_sentence_mean", "chrf": "strict_chrf",
        "comet": "comet", "bleu": "bleu", "severe_rate": "severe_rate",
        "disputed_rate": "disputed_rate", "completion_rate": "completion_rate",
        "length_cap_rate": "length_cap_rate",
    }
    if name in key_map:
        return _finite_or_none(summary.get(key_map[name]))
    n = summary.get("n")
    res = summary.get("resources") if type(summary.get("resources")) is dict else {}
    if name == "latency_ms_mean":
        tot, cnt = res.get("latency_ms_total"), res.get("latency_n")
        if type(cnt) is int and type(n) is int and cnt == n and cnt > 0 and _is_num(tot):
            return float(tot) / cnt
        return None
    if name == "generated_tokens_mean":
        tot, cnt = res.get("generated_tokens"), res.get("tokens_n")
        if type(cnt) is int and type(n) is int and cnt == n and cnt > 0 and _is_num(tot):
            return float(tot) / cnt
        return None
    if name == "peak_vram_bytes":
        peak, cnt = res.get("peak_vram_bytes"), res.get("peak_n")
        if type(cnt) is int and type(n) is int and cnt == n and cnt > 0 and _is_num(peak):
            return float(peak)
        return None
    if name.startswith("domain_flag_rate:"):
        rule = name.split(":", 1)[1]
        flags = summary.get("domain_flags")
        if type(flags) is dict and rule in flags and type(n) is int and n > 0 and _is_num(flags[rule]):
            return float(flags[rule]) / n
        return None
    return _finite_or_none(summary.get(name))


def _apply_op(op, lhs, rhs):
    if op == ">=":
        return lhs >= rhs
    if op == "<=":
        return lhs <= rhs
    if op == ">":
        return lhs > rhs
    if op == "<":
        return lhs < rhs
    if op == "==":
        return abs(lhs - rhs) <= 1e-9
    raise ContractError("unsupported constraint operator")


def _summary_semantic_status(summary):
    if type(summary) is not dict:
        return "PENDING_REVIEW"
    s = summary.get("semantic_status")
    return s if s in ("REVIEWED", "PENDING_REVIEW", "DEGRADED") else "PENDING_REVIEW"


def evaluate_hard_constraints(constraints, cand_dirs, base_dirs, cand_doms, base_doms,
                              required_directions, required_domains, metric_directions):
    """Evaluate policy hard constraints per direction or per (direction, domain).

    Returns structured results where ``baseline``/``candidate`` are floats or None
    (never 0 for missing values) and ``passed`` is True, False, or None (unobserved /
    mismatched denominator). Overall ``passed`` is True only when every result is
    explicitly True.
    """
    constraints = list(constraints or ())
    dirs = list(required_directions)
    if required_domains == ("*",):
        doms = sorted({d for dd in list(cand_doms.values()) + list(base_doms.values())
                       if type(dd) is dict for d in dd if d != "UNSPECIFIED"})
        doms = doms or sorted({d for dd in list(cand_doms.values()) + list(base_doms.values())
                               if type(dd) is dict for d in dd})
    else:
        doms = list(required_domains)

    results = []
    for c in constraints:
        m = c["metric"]
        mdir = metric_directions.get(m) or METRIC_CATALOG.get(m, {}).get("direction")
        cells = []
        if c["scope"] == "direction":
            for d in dirs:
                cells.append((d, cand_dirs.get(d), base_dirs.get(d), True))
        else:
            for d in dirs:
                if not doms:
                    cells.append((f"{d}|UNSPECIFIED_DOMAIN_SET", None, None, False))
                for dom in doms:
                    cd_map = (cand_doms or {}).get(d) if type(cand_doms.get(d)) is dict else {}
                    bd_map = (base_doms or {}).get(d) if type(base_doms.get(d)) is dict else {}
                    cs, bs = cd_map.get(dom), bd_map.get(dom)
                    same_den = (type(cs) is dict and type(bs) is dict
                                and type(cs.get("n")) is int and cs.get("n") == bs.get("n")
                                and cs.get("row_ids_digest") == bs.get("row_ids_digest"))
                    cells.append((f"{d}|{dom}", cs, bs, bool(same_den)))

        for scope_key, cs, bs, denom_ok in cells:
            cv = metric_value(cs, m) if denom_ok else None
            bv = metric_value(bs, m) if (denom_ok and c["mode"] == "DELTA") else (
                metric_value(bs, m) if denom_ok else None)
            imp = None
            reason = None
            if cv is None or (c["mode"] == "DELTA" and bv is None):
                passed = None
                if not denom_ok:
                    reason = "DOMAIN_DENOMINATOR_OR_BREAKDOWN_MISMATCH"
                else:
                    reason = "MISSING_METRIC:" + m
            elif c["mode"] == "ABSOLUTE":
                passed = bool(_apply_op(c["op"], cv, c["value"]))
                if not passed:
                    reason = "HARD_CONSTRAINT_FAILED:" + c["name"]
            else:
                sign = 1.0 if mdir == "higher" else (-1.0 if mdir == "lower" else None)
                if sign is None:
                    passed, reason = None, "METRIC_DIRECTION_MISSING:" + m
                else:
                    imp = (cv - bv) * sign
                    passed = bool(imp >= c["value"] - 1e-9)
                    if not passed:
                        reason = "HARD_CONSTRAINT_DELTA_FAILED:" + c["name"]
            results.append({
                "name": c["name"], "metric": m, "mode": c["mode"], "op": c["op"],
                "value": c["value"], "scope": c["scope"], "scope_key": scope_key,
                "baseline": bv, "candidate": cv, "improvement": imp,
                "passed": passed, "reason": reason,
            })
    reasons = sorted({r["reason"] for r in results if r["passed"] is not True and r["reason"]})
    return {
        "passed": all(r["passed"] is True for r in results),
        "results": results, "reasons": reasons,
        "unobserved": any(r["passed"] is None for r in results),
        "failed": any(r["passed"] is False for r in results),
    }


def _report_of(score_record):
    if hasattr(score_record, "report") and type(score_record.report) is dict:
        return score_record.report
    if type(score_record) is dict and "directions" in score_record:
        return score_record
    raise ContractError("expected Scored record or report dict")


def _validate_extra_metrics(extra_metrics, pd):
    extra = extra_metrics or {}
    require(type(extra) is dict, "extra_metrics must be a dict")
    mnames = {m["name"] for m in pd.metrics}
    native = set(_NATIVE_MEASURED_METRICS)
    for d_key, mapping in extra.items():
        require(d_key in pd.directions, "extra_metrics direction outside protocol directions")
        require(type(mapping) is dict, "extra_metrics direction value must be dict")
        for mk, mv in mapping.items():
            require(mk in mnames, "extra_metrics metric not declared in protocol: " + str(mk))
            require(mk not in native, "extra_metrics cannot override native measured metric: " + mk)
            require(mv is None or _is_num(mv), "extra_metrics values must be finite numbers or None")
    return extra


def _arm_summaries(score_record, pd, extra_metrics=None):
    """Return (direction summaries, domain summaries, extra_digest) with merged metrics."""
    report = _report_of(score_record)
    extra = _validate_extra_metrics(extra_metrics, pd)
    mnames = [m["name"] for m in pd.metrics]
    report_dirs = report.get("directions") if type(report.get("directions")) is dict else {}
    report_doms = report.get("domain_metrics") if type(report.get("domain_metrics")) is dict else {}

    dir_summaries = {}
    for d, sd in report_dirs.items():
        if type(sd) is not dict:
            continue
        mv = dict(sd.get("metric_values")) if type(sd.get("metric_values")) is dict else {}
        for m in mnames:
            if m not in mv:
                mv[m] = metric_value(sd, m)
        for mk, val in extra.get(d, {}).items():
            mv[mk] = _finite_or_none(val)
        dir_summaries[d] = {**sd, "metric_values": mv}

    dom_summaries = {}
    for d, dmap in report_doms.items():
        if type(dmap) is not dict:
            continue
        dom_summaries[d] = {}
        for dom, dd in dmap.items():
            if type(dd) is not dict:
                continue
            mv = dict(dd.get("metric_values")) if type(dd.get("metric_values")) is dict else {}
            for m in mnames:
                if m not in mv:
                    mv[m] = metric_value(dd, m)
            dom_summaries[d][dom] = {**dd, "metric_values": mv}
    return dir_summaries, dom_summaries, digest(extra)


def _scorecard_view(report, pd, dir_summaries, dom_summaries, extra, extra_digest):
    mnames = [m["name"] for m in pd.metrics]
    dirs_out, doms_out = {}, {}
    for d in pd.directions:
        sd = dir_summaries.get(d)
        present = type(sd) is dict
        metrics = {m: (metric_value(sd, m) if present else None) for m in mnames}
        dirs_out[d] = {
            "present": present, "n": (sd.get("n") if present and type(sd.get("n")) is int else None),
            "metrics": metrics, "missing_metrics": sorted(k for k, v in metrics.items() if v is None),
            "semantic_status": _summary_semantic_status(sd),
            "reference_complete": reference_complete(sd) if present else False,
            "reference_count": (sd.get("reference_count") if present and type(sd.get("reference_count")) is int else None),
            "missing_reference_count": (sd.get("missing_reference_count")
                                        if present and type(sd.get("missing_reference_count")) is int else None),
        }
        dmap = dom_summaries.get(d) or {}
        doms_out[d] = {}
        for dom in sorted(set(dmap) | (set(pd.domains) - {"*"})):
            dd = dmap.get(dom)
            dpresent = type(dd) is dict
            dmetrics = {m: (metric_value(dd, m) if dpresent else None) for m in mnames}
            doms_out[d][dom] = {
                "present": dpresent,
                "n": (dd.get("n") if dpresent and type(dd.get("n")) is int else None),
                "metrics": dmetrics,
                "missing_metrics": sorted(k for k, v in dmetrics.items() if v is None),
                "semantic_status": _summary_semantic_status(dd),
            }
    body = {
        "scope": "PROTOCOL_SCORECARD", "model_digest": report.get("model_digest"),
        "namespace": report.get("namespace"), "role": report.get("role"),
        "protocol_digest": report.get("protocol_digest"),
        "manifest_digest": report.get("manifest_digest"),
        "controls_digest": report.get("controls_digest"),
        "direction_contract_digest": report.get("direction_contract_digest"),
        "metrics": mnames, "directions": dirs_out, "domain_metrics": doms_out,
        "external_metrics_digest": extra_digest,
        "external_metrics_provenance": "DECLARED_NOT_AUTHENTICATED" if extra else "NONE",
        "includes_reference_text": False, "includes_output_text": False,
        "adoption": "NOT_DETERMINED",
    }
    return {**body, "scorecard_digest": digest(body)}


def scorecard_for(score_record, protocol, *, extra_metrics=None):
    """Project one Scored (or report dict) onto fixed protocol metrics (aggregate only).

    Missing declared metrics stay ``None`` and are listed in ``missing_metrics``.
    ``extra_metrics`` (e.g. local COMET from an external runner) may only supply
    non-native declared metrics and is labeled DECLARED_NOT_AUTHENTICATED.
    """
    pd = protocol if isinstance(protocol, ProtocolDigest) else None
    if pd is None:
        raise ContractError("scorecard_for requires a ProtocolDigest")
    report = _report_of(score_record)
    dir_summaries, dom_summaries, extra_digest = _arm_summaries(score_record, pd, extra_metrics)
    extra = _validate_extra_metrics(extra_metrics, pd)
    return _scorecard_view(report, pd, dir_summaries, dom_summaries, extra, extra_digest)


def resolve_batch_size(protocol, *, batch_anomaly=False):
    """Return declared batch size or pinned fallback batch 1 on batch anomaly (08A hook)."""
    pd = protocol if isinstance(protocol, ProtocolDigest) else None
    if pd is None:
        raise ContractError("resolve_batch_size requires a ProtocolDigest")
    require(type(batch_anomaly) is bool, "batch_anomaly must be bool")
    fb = pd.fallback
    return {
        "batch_size": (fb["batch_size_fallback"] if batch_anomaly else pd.decoding["batch_size"]),
        "configured_batch_size": pd.decoding["batch_size"],
        "fallback_applied": batch_anomaly,
        "reason": "BATCH_ANOMALY_FALLBACK_TO_1" if batch_anomaly else None,
        "protocol_digest": pd.protocol_digest,
    }


def human_adoption_decision(comparison, *, choice, actor, confirmed, actor_kind="HUMAN", note=None):
    """Create a separate human adoption receipt; never mutates metrics comparison.

    ``choice='ADOPT_CANDIDATE'`` additionally requires that the fixed-protocol
    comparison actually passed all gates (so incomparable or unreviewed semantics
    can never be promoted under a human label). The receipt records a decision only:
    ``applied=False`` and ``model_replaced=False`` — model swap/deploy is a separate
    authorized workflow step.
    """
    require(type(comparison) is dict and comparison.get("scope") == "FIXED_PROTOCOL_COMPARISON",
            "FIXED_PROTOCOL_COMPARISON record required")
    cdg = comparison.get("comparison_digest")
    require(_is_hex64(cdg) and digest({k: v for k, v in comparison.items()
                                       if k != "comparison_digest"}) == cdg,
            "comparison integrity digest mismatch")
    if choice not in ("ADOPT_CANDIDATE", "KEEP_BASELINE", "REJECT_CANDIDATE"):
        raise FieldError("choice", "invalid human adoption choice", None, code="INVALID_ADOPTION_CHOICE",
                         allowed=["ADOPT_CANDIDATE", "KEEP_BASELINE", "REJECT_CANDIDATE"])
    require(confirmed is True, "explicit human confirmation (confirmed=True) required")
    require(actor_kind == "HUMAN", "human adoption requires actor_kind='HUMAN'")
    require(type(actor) is str and 0 < len(actor.strip()) <= 128
            and actor.strip().lower() not in {"auto", "system", "automatic", "llm", "agent"},
            "explicit human actor identity required")
    actor_clean = actor.strip()
    if choice == "ADOPT_CANDIDATE":
        require(comparison.get("gate", {}).get("passed") is True
                and comparison.get("outcome") == "IMPROVED",
                "candidate cannot be adopted from an unreviewed, incomplete or non-passing comparison")
        target = comparison["candidate_model_digest"]
    else:
        target = comparison["baseline_model_digest"]
    if note is not None:
        require(type(note) is str and len(note) <= 1000, "note must be string <= 1000 chars")
    body = {
        "schema": "xmodel.r6.human-adoption-decision.v1", "kind": "HUMAN_ADOPTION_DECISION",
        "choice": choice, "actor": actor_clean, "actor_kind": "HUMAN", "confirmed": True,
        "comparison_digest": cdg, "protocol_digest": comparison["protocol_digest"],
        "role": comparison["role"], "namespace": comparison["namespace"],
        "baseline_model_digest": comparison["baseline_model_digest"],
        "candidate_model_digest": comparison["candidate_model_digest"],
        "target_model_digest": target, "metric_decision": comparison["decision"],
        "note": note, "separate_from_metrics": True, "applied": False,
        "model_replaced": False, "deployment_authorized": False, "training_authorized": False,
    }
    return {**body, "adoption_receipt_digest": digest(body)}


def _mandatory_gates(audit, pd, cand_dirs, base_dirs, cand_doms, base_doms):
    """Non-compensable platform gates shared by pair decision and candidate ranking."""
    required = list(pd.directions)
    reasons = []
    dir_cov = bool(required) and all(
        type(cand_dirs.get(d)) is dict and type(base_dirs.get(d)) is dict
        and type(cand_dirs[d].get("n")) is int and cand_dirs[d]["n"] > 0
        and cand_dirs[d]["n"] == base_dirs[d].get("n") for d in required)
    min_ref = pd.references.get("min_reference_count")
    if not dir_cov:
        reasons.append("MISSING_REQUIRED_DIRECTION")

    ref_ok = bool(audit.get("reference_complete"))
    if not ref_ok:
        reasons.append("MISSING_REFERENCE")
    if min_ref is not None:
        for d in required:
            for side in (cand_dirs.get(d), base_dirs.get(d)):
                n = side.get("n") if type(side) is dict else None
                if type(n) is not int or n < min_ref:
                    ref_ok = False
                    reasons.append("REFERENCE_COUNT_BELOW_MIN")

    if pd.domains == ("*",):
        dom_cov = True
    else:
        dom_cov = True
        for d in required:
            cd_map = cand_doms.get(d) or {}
            bd_map = base_doms.get(d) or {}
            for dom in pd.domains:
                cs, bs = cd_map.get(dom), bd_map.get(dom)
                ok = (type(cs) is dict and type(bs) is dict
                      and type(cs.get("n")) is int and cs["n"] > 0 and cs["n"] == bs.get("n")
                      and cs.get("row_ids_digest") == bs.get("row_ids_digest"))
                if not ok:
                    dom_cov = False
        if not dom_cov:
            reasons.append("MISSING_REQUIRED_DOMAIN")

    sem_ok = True
    degraded = False
    for d in required:
        csem = _summary_semantic_status(cand_dirs.get(d))
        bsem = _summary_semantic_status(base_dirs.get(d))
        if csem == "DEGRADED" or bsem == "DEGRADED":
            degraded = True
            sem_ok = False
            if "SEMANTIC_DEGRADED" not in reasons:
                reasons.append("SEMANTIC_DEGRADED")
        elif csem != SEMANTIC_REVIEWED or bsem != SEMANTIC_REVIEWED:
            sem_ok = False
            if "SEMANTIC_PENDING_REVIEW" not in reasons:
                reasons.append("SEMANTIC_PENDING_REVIEW")
    if dom_cov:
        for d in required:
            for dom in (pd.domains if pd.domains != ("*",) else (cand_doms.get(d) or {})):
                cd_map = cand_doms.get(d) or {}
                bd_map = base_doms.get(d) or {}
                if dom in cd_map and dom in bd_map:
                    if (_summary_semantic_status(cd_map[dom]) != SEMANTIC_REVIEWED
                            or _summary_semantic_status(bd_map[dom]) != SEMANTIC_REVIEWED):
                        sem_ok = False
                        if "SEMANTIC_PENDING_REVIEW" not in reasons:
                            reasons.append("SEMANTIC_PENDING_REVIEW")

    gates = {
        "arms_matched": bool(audit.get("arms_matched")),
        "direction_coverage_complete": bool(dir_cov),
        "domain_coverage_complete": bool(dom_cov),
        "reference_complete": bool(ref_ok),
        "semantic_review_complete": bool(sem_ok),
        "semantic_degraded": bool(degraded),
        "passed": bool(audit.get("arms_matched") and dir_cov and dom_cov and ref_ok and sem_ok),
        "reasons": sorted(set(reasons)),
    }
    return gates


def decide_pair_from_summaries(pd, audit, cand_dirs, base_dirs, cand_doms, base_doms):
    """Pure fixed-protocol pair gate/outcome/decision computation (no side effects)."""
    gates = _mandatory_gates(audit, pd, cand_dirs, base_dirs, cand_doms, base_doms)
    hard = evaluate_hard_constraints(
        pd.hard_constraints, cand_dirs, base_dirs, cand_doms, base_doms,
        list(pd.directions), pd.domains, pd.metric_directions)
    gate_passed = bool(gates["passed"] and hard["passed"])
    gate_reasons = sorted(set(gates["reasons"]) | set(hard["reasons"]) | set(audit["reasons"]))

    fb = pd.fallback
    criteria = pd.ranking["criteria"]
    outcome_reasons = []
    decided_by = None
    ranking_trace = []

    if not gates["arms_matched"]:
        outcome = "INCOMPARABLE"
        decision = fb["on_incomparable"]
    elif not gates["direction_coverage_complete"]:
        outcome = "MISSING_DIRECTION"
        decision = "RETAIN_BASELINE"
    elif not gates["domain_coverage_complete"]:
        outcome = "MISSING_DOMAIN"
        decision = "RETAIN_BASELINE"
    elif not gates["reference_complete"]:
        outcome = "MISSING_REFERENCE"
        decision = fb["on_missing_metric"]
    elif gates["semantic_degraded"]:
        outcome = "HARD_CONSTRAINT_FAILED"
        decision = "RETAIN_BASELINE"
    elif not gates["semantic_review_complete"]:
        outcome = "PENDING_REVIEW"
        decision = "RETAIN_BASELINE"
    elif hard["unobserved"]:
        outcome = "MISSING_METRIC"
        decision = fb["on_missing_metric"]
    elif hard["failed"]:
        outcome = "HARD_CONSTRAINT_FAILED"
        decision = "RETAIN_BASELINE"
    else:
        dirs = list(pd.directions)
        tol = 1e-9
        outcome = "NO_GAIN"
        decision = "RETAIN_BASELINE"
        for crit in criteria:
            m, cdir, md = crit["metric"], crit["direction"], crit["min_delta"]
            cv = {d: metric_value(cand_dirs.get(d), m) for d in dirs}
            bv = {d: metric_value(base_dirs.get(d), m) for d in dirs}
            missing_dirs = sorted(d for d in dirs if cv[d] is None or bv[d] is None)
            ranking_trace.append({"metric": m, "direction": cdir, "missing_directions": missing_dirs})
            if missing_dirs:
                outcome = "MISSING_METRIC"
                decision = fb["on_missing_metric"]
                outcome_reasons.append("MISSING_METRIC:" + m)
                break
            gains = {}
            for d in dirs:
                sign = 1.0 if cdir == "higher" else -1.0
                gains[d] = (cv[d] - bv[d]) * sign
            ranking_trace[-1]["improvement_by_direction"] = {d: float(gains[d]) for d in dirs}
            meets = {d: (gains[d] > tol and gains[d] >= md - tol) for d in dirs}
            regressed = {d: (gains[d] < -tol) for d in dirs}
            all_meet = all(meets.values())
            any_reg = any(regressed.values())
            any_meet = any(meets.values())
            all_flat = all(abs(gains[d]) <= tol for d in dirs)
            if all_meet:
                outcome = "IMPROVED"
                decision = "RECOMMEND_CANDIDATE"
                decided_by = m
                break
            if any_reg and any_meet:
                outcome = "PARTIAL_IMPROVEMENT"
                outcome_reasons.append("DIRECTION_MIXED_OUTCOME:" + m)
                decision = "RETAIN_BASELINE"
                break
            if any_reg:
                outcome = "REGRESSED"
                outcome_reasons.append("METRIC_REGRESSION:" + m)
                decision = "RETAIN_BASELINE"
                break
            if not all_flat:
                # Some directions improved, none regressed, but not uniform gain.
                outcome = "PARTIAL_IMPROVEMENT"
                outcome_reasons.append("PARTIAL_GAIN:" + m)
                decision = "RETAIN_BASELINE"
                break
            # Uniform tie on this criterion: fall through to declared tie-breaker.
        if outcome == "NO_GAIN":
            outcome_reasons.append("NO_SCORE_MARGIN")

    body = {
        "outcome": outcome, "decision": decision,
        "decided_by": decided_by, "gate_passed": gate_passed,
        "gates": gates, "hard_constraints": hard,
        "ranking": {"mode": pd.ranking["mode"], "criteria": criteria, "trace": ranking_trace},
        "reasons": sorted(set(gate_reasons + outcome_reasons + list(audit["reasons"]))),
    }
    return body


def rank_candidates(candidates, protocol, baseline, *, candidate_extra=None, baseline_extra=None):
    """Gate-first candidate ranking with Pareto frontier and deterministic tie-break.

    Candidates failing comparability, direction/reference completeness, reviewed
    semantics, hard constraints or observed ranking metrics are listed separately in
    ``ineligible`` with reasons — never ranked using fabricated zeros.
    """
    pd = protocol if isinstance(protocol, ProtocolDigest) else None
    require(pd is not None, "rank_candidates requires a ProtocolDigest")
    require(isinstance(baseline, object) and baseline is not None, "baseline score required")
    b_dirs, b_doms, _ = _arm_summaries(baseline, pd, baseline_extra)
    b_model = _report_of(baseline).get("model_digest")

    if type(candidates) is dict:
        items = list(candidates.values())
    elif type(candidates) in (list, tuple):
        items = list(candidates)
    else:
        raise ContractError("candidates must be a list or mapping of score records")
    from .directional import protocol_comparability

    seen_models = set()
    entries, eligible_internal = [], []
    criteria = pd.ranking["criteria"]
    mnames = [m["name"] for m in pd.metrics]
    for item in items:
        rep = _report_of(item)
        mdl = rep.get("model_digest")
        require(_is_hex64(mdl), "candidate score must carry model_digest")
        require(mdl not in seen_models, "duplicate candidate model_digest")
        seen_models.add(mdl)
        extra = (candidate_extra or {}).get(mdl) if type(candidate_extra or {}) is dict else None
        c_dirs, c_doms, _ = _arm_summaries(item, pd, extra)
        audit = protocol_comparability(item, baseline, expected_directions=list(pd.directions), protocol=pd)
        decision_info = decide_pair_from_summaries(pd, audit, c_dirs, b_dirs, c_doms, b_doms)
        missing_rank = sorted({
            crit["metric"] for crit in criteria
            if any(metric_value(c_dirs.get(d), crit["metric"]) is None for d in pd.directions)
        })
        reasons = list(decision_info["reasons"])
        for rm in missing_rank:
            reasons.append("MISSING_RANKING_METRIC:" + rm)
        eligible = decision_info["decision"] == "RECOMMEND_CANDIDATE" and not missing_rank
        dir_metrics = {
            d: {m: metric_value(c_dirs.get(d), m) for m in mnames} for d in pd.directions
        }
        entries.append({
            "model_digest": mdl, "eligible": eligible, "outcome": decision_info["outcome"],
            "reasons": sorted(set(reasons)), "direction_metrics": dir_metrics,
            "metrics_delta": {
                d: {m: (dir_metrics[d][m] - metric_value(b_dirs.get(d), m)
                        if dir_metrics[d][m] is not None and metric_value(b_dirs.get(d), m) is not None
                        and audit.get("directions_comparable", {}).get(d, False) else None)
                    for m in mnames}
                for d in pd.directions
            },
        })
        if eligible:
            # Objectives minimized (higher -> -value, lower -> value), per criterion per direction.
            obj = []
            sort_key = []
            for crit in criteria:
                for d in pd.directions:
                    v = float(dir_metrics[d][crit["metric"]])
                    sv = -v if crit["direction"] == "higher" else v
                    obj.append(sv)
                    sort_key.append(sv)
            eligible_internal.append({"model_digest": mdl, "obj": obj, "sort_key": tuple(sort_key)})

    frontier = []
    for a in eligible_internal:
        dominated = False
        for b in eligible_internal:
            if a is b:
                continue
            if all(y <= x for x, y in zip(b["obj"], a["obj"])) and any(y < x for x, y in zip(b["obj"], a["obj"])):
                dominated = True
                break
        if not dominated:
            frontier.append(a["model_digest"])
    frontier = sorted(frontier)
    fset = set(frontier)
    ordered = sorted(eligible_internal,
                     key=lambda e: (0 if e["model_digest"] in fset else 1, e["sort_key"], e["model_digest"]))
    ranked_ids = [e["model_digest"] for e in ordered]
    entries.sort(key=lambda e: (0 if e["eligible"] else 1,
                                (ranked_ids.index(e["model_digest"]) if e["eligible"] else 0),
                                e["model_digest"]))
    body = {
        "scope": "PROTOCOL_CANDIDATE_RANKING", "protocol_digest": pd.protocol_digest,
        "role": pd.role, "baseline_model_digest": b_model, "ranked": ranked_ids,
        "entries": entries, "pareto_frontier": frontier,
        "best_metric_candidate": (ranked_ids[0] if ranked_ids else None),
        "adoption": "NOT_DETERMINED", "scientific_adoption": "NOT_DETERMINED",
        "auto_promote": False, "auto_adopt": False, "human_adoption_required": True,
        "training_authorized": False, "includes_reference_text": False,
        "includes_output_text": False,
    }
    return {**body, "ranking_digest": digest(body)}


# ---------------------------------------------------------------------------
# Chat draft creation and conversion (01D ChatStore intent="evaluation").
# ---------------------------------------------------------------------------

_LANG_NAME_DIRECTIONS = (
    ("中缅双向", ("zh-my", "my-zh")), ("中缅互译", ("zh-my", "my-zh")),
    ("中英双向", ("zh-en", "en-zh")), ("中英互译", ("zh-en", "en-zh")),
    ("英缅双向", ("en-my", "my-en")), ("缅中", ("my-zh",)), ("中缅", ("zh-my",)),
    ("英中", ("en-zh",)), ("中英", ("zh-en",)), ("英缅", ("en-my",)), ("缅英", ("my-en",)),
)


def _extract_text_hints(text):
    out = {"metrics": None, "decoding": {}, "references": {}, "domains": None,
           "directions": None, "hard_constraints": None, "ranking": None, "fallback": None}
    fs = {}
    if type(text) is not str or not text.strip():
        return out, fs
    low = text.lower()
    greedy = bool("贪心" in text or "greedy" in low or re.search(r"do_sample\s*=\s*false", low))

    dec = {}
    m = re.search(r"max_new_tokens\s*[=:：]?\s*(\d{1,5})", low) or re.search(
        r"(?:最大输出(?:token)?数?|最大长度)\s*[=:：]?\s*(\d{1,5})", low)
    if m and int(m.group(1)) >= 1:
        dec["max_new_tokens"] = int(m.group(1))
    if greedy:
        dec["do_sample"] = False
    else:
        if re.search(r"do_sample\s*=\s*true", low) or "采样解码" in text:
            dec["do_sample"] = True
        t = re.search(r"(?:temperature|温度)\s*[=:：]?\s*(\d+(?:\.\d+)?)", low)
        if t:
            tv = float(t.group(1))
            if 0 < tv <= 2:
                dec["temperature"] = tv
                if tv > 0:
                    dec["do_sample"] = True
        tp = re.search(r"top_p\s*[=:：]?\s*(\d+(?:\.\d+)?)", low)
        if tp and 0 < float(tp.group(1)) <= 1:
            dec["top_p"] = float(tp.group(1))
            dec["do_sample"] = True
        tk = re.search(r"top_k\s*[=:：]?\s*(\d{1,4})", low)
        if tk:
            dec["top_k"] = int(tk.group(1))
            dec["do_sample"] = True
    bm = re.search(r"(?:num_beams|beam)\s*[=:：]?\s*(\d{1,3})", low)
    if bm and int(bm.group(1)) >= 1:
        dec["num_beams"] = int(bm.group(1))
    bsz = (re.search(r"(?:batch_size)\s*[=:：]?\s*(\d{1,5})", low)
           or re.search(r"\bbatch\s*[=:]\s*(\d{1,5})", low)
           or re.search(r"\bbatch\s+(\d{1,5})\b", low)
           or re.search(r"批量大小\s*[=:：]?\s*(\d{1,5})", text))
    if bsz and int(bsz.group(1)) >= 1:
        dec["batch_size"] = int(bsz.group(1))
    sd = re.search(r"(?:\bseed\b|种子)\s*[=:：]?\s*(\d{1,10})", low)
    if sd:
        dec["seed"] = int(sd.group(1))
    if dec:
        out["decoding"] = dec
        fs["decoding"] = "TEXT_EXTRACTION"

    dirs = set()
    for a, b in re.findall(r"(?<![a-z])([a-z]{2})-([a-z]{2})(?![a-z])", low):
        if valid_pair_code(f"{a}-{b}"):
            dirs.add(f"{a}-{b}")
    if "六向" in text:
        x = "my" if ("缅" in text or "my" in low) else ("vi" if ("越" in text or "vi" in low) else "my")
        dirs.update(six_directions(x))
    else:
        for phrase, mapped in _LANG_NAME_DIRECTIONS:
            if phrase in text:
                # Avoid "中英" double-adding when "中英双向" or explicit codes already present.
                if phrase == "中英" and ("中英双向" in text or "中英互译" in text or dirs):
                    continue
                dirs.update(mapped)
    if dirs:
        out["directions"] = sorted(dirs)
        fs["directions"] = "TEXT_EXTRACTION"

    metric_names = {}
    if "chrf++" in low or "chrfpp" in low:
        metric_names["chrfpp"] = {}
    if re.search(r"chrf(?!\+|pp)", low):
        metric_names["chrf"] = {}
    if re.search(r"\bcomet\b", low):
        metric_names["comet"] = {}
    if re.search(r"\bbleu\b", low) and "chrf" not in low:
        metric_names["bleu"] = {}
    beta_m = re.search(r"\bbeta\s*[=:：]\s*(\d+(?:\.\d+)?)", low)
    wo_m = re.search(r"word_order\s*[=:：]\s*(\d)", low)
    for cname in ("chrfpp", "chrf"):
        if cname in metric_names:
            p = {}
            if beta_m:
                p["beta"] = float(beta_m.group(1))
            if wo_m:
                p["word_order"] = int(wo_m.group(1))
            metric_names[cname] = p

    hc = {}
    cm = re.search(r"(?:完成率|completion_rate)\s*(?:不低于|>=|>|至少|=|:)?\s*(\d+(?:\.\d+)?)\s*(%?)", text, re.I)
    if cm:
        v = float(cm.group(1)) / (100.0 if cm.group(2) == "%" or float(cm.group(1)) > 1 else 1.0)
        if 0 < v <= 1:
            hc["min_completion_rate"] = round(v, 6)
            metric_names.setdefault("completion_rate", {})
    sm = re.search(r"(?:严重错误率|severe_rate)\s*(?:不超过|<=|<|至多|=|:)?\s*(\d+(?:\.\d+)?)\s*(%?)", text, re.I)
    if sm:
        v = float(sm.group(1)) / (100.0 if sm.group(2) == "%" or float(sm.group(1)) > 1 else 1.0)
        if 0 <= v <= 1:
            hc["max_severe_rate"] = round(v, 6)
            metric_names.setdefault("severe_rate", {})
    lm = re.search(r"(?:截断率|length_cap_rate)\s*(?:不超过|<=|<|=|:)?\s*(\d+(?:\.\d+)?)\s*(%?)", text, re.I)
    if lm:
        v = float(lm.group(1)) / (100.0 if lm.group(2) == "%" or float(lm.group(1)) > 1 else 1.0)
        if 0 <= v <= 1:
            hc["max_length_cap_rate"] = round(v, 6)
            metric_names.setdefault("length_cap_rate", {})
    mm = re.search(r"(?:提升至少|最少提升|min_margin|min_chrfpp_gain)\s*[=:：]?\s*(\d+(?:\.\d+)?)", text)
    min_margin = None
    if mm:
        min_margin = float(mm.group(1))
        if min_margin > 0:
            hc["min_margin"] = min_margin
            metric_names.setdefault("chrfpp", {})

    # Base completeness/semantic metrics in Chat-defined evaluation methods so domain
    # and constraint reporting always has denominators and semantic context.
    metric_names.setdefault("completion_rate", {})
    metric_names.setdefault("severe_rate", {})
    metric_names.setdefault("length_cap_rate", {})
    out["metrics"] = [{"name": k, "params": metric_names[k]} for k in sorted(metric_names)]
    fs["metrics"] = "TEXT_EXTRACTION"

    if hc:
        out["hard_constraints"] = hc
        fs["hard_constraints"] = "TEXT_EXTRACTION"

    rk_match = (re.search(r"(?:按|按指标)\s*([^。;\n]{1,90}?)\s*排序", text)
                or re.search(r"rank\s+by\s+([^.;,\n]{1,90})", low))
    if rk_match:
        seg = rk_match.group(1).lower()
        tokens = []
        for label, key in (("chrf++", "chrfpp"), ("chrfpp", "chrfpp"), ("comet", "comet"),
                           ("latency", "latency_ms_mean"), ("延迟", "latency_ms_mean"),
                           ("severe", "severe_rate"), ("严重", "severe_rate")):
            pos = seg.find(label)
            if pos >= 0 and key not in [t[1] for t in tokens]:
                tokens.append((pos, key))
        bare_chrf = re.search(r"chrf(?!\+|pp)", seg)
        if bare_chrf and "chrf" not in [t[1] for t in tokens]:
            tokens.append((bare_chrf.start(), "chrf"))
        tokens.sort()
        if tokens:
            crits = []
            for i, (_, key) in enumerate(tokens):
                crits.append({"metric": key, "direction": METRIC_CATALOG[key]["direction"],
                              "min_delta": (min_margin if (i == 0 and min_margin is not None) else 0.0)})
            out["ranking"] = crits
            fs["ranking"] = "TEXT_EXTRACTION"
            present = {m["name"] for m in out["metrics"]}
            for c in crits:
                if c["metric"] not in present:
                    out["metrics"].append({"name": c["metric"]})
                    out["metrics"].sort(key=lambda x: x["name"])

    dm = re.search(r"(?:domains?|领域)\s*[=:：]\s*([^。；;\n]{1,120})", text, re.I)
    if dm:
        seg = re.split(r"[,，、\s]+(?:硬约束|排序|回退|解码|指标|参考|hard constraint|rank)", dm.group(1))[0]
        parts = [p for p in re.split(r"[,，、/\s]+", seg.strip()) if p and len(p) <= 40
                 and not any(w in p for w in ("硬约束", "排序", "回退", "解码"))]
        if parts:
            out["domains"] = parts
            fs["domains"] = "TEXT_EXTRACTION"

    fb = {}
    if "保留基线" in text:
        fb["on_no_gain"] = "RETAIN_BASELINE"
    if "批量异常回退" in text or "batch anomaly" in low:
        fb["on_batch_anomaly"] = "REDUCE_BATCH_TO_1"
        fb["batch_size_fallback"] = 1
    if fb:
        out["fallback"] = fb
        fs["fallback"] = "TEXT_EXTRACTION"

    refs_hint = {}
    if "nfkc" in low:
        refs_hint["normalization"] = "NFKC"
    elif "nfc" in low:
        refs_hint["normalization"] = "NFC"
    rmc = (re.search(r"(?:min_reference_count)\s*[=:：]?\s*(\d{1,6})", low)
           or re.search(r"(?:至少|最少)\s*(\d{1,6})\s*条参考", text))
    if rmc and int(rmc.group(1)) >= 1:
        refs_hint["min_reference_count"] = int(rmc.group(1))
    mfd = re.search(r"manifest(?:_digest)?\s*[=:：]\s*([0-9a-f]{64})\b", low)
    if mfd:
        refs_hint["manifest_digest"] = mfd.group(1)
    if refs_hint:
        out["references"] = refs_hint
        fs["references"] = "TEXT_EXTRACTION"
    return out, fs


def draft_eval_method_from_source(source=None, *, project_id="default", session_id="eval-draft",
                                  method_id=None, policy_id=None, title=None, role="DEV_SELECTION",
                                  metrics=None, references=None, decoding=None, domains=None,
                                  directions=None, hard_constraints=None, ranking=None,
                                  fallback=None, direction_contract=None, parameters=None,
                                  refs=(), request_key=None, text=None):
    """Create a sourced non-executing Chat draft (intent ``evaluation``) offline.

    ``text`` is parsed deterministically (never sent to network); structured
    keyword arguments override extracted hints. Result carries a ``chat`` payload
    directly compatible with ``ChatStore.import_draft``.
    """
    _project_id(project_id)
    _identifier(session_id, "session_id")
    chat_refs = _validate_chat_refs(refs, project_id)
    if isinstance(source, dict):
        src_locator = str(source.get("locator") or source.get("url") or source.get("value") or "manual")[:500]
        src_kind = source.get("kind", "manual")
        src_title = source.get("title") or title
        inline_text = source.get("text")
        chat_text = text if text is not None else (inline_text if isinstance(inline_text, str) else src_locator)
    else:
        s = source if isinstance(source, str) else ""
        low_s = s.lower()
        src_kind = ("paper" if ("arxiv.org" in low_s or low_s.startswith("arxiv:")) else
                    "github" if ("github.com" in low_s) else "name" if s.strip() else "manual")
        src_locator = (s.strip() or "manual:eval-method")[:500]
        src_title = title
        chat_text = text if text is not None else s
    if src_kind not in SOURCE_KINDS:
        src_kind = "manual"
    if not chat_text.strip():
        chat_text = "手工评测方式草案"

    hints, hint_origins = _extract_text_hints(chat_text)
    param_dec = {}
    if parameters is not None:
        require(type(parameters) is dict, "parameters must be an object")
        for k, v in parameters.items():
            if k in _DECODING_DEFAULTS:
                param_dec[k] = v

    merged_dec = {**hints["decoding"], **param_dec, **(decoding or {})}
    merged_refs = {**hints["references"], **(references or {})}
    dirs_in = directions if directions is not None else hints["directions"]
    dc_digest = None
    if direction_contract is not None:
        require(isinstance(direction_contract, DirectionSetContract), "DirectionSetContract required")
        dc_digest = direction_contract.contract_digest
        if dirs_in is None:
            dirs_in = direction_contract.directions
        else:
            require(set(_normalize_directions(dirs_in)) == set(direction_contract.directions),
                    "directions differ from direction contract")
    domains_in = domains if domains is not None else hints["domains"]
    m_in = metrics if metrics is not None else hints["metrics"]

    hc_in = hard_constraints if hard_constraints is not None else hints["hard_constraints"]
    rk_in = ranking if ranking is not None else hints["ranking"]
    fb_in = fallback if fallback is not None else hints["fallback"]

    field_sources = {}
    for key, origin in hint_origins.items():
        field_sources[key] = {"origin": origin, "quote": chat_text[:120], "verified": False}
    for key, val in (("metrics", metrics), ("references", references), ("decoding", decoding),
                     ("domains", domains), ("directions", directions),
                     ("hard_constraints", hard_constraints), ("ranking", ranking), ("fallback", fallback)):
        if val is not None:
            field_sources[key] = {"origin": "CALLER_INPUT", "quote": None, "verified": False}
    if param_dec and decoding is None:
        field_sources["decoding"] = {"origin": "CALLER_INPUT", "quote": None, "verified": False}

    mid = _identifier(method_id or "chat-eval", "method_id")
    clean_title = (title or src_title or mid)[:200]
    sources = [{"kind": src_kind, "locator": src_locator, "title": clean_title,
                "notes": "离线解析来源声明；内容未联网核验，Chat 确认不等于执行或采纳授权"}]
    em = EvalMethod(
        project_id=project_id, method_id=mid, revision=1, title=clean_title, role=role,
        metrics=m_in, references=merged_refs, decoding=merged_dec, domains=domains_in,
        directions=dirs_in, direction_contract_digest=dc_digest, sources=sources,
        field_sources=field_sources)
    sp = SelectionPolicy(
        project_id=project_id, policy_id=(policy_id or "selection-policy"), revision=1,
        hard_constraints=hc_in, ranking=rk_in, fallback=fb_in, sources=sources)
    proposal = em.to_proposal(sp)
    proposal["sources"] = list(em.sources)

    rk = request_key or ("eval-draft-" + digest(proposal)[:24])
    require(isinstance(rk, str) and 1 <= len(rk) <= 128, "invalid request_key")
    return {
        "schema": DRAFT_SCHEMA, "project_id": project_id, "session_id": session_id,
        "intent": CHAT_INTENT, "state": "DRAFT", "source": "MANUAL",
        "proposal": proposal, "refs": chat_refs, "sources": list(em.sources),
        "method_id": mid, "policy_id": sp.policy_id,
        "protocol_digest": compile_protocol(em, sp).protocol_digest,
        "chat": {"project_id": project_id, "session_id": session_id, "intent": CHAT_INTENT,
                 "refs": chat_refs, "proposal": proposal, "text": chat_text[:4000], "request_key": rk},
        "execution_started": False, "runnable": False, "training_authorized": False,
        "auto_execute": False, "auto_promote": False, "requires_user_confirmation": True,
    }


def persist_eval_chat_draft(chat_store, draft, *, session_id=None, request_key=None):
    """Persist an evaluation draft into a 01D ChatStore via import_draft (never runs)."""
    require(callable(getattr(chat_store, "import_draft", None)), "chat_store must provide import_draft")
    require(type(draft) is dict, "draft dict required")
    body = draft.get("chat") if type(draft.get("chat")) is dict else None
    if body is None:
        body = {"project_id": draft.get("project_id"), "session_id": draft.get("session_id"),
                "refs": draft.get("refs", []), "proposal": draft.get("proposal"),
                "text": draft.get("text") or "导入评测方式草案",
                "request_key": draft.get("request_key")}
    require(body.get("project_id") is not None and body.get("proposal") is not None,
            "draft chat payload incomplete")
    _assert_proposal_safe(body["proposal"])
    rk = request_key or body.get("request_key") or ("eval-draft-" + digest(body["proposal"])[:24])
    result = chat_store.import_draft(
        body["project_id"], session_id or body.get("session_id") or "eval-draft",
        CHAT_INTENT, body.get("refs") or [], body["proposal"],
        body.get("text") or "导入评测方式草案", rk)
    require(isinstance(result, dict) and result.get("execution_started") is False,
            "ChatStore must never start execution on import")
    return result


def _unwrap_eval_draft(draft, project_id):
    if type(draft) is not dict:
        raise ContractError("evaluation draft must be an object")
    outer_pid = draft.get("project_id") if type(draft.get("project_id")) is str else None
    if type(draft.get("draft")) is dict:
        require(draft.get("execution_started") is not True, "draft response cannot claim execution started")
        draft = draft["draft"]
    if "proposal" in draft:
        require(type(draft["proposal"]) is dict, "draft proposal must be an object")
        intent = draft.get("intent")
        if intent is not None:
            require(intent == CHAT_INTENT, "draft intent must be evaluation (not training method)")
        proposal = _copy(draft["proposal"], "proposal")
        _check_no_authority(proposal, "proposal", policy=True)
        env_pid = draft.get("project_id")
        pid = project_id or env_pid or proposal.get("project_id")
        if pid is None:
            raise FieldError("project_id", "project_id required for evaluation draft", None)
        _project_id(pid)
        if env_pid is not None:
            require(env_pid == pid, "cross-project draft project mismatch")
        if proposal.get("project_id") is not None:
            require(proposal["project_id"] == pid, "cross-project proposal")
        refs = _validate_chat_refs(draft.get("refs") or (), pid)
        rev = draft.get("revision", 1)
        _int(rev, "revision", minimum=1)
        dd = draft.get("digest")
        if dd is not None:
            require(_is_hex64(dd), "invalid draft digest")
        pdg = draft.get("parent_digest")
        if pdg is not None:
            require(_is_hex64(pdg), "invalid parent_digest")
        state = draft.get("state", "DRAFT")
        require(state in ("DRAFT", "CONFIRMED"), "invalid chat draft state")
        origin = {
            "session_id": draft.get("session_id") or draft.get("id"), "draft_revision": rev,
            "draft_digest": dd, "chat_state": state,
            "chat_source": draft.get("source") if type(draft.get("source")) is str else "MANUAL",
        }
        return {"project_id": pid, "proposal": proposal, "refs": refs, "revision": rev,
                "parent_digest": pdg, "origin": origin}
    proposal = _copy(draft, "proposal")
    _check_no_authority(proposal, "proposal", policy=True)
    pid = project_id or proposal.get("project_id")
    if pid is None:
        raise FieldError("project_id", "project_id required for bare proposal", None)
    _project_id(pid)
    return {"project_id": pid, "proposal": proposal, "refs": [], "revision": 1,
            "parent_digest": None, "origin": None}


def _as_list_or_none(v):
    if v is None:
        return None
    if type(v) is str:
        return [v]
    return v


def eval_method_from_draft(draft, *, project_id=None, method_id=None, revision=None):
    env = _unwrap_eval_draft(draft, project_id)
    p = env["proposal"]
    ptype = p.get("proposal_type")
    if ptype is not None:
        require(ptype in ("eval_method", "evaluation"), "proposal is not an eval_method proposal")
    params = p.get("parameters") if type(p.get("parameters")) is dict else {}
    dec = dict(p.get("decoding") or {}) if type(p.get("decoding") or {}) is dict else {}
    for k in _DECODING_DEFAULTS:
        if k in params:
            dec[k] = params[k]
        elif k in p and k not in dec:
            dec[k] = p[k]
    mid = method_id or p.get("method_id") or p.get("id") or "chat-eval"
    mid = _identifier(mid, "method_id")
    rev = revision if revision is not None else env["revision"]
    _int(rev, "revision", minimum=1)
    parent = env["parent_digest"] if env["parent_digest"] is not None else p.get("parent_digest")
    return EvalMethod(
        project_id=env["project_id"], method_id=mid, revision=rev,
        title=p.get("title") if type(p.get("title")) is str else mid,
        role=p.get("role", "DEV_SELECTION"),
        metrics=p.get("metrics", params.get("metrics")),
        references=p.get("references") or params.get("references"),
        decoding=dec or None, domains=_as_list_or_none(p.get("domains")),
        directions=_as_list_or_none(p.get("directions", params.get("directions"))),
        direction_contract_digest=p.get("direction_contract_digest"),
        views=p.get("views"), sources=tuple(p.get("sources") or ()),
        parent_digest=parent, origin=env["origin"],
        field_sources=p.get("field_sources") or {})


def selection_policy_from_draft(draft, *, project_id=None, policy_id=None, revision=None):
    env = _unwrap_eval_draft(draft, project_id)
    p = env["proposal"]
    ptype = p.get("proposal_type")
    if ptype is not None:
        require(ptype in ("selection_policy", "eval_method", "evaluation"),
                "proposal cannot supply a selection policy")
    nested = p.get("selection_policy") if type(p.get("selection_policy")) is dict else {}
    if not nested and type(p.get("policy")) is dict:
        nested = p["policy"]
    hc = p.get("hard_constraints", nested.get("hard_constraints"))
    rk = p.get("ranking", nested.get("ranking"))
    fb = p.get("fallback", nested.get("fallback"))
    pid = policy_id or p.get("policy_id") or nested.get("policy_id") or "selection-policy"
    pid = _identifier(pid, "policy_id")
    rev = revision if revision is not None else env["revision"]
    _int(rev, "revision", minimum=1)
    return SelectionPolicy(
        project_id=env["project_id"], policy_id=pid, revision=rev,
        title=p.get("policy_title") or nested.get("title") or pid,
        hard_constraints=hc, ranking=rk, fallback=fb,
        sources=tuple(p.get("sources") or ()), origin=env["origin"],
        field_sources=p.get("field_sources") or {})


def protocol_from_draft(draft, *, project_id=None, selection_policy=None):
    """Compile an evaluation Chat draft (or bare proposal) into ``ProtocolDigest``."""
    em = eval_method_from_draft(draft, project_id=project_id)
    sp = (_coerce_policy(selection_policy, project_id=em.project_id) if selection_policy is not None
          else selection_policy_from_draft(draft, project_id=em.project_id))
    return compile_protocol(em, sp)


def protocol_digest_from_draft(draft, *, project_id=None, selection_policy=None):
    return protocol_from_draft(draft, project_id=project_id, selection_policy=selection_policy).protocol_digest


# ---------------------------------------------------------------------------
# Non-raising form/schema read model for the template evaluation tab (05B ready).
# ---------------------------------------------------------------------------

_SECTION_DEFS = (
    ("metrics", "指标", ["metrics"]),
    ("references", "参考", ["references"]),
    ("decoding", "解码", ["decoding"]),
    ("domains", "分域与方向", ["domains", "directions"]),
    ("hard_constraints", "硬约束", ["hard_constraints"]),
    ("ranking", "排序", ["ranking"]),
    ("fallback", "回退", ["fallback"]),
)


def eval_method_schema(eval_method, selection_policy=None, *, project_id=None):
    """Form read model (Chat and form share draft) with non-raising field errors."""
    field_errors = []
    em = sp = pd = None
    try:
        em = _coerce_method(eval_method, project_id=project_id)
    except ContractError as exc:
        field_errors.extend(getattr(exc, "field_errors", None) or
                            [{"field": "eval_method", "code": "INVALID_EVAL_METHOD", "reason": str(exc)}])
    try:
        sp = (_coerce_policy(selection_policy, project_id=(em.project_id if em else project_id))
              if selection_policy is not None else
              SelectionPolicy(project_id=(em.project_id if em else (project_id or "default"))))
    except ContractError as exc:
        field_errors.extend(getattr(exc, "field_errors", None) or
                            [{"field": "selection_policy", "code": "INVALID_POLICY", "reason": str(exc)}])
    if em is not None and sp is not None and not field_errors:
        try:
            pd = compile_protocol(em, sp)
        except ContractError as exc:
            field_errors.extend(getattr(exc, "field_errors", None) or
                                [{"field": "protocol", "code": "INVALID_PROTOCOL", "reason": str(exc)}])
    origin = (em or sp).origin if (em or sp) else None
    chat_state = origin.get("chat_state") if type(origin) is dict else None
    values = {
        "metrics": ([dict(m) for m in em.metrics] if em else None),
        "references": (dict(em.references) if em else None),
        "decoding": (dict(em.decoding) if em else None),
        "domains": (list(em.domains) if em else None),
        "directions": (list(em.directions) if em else None),
        "hard_constraints": ([dict(c) for c in sp.hard_constraints] if sp else None),
        "ranking": ({"mode": sp.ranking["mode"],
                     "criteria": ([dict(c) for c in sp.ranking["criteria"]]
                                  if sp and sp.ranking["criteria"] is not None else None)} if sp else None),
        "fallback": (dict(sp.fallback) if sp else None),
    }
    body = {
        "version": PROTOCOL_SCHEMA, "kind": "EVAL_METHOD_FORM_SCHEMA",
        "project_id": (em or sp).project_id if (em or sp) else project_id,
        "method_id": em.method_id if em else None, "method_revision": em.revision if em else None,
        "policy_id": sp.policy_id if sp else None, "role": em.role if em else None,
        "title": em.title if em else (sp.title if sp else None),
        "section_keys": [k for k, _, _ in _SECTION_DEFS],
        "sections": [{"key": k, "label": label, "fields": list(fields), "order": i}
                     for i, (k, label, fields) in enumerate(_SECTION_DEFS)],
        "values": values, "protocol_digest": (pd.protocol_digest if pd else None),
        "evaluation_protocol": ({"protocol_digest": pd.protocol_digest, "role": pd.role} if pd else None),
        "controls_digest": (pd.controls_digest if pd else None),
        "field_errors": field_errors, "config_valid": not field_errors, "valid": not field_errors,
        "state": "VALID" if not field_errors else "INVALID",
        "chat_origin": origin, "chat_state": chat_state,
        "chat_confirmed": chat_state == "CONFIRMED",
        "confirmation_grants_adoption": False, "confirmation_grants_execution": False,
        "auto_promote": False, "adoption": "NOT_DETERMINED",
        "human_adoption_required": True, "runnable": False, "training_authorized": False,
    }
    sd = digest(body)
    return {**body, "schema_digest": sd, "snapshot_digest": sd}


def eval_form_contract():
    """Static form contract for evaluation method and selection policy tabs."""
    return {
        "version": PROTOCOL_SCHEMA, "kind": "EVAL_FORM_CONTRACT",
        "chat_intent": CHAT_INTENT, "chat_endpoint_hint": "/chats/{session_id}/messages|import",
        "confirm_endpoint_hint": "/drafts/{session_id}/confirm",
        "roles": sorted(EVAL_ROLES),
        "section_keys": [k for k, _, _ in _SECTION_DEFS],
        "sections": [{"key": k, "label": label, "fields": list(fields)}
                     for k, label, fields in _SECTION_DEFS],
        "metric_catalog": {k: dict(v) for k, v in sorted(METRIC_CATALOG.items())},
        "decoding_defaults": dict(_DECODING_DEFAULTS),
        "constraint_ops": list(_CONSTRAINT_OPS),
        "constraint_scopes": ["direction", "domain"],
        "constraint_shorthands": sorted(_CONSTRAINT_SHORTHANDS),
        "fallback_defaults": dict(_FALLBACK_DEFAULTS),
        "hard_rule_notes": [
            "缺方向不补零且不自动晋级", "同名但语义不同的协议不可直接比较",
            "分母或参考集变化不可比", "未审语义不得晋级或采纳",
            "指标通过不等于采纳，采纳须另行人工确认",
        ],
        "auto_promote": False, "runnable": False, "training_authorized": False,
    }


# ---------------------------------------------------------------------------
# Independent append-only evaluation version store (never training method tables).
# ---------------------------------------------------------------------------

_STORE_DDL = """
CREATE TABLE IF NOT EXISTS eval_method_revisions(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,
 digest TEXT NOT NULL,title TEXT NOT NULL,body_json TEXT NOT NULL,created_at TEXT NOT NULL,
 PRIMARY KEY(project_id,id,revision),UNIQUE(project_id,digest)
);
CREATE INDEX IF NOT EXISTS idx_emr_created ON eval_method_revisions(project_id,created_at DESC,id DESC);
CREATE TABLE IF NOT EXISTS eval_method_current(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,
 PRIMARY KEY(project_id,id)
);
CREATE TABLE IF NOT EXISTS selection_policy_revisions(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,
 digest TEXT NOT NULL,title TEXT NOT NULL,body_json TEXT NOT NULL,created_at TEXT NOT NULL,
 PRIMARY KEY(project_id,id,revision),UNIQUE(project_id,digest)
);
CREATE INDEX IF NOT EXISTS idx_spr_created ON selection_policy_revisions(project_id,created_at DESC,id DESC);
CREATE TABLE IF NOT EXISTS selection_policy_current(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,
 PRIMARY KEY(project_id,id)
);
CREATE TABLE IF NOT EXISTS protocol_revisions(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,
 digest TEXT NOT NULL,protocol_digest TEXT NOT NULL,title TEXT NOT NULL,
 body_json TEXT NOT NULL,created_at TEXT NOT NULL,
 PRIMARY KEY(project_id,id,revision),UNIQUE(project_id,id,digest)
);
CREATE INDEX IF NOT EXISTS idx_pr_created ON protocol_revisions(project_id,created_at DESC,id DESC);
CREATE INDEX IF NOT EXISTS idx_pr_pd ON protocol_revisions(project_id,protocol_digest);
CREATE TABLE IF NOT EXISTS protocol_current(
 project_id TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,
 PRIMARY KEY(project_id,id)
);
"""

_REV_TABLES = ("eval_method_revisions", "selection_policy_revisions", "protocol_revisions")
_STORE_TRIGGERS = "\n".join(
    f"CREATE TRIGGER IF NOT EXISTS {t}_no_update BEFORE UPDATE ON {t} "
    "BEGIN SELECT RAISE(ABORT,'evaluation versions are append-only'); END;\n"
    f"CREATE TRIGGER IF NOT EXISTS {t}_no_delete BEFORE DELETE ON {t} "
    "BEGIN SELECT RAISE(ABORT,'evaluation versions are append-only'); END;"
    for t in _REV_TABLES
)


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _encode_cursor(created_at, ident):
    raw = canonical([created_at, ident])
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_cursor(cursor):
    if cursor is None:
        return None
    require(type(cursor) is str and 0 < len(cursor) <= 512, "invalid cursor")
    try:
        pad = "=" * (-len(cursor) % 4)
        val = loads(base64.urlsafe_b64decode((cursor + pad).encode("ascii")).decode("utf-8"))
    except Exception as exc:
        raise ContractError("invalid cursor encoding") from exc
    require(type(val) is list and len(val) == 2 and all(type(x) is str for x in val),
            "cursor must encode [created_at, id]")
    return val[0], val[1]


class EvaluationProtocolStore:
    """SQLite append-only version store for EvalMethod, SelectionPolicy and protocols.

    Uses its own tables (never training ``method_revisions`` or model adoption
    tables). Version rows are immutable via database triggers; current pointers
    advance under ``expected_revision`` optimistic concurrency. Reopening the same
    file preserves every revision unchanged.
    """

    def __init__(self, path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, timeout=10, isolation_level=None,
                                     check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._lock:
            self._conn.executescript(_STORE_DDL)
            self._conn.executescript(_STORE_TRIGGERS)

    def close(self):
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _tx_begin(self):
        self._conn.execute("BEGIN IMMEDIATE")

    def _tx_commit(self):
        self._conn.execute("COMMIT")

    def _tx_rollback(self):
        try:
            self._conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def _current_revision(self, current_table, project_id, ident):
        row = self._conn.execute(
            f"SELECT revision FROM {current_table} WHERE project_id=? AND id=?",
            (project_id, ident)).fetchone()
        return row["revision"] if row is not None else 0

    def _save_simple_version(self, rev_table, cur_table, obj, expected_revision, id_col, rev_table_col):
        project_id, ident, rev, dg = obj.project_id, getattr(obj, id_col), obj.revision, obj.digest
        payload = obj.to_dict()
        raw = canonical(payload).decode("utf-8")
        created_at = _utc_now_iso()
        with self._lock:
            self._tx_begin()
            try:
                cur_rev = self._current_revision(cur_table, project_id, ident)
                if cur_rev and rev == cur_rev:
                    row = self._conn.execute(
                        f"SELECT digest FROM {rev_table} WHERE project_id=? AND id=? AND revision=?",
                        (project_id, ident, rev)).fetchone()
                    if row is not None and row["digest"] == dg:
                        self._tx_commit()
                        return obj
                if expected_revision is not None and expected_revision != cur_rev:
                    raise StateConflict(f"expected_revision {expected_revision} != current {cur_rev}")
                if rev <= cur_rev:
                    raise StateConflict(f"revision {rev} is not greater than current {cur_rev}; "
                                        "version rows are append-only")
                self._conn.execute(
                    f"INSERT INTO {rev_table}(project_id,id,revision,digest,title,body_json,created_at) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (project_id, ident, rev, dg, obj.title, raw, created_at))
                self._conn.execute(
                    f"INSERT INTO {cur_table}(project_id,id,revision) VALUES(?,?,?) "
                    "ON CONFLICT(project_id,id) DO UPDATE SET revision=excluded.revision",
                    (project_id, ident, rev))
                self._tx_commit()
            except BaseException:
                self._tx_rollback()
                raise
        return obj

    def _pin_simple_row_if_absent(self, rev_table, cur_table, obj, id_col):
        project_id, ident, rev, dg = obj.project_id, getattr(obj, id_col), obj.revision, obj.digest
        raw = canonical(obj.to_dict()).decode("utf-8")
        row = self._conn.execute(
            f"SELECT digest FROM {rev_table} WHERE project_id=? AND id=? AND revision=?",
            (project_id, ident, rev)).fetchone()
        if row is not None:
            if row["digest"] != dg:
                raise StateConflict(f"immutable {rev_table} version digest conflict at revision {rev}")
            return
        self._conn.execute(
            f"INSERT INTO {rev_table}(project_id,id,revision,digest,title,body_json,created_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (project_id, ident, rev, dg, obj.title, raw, _utc_now_iso()))
        cur_rev = self._current_revision(cur_table, project_id, ident)
        if rev > cur_rev:
            self._conn.execute(
                f"INSERT INTO {cur_table}(project_id,id,revision) VALUES(?,?,?) "
                "ON CONFLICT(project_id,id) DO UPDATE SET revision=excluded.revision",
                (project_id, ident, rev))

    def save_eval_method(self, method, *, expected_revision=None):
        em = _coerce_method(method)
        if expected_revision is not None:
            _int(expected_revision, "expected_revision", minimum=0)
        return self._save_simple_version(
            "eval_method_revisions", "eval_method_current", em, expected_revision, "method_id", "id")

    def save_selection_policy(self, policy, *, expected_revision=None):
        sp = _coerce_policy(policy)
        if expected_revision is not None:
            _int(expected_revision, "expected_revision", minimum=0)
        return self._save_simple_version(
            "selection_policy_revisions", "selection_policy_current", sp,
            expected_revision, "policy_id", "id")

    def _get_revision_json(self, table, project_id, ident, revision):
        _project_id(project_id)
        if revision is None:
            cur_table = {"eval_method_revisions": "eval_method_current",
                         "selection_policy_revisions": "selection_policy_current",
                         "protocol_revisions": "protocol_current"}[table]
            row = self._conn.execute(
                f"SELECT revision FROM {cur_table} WHERE project_id=? AND id=?",
                (project_id, ident)).fetchone()
            if row is None:
                raise KeyError(f"{table} {project_id}:{ident} not found")
            revision = row["revision"]
        _int(revision, "revision", minimum=1)
        row = self._conn.execute(
            f"SELECT body_json, created_at FROM {table} WHERE project_id=? AND id=? AND revision=?",
            (project_id, ident, revision)).fetchone()
        if row is None:
            raise KeyError(f"{table} {project_id}:{ident} revision {revision} not found")
        return loads(row["body_json"]), row["created_at"]

    def get_eval_method(self, project_id, method_id, revision=None):
        body, _ = self._get_revision_json("eval_method_revisions", project_id, method_id, revision)
        return EvalMethod.from_dict(body)

    def get_selection_policy(self, project_id, policy_id, revision=None):
        body, _ = self._get_revision_json("selection_policy_revisions", project_id, policy_id, revision)
        return SelectionPolicy.from_dict(body)

    def get_protocol(self, project_id, protocol_id, revision=None):
        body, created_at = self._get_revision_json("protocol_revisions", project_id, protocol_id, revision)
        return {**body, "created_at": created_at,
                "ref": {"project_id": project_id, "kind": "evaluation_protocol",
                        "id": protocol_id, "revision": body["revision"], "digest": body["digest"]}}

    def get_protocol_digest(self, project_id, protocol_id, revision=None):
        body, _ = self._get_revision_json("protocol_revisions", project_id, protocol_id, revision)
        return ProtocolDigest(body["protocol_digest"], body["role"], body["specification"])

    def save_protocol(self, eval_method, selection_policy=None, *, protocol_id=None, revision=None,
                      expected_revision=None, title=None):
        em = _coerce_method(eval_method)
        sp = (_coerce_policy(selection_policy, project_id=em.project_id)
              if selection_policy is not None else SelectionPolicy(project_id=em.project_id))
        pd = compile_protocol(em, sp, project_id=em.project_id)
        pid = _identifier(protocol_id or em.method_id, "protocol_id")
        if expected_revision is not None:
            _int(expected_revision, "expected_revision", minimum=0)
        with self._lock:
            self._tx_begin()
            try:
                cur_rev = self._current_revision("protocol_current", em.project_id, pid)
                new_rev = (cur_rev + 1) if revision is None else _int(revision, "revision", minimum=1)
                prev_dg = None
                if cur_rev:
                    prow = self._conn.execute(
                        "SELECT digest FROM protocol_revisions WHERE project_id=? AND id=? AND revision=?",
                        (em.project_id, pid, cur_rev)).fetchone()
                    prev_dg = prow["digest"]
                if new_rev <= cur_rev:
                    # Allow exact idempotent replay of the identical protocol spec at that revision.
                    row = self._conn.execute(
                        "SELECT body_json FROM protocol_revisions WHERE project_id=? AND id=? AND revision=?",
                        (em.project_id, pid, new_rev)).fetchone()
                    if row is not None:
                        existing = loads(row["body_json"])
                        if (existing["protocol_digest"] == pd.protocol_digest
                                and existing["method_ref"] == em.ref
                                and existing["policy_ref"] == sp.ref):
                            self._tx_commit()
                            return self.get_protocol(em.project_id, pid, new_rev)
                    raise StateConflict("protocol revision must be append-only and increase")
                if expected_revision is not None and expected_revision != cur_rev:
                    raise StateConflict(f"expected_revision {expected_revision} != current {cur_rev}")

                self._pin_simple_row_if_absent(
                    "eval_method_revisions", "eval_method_current", em, "method_id")
                self._pin_simple_row_if_absent(
                    "selection_policy_revisions", "selection_policy_current", sp, "policy_id")

                body = {
                    "schema_version": STORE_SCHEMA_VERSION, "kind": "evaluation_protocol_version",
                    "project_id": em.project_id, "id": pid, "revision": new_rev,
                    "title": (title or em.title)[:200], "protocol_digest": pd.protocol_digest,
                    "role": em.role, "specification": pd.to_dict()["specification"],
                    "method_ref": em.ref, "policy_ref": sp.ref,
                    "eval_method": em.to_dict(), "selection_policy": sp.to_dict(),
                    "parent_record_digest": prev_dg, "auto_promote": False,
                    "adoption": "NOT_DETERMINED", "runnable": False, "training_authorized": False,
                }
                dg = digest(body)
                full_body = {**body, "digest": dg}
                created_at = _utc_now_iso()
                self._conn.execute(
                    "INSERT INTO protocol_revisions"
                    "(project_id,id,revision,digest,protocol_digest,title,body_json,created_at) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (em.project_id, pid, new_rev, dg, pd.protocol_digest, body["title"],
                     canonical(full_body).decode("utf-8"), created_at))
                self._conn.execute(
                    "INSERT INTO protocol_current(project_id,id,revision) VALUES(?,?,?) "
                    "ON CONFLICT(project_id,id) DO UPDATE SET revision=excluded.revision",
                    (em.project_id, pid, new_rev))
                self._tx_commit()
            except BaseException:
                self._tx_rollback()
                raise
        return self.get_protocol(em.project_id, pid, new_rev)

    def _list_current(self, rev_table, cur_table, project_id, *, cursor, limit, key=None):
        _project_id(project_id)
        if type(limit) is not int or not (1 <= limit <= 200):
            raise FieldError("limit", "limit must be int in [1, 200]", None, code="INVALID_LIMIT")
        cur = _decode_cursor(cursor)
        sql = (f"SELECT r.body_json, r.created_at FROM {rev_table} r "
               f"JOIN {cur_table} c ON c.project_id=r.project_id AND c.id=r.id AND c.revision=r.revision "
               "WHERE r.project_id=?")
        params = [project_id]
        if cur is not None:
            sql += " AND (r.created_at < ? OR (r.created_at = ? AND r.id < ?))"
            params.extend([cur[0], cur[0], cur[1]])
        sql += " ORDER BY r.created_at DESC, r.id DESC LIMIT ?"
        params.append(limit + 1)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        more = len(rows) > limit
        page = rows[:limit]
        items = []
        for r in page:
            body = loads(r["body_json"])
            items.append((body, r["created_at"]))
        next_cursor = None
        if more and page:
            last_body = loads(page[-1]["body_json"])
            next_cursor = _encode_cursor(page[-1]["created_at"], last_body[key] if key else last_body["id"])
        return items, next_cursor

    def list_eval_methods(self, project_id, *, cursor=None, limit=50):
        rows, nxt = self._list_current("eval_method_revisions", "eval_method_current",
                                       project_id, cursor=cursor, limit=limit, key="method_id")
        return {"items": [b for b, _ in rows], "next": nxt}

    def list_selection_policies(self, project_id, *, cursor=None, limit=50):
        rows, nxt = self._list_current("selection_policy_revisions", "selection_policy_current",
                                       project_id, cursor=cursor, limit=limit, key="policy_id")
        return {"items": [b for b, _ in rows], "next": nxt}

    def list_protocols(self, project_id, *, cursor=None, limit=50):
        rows, nxt = self._list_current("protocol_revisions", "protocol_current",
                                       project_id, cursor=cursor, limit=limit, key="id")
        return {"items": [b for b, _ in rows], "next": nxt}

    def history_eval_method(self, project_id, method_id):
        _project_id(project_id)
        rows = self._conn.execute(
            "SELECT body_json FROM eval_method_revisions WHERE project_id=? AND id=? ORDER BY revision DESC",
            (project_id, method_id)).fetchall()
        return [EvalMethod.from_dict(loads(r["body_json"])) for r in rows]

    def history_protocol(self, project_id, protocol_id):
        _project_id(project_id)
        rows = self._conn.execute(
            "SELECT body_json, created_at FROM protocol_revisions WHERE project_id=? AND id=? "
            "ORDER BY revision DESC", (project_id, protocol_id)).fetchall()
        out = []
        for r in rows:
            b = loads(r["body_json"])
            out.append({**b, "created_at": r["created_at"],
                        "ref": {"project_id": project_id, "kind": "evaluation_protocol",
                                "id": protocol_id, "revision": b["revision"], "digest": b["digest"]}})
        return out

    def find_protocol_versions(self, project_id, *, protocol_digest_value=None, title=None, limit=100):
        _project_id(project_id)
        sql = "SELECT body_json, created_at FROM protocol_revisions WHERE project_id=?"
        params = [project_id]
        if protocol_digest_value is not None:
            require(_is_hex64(protocol_digest_value), "invalid protocol_digest")
            sql += " AND protocol_digest=?"
            params.append(protocol_digest_value)
        if title is not None:
            sql += " AND title=?"
            params.append(title)
        sql += " ORDER BY created_at DESC, id DESC, revision DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [loads(r["body_json"]) for r in rows]


EvalProtocolStore = EvaluationProtocolStore
