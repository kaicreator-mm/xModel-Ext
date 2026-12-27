"""R6 09B pure experience retrieval, evidence-bounded advice and run->template draft.

Pure deterministic domain contract (`objective+facts -> Advice+refs`; `run -> draft`).
No FastAPI, SQLite or network I/O lives here. All inputs are canonicalized, cross-project
inputs fail closed, 09A Facts/RunExperiences and 08A Scorecards/Decisions are verified,
and outputs never grant execution, training, deployment or adoption authority.

Evidence & promotion policy (L2 execution semantics #4 + L3 09B):
  1) Filter first (model / language / domain / hardware / deployment, plus method,
     template_id, outcome and free-text query), within a plan scope ("plan") or across
     all runs of the current project ("global" — never across projects).
  2) Facts/RunExperiences are 09A read-only facts. Positive quality support requires an
     explicit 09A positive signal (`negative_result is False` or `quality_status=="POSITIVE"`)
     on a settled `SUCCEEDED` Fact whose hardware snapshot is not stale. Status SUCCEEDED
     alone, policy skips, cancelled/failed runs and unknown metrics are never positive support.
  3) Freshness: environment snapshot `stale=True`, UNKNOWN status/HOLD with stale flag, or
     age (`now - sampled_at`) outside `ttl_seconds` marks hardware STALE. Stale hardware
     facts are cited for audit context (`usable_for_support=False`) and listed in
     `stale_hardware`, never as current positive recommendation support.
  4) Single observation never promotes directly to a recommendation: a parameter value
     needs support from at least `min_distinct_runs` (default 2) distinct `run_id`s.
     One run (even with multiple attempts/facts) yields `hypotheses` (`promoted=False`)
     and `state="UNKNOWN"`, keeping baseline/preset.
  5) Contrary evidence: fresh negative facts at matched conditions for the SAME parameter
     value produce `contradictions` and block that parameter (`CONTRADICTED_EVIDENCE`),
     citing BOTH positive and negative fact refs. Negative facts at different parameter
     values (and policy skips) remain cited counterexamples / risk context. Real 08A
     Scorecards/Decisions are digest-verified and cited: non-promoting outcomes
     (`DEGRADED`, `HARD_CONSTRAINT_FAILED`, `NO_GAIN`, `PARTIAL_IMPROVEMENT`, `PARTIAL_GAIN`)
     become `SCORECARD_DECISION` counterexamples; `PENDING_REVIEW` is never positive support
     and blocks suggestions when `require_semantic_complete=True`; `INCOMPARABLE` is
     context only. Adoption always remains `NOT_DETERMINED`.
  6) Rejections are user feedback bound to `(project_id, rejection_scope_digest)` (scope covers
     project + core objective languages/directions/domain/deployment, robust to filter tweaks)
     and specific `suggestion_key`/`suggestion_id` (`suggestion_key` includes the parameter
     value). Rejected suggestions leave active `suggestions`, are recorded in
     `rejected_suggestions` with `SUGGESTION_REJECTED_BY_USER`, and fall back to baseline.
     Facts, observations and counterexamples are NEVER erased by rejection.
  7) Template extraction removes paths, secrets (keys and inline tokens), runtime state,
     executable script fields, sample bodies and auto-promotion/authority flags, produces
     a `validate_template`-clean `TemplateRevision` dict and a 01D `ChatStore`-safe
     `chat_proposal` that 05B `normalizeTemplateProposal` / TemplateDesigner can load.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Iterable

from .legacy import ContractError, canonical, digest, loads, require
from .recipe import FieldError
from .studio import RevisionRef
from .experience import validate_fact, validate_run_experience
from .template_graph import DEFAULT_EXECUTION, ID_RE, validate_template, TemplateRevision

R6_ADVICE_SCOPE = "R6_09B_EXPERIENCE_ADVICE"
R6_ADVICE_VERSION = "r6-09b-advisor-v1"
R6_RUN_DRAFT_SCOPE = "R6_09B_RUN_TEMPLATE_DRAFT"
R6_RETRIEVAL_SCOPE = "R6_09B_EXPERIENCE_RETRIEVAL"
ADVICE_STATES = ("SUGGESTED", "UNKNOWN", "NO_SIMILAR_EVIDENCE")
MIN_DISTINCT_RUNS_DEFAULT = 2
DEFAULT_TTL_SECONDS = 60.0

CHAT_FORBIDDEN_KEYS = frozenset({
    "execute", "autostart", "training_authorized", "runnable", "run_id", "command", "shell",
})
_SAFE_EXECUTION = dict(DEFAULT_EXECUTION)

_SECRET_EXACT = frozenset({
    "api_key", "apikey", "password", "passwd", "secret", "access_token", "refresh_token",
    "auth_token", "private_key", "credentials", "credential", "authorization", "cookie",
    "hf_token", "token", "bearer_token", "session_token", "id_token", "secret_key",
    "access_key", "client_secret", "ssh_private_key", "api_secret", "encryption_key",
    "signing_key", "aws_secret_access_key",
})
_SCRIPT_KEYS = frozenset({
    "command", "shell", "script", "argv", "executable", "subprocess", "exec_cmd",
    "bash_command", "shell_command",
})
_RUNTIME_KEYS = frozenset({
    "run_id", "run_state", "runtime_status", "attempt_id", "worker_pid", "lease_id",
    "started_at", "finished_at", "attempt_status", "attempt", "attempts", "generation",
    "worker_generation", "lease_generation", "owner", "worker_owner", "receipt_digest",
    "input_digest", "output_digest", "fact_ids", "fact_digests", "source_event_sequences",
    "created_at", "completed_at", "duration_seconds", "recovery", "cursor", "invalidated",
    "unknown_fields", "resume_ref", "native_terminal_path", "exit_code", "recorded_at",
})
_SAMPLE_KEYS = frozenset({
    "sample", "sample_text", "sample_rows", "sample_content", "samples", "predictions",
    "reference_text", "hypothesis_text", "source_text", "target_text", "raw_outputs",
    "prompt_body", "completion_text", "sample_body", "sample_data", "sample_items",
    "sample_input", "sample_output",
})
_PATH_EXACT = frozenset({
    "path", "paths", "dir", "dirs", "directory", "directories", "model_path",
    "base_model_path", "output_dir", "output_path", "out_dir", "run_dir", "work_dir",
    "working_dir", "checkpoint_dir", "checkpoint_path", "ckpt_dir", "artifact_path",
    "log_dir", "log_path", "file_path", "filepath", "data_path", "dataset_path",
    "cache_dir", "root_dir", "src_dir", "target_dir", "save_dir", "load_dir",
})
_AUTO_PROMOTE_KEYS = frozenset({
    "auto_promote", "auto_adopt", "auto_replace", "autopromote", "autoapply", "replace_baseline",
    "auto_adoption", "auto_execute", "auto_start",
})
_AUTHORITY_KEYS = frozenset({
    "autostart", "auto_start", "execute", "training_authorized", "runnable",
    "training_admission_granted", "adoption_authorized", "run_authorized",
    "execution_authorized", "adoption_granted",
})

# Context/facet or internal identity parameter names that are not tunable hyperparameters.
# Note: `seed` is collected in candidate_parameters so supporters' seed_count/seeds are
# accurate, and separately excluded from promoted target names below.
_CONTEXT_PARAM_KEYS = frozenset({
    "model", "model_id", "model_ref", "base_model", "base_model_id", "adapter_id",
    "domain", "deployment", "deployment_target", "target_deployment", "languages",
    "language", "direction", "directions", "source_lang", "target_lang", "device",
    "hardware", "gpu", "gpu_name", "graph_digest", "plan_digest", "scope", "digest",
    "namespace", "admission_scope", "task_type", "template_id",
})

_ABS_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|~/|/[A-Za-z_][A-Za-z0-9_.-]*(?:/|$))")
_INLINE_ABS_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/][A-Za-z0-9_.\\-]+|\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_.\\-]+"
    r"|(?<![A-Za-z0-9:/])/(?:home|mnt|data|tmp|var|opt|root|Users|usr|etc)/[A-Za-z0-9_./-]*)"
)
_INLINE_REL_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:\.\.?/)[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")
_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{10,}"),
    re.compile(r"hf_[A-Za-z0-9]{10,}"),
    re.compile(r"AKIA[0-9A-Z]{12,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{16,}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._-]{8,}"),
    re.compile(r"(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|secret|token|client[_-]?secret|secret[_-]?key)\s*[:=]\s*[^\s,;]+"),
    re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@"),
)

_PARAM_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_NONNEG_INT = lambda v: type(v) is int and v >= 0

_08A_POSITIVE_OUTCOMES = frozenset({"IMPROVED"})
_08A_NEGATIVE_OUTCOMES = frozenset({
    "DEGRADED", "HARD_CONSTRAINT_FAILED", "NO_GAIN", "PARTIAL_IMPROVEMENT", "PARTIAL_GAIN",
})


def _fail(field, message, code):
    raise FieldError(field, message, None, code=code)


def _is_finite_number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _is_hex64(v):
    return isinstance(v, str) and _HEX64_RE.fullmatch(v) is not None


def _jcopy(v):
    return loads(canonical(v).decode("utf-8"))


def _canon_numbers(value):
    """Normalize integer-valued floats to int so Python/JS JSON tokens agree (`60.0` vs `60`).

    Cross-language JSON round-trips (browser JS JSON.parse -> JSON.stringify) emit
    integer-valued floats without `.0`; normalizing before hashing avoids false tamper
    mismatches on TTLs/timestamps/values like `60.0` and `1100.0`.
    """
    if type(value) is float and math.isfinite(value) and value.is_integer() and abs(value) <= (2 ** 53):
        return int(value)
    if isinstance(value, dict):
        return {k: _canon_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_canon_numbers(v) for v in value]
    return value


def _strip_volatile_wall_fields(value):
    """L2 canonical digest projection: exclude self `advice_digest` and wall-only fields.

    Per L2 transient-time rule, `evaluated_at` and relative `age_seconds` do not change
    semantic advice identity; Chat delivery routing fields (`chat_session_id`/`chat_intent`)
    are delivery metadata rather than advice content and likewise excluded. Semantic
    freshness fields (`state`/`stale`/`sampled_at`/`ttl_seconds`/`reasons`) and all
    parameters/evidence remain covered.
    """
    if isinstance(value, dict):
        return {k: _strip_volatile_wall_fields(v) for k, v in value.items()
                if k not in ("advice_digest", "evaluated_at", "age_seconds",
                             "chat_session_id", "chat_intent")}
    if isinstance(value, list):
        return [_strip_volatile_wall_fields(v) for v in value]
    return value


def _advice_digest_of(advice_dict):
    """L2 canonical advice digest (excludes self digest, wall fields, Chat routing metadata)."""
    return digest(_canon_numbers(_strip_volatile_wall_fields(advice_dict)))


def _dedupe_sorted(items):
    return sorted({str(x) for x in items if isinstance(x, str) and x.strip()})


def _sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sanitize_template_id(raw, fallback="extracted-template"):
    """Mirror apps/web/src/templates/model.ts sanitizeEntityId -> TemplateRevision ID."""
    raw_s = str(raw or "").strip()
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", raw_s)
    cleaned = re.sub(r"-+", "-", cleaned)
    cleaned = re.sub(r"^[^A-Za-z]+", "", cleaned)
    base = cleaned or fallback
    if not base or not base[0].isalpha() or not base[0].isascii():
        base = "tpl-" + base
    if len(base) > 64:
        base = base[:51] + "-" + _sha256_text(raw_s)[:12]
    if not ID_RE.fullmatch(base):
        base = ("t-" + _sha256_text(raw_s)[:20])[:64]
    return base


def sanitize_chat_session_id(raw, fallback="session"):
    """Mirror apps/web/src/templates/model.ts sanitizeSessionId."""
    raw_s = str(raw or "").strip()
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", raw_s)
    cleaned = re.sub(r"_+", "_", cleaned)
    prefixed = cleaned if cleaned[:1].isalpha() and cleaned[:1].isascii() else f"{fallback}_{cleaned}"
    if len(prefixed) > 64:
        prefixed = prefixed[:51] + "_" + _sha256_text(raw_s)[:12]
    return prefixed[:64] if prefixed else "session"


def session_for_template_entity(template_id):
    """Mirror 05B `sessionForEntity("template", template_id)`."""
    return sanitize_chat_session_id("tpl_" + sanitize_template_id(template_id, "draft"), "tpl")


# ---------------------------------------------------------------------------
# Path / secret / runtime / sample redaction (never echoes removed values)
# ---------------------------------------------------------------------------

def _norm_key_name(key):
    s = str(key)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s)
    return s.lower().replace("-", "_").replace(" ", "_")


def _is_internal_param_key(k):
    return isinstance(k, str) and (k in _CONTEXT_PARAM_KEYS or k.endswith("_digest")
                                   or _norm_key_name(k).endswith("_digest"))


def _is_suggest_target_key(k):
    return (isinstance(k, str) and _PARAM_NAME_RE.fullmatch(k) is not None
            and k != "seed" and not _is_internal_param_key(k) and _key_category(k) is None)


def _key_category(key):
    kn = _norm_key_name(key)
    if (kn in _SECRET_EXACT or kn.endswith("_api_key") or kn.endswith("_secret")
            or "credential" in kn or kn == "token" or kn.endswith("_token")):
        return "secret"
    if kn in _SCRIPT_KEYS:
        return "script"
    if kn in _RUNTIME_KEYS:
        return "runtime"
    if kn in _SAMPLE_KEYS:
        return "sample"
    if (kn in _PATH_EXACT or kn.endswith("_path") or kn.endswith("_dir")
            or kn.endswith("_directory") or kn.endswith("_filepath") or kn.endswith("_file")):
        return "path"
    if kn in _AUTO_PROMOTE_KEYS:
        return "autopromote"
    if kn in _AUTHORITY_KEYS:
        return "authority"
    return None


def _has_inline_secret(text):
    return isinstance(text, str) and any(rx.search(text) for rx in _SECRET_PATTERNS)


def redact_text_secrets_and_paths(text, *, max_len=None):
    """Redact inline secrets and filesystem (absolute or relative) paths in free text."""
    if not isinstance(text, str):
        return ""
    out = text
    for rx in _SECRET_PATTERNS:
        out = rx.sub("<REDACTED_SECRET>", out)
    out = _INLINE_ABS_PATH_RE.sub("<REDACTED_PATH>", out)
    out = _INLINE_REL_PATH_RE.sub("<REDACTED_PATH>", out)
    if _string_is_forbidden_value(out.strip()):
        out = "<REDACTED_PATH>"
    if max_len is not None:
        out = out[:max_len]
    return out


def _string_is_forbidden_value(s):
    if not isinstance(s, str):
        return False
    st = s.strip()
    return bool(
        _ABS_PATH_RE.match(st) or st.startswith("file://") or _INLINE_ABS_PATH_RE.search(st)
        or st.startswith("./") or st.startswith("../") or _INLINE_REL_PATH_RE.search(st)
    )


def _walk_redact(value, path, in_params, entries, unbound, counts, parent_key=None):
    if isinstance(value, dict):
        out = {}
        for k in sorted(value.keys(), key=lambda x: str(x)):
            ks = str(k)
            sub = f"{path}.{ks}" if path else ks
            cat = _key_category(ks)
            child_in_params = in_params or (ks == "parameters")
            if cat is not None:
                entries.append({"path": sub, "key": ks, "category": cat,
                                "reason": f"{cat.upper()}_KEY_REMOVED"})
                counts[cat] = counts.get(cat, 0) + 1
                if cat in ("secret", "path"):
                    unbound.add(ks)
                    if parent_key:
                        unbound.add(parent_key)
                continue
            item = value[k]
            if isinstance(item, str) and _string_is_forbidden_value(item):
                entries.append({"path": sub, "key": ks, "category": "path",
                                "reason": "PATH_VALUE_REMOVED"})
                counts["path"] = counts.get("path", 0) + 1
                unbound.add(ks)
                if parent_key:
                    unbound.add(parent_key)
                continue
            if isinstance(item, str) and _has_inline_secret(item):
                if child_in_params:
                    entries.append({"path": sub, "key": ks, "category": "secret",
                                    "reason": "INLINE_SECRET_IN_PARAMETER_REMOVED"})
                    counts["secret"] = counts.get("secret", 0) + 1
                    unbound.add(ks)
                    continue
                cleaned_text = redact_text_secrets_and_paths(item)
                entries.append({"path": sub, "key": ks, "category": "secret",
                                "reason": "INLINE_SECRET_REDACTED_IN_TEXT"})
                counts["secret"] = counts.get("secret", 0) + 1
                out[k] = cleaned_text
                continue
            if type(item) is float and not math.isfinite(item):
                entries.append({"path": sub, "key": ks, "category": "runtime",
                                "reason": "NON_FINITE_NUMBER_REMOVED"})
                counts["runtime"] = counts.get("runtime", 0) + 1
                continue
            out[k] = _walk_redact(item, sub, child_in_params, entries, unbound, counts,
                                  parent_key=(ks if child_in_params else parent_key))
        return out
    if isinstance(value, (list, tuple)):
        out_list = []
        for i, item in enumerate(value):
            sub = f"{path}[{i}]"
            if isinstance(item, str) and _string_is_forbidden_value(item):
                entries.append({"path": sub, "key": parent_key, "category": "path",
                                "reason": "PATH_LIST_ITEM_REMOVED"})
                counts["path"] = counts.get("path", 0) + 1
                if parent_key:
                    unbound.add(parent_key)
                continue
            if isinstance(item, str) and _has_inline_secret(item):
                if in_params:
                    entries.append({"path": sub, "key": parent_key, "category": "secret",
                                    "reason": "SECRET_LIST_ITEM_REMOVED"})
                    counts["secret"] = counts.get("secret", 0) + 1
                    if parent_key:
                        unbound.add(parent_key)
                    continue
                entries.append({"path": sub, "key": parent_key, "category": "secret",
                                "reason": "INLINE_SECRET_LIST_ITEM_REDACTED"})
                counts["secret"] = counts.get("secret", 0) + 1
                out_list.append(redact_text_secrets_and_paths(item))
                continue
            out_list.append(_walk_redact(item, sub, in_params, entries, unbound, counts,
                                         parent_key=parent_key))
        return out_list
    if type(value) is float and not math.isfinite(value):
        return None
    return value


def redact_template_payload(payload, *, is_parameters_root=False):
    """Deep-redact secrets, paths, runtime state, samples and script/authority fields.

    Removed secret/path VALUES are never echoed anywhere in the report (only field
    paths, leaf key names, categories and reason codes).
    """
    entries, unbound, counts = [], set(), {}
    clean = _walk_redact(payload, "", bool(is_parameters_root), entries, unbound, counts)
    return {
        "clean": clean,
        "removed": [e["path"] for e in entries],
        "removed_fields": entries,
        "counts": counts,
        "unbound_fields": sorted(unbound),
    }


def _redact_text_list(values, max_items=8):
    out = []
    for v in values or ():
        if isinstance(v, str) and v.strip():
            out.append(redact_text_secrets_and_paths(v, max_len=300))
            if len(out) >= max_items:
                break
    return out


# ---------------------------------------------------------------------------
# ChatStore-safe value projection (exact 01D forbidden keys, no authority)
# ---------------------------------------------------------------------------

def chat_safe_value(value):
    if isinstance(value, dict):
        out = {}
        for k in sorted(value.keys(), key=lambda x: str(x)):
            if k in CHAT_FORBIDDEN_KEYS or k in _AUTO_PROMOTE_KEYS:
                continue
            out_k = "source_run_id" if k == "run_id" else str(k)
            out[out_k] = chat_safe_value(value[k])
        return out
    if isinstance(value, (list, tuple)):
        return [chat_safe_value(v) for v in value]
    if type(value) is float and not math.isfinite(value):
        return None
    return value


def is_valid_chat_ref(item, project_id=None):
    try:
        if not isinstance(item, dict) or set(item.keys()) != {
                "project_id", "kind", "id", "revision", "digest"}:
            return False
        ref = RevisionRef(**item)
        if project_id is not None and ref.project_id != project_id:
            return False
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Objective & filter normalization
# ---------------------------------------------------------------------------

def _language_parts(values):
    langs, dirs = set(), set()
    for v in values or ():
        if not isinstance(v, str):
            continue
        s = v.strip().lower()
        if not s:
            continue
        if "-" in s and re.fullmatch(r"[a-z]{2,3}-[a-z]{2,3}(-[a-z]{2,3})?", s):
            dirs.add(s)
            for part in s.split("-"):
                if re.fullmatch(r"[a-z]{2,3}", part):
                    langs.add(part)
        else:
            langs.add(s)
            if "-" in s:
                dirs.add(s)
    return sorted(langs), sorted(dirs)


def _extract_str_field(d, names):
    for n in names:
        v = d.get(n)
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, dict):
            for sub in ("id", "model_id", "name"):
                if isinstance(v.get(sub), str) and v[sub].strip():
                    return v[sub].strip()
    return None


def normalize_objective(objective, *, project_id=None):
    """Normalize Objective / ObjectiveRevision dict / envelope / objective dict."""
    if hasattr(objective, "to_dict"):
        objective = objective.to_dict()
    if objective is None:
        objective = {}
    if not isinstance(objective, dict):
        _fail("objective", "objective must be a dict or Objective", "INVALID_OBJECTIVE")

    pid = project_id
    inner = objective.get("objective") if isinstance(objective.get("objective"), dict) else objective
    cand_pids = []
    for src in (objective, objective.get("ref") if isinstance(objective.get("ref"), dict) else {}):
        p = src.get("project_id")
        if isinstance(p, str) and p.strip():
            cand_pids.append(p)
    if isinstance(inner, dict):
        # Flat dict objective may carry project_id (already inside cand_pids if inner is objective).
        p = inner.get("project_id") if inner is not objective else None
        if isinstance(p, str) and p.strip():
            cand_pids.append(p)
    if pid is None and cand_pids:
        pid = cand_pids[0]
    for cp in cand_pids:
        if pid is not None and cp != pid:
            _fail("objective", f"objective project_id {cp!r} differs from context project {pid!r}",
                  "CROSS_PROJECT_OBJECTIVE")

    raw_langs = inner.get("languages") if isinstance(inner.get("languages"), (list, tuple)) else []
    if not raw_langs and isinstance(inner.get("language"), str):
        raw_langs = [inner["language"]]
    raw_dirs = inner.get("directions") if isinstance(inner.get("directions"), (list, tuple)) else []
    if not raw_dirs and isinstance(inner.get("direction"), str):
        raw_dirs = [inner["direction"]]
    langs, lang_dirs = _language_parts(list(raw_langs) + [d for d in raw_dirs if isinstance(d, str)])
    _, explicit_dirs = _language_parts(list(raw_dirs))
    dirs = sorted(set(dirs_all for dirs_all in (list(lang_dirs) + list(explicit_dirs))))
    if not langs and explicit_dirs:
        langs, _ = _language_parts(list(explicit_dirs))

    domain = inner.get("domain") if isinstance(inner.get("domain"), str) else ""
    deployment = inner.get("deployment") if isinstance(inner.get("deployment"), str) else ""
    qp = inner.get("quality_priorities") if isinstance(inner.get("quality_priorities"), (list, tuple)) else []
    model = inner.get("model")
    if isinstance(model, dict):
        model = model.get("id") or model.get("model_id") or model.get("name")
    if not isinstance(model, str) or not model.strip():
        model = inner.get("model_id") if isinstance(inner.get("model_id"), str) else None
    hardware = inner.get("hardware") if isinstance(inner.get("hardware"), str) else (
        inner.get("gpu") if isinstance(inner.get("gpu"), str) else None)

    body = {
        "project_id": pid,
        "languages": sorted(set(langs)),
        "directions": sorted(set(dirs)),
        "domain": domain.strip()[:120],
        "deployment": deployment.strip()[:120],
        "model": model.strip()[:160] if isinstance(model, str) and model.strip() else None,
        "hardware": hardware.strip()[:160] if isinstance(hardware, str) and hardware.strip() else None,
        "quality_priorities": sorted({str(q).strip() for q in qp if isinstance(q, str) and q.strip()})[:8],
    }
    return body


def normalize_advisor_filters(filters=None, **overrides):
    allowed_input = {
        "model", "model_id", "language", "languages", "direction", "domain", "hardware",
        "deployment", "outcome", "method", "template_id", "query", "q", "text",
        "require_fresh_hardware",
    }
    if filters is not None and not isinstance(filters, dict):
        _fail("filters", "filters must be a dict", "INVALID_FILTERS")
    merged = dict(filters or {})
    merged.update(overrides)
    bad = sorted(str(k) for k in merged if k not in allowed_input)
    if bad:
        _fail("filters", "unsupported filter fields: " + ", ".join(bad), "UNKNOWN_FILTER_FIELD")

    lang_vals = []
    for k in ("language", "languages", "direction"):
        v = merged.get(k)
        if isinstance(v, str) and v.strip():
            lang_vals.extend(x.strip() for x in v.split(",") if x.strip())
        elif isinstance(v, (list, tuple)):
            lang_vals.extend(x for x in v if isinstance(x, str) and x.strip())
    lang_codes, lang_dirs = _language_parts(lang_vals)

    def _opt_str(*keys):
        for k in keys:
            v = merged.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return None

    outcome = merged.get("outcome")
    if outcome is not None:
        if not isinstance(outcome, str) or outcome.strip().upper() not in ("POSITIVE", "NEGATIVE"):
            _fail("filters.outcome", "outcome must be POSITIVE or NEGATIVE", "INVALID_FILTER_OUTCOME")
        outcome = outcome.strip().upper()
    rfh = merged.get("require_fresh_hardware", False)
    if type(rfh) is not bool:
        _fail("filters.require_fresh_hardware", "require_fresh_hardware must be bool",
              "INVALID_FILTER_FIELD")
    # Preserve direction tokens in a deterministic order: single tokens plus direction strings.
    lang_filter = sorted(set(lang_codes + [d for d in lang_vals if "-" in d.lower()])) if (
        lang_dirs or any("-" in s for s in lang_vals)) else sorted(set(lang_codes))
    # Also keep bare hyphenated tokens passed directly as language (e.g. "zh-my").
    for s in lang_vals:
        st = s.strip().lower()
        if "-" in st and st not in lang_filter:
            lang_filter.append(st)
    lang_filter = sorted(set(lang_filter))
    return {
        "model": _opt_str("model", "model_id"),
        "language": lang_filter,
        "domain": _opt_str("domain"),
        "hardware": _opt_str("hardware"),
        "deployment": _opt_str("deployment"),
        "outcome": outcome,
        "method": _opt_str("method"),
        "template_id": _opt_str("template_id"),
        "query": _opt_str("query", "q", "text"),
        "require_fresh_hardware": rfh,
    }


# ---------------------------------------------------------------------------
# Hardware freshness, facets and polarity
# ---------------------------------------------------------------------------

def hardware_freshness(environment, *, now=None, default_ttl_seconds=DEFAULT_TTL_SECONDS):
    """Fail-closed hardware snapshot freshness: FRESH only with observed snapshot within TTL.

    Requires: dict snapshot present, `snapshot.status == "OBSERVED"`, `stale` not True,
    finite `sampled_at` AND finite evaluation `now`, `env.status != "UNKNOWN"`, and
    `0-ish age = now - sampled_at` inside `[-5, ttl_seconds]`. Without `now` TTL age cannot
    be verified and state is `UNKNOWN` (never FRESH).
    """
    env = environment if isinstance(environment, dict) else {}
    snap = env.get("snapshot") if isinstance(env.get("snapshot"), dict) else None
    sampled = env.get("sampled_at")
    if not _is_finite_number(sampled) and snap is not None:
        sampled = snap.get("sampled_at")
    sampled_at = float(sampled) if _is_finite_number(sampled) else None
    ttl_raw = snap.get("ttl_seconds") if snap is not None else None
    ttl = float(ttl_raw) if _is_finite_number(ttl_raw) and float(ttl_raw) > 0 else float(default_ttl_seconds)

    reasons = []
    age = None
    explicitly_stale = bool(snap is not None and snap.get("stale") is True)
    if explicitly_stale:
        reasons.append("SNAPSHOT_MARKED_STALE")

    ttl_expired = False
    clock_skew = False
    if sampled_at is not None and _is_finite_number(now):
        age = float(now) - sampled_at
        if age > ttl:
            ttl_expired = True
            reasons.append("SNAPSHOT_TTL_EXPIRED")
        elif age < -5.0:
            clock_skew = True
            reasons.append("SNAPSHOT_CLOCK_SKEW")

    stale = bool(explicitly_stale or ttl_expired or clock_skew)
    if stale:
        state = "STALE"
    else:
        if snap is None or not snap:
            reasons.append("SNAPSHOT_MISSING")
        elif sampled_at is None:
            reasons.append("SAMPLED_AT_MISSING")
        if not _is_finite_number(now):
            reasons.append("EVALUATION_TIME_REQUIRED_FOR_FRESHNESS")
        if snap is not None and snap.get("status") != "OBSERVED":
            reasons.append("SNAPSHOT_STATUS_NOT_OBSERVED")
        if env.get("status") == "UNKNOWN":
            reasons.append("ENVIRONMENT_STATUS_UNKNOWN")
        state = "FRESH" if (not reasons and sampled_at is not None and age is not None) else "UNKNOWN"

    ttl_out = int(ttl) if float(ttl).is_integer() else round(ttl, 6)
    age_out = (int(round(age, 6)) if float(round(age, 6)).is_integer() else round(age, 6)) if age is not None else None
    sampled_out = int(sampled_at) if (sampled_at is not None and sampled_at.is_integer()) else sampled_at
    return {
        "state": state, "stale": stale, "sampled_at": sampled_out,
        "age_seconds": age_out, "ttl_seconds": ttl_out, "reasons": reasons,
    }


def fact_polarity(fd):
    status = fd.get("status")
    if fd.get("invalidated") is True:
        return "NEUTRAL", "INVALIDATED"
    if fd.get("policy_skip") is True or status == "SKIPPED":
        return "NEUTRAL", "POLICY_SKIP"
    m = fd.get("metrics") or {}
    if status == "FAILED":
        return "NEGATIVE", "EXECUTION_FAILURE"
    if m.get("negative_result") is True or m.get("quality_status") == "NEGATIVE":
        return "NEGATIVE", "QUALITY_NEGATIVE"
    if status == "SUCCEEDED" and (m.get("negative_result") is False or m.get("quality_status") == "POSITIVE"):
        return "POSITIVE", "QUALITY_POSITIVE"
    return "NEUTRAL", "UNKNOWN_QUALITY"


def _param_scalars(fd):
    """Collect safe scalar candidate parameters from plan/node/effective parameters."""
    p = fd.get("parameters") or {}
    out = {}

    def absorb(mapping):
        if not isinstance(mapping, dict):
            return
        for k, v in mapping.items():
            if not isinstance(k, str) or not _PARAM_NAME_RE.fullmatch(k):
                continue
            if _is_internal_param_key(k) or _key_category(k) is not None:
                continue
            if type(v) in (int, float) and _is_finite_number(v):
                out[k] = v
            elif type(v) is bool or (isinstance(v, str) and not _string_is_forbidden_value(v)
                                     and not _has_inline_secret(v) and len(v) <= 120):
                out[k] = v

    # Effective reflects runtime consumed values most closely; fall back plan -> node -> effective.
    absorb(p.get("plan"))
    absorb(p.get("node"))
    absorb(p.get("effective"))
    # Nested runtime parameters dicts sometimes hold direct knobs (not emit/sample bodies).
    return out


def _collect_model_ids(mapping, out, depth=0):
    if depth > 4 or not isinstance(mapping, (dict, list)):
        return
    if isinstance(mapping, list):
        for x in mapping[:32]:
            _collect_model_ids(x, out, depth + 1)
        return
    for k, v in mapping.items():
        kl = str(k).lower()
        if kl in ("model_id", "base_model_id", "adapter_id", "model_name") and isinstance(v, str) and v:
            out.add(v)
        elif kl in ("model", "base_model", "model_ref", "adapter") and isinstance(v, str) and v:
            out.add(v)
        elif isinstance(v, dict) and (kl in ("model", "base_model", "model_ref") or v.get("kind") == "model"):
            for sub in ("id", "model_id", "digest", "artifact_digest"):
                if isinstance(v.get(sub), str) and v[sub]:
                    out.add(v[sub])
        if isinstance(v, (dict, list)) and kl not in ("sample", "outputs"):
            _collect_model_ids(v, out, depth + 1)


def extract_fact_facets(fd, run_context=None):
    rc = run_context if isinstance(run_context, dict) else {}
    p = fd.get("parameters") or {}
    models = set(rc.get("models") or ())
    langs, dirs = set(), set()
    for l in rc.get("languages") or ():
        ls, _ = _language_parts([l])
        langs.update(ls)
    for d in rc.get("directions") or ():
        _, ds = _language_parts([d])
        dirs.update(ds)
    domains = set()
    deployments = set()
    method_names = set()

    # Plan-level parameter facts first, then node-level (node is more specific).
    for container in (p.get("plan"), p.get("node"), p.get("effective"), p.get("inputs")):
        if not isinstance(container, dict):
            continue
        _collect_model_ids(container, models)
        for k in ("languages", "language"):
            if isinstance(container.get(k), list):
                ls, ds = _language_parts(container[k])
                langs.update(ls)
                dirs.update(ds)
            elif isinstance(container.get(k), str):
                ls, ds = _language_parts([container[k]])
                langs.update(ls)
                dirs.update(ds)
        for k in ("direction", "directions"):
            v = container.get(k)
            vals = v if isinstance(v, list) else ([v] if isinstance(v, str) else [])
            for vv in vals:
                ls, ds = _language_parts([vv])
                langs.update(ls)
                dirs.update(ds)
        for k in ("domain",):
            if isinstance(container.get(k), str) and container[k].strip():
                domains.add(container[k].strip())
        for k in ("deployment", "deployment_target", "target_deployment"):
            if isinstance(container.get(k), str) and container[k].strip():
                deployments.add(container[k].strip())
        mref = container.get("method") or container.get("method_id")
        if isinstance(mref, str):
            method_names.add(mref)
        elif isinstance(mref, dict) and isinstance(mref.get("id"), str):
            method_names.add(mref["id"])

    rc_domain = rc.get("domain")
    if domains:
        domain = sorted(domains)[0]
    elif isinstance(rc_domain, str) and rc_domain:
        domain = rc_domain
    else:
        domain = ""
    rc_dep = rc.get("deployment")
    deployment = sorted(deployments)[0] if deployments else (
        rc_dep if isinstance(rc_dep, str) else "")
    if not models and rc.get("model"):
        models.add(rc["model"])

    # Objective fallback facets from run_context are always relevant if present.
    for l in rc.get("objective_languages") or ():
        ls, _ = _language_parts([l])
        langs.update(ls)
    if not domain and isinstance(rc.get("objective_domain"), str):
        domain = rc["objective_domain"]
    if not deployment and isinstance(rc.get("objective_deployment"), str):
        deployment = rc["objective_deployment"]

    env = fd.get("environment") or {}
    snap = env.get("snapshot") if isinstance(env.get("snapshot"), dict) else {}
    hw_tags = set()
    gpu_names = []
    gpu = snap.get("gpu") if isinstance(snap.get("gpu"), dict) else {}
    devs = gpu.get("devices") if isinstance(gpu.get("devices"), list) else []
    for dev in devs:
        if isinstance(dev, dict):
            if isinstance(dev.get("name"), str) and dev["name"]:
                gpu_names.append(dev["name"])
                hw_tags.add(dev["name"].lower())
            if isinstance(dev.get("uuid"), str) and dev["uuid"]:
                hw_tags.add(dev["uuid"].lower())
    if isinstance(gpu.get("name"), str) and gpu["name"]:
        gpu_names.append(gpu["name"])
        hw_tags.add(gpu["name"].lower())
    rk = env.get("resource_kind")
    if isinstance(rk, str) and rk:
        hw_tags.add(rk.lower())
    cap_lvl = snap.get("capability_level")
    if isinstance(cap_lvl, str) and cap_lvl:
        hw_tags.add(cap_lvl.lower())
    if isinstance(env.get("device_uuid"), str) and env["device_uuid"]:
        hw_tags.add(env["device_uuid"].lower())
    if not gpu_names and not rk and rc.get("hardware"):
        hw_tags.update(str(h).lower() for h in rc["hardware"] if isinstance(h, str))

    hardware_label = gpu_names[0] if gpu_names else (
        ("CPU / " + rk) if rk == "cpu" else (str(rk).upper() if rk else "未知"))
    v = fd.get("versions") or {}
    template_id = v.get("template_id") or rc.get("template_id")
    mrefs = v.get("method_ref") if isinstance(v.get("method_ref"), dict) else {}
    if isinstance(mrefs.get("id"), str):
        method_names.add(mrefs["id"])

    return {
        "models": sorted(models),
        "languages": sorted(langs),
        "directions": sorted(dirs),
        "domain": domain,
        "deployment": deployment,
        "hardware_tags": sorted(hw_tags),
        "gpu_names": sorted(set(gpu_names)),
        "hardware_label": hardware_label,
        "template_id": template_id,
        "methods": sorted(method_names),
    }


def _filter_exclusions(item_facets, fd, freshness, filters, query_blob):
    reasons = []
    if filters.get("model"):
        m = filters["model"].strip().lower()
        hay = " ".join(item_facets["models"]).lower()
        if m not in hay:
            reasons.append("MODEL_MISMATCH")
    if filters.get("language"):
        ok_all = True
        for lf in filters["language"]:
            lfl = lf.lower()
            if "-" in lfl:
                parts = [p for p in lfl.split("-") if p]
                if lfl not in [d.lower() for d in item_facets["directions"]] and not all(
                        p in [x.lower() for x in item_facets["languages"]] for p in parts):
                    ok_all = False
                    break
            else:
                if lfl not in [x.lower() for x in item_facets["languages"]] and not any(
                        lfl == d.lower() for d in item_facets["directions"]):
                    ok_all = False
                    break
        if not ok_all:
            reasons.append("LANGUAGE_MISMATCH")
    if filters.get("domain"):
        d = filters["domain"].strip().lower()
        if d not in item_facets["domain"].lower():
            reasons.append("DOMAIN_MISMATCH")
    if filters.get("hardware"):
        h = filters["hardware"].strip().lower()
        tags = [t.lower() for t in item_facets["hardware_tags"]]
        if not any(h in t for t in tags):
            reasons.append("HARDWARE_MISMATCH")
    if filters.get("deployment"):
        dep = filters["deployment"].strip().lower()
        if dep not in item_facets["deployment"].lower():
            reasons.append("DEPLOYMENT_MISMATCH")
    if filters.get("method"):
        mm = filters["method"].strip().lower()
        if not any(mm in m.lower() for m in item_facets["methods"]):
            reasons.append("METHOD_MISMATCH")
    if filters.get("template_id"):
        tid = filters["template_id"]
        if item_facets.get("template_id") != tid:
            reasons.append("TEMPLATE_ID_MISMATCH")
    if filters.get("require_fresh_hardware") and freshness.get("state") != "FRESH":
        reasons.append("STALE_HARDWARE_EXCLUDED")
    return reasons


# ---------------------------------------------------------------------------
# Pure retrieval: plan-scoped view & project-global search
# ---------------------------------------------------------------------------

def _safe_versions(fd):
    v = fd.get("versions") or {}
    out = {}
    for k in ("plan_digest", "plan_revision_id", "template_id", "template_revision",
              "template_digest", "protocol_digest"):
        val = v.get(k)
        if isinstance(val, (str, int)) and (type(val) is not int or val >= 0):
            out[k] = val
    mr = v.get("method_ref")
    if isinstance(mr, dict):
        out["method_ref"] = {kk: mr[kk] for kk in ("id", "revision", "digest", "kind")
                             if kk in mr and isinstance(mr[kk], (str, int))}
    return out


def _build_fact_item(fd, run_context, filters, freshness, now):
    polarity, pkind = fact_polarity(fd)
    facets = extract_fact_facets(fd, run_context)
    cand_params = _param_scalars(fd)
    m = fd.get("metrics") or {}
    values = m.get("values") if isinstance(m.get("values"), dict) else {}
    metrics_values = {k: v for k, v in values.items() if type(v) in (int, float) and _is_finite_number(v)}
    safe_params = redact_template_payload(fd.get("parameters") or {})["clean"]
    plan_dg = (fd.get("versions") or {}).get("plan_digest")
    plan_id = (run_context or {}).get("plan_id") or (fd.get("versions") or {}).get("plan_revision_id")
    failure = fd.get("failure") if isinstance(fd.get("failure"), dict) else None
    safe_failure = None
    if failure is not None:
        safe_failure = {
            "code": redact_text_secrets_and_paths(str(failure.get("code") or ""), max_len=120),
            "detail": redact_text_secrets_and_paths(str(failure.get("detail") or ""), max_len=300),
        }
    item = {
        "kind": "fact",
        "fact_id": fd["fact_id"], "fact_digest": fd["fact_digest"],
        "project_id": fd["project_id"], "run_id": fd["run_id"], "task_id": fd["task_id"],
        "attempt": fd["attempt"], "subject_kind": fd["subject_kind"],
        "status": fd["status"], "settled": fd["settled"], "policy_skip": fd["policy_skip"],
        "invalidated": fd["invalidated"], "polarity": polarity, "polarity_kind": pkind,
        "quality_status": m.get("quality_status"), "quality_outcome": m.get("quality_outcome"),
        "negative_reasons": list(m.get("negative_reasons") or []),
        "metrics_values": metrics_values, "parameters": safe_params,
        "candidate_parameters": cand_params, "versions": _safe_versions(fd),
        "facets": facets, "freshness": freshness, "hardware_label": facets["hardware_label"],
        "plan_id": plan_id, "plan_digest": plan_dg, "failure": safe_failure,
        "source_event_sequences": list(fd.get("source_event_sequences") or [])[:32],
        "first_event_sequence": (fd.get("recovery") or {}).get("first_event_sequence", 0),
        "ref": {"kind": "fact", "id": fd["fact_id"], "digest": fd["fact_digest"],
                "project_id": fd["project_id"]},
    }
    return item, (polarity, pkind, facets, cand_params, safe_failure)


def _objective_constraint_filters(norm_obj, *, include_domain=True):
    langs = norm_obj.get("directions") or norm_obj.get("languages") or []
    d = norm_obj.get("domain") if include_domain else None
    return {
        "model": norm_obj.get("model") or None,
        "language": list(langs) if langs else [],
        "domain": d if isinstance(d, str) and d.strip() else None,
        "hardware": norm_obj.get("hardware") or None,
        "deployment": norm_obj.get("deployment") if norm_obj.get("deployment") else None,
        "require_fresh_hardware": False,
    }


def retrieve_facts(objective, facts, *, project_id=None, filters=None, scope="global",
                   plan_id=None, plan_digests=None, run_contexts=None, now=None,
                   default_ttl_seconds=DEFAULT_TTL_SECONDS, relax_objective_domain=False,
                   apply_objective_defaults=True):
    """Plan-scoped ("plan") or project-global ("global") Fact retrieval with filters.

    Objective core fields constrain similarity by default (AND-combined with explicit
    `filters`). Explicit `filters` are never relaxed. Cross-project Facts raise
    `FieldError(code="CROSS_PROJECT_EVIDENCE")`.
    """
    norm_obj = normalize_objective(objective, project_id=project_id)
    eff_pid = project_id or norm_obj.get("project_id")
    nf = normalize_advisor_filters(filters)
    of = (_objective_constraint_filters(norm_obj, include_domain=not relax_objective_domain)
          if apply_objective_defaults else
          _objective_constraint_filters({}, include_domain=False))
    if scope not in ("global", "plan"):
        _fail("scope", "scope must be 'global' or 'plan'", "INVALID_VIEW_SCOPE")
    pd_set = {str(x) for x in (plan_digests or ()) if isinstance(x, str) and x}
    if scope == "plan" and not (plan_id or pd_set):
        _fail("scope", "plan scope requires plan_id or plan_digests", "PLAN_SCOPE_REQUIRED")

    if facts is None or isinstance(facts, (str, bytes, dict)):
        _fail("facts", "facts must be an iterable of 09A Fact dicts/objects", "INVALID_FACTS_INPUT")

    validated = []
    seen = {}
    for raw in facts:
        f = validate_fact(raw)
        fd = f.to_dict()
        if eff_pid is not None and fd["project_id"] != eff_pid:
            _fail("facts", f"cross-project fact {fd['project_id']!r} in {eff_pid!r} scope",
                  "CROSS_PROJECT_EVIDENCE")
        eff_pid = eff_pid or fd["project_id"]
        if fd["fact_id"] not in seen:
            seen[fd["fact_id"]] = True
            validated.append(fd)
    validated.sort(key=lambda x: (x["recovery"]["first_event_sequence"], x["fact_id"]))

    rcs = run_contexts if isinstance(run_contexts, dict) else {}
    items, excluded = [], []
    reason_counts = {}
    obj_reason_counts = {}
    in_scope_cnt = 0

    def exclude_one(entry, reasons, obj_reasons=()):
        for r in reasons:
            reason_counts[r] = reason_counts.get(r, 0) + 1
        for r in obj_reasons:
            obj_reason_counts[r] = obj_reason_counts.get(r, 0) + 1
        if len(excluded) < 100:
            excluded.append({"fact_id": entry["fact_id"], "run_id": entry["run_id"],
                             "task_id": entry["task_id"], "reasons": sorted(set(reasons)),
                             "objective_reasons": sorted(set(obj_reasons)),
                             "hardware_label": entry["hardware_label"], "polarity": entry["polarity"]})

    for fd in validated:
        rc = rcs.get(fd["run_id"]) if isinstance(rcs.get(fd["run_id"]), dict) else {}
        fr = hardware_freshness(fd.get("environment"), now=now, default_ttl_seconds=default_ttl_seconds)
        item, (_, _, facets, _, _) = _build_fact_item(fd, rc, nf, fr, now)
        in_plan = True
        if scope == "plan":
            v_pd = (fd.get("versions") or {}).get("plan_digest")
            v_prid = (fd.get("versions") or {}).get("plan_revision_id")
            in_plan = bool(
                (v_pd is not None and v_pd in pd_set)
                or (plan_id is not None and (v_prid == plan_id or rc.get("plan_id") == plan_id
                                             or fd.get("plan_id") == plan_id))
            )
        if not in_plan:
            exclude_one(item, ["OUTSIDE_PLAN_SCOPE"])
            continue
        in_scope_cnt += 1
        obj_reasons = _filter_exclusions(facets, fd, fr, of, "") if apply_objective_defaults else []
        item["domain_match"] = ("DOMAIN_MISMATCH" not in obj_reasons)
        reasons = _filter_exclusions(facets, fd, fr, nf, "")
        all_reasons = list(dict.fromkeys(obj_reasons + reasons))
        if nf.get("outcome") and item["polarity"] != nf["outcome"]:
            all_reasons.append("OUTCOME_MISMATCH")
        if nf.get("query"):
            q = nf["query"].lower()
            blob = " ".join([
                fd["task_id"], fd["status"], item["polarity"], facets["domain"],
                facets["deployment"], facets["hardware_label"], " ".join(facets["models"]),
                str(item_facets_template(facets)), canonical(item["candidate_parameters"]).decode("utf-8"),
                " ".join(item["negative_reasons"]),
            ]).lower()
            if q not in blob and "QUERY_TEXT_MISMATCH" not in all_reasons:
                all_reasons.append("QUERY_TEXT_MISMATCH")
        if all_reasons:
            exclude_one(item, all_reasons, obj_reasons)
        else:
            items.append(item)

    items.sort(key=lambda x: (x["first_event_sequence"], x["fact_id"]))
    matched_count = len(items)
    stale_count = sum(1 for i in items if i["freshness"]["stale"])
    body = {
        "scope": R6_RETRIEVAL_SCOPE, "view_scope": scope, "project_id": eff_pid,
        "plan_id": plan_id, "filters": nf, "objective_filters": of,
        "domain_relaxed": bool(relax_objective_domain),
        "scanned_fact_count": len(validated), "in_scope_fact_count": in_scope_cnt,
        "matched_count": matched_count, "similar_count": matched_count,
        "no_similar_experience": matched_count == 0, "items": items,
        "excluded_count": len(validated) - matched_count, "excluded": excluded,
        "exclusion_reason_counts": reason_counts,
        "objective_exclusion_reason_counts": obj_reason_counts,
        "stale_matched_count": stale_count,
        "notice": ("无相似项：当前过滤条件与查看范围内未检索到相似事实，明示无相似项，不编造证据。"
                   if matched_count == 0 else
                   f"检索到 {matched_count} 条匹配事实（项目内范围，跨项目已隔离）。"),
    }
    body["retrieval_digest"] = digest(body)
    return body


def item_facets_template(facets):
    return facets.get("template_id") or ""


# ---------------------------------------------------------------------------
# Advice core: promotion, contradiction, stale hardware, rejection, 08A, refs
# ---------------------------------------------------------------------------

def _default_llm_descriptor():
    return {
        "mode": "DETERMINISTIC_OFFLINE", "real_llm": "NOT_RUN", "llm_called": False,
        "external_llm_called": False, "paid_api_called": False,
        "provider_label": "deterministic-offline-rules",
    }


def _advice_safety():
    return {
        "runnable": False, "training_authorized": False, "training_admission_granted": False,
        "auto_apply": False, "auto_execute": False, "auto_executed": False,
        "model_replaced": False, "adoption": "NOT_DETERMINED",
        "requires_user_confirmation": True, "requires_fresh_preflight": True,
        "preflight_required": True,
    }


def _fact_citation(item, *, role, polarity, usable, reason):
    return {
        "kind": "fact", "project_id": item["project_id"], "id": item["fact_id"],
        "fact_id": item["fact_id"], "digest": item["fact_digest"],
        "fact_digest": item["fact_digest"], "run_id": item["run_id"],
        "task_id": item["task_id"], "attempt": item["attempt"],
        "polarity": polarity, "role": role, "usable_for_support": bool(usable), "reason": reason,
    }


def _counterexample_item(item, *, context_note, mismatch_reasons=None):
    return {
        "evidence_kind": "FACT_NEGATIVE", "kind": "FACT_NEGATIVE",
        "project_id": item["project_id"],
        "fact_id": item["fact_id"], "fact_digest": item["fact_digest"],
        "run_id": item["run_id"], "task_id": item["task_id"], "attempt": item["attempt"],
        "polarity": "negative", "polarity_kind": item["polarity_kind"],
        "status": item["status"], "quality_status": item["quality_status"],
        "quality_outcome": item["quality_outcome"],
        "reasons": list(item["negative_reasons"] or [item["polarity_kind"]]),
        "negative_reasons": list(item["negative_reasons"]),
        "candidate_parameters": _jcopy(item["candidate_parameters"]),
        "hardware_label": item["hardware_label"],
        "freshness_state": item["freshness"]["state"],
        "context_match": context_note, "mismatch_reasons": list(mismatch_reasons or []),
    }


def _budget_sig(item):
    p = (item.get("parameters") or {}).get("plan")
    if not isinstance(p, dict):
        p = {}
    out = {}
    for k in ("max_steps", "token_budget", "max_tokens", "batch_size"):
        v = p.get(k)
        if type(v) in (int, float) and _is_finite_number(v):
            out[k] = v
    return out


def _same_condition_for(pos_item, neg_item):
    """Context comparability for counterexamples (task, model, hardware, protocol, budget)."""
    reasons = []
    if pos_item.get("task_id") != neg_item.get("task_id"):
        reasons.append("TASK_MISMATCH")
    pf = pos_item.get("facets") or {}
    nf = neg_item.get("facets") or {}
    pm, nm = set(pf.get("models") or ()), set(nf.get("models") or ())
    if (pm or nm) and not (pm & nm):
        reasons.append("MODEL_MISMATCH")
    pg = {str(g).lower() for g in (pf.get("gpu_names") or ())}
    ng = {str(g).lower() for g in (nf.get("gpu_names") or ())}
    if (pg or ng) and not (pg & ng):
        reasons.append("HARDWARE_MISMATCH")
    pa = next((t for t in ("cpu", "gpu") if t in (pf.get("hardware_tags") or ())), None)
    nb = next((t for t in ("cpu", "gpu") if t in (nf.get("hardware_tags") or ())), None)
    if pa and nb and pa != nb:
        reasons.append("HARDWARE_MISMATCH")
    pp = (pos_item.get("versions") or {}).get("protocol_digest")
    np = (neg_item.get("versions") or {}).get("protocol_digest")
    if (pp is not None or np is not None) and pp != np:
        reasons.append("PROTOCOL_MISMATCH")
    if _budget_sig(pos_item) != _budget_sig(neg_item):
        reasons.append("BUDGET_MISMATCH")
    return (not reasons), reasons


def _verify_and_normalize_evaluations(evaluations, project_id):
    out = []
    for ev in evaluations or ():
        if not isinstance(ev, dict):
            _fail("evaluations", "evaluation must be a dict", "INVALID_EVALUATION")
        ev_pid = ev.get("project_id")
        if not isinstance(ev_pid, str) or not ev_pid.strip():
            _fail("evaluations", "08A evaluation requires project_id attribution",
                  "EVALUATION_PROJECT_MISSING")
        if project_id is not None and ev_pid != project_id:
            _fail("evaluations", "cross-project 08A evaluation", "CROSS_PROJECT_EVALUATION")
        scs = ev.get("scorecards")
        dec = ev.get("decision")
        if not isinstance(scs, list) or not isinstance(dec, dict):
            _fail("evaluations", "evaluation requires scorecards list and decision dict",
                  "INVALID_EVALUATION")
        from ..evaluation.independent import verify_scorecard_digest
        for sc in scs:
            sc_pid = sc.get("project_id")
            if isinstance(sc_pid, str) and sc_pid and sc_pid != ev_pid:
                _fail("evaluations", "scorecard inner project_id differs from evaluation",
                      "CROSS_PROJECT_EVALUATION")
            mref = sc.get("model_ref") if isinstance(sc.get("model_ref"), dict) else {}
            if isinstance(mref.get("project_id"), str) and mref["project_id"] and mref["project_id"] != ev_pid:
                _fail("evaluations", "scorecard model_ref project_id differs from evaluation",
                      "CROSS_PROJECT_EVALUATION")
            try:
                verify_scorecard_digest(sc)
            except Exception as exc:
                _fail("evaluations", f"08A scorecard digest verification failed: {exc}",
                      "SCORECARD_DIGEST_MISMATCH")
        dd = dec.get("decision_digest")
        if not isinstance(dd, str) or not _is_hex64(dd):
            _fail("evaluations", "08A decision_digest is required (hex64)", "DECISION_DIGEST_MISSING")
        expected_dd = digest({k: v for k, v in dec.items() if k != "decision_digest"})
        if expected_dd != dd:
            _fail("evaluations", "08A decision_digest mismatch (tampered decision)",
                  "DECISION_DIGEST_MISMATCH")
        dec_pid = dec.get("project_id")
        if isinstance(dec_pid, str) and dec_pid and dec_pid != ev_pid:
            _fail("evaluations", "decision inner project_id differs from evaluation",
                  "CROSS_PROJECT_EVALUATION")
        sc_digs = [sc["scorecard_digest"] for sc in scs]
        outcome = str(dec.get("outcome") or "")
        adoption = str(dec.get("adoption") or "NOT_DETERMINED")
        comparable = dec.get("comparable") is not False and outcome != "INCOMPARABLE"
        if outcome in _08A_POSITIVE_OUTCOMES and dec.get("decision") == "RECOMMEND_CANDIDATE" and comparable:
            epol = "positive"
        elif outcome in _08A_NEGATIVE_OUTCOMES or (comparable and dec.get("decision") == "RETAIN_BASELINE"
                                                  and outcome not in ("SINGLE_MODEL_ONLY",)):
            epol = "negative"
        else:
            epol = "context"
        model_hay = []
        for sc in scs:
            for k in ("label", "model_digest"):
                if isinstance(sc.get(k), str):
                    model_hay.append(sc[k].lower())
        for k in ("baseline_model_digest", "recommended_model_digest", "retained_model_digest"):
            if isinstance(dec.get(k), str):
                model_hay.append(dec[k].lower())
        out.append({
            "raw": ev, "project_id": ev_pid, "evaluation_id": ev.get("evaluation_id"),
            "decision_digest": dd, "decision": dec, "scorecards": scs,
            "scorecard_digests": sc_digs, "outcome": outcome, "decision_action": dec.get("decision"),
            "adoption": adoption, "comparable": comparable, "polarity": epol,
            "model_hay": sorted(set(model_hay)),
            "reasons": _redact_text_list(dec.get("reasons") or dec.get("rationale") or []),
        })
    return out


def _normalize_rejections(rejections, project_id, scope_digest):
    out_keys, out_ids, records = set(), set(), []
    # Fail closed on missing expected scope: never cross-target suppress.
    if not isinstance(scope_digest, str) or not scope_digest.strip():
        return out_keys, out_ids, records
    for r in rejections or ():
        if not isinstance(r, dict):
            continue
        rpid = r.get("project_id")
        if not isinstance(rpid, str) or not rpid.strip():
            _fail("rejections", "rejection decision requires project_id", "REJECTION_PROJECT_MISSING")
        if project_id is not None and rpid != project_id:
            _fail("rejections", "cross-project rejection decision", "CROSS_PROJECT_REJECTION")
        if r.get("decision", "REJECTED") != "REJECTED":
            continue
        rscope = r.get("scope_digest")
        if not isinstance(rscope, str) or not rscope.strip() or rscope != scope_digest:
            continue
        keys = [k for k in (r.get("suppressed_keys") or []) if isinstance(k, str)]
        ids = [i for i in (r.get("suppressed_ids") or []) if isinstance(i, str)]
        if r.get("suggestion_key") and r["suggestion_key"] not in keys and r["suggestion_key"] != "*":
            keys.append(r["suggestion_key"])
        if r.get("suggestion_id") and r["suggestion_id"] not in ids:
            ids.append(r["suggestion_id"])
        if r.get("suggestion_key") == "*":
            out_keys.add("*")
        out_keys.update(keys)
        out_ids.update(ids)
        records.append({
            "decision_id": r.get("decision_id"), "decision_digest": r.get("decision_digest"),
            "suggestion_key": r.get("suggestion_key"), "suggestion_id": r.get("suggestion_id"),
            "reason": redact_text_secrets_and_paths(str(r.get("reason") or ""), max_len=500),
            "created_at": r.get("created_at"),
            "suppressed_keys": sorted(set(keys)), "suppressed_ids": sorted(set(ids)),
        })
    return out_keys, out_ids, records


def _cross_domain_hypotheses(fb_items, *, min_distinct_runs):
    """Build cross-domain reference hypotheses ONLY (promoted=False, suggested=False)."""
    pairs = sorted({
        (i["task_id"], k) for i in fb_items
        if i.get("polarity") == "POSITIVE" and i.get("freshness", {}).get("state") == "FRESH"
        for k in (i.get("candidate_parameters") or {})
        if _is_suggest_target_key(k)
    })
    out = []
    for task_id, p in pairs:
        members = [i for i in fb_items
                   if i["task_id"] == task_id and i.get("polarity") == "POSITIVE"
                   and i.get("freshness", {}).get("state") == "FRESH"
                   and p in (i.get("candidate_parameters") or {})]
        groups = {}
        for it in members:
            vk = canonical(it["candidate_parameters"][p]).decode("utf-8")
            groups.setdefault(vk, []).append(it)
        for vk in sorted(groups.keys()):
            supporters = sorted(groups[vk], key=lambda x: (x["run_id"], x["fact_id"]))
            sample_v = supporters[0]["candidate_parameters"][p]
            sup_runs = sorted({i["run_id"] for i in supporters})
            out.append({
                "kind": "CROSS_DOMAIN_REFERENCE_HYPOTHESIS", "stage": "HYPOTHESIS",
                "field": p, "parameter": p, "task_id": task_id, "scope_task": task_id,
                "value": sample_v, "promoted": False, "suggested": False,
                "distinct_run_count": len(sup_runs), "sample_count": len(supporters),
                "run_count": len(sup_runs), "required_distinct_runs": min_distinct_runs,
                "domain_fallback": True, "cross_domain_reference_only": True,
                "reason_codes": ["OBJECTIVE_DOMAIN_FALLBACK", "CROSS_DOMAIN_REFERENCE_ONLY"],
                "reasons": ["目标领域无相似经验；跨领域事实仅在显式 allow_domain_fallback 下作为参考假设列出，"
                            "不生成激活建议、不晋级、须人工核对领域与硬件差异"],
                "source_run_ids": sup_runs,
                "fact_ids": sorted(i["fact_id"] for i in supporters),
                "runnable": False, "training_authorized": False,
            })
    out.sort(key=lambda h: (h["task_id"], h["field"], canonical(h["value"]).decode("utf-8")))
    return out


def _safe_param_defaults(mapping):
    if not isinstance(mapping, dict):
        return {}
    out = {}
    for k, v in mapping.items():
        if not isinstance(k, str) or k == "seed" or _is_internal_param_key(k) or _key_category(k) is not None:
            continue
        if (type(v) in (int, float) and _is_finite_number(v)) or type(v) is bool or (
                isinstance(v, str) and not _string_is_forbidden_value(v) and not _has_inline_secret(v)
                and len(v) <= 120):
            out[k] = v
    return out


def advise_from_objective_facts(
    objective, facts, *, project_id=None, filters=None, scope="global", plan_id=None,
    plan_digests=None, run_experiences=None, evaluations=None, rejections=None,
    run_contexts=None, baseline_parameters=None, current_parameters=None, now=None,
    min_distinct_runs=MIN_DISTINCT_RUNS_DEFAULT, default_ttl_seconds=DEFAULT_TTL_SECONDS,
    require_semantic_complete=False, llm_descriptor=None, include_evaluations=True,
    chat_session_id=None, chat_intent=None, allow_domain_fallback=False,
):
    """Pure `objective + facts -> Advice + refs` with L2 canonical `advice_digest`.

    Rules (fail-closed):
      - Objective model/language/domain/direction/hardware/deployment hard-filter similarity
        by default (explicit `filters` narrow further). Domain is strict by default: zero
        in-domain match yields `NO_SIMILAR_EVIDENCE`, `no_similar_experience=True`,
        `suggestions=[]` (consistent with search). Cross-domain reference is ONLY available
        via explicit opt-in `allow_domain_fallback=True` and lists reference hypotheses ONLY
        (`state="NO_SIMILAR_EVIDENCE"`, `no_similar_experience=True`, `suggestions=[]`).
      - Only `freshness.state == "FRESH"` facts count as positive support (`UNKNOWN` or
        `STALE` never promote). Without finite `now` nothing is FRESH -> nothing promotes.
      - Promotion per `(task_id, parameter, value)` on >= `min_distinct_runs` distinct runs.
        Value contradictions only block THAT value when fresh negative facts match task,
        model, hardware, protocol and budget conditions. Unchanged values (`changes_current
        == False`) are marked `UNCHANGED` in assessments, never active `SUGGESTED`.
      - Rejections bind `(project_id, model, hardware, core objective)` and specific
        `suggestion_key`/`suggestion_id`. Rejection never mutates facts or evidence refs.
      - `advice_digest` is the L2 canonical digest excluding only self `advice_digest` and
        wall-only `evaluated_at`/`age_seconds` and Chat routing metadata (floats normalized).
    """
    if not (type(min_distinct_runs) is int and min_distinct_runs >= 1):
        _fail("min_distinct_runs", "min_distinct_runs must be int >= 1", "INVALID_MIN_RUNS")
    if type(require_semantic_complete) is not bool or type(include_evaluations) is not bool:
        _fail("flags", "require_semantic_complete/include_evaluations must be bool", "INVALID_FLAG")
    if type(allow_domain_fallback) is not bool:
        _fail("flags", "allow_domain_fallback must be bool", "INVALID_FLAG")

    norm_obj = normalize_objective(objective, project_id=project_id)
    eff_pid = project_id or norm_obj.get("project_id")
    nf = normalize_advisor_filters(filters)

    retr_strict = retrieve_facts(
        norm_obj, facts, project_id=eff_pid, filters=nf, scope=scope, plan_id=plan_id,
        plan_digests=plan_digests, run_contexts=run_contexts, now=now,
        default_ttl_seconds=default_ttl_seconds, relax_objective_domain=False,
        apply_objective_defaults=True,
    )
    # Main advice/references always come from STRICT retrieval only (never cross-domain auto-promotion).
    domain_fallback = False
    cross_hyp = []
    retr = retr_strict
    if (allow_domain_fallback and retr_strict["matched_count"] == 0 and not nf.get("domain")
            and isinstance(norm_obj.get("domain"), str) and norm_obj["domain"].strip()):
        retr_fb = retrieve_facts(
            norm_obj, facts, project_id=eff_pid, filters=nf, scope=scope, plan_id=plan_id,
            plan_digests=plan_digests, run_contexts=run_contexts, now=now,
            default_ttl_seconds=default_ttl_seconds, relax_objective_domain=True,
            apply_objective_defaults=True,
        )
        if retr_fb["matched_count"] > 0:
            cross_hyp = _cross_domain_hypotheses(retr_fb["items"], min_distinct_runs=min_distinct_runs)
            domain_fallback = bool(cross_hyp)

    eff_pid = retr["project_id"]
    objective_digest = digest(norm_obj)
    eff_model = (nf.get("model") or norm_obj.get("model") or "")
    eff_hw = (nf.get("hardware") or norm_obj.get("hardware") or "")
    objective_core = {
        "languages": list(norm_obj["languages"]), "directions": list(norm_obj["directions"]),
        "domain": norm_obj["domain"].strip().lower(), "deployment": norm_obj["deployment"].strip().lower(),
        "model": eff_model.strip().lower(), "hardware": eff_hw.strip().lower(),
    }
    rejection_scope_digest = digest({"project_id": eff_pid, "objective_core_digest": digest(objective_core)})

    run_exps_valid = []
    for rx in run_experiences or ():
        r = validate_run_experience(rx)
        if eff_pid is not None and r.project_id != eff_pid:
            _fail("run_experiences", "cross-project RunExperience in advice input",
                  "CROSS_PROJECT_EVIDENCE")
        run_exps_valid.append(r.to_dict())

    ev_norm_all = _verify_and_normalize_evaluations(evaluations if include_evaluations else [], eff_pid)
    mfilter = nf.get("model") or norm_obj.get("model")
    ev_in = []
    for en in ev_norm_all:
        # Empty model_hay NEVER fails open when a model constraint is present.
        if mfilter and not any(mfilter.lower() in h for h in en["model_hay"]):
            continue
        ev_in.append(en)
    ev_in.sort(key=lambda en: en["decision_digest"])
    ev_in = ev_in[:50]
    pending_reviews = [
        {"evaluation_id": en["evaluation_id"], "decision_digest": en["decision_digest"],
         "outcome": en["outcome"], "reason": "SEMANTIC_REVIEW_PENDING", "project_id": eff_pid}
        for en in ev_in if en["outcome"] == "PENDING_REVIEW"
    ]
    semantic_blocked = bool(require_semantic_complete and pending_reviews)

    items = retr["items"]
    positive_fresh = [i for i in items if i["polarity"] == "POSITIVE" and i["freshness"]["state"] == "FRESH"]
    stale_pos_items = [i for i in items if i["polarity"] == "POSITIVE" and i["freshness"]["state"] == "STALE"]
    unknown_pos_items = [i for i in items if i["polarity"] == "POSITIVE" and i["freshness"]["state"] == "UNKNOWN"]
    negative_items = [i for i in items if i["polarity"] == "NEGATIVE" and not i["invalidated"]]
    fresh_neg_items = [i for i in negative_items if i["freshness"]["state"] == "FRESH"]

    no_similar = (retr["matched_count"] == 0)
    plan_observed_defaults = {}
    for it in reversed(items):
        psec = (it.get("parameters") or {}).get("plan")
        if isinstance(psec, dict):
            plan_observed_defaults = {**_safe_param_defaults(psec), **plan_observed_defaults}
    baseline_params = {**plan_observed_defaults, **_safe_param_defaults(baseline_parameters)}
    current_params = {**baseline_params, **_safe_param_defaults(current_parameters)}

    rj_keys, rj_ids, rj_records = _normalize_rejections(rejections, eff_pid, rejection_scope_digest)

    task_param_pairs = sorted({
        (i["task_id"], k) for i in positive_fresh for k in i["candidate_parameters"]
        if _is_suggest_target_key(k)
    })
    def assess_key(tid, p):
        # Stable task-qualified key: never changes with how many tasks contain `p`.
        return f"{tid}.{p}"

    assessments = {}
    suggestions = []
    hypotheses = []
    contradictions = []
    used_assess_keys = set()

    for task_id, p in task_param_pairs:
        akey = assess_key(task_id, p)
        used_assess_keys.add(akey)
        pool = [i for i in positive_fresh if i["task_id"] == task_id and p in i["candidate_parameters"]]
        task_neg_all = [n for n in negative_items if n["task_id"] == task_id]
        task_fresh_neg = [n for n in task_neg_all if n["freshness"]["state"] == "FRESH"]
        groups = {}
        for it in pool:
            vk = canonical(it["candidate_parameters"][p]).decode("utf-8")
            groups.setdefault(vk, []).append(it)

        cur_v = current_params.get(p, baseline_params.get(p))
        preset_v = baseline_params.get(p, cur_v)
        disagree_values = []
        candidate_recs = []
        noop_pool = []
        any_partial_run_support = False
        value_contradicted_count = 0

        for vk in sorted(groups.keys()):
            supporters = sorted(groups[vk], key=lambda x: (x["run_id"], x["fact_id"]))
            sup_runs = sorted({i["run_id"] for i in supporters})
            sample_v = supporters[0]["candidate_parameters"][p]
            pos_ref = supporters[0]

            # Negative items for this parameter on same task, each honestly context-labeled.
            rel_negs = [ni for ni in task_neg_all if p in ni["candidate_parameters"]]
            if not rel_negs:
                rel_negs = task_neg_all
            ce_for_val = []
            n_same = []
            for ni in rel_negs[:30]:
                cond_ok, mm_reasons = _same_condition_for(pos_ref, ni)
                ni_has_p = p in ni["candidate_parameters"]
                same_val = ni_has_p and (canonical(ni["candidate_parameters"][p]).decode("utf-8") == vk)
                is_fresh_blocker = (cond_ok and same_val and ni in fresh_neg_items
                                    and all(_same_condition_for(s, ni)[0] for s in supporters))
                if cond_ok and same_val:
                    ctx_note = "MATCHED_VALUE_AND_CONDITIONS"
                elif cond_ok:
                    ctx_note = "MATCHED_CONDITIONS_DIFFERENT_VALUE"
                else:
                    ctx_note = "DIFFERENT_CONDITION_RISK_CONTEXT"
                ce_item = _counterexample_item(ni, context_note=ctx_note, mismatch_reasons=mm_reasons)
                ce_item["parameter"] = p
                ce_item["observed_value"] = ni["candidate_parameters"].get(p)
                ce_item["blocks_same_value_support"] = bool(is_fresh_blocker)
                ce_for_val.append(ce_item)
                if is_fresh_blocker:
                    n_same.append(ni)

            if n_same:
                value_contradicted_count += 1
                contradictions.append({
                    "parameter": p, "task_id": task_id, "value": sample_v,
                    "reason": "POSITIVE_AND_NEGATIVE_SAME_CONDITION_VALUE",
                    "positive_fact_ids": sorted(i["fact_id"] for i in supporters),
                    "negative_fact_ids": sorted({i["fact_id"] for i in n_same}),
                    "positive_run_ids": sup_runs,
                    "negative_run_ids": sorted({i["run_id"] for i in n_same}),
                })

            skey = f"param:{task_id}:{p}={vk}"
            sid = digest({
                "scope": R6_ADVICE_SCOPE, "advice_version": R6_ADVICE_VERSION,
                "project_id": eff_pid, "rejection_scope_digest": rejection_scope_digest,
                "suggestion_key": skey, "objective_digest": objective_digest,
            })
            sources = [{
                "fact_id": i["fact_id"], "fact_digest": i["fact_digest"], "run_id": i["run_id"],
                "source_run_id": i["run_id"], "task_id": i["task_id"], "seed": i["candidate_parameters"].get("seed"),
                "value": sample_v, "polarity": "positive", "hardware_label": i["hardware_label"],
                "freshness_state": i["freshness"]["state"],
            } for i in supporters]

            seeds = sorted({s["seed"] for s in sources if type(s.get("seed")) is int})
            rec = {
                "suggestion_id": sid, "suggestion_key": skey, "kind": "PARAMETER_VALUE",
                "field": p, "parameter": p, "task_id": task_id, "scope_task": task_id,
                "value": sample_v, "suggested_value": sample_v,
                "current_value": cur_v, "preset_value": preset_v,
                "changes_current": (canonical(sample_v) != canonical(cur_v)),
                "overrides": {p: sample_v}, "task_overrides": {task_id: {p: sample_v}},
                "distinct_run_count": len(sup_runs), "run_count": len(sup_runs),
                "sample_count": len(supporters),
                "seed_count": len(seeds), "seeds": seeds,
                "sources": sources, "source_run_ids": sup_runs,
                "counterexamples": ce_for_val, "counterexample_count": len(ce_for_val),
                "domain_fallback": domain_fallback,
            }
            candidate_recs.append(rec)

            enough_runs = (len(sup_runs) >= min_distinct_runs)
            clean_value = (enough_runs and not n_same and not semantic_blocked)
            if clean_value and rec["changes_current"]:
                disagree_values.append((rec, (skey in rj_keys) or (sid in rj_ids)))
            elif clean_value and not rec["changes_current"]:
                noop_pool.append(rec)

            if (1 <= len(sup_runs) < min_distinct_runs) and not n_same:
                any_partial_run_support = True
                hypotheses.append({
                    "kind": "PARAMETER_HYPOTHESIS", "stage": "HYPOTHESIS", "field": p, "parameter": p,
                    "task_id": task_id, "scope_task": task_id,
                    "value": sample_v, "promoted": False, "suggested": False,
                    "distinct_run_count": len(sup_runs), "sample_count": len(supporters),
                    "run_count": len(sup_runs), "required_distinct_runs": min_distinct_runs,
                    "reason_codes": ["INSUFFICIENT_INDEPENDENT_RUNS"] + (["OBJECTIVE_DOMAIN_FALLBACK"] if domain_fallback else []),
                    "reasons": [f"仅 {len(sup_runs)} 个独立运行正向观察（需 ≥{min_distinct_runs} 个），单次观察不直升推荐"],
                    "source_run_ids": sup_runs,
                    "fact_ids": sorted(i["fact_id"] for i in supporters),
                })

        active_pool = [rec for rec, rj_hit in disagree_values if not rj_hit]
        rejected_pool = [rec for rec, rj_hit in disagree_values if rj_hit]
        all_same_cond_ce = [ce for ce in (active_pool[0]["counterexamples"] if active_pool else [])
                            if ce["context_match"].startswith("MATCHED_CONDITIONS")
                            or ce["context_match"] == "MATCHED_VALUE_AND_CONDITIONS"]
        cross_cond_ce = [ce for rec in active_pool for ce in rec["counterexamples"]
                         if ce["context_match"] == "DIFFERENT_CONDITION_RISK_CONTEXT"]

        row = {
            "field": p, "parameter": p, "task_id": task_id, "scope_task": task_id,
            "state": "UNKNOWN", "value": cur_v, "suggested_value": None,
            "current_value": cur_v, "preset_value": preset_v,
            "changes_current": False, "keep_preset": True,
            "distinct_run_count": max([0] + [len({i["run_id"] for i in groups[vk]}) for vk in groups]),
            "sample_count": sum(len(v) for v in groups.values()),
            "suggestion_id": None, "suggestion_key": None,
            "sources": [],
            "counterexamples": (active_pool[0]["counterexamples"] if active_pool else
                                (ce_for_val if groups else [])),
            "counterexample_count": 0,
            "rejected": False, "contradicted": (value_contradicted_count > 0),
            "value_contradicted_count": value_contradicted_count,
            "reason_codes": [], "explanation": "",
            "uncertainty": {"level": "UNKNOWN", "reasons": []},
            "runnable": False, "training_authorized": False,
        }
        row["counterexample_count"] = len(row["counterexamples"])

        # Attach rejected records of suppressed values to report-level rejected_suggestions list.
        # Rejection disclosure is independent of later evidence becoming contradictory: keep listing
        # user-suppressed candidates from `pool` (deduped by suggestion_key), while active_pool/state
        # safety gates above remain completely unchanged (still never SUGGESTED when contradicted).
        rej_from_pool = list(rejected_pool)
        seen_rej_sk = {rec["suggestion_key"] for rec in rej_from_pool}
        for rec in candidate_recs:
            suppressed_hit = (rec["suggestion_key"] in rj_keys) or (rec["suggestion_id"] in rj_ids)
            if suppressed_hit and rec["suggestion_key"] not in seen_rej_sk:
                seen_rej_sk.add(rec["suggestion_key"])
                rej_from_pool.append(rec)
        for rec in rej_from_pool:
            rej_meta = next((r for r in rj_records if rec["suggestion_key"] in r["suppressed_keys"]
                             or (r["suggestion_id"] and r["suggestion_id"] == rec["suggestion_id"])),
                            rj_records[0] if rj_records else {})
            row_rec = {
                **rec, "state": "REJECTED", "stage": "REJECTED", "rejected": True,
                "suggested_value": None, "value": rec["value"], "fallback_value": cur_v,
                "kept_baseline_value": cur_v, "keep_preset": True,
                "rejection_id": rej_meta.get("decision_id"),
                "rejection_decision_digest": rej_meta.get("decision_digest"),
                "rejection_reason": rej_meta.get("reason") or "",
                "explanation": f"{p}={rec['value']} 建议已被用户拒绝，回退当前/基线 {cur_v} 并抑制自动再推荐。",
            }
            row.setdefault("_rejected_items", []).append(row_rec)

        if semantic_blocked and pool:
            row["reason_codes"] = ["EVALUATION_SEMANTIC_PENDING", "PRESET_RETAINED_UNKNOWN"]
            row["explanation"] = "08A 评测语义待审（PENDING_REVIEW），按严格语义门禁不给出参数建议，保留基线。"
            row["uncertainty"] = {"level": "UNKNOWN", "reasons": ["SEMANTIC_REVIEW_PENDING"]}
        elif len(active_pool) == 1:
            rec = active_pool[0]
            ureasons = []
            ulevel = "LOW"

            def bump(lv):
                nonlocal ulevel
                order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
                if order[lv] > order[ulevel]:
                    ulevel = lv

            same_cond_other_ce = [c for c in rec["counterexamples"] if c["context_match"] == "MATCHED_CONDITIONS_DIFFERENT_VALUE"]
            other_ce = [c for c in rec["counterexamples"] if c["context_match"] == "DIFFERENT_CONDITION_RISK_CONTEXT"]
            if same_cond_other_ce:
                bump("HIGH")
                ureasons.append("NONPOSITIVE_LOCAL_COUNTEREXAMPLES_AT_SAME_CONDITIONS")
            if other_ce:
                bump("MEDIUM")
                ureasons.append("COUNTEREXAMPLES_AT_DIFFERENT_HARDWARE_OR_CONDITION")
            if value_contradicted_count:
                bump("MEDIUM")
                ureasons.append("ALTERNATIVE_VALUE_CONTRADICTED_EXCLUDED")
            if rec["seed_count"] < 2:
                bump("MEDIUM")
                ureasons.append("SINGLE_SEED_SUPPORT")
            if domain_fallback:
                bump("MEDIUM")
                ureasons.append("OBJECTIVE_DOMAIN_FALLBACK")
            codes = ["MULTI_RUN_POSITIVE_VERIFIED"]
            if rejected_pool:
                codes.append("SOME_VALUES_REJECTED_BY_USER")
            if value_contradicted_count:
                codes.append("ALTERNATIVE_VALUE_CONTRADICTED_EXCLUDED")
            explanation = (
                f"任务 {task_id} 的 {p}={rec['value']} 由 {rec['distinct_run_count']} 个独立运行、"
                f"{rec['sample_count']} 条 FRESH 硬件快照上的正向质量 Fact 复验支持，匹配当前目标与过滤条件；"
                "仍需人工确认与新预检，不自动执行、不等于模型采纳。"
            )
            if domain_fallback:
                explanation += " 注意：本次检索使用了明示的目标领域降级（domain_fallback），跨领域差异须人工核对。"
            row.update({
                "state": "SUGGESTED", "value": cur_v, "suggested_value": rec["value"],
                "changes_current": True, "keep_preset": False,
                "suggestion_id": rec["suggestion_id"], "suggestion_key": rec["suggestion_key"],
                "sources": rec["sources"], "distinct_run_count": rec["distinct_run_count"],
                "sample_count": rec["sample_count"],
                "counterexamples": rec["counterexamples"], "counterexample_count": rec["counterexample_count"],
                "reason_codes": codes, "explanation": explanation,
                "uncertainty": {"level": ulevel, "reasons": ureasons},
            })
            s_out = {**rec, "stage": "RECOMMENDATION", "state": "SUGGESTED",
                     "traceable": True, "rejectable": True, "editable": True,
                     "auto_apply": False, "auto_execute": False, "runnable": False,
                     "training_authorized": False, "requires_user_confirmation": True,
                     "requires_fresh_preflight": True,
                     "uncertainty": row["uncertainty"], "explanation": row["explanation"]}
            suggestions.append(s_out)
        elif len(active_pool) > 1:
            row["reason_codes"] = ["PARAMETER_VALUE_DISAGREEMENT", "PRESET_RETAINED_UNKNOWN"]
            row["explanation"] = f"{p}（任务 {task_id}）有多个取值各自获得 ≥{min_distinct_runs} 个独立运行支持，存在分歧，不自动择值。"
            row["uncertainty"] = {"level": "HIGH", "reasons": ["PARAMETER_VALUE_DISAGREEMENT"]}
            for rec in active_pool:
                hypotheses.append({
                    "kind": "PARAMETER_HYPOTHESIS", "stage": "HYPOTHESIS", "field": p, "parameter": p,
                    "task_id": task_id, "scope_task": task_id,
                    "value": rec["value"], "promoted": False, "suggested": False,
                    "distinct_run_count": rec["distinct_run_count"], "sample_count": rec["sample_count"],
                    "run_count": rec["run_count"], "reason_codes": ["PARAMETER_VALUE_DISAGREEMENT"],
                    "source_run_ids": rec["source_run_ids"], "fact_ids": [s["fact_id"] for s in rec["sources"]],
                })
        else:
            if noop_pool and not rejected_pool:
                row["state"] = "UNCHANGED"
                row["reason_codes"] = ["VALUE_ALREADY_CURRENT", "NO_CHANGE_SUGGESTION_SUPPRESSED"]
                row["suggested_value"] = noop_pool[0]["value"]
                row["changes_current"] = False
                row["explanation"] = (
                    f"{p}（任务 {task_id}）的正向支持取值 {noop_pool[0]['value']} 与当前值 {cur_v} 相同"
                    "（changes_current=false），不生成激活变更建议，保留当前/基线。"
                )
                row["uncertainty"] = {"level": "LOW", "reasons": ["VALUE_ALREADY_CURRENT"]}
            else:
                codes = []
                if rejected_pool:
                    row["rejected"] = True
                    codes.append("SUGGESTION_REJECTED_BY_USER")
                if any_partial_run_support and pool:
                    codes.append("INSUFFICIENT_INDEPENDENT_RUNS")
                if pool and not any_partial_run_support and not rejected_pool and value_contradicted_count:
                    codes.append("CONTRADICTED_EVIDENCE")
                if not pool:
                    codes.append("NO_FRESH_POSITIVE_SUPPORT")
                codes.append("PRESET_RETAINED_UNKNOWN")
                row["reason_codes"] = codes
                if row["rejected"]:
                    row["explanation"] = f"{p}（任务 {task_id}）的建议已被用户拒绝，回退当前/基线 {cur_v}（事实与正反证据仍保留引用）。"
                elif value_contradicted_count and not rejected_pool:
                    row["explanation"] = f"{p}（任务 {task_id}）候选取值在同条件下存在相反证据冲突，不给出建议并保留当前/基线 {cur_v}。"
                elif any_partial_run_support:
                    row["explanation"] = f"{p}（任务 {task_id}）仅有单次观察或独立运行复验不足（<{min_distinct_runs} 个独立运行），不直升推荐，保留当前/基线 {cur_v}。"
                else:
                    row["explanation"] = f"{p}（任务 {task_id}）没有 FRESH 硬件快照上的正向质量 Fact 支持（可能缺失、未知或快照过期），保留当前/基线 {cur_v}。"
                row["uncertainty"] = {"level": "UNKNOWN", "reasons": list(codes)}
        assessments[akey] = row

    rejected_suggestions = []
    for a in assessments.values():
        for item in a.pop("_rejected_items", []):
            rejected_suggestions.append(item)
    suggestions.sort(key=lambda s: (s["field"], s.get("task_id") or ""))
    rejected_suggestions.sort(key=lambda s: (s["field"], s.get("task_id") or ""))
    if domain_fallback and cross_hyp:
        hypotheses.extend(cross_hyp)
    hypotheses.sort(key=lambda h: (h.get("task_id") or "", h.get("field") or "",
                                   canonical(h.get("value")).decode("utf-8")))
    assessments_out = {k: assessments[k] for k in sorted(assessments.keys())}
    contradictions.sort(key=lambda c: (c["parameter"], c.get("task_id") or "",
                                       canonical(c["value"]).decode("utf-8")))

    all_rcodes = []
    if contradictions:
        all_rcodes.append("CONTRADICTED_EVIDENCE")
    if stale_pos_items:
        all_rcodes.append("STALE_HARDWARE_EXCLUDED")
    if unknown_pos_items:
        all_rcodes.append("HARDWARE_FRESHNESS_UNKNOWN_EXCLUDED")
    if any(a["rejected"] for a in assessments_out.values()):
        all_rcodes.append("SUGGESTION_REJECTED_BY_USER")
    if domain_fallback:
        all_rcodes.extend(["OBJECTIVE_DOMAIN_FALLBACK", "CROSS_DOMAIN_REFERENCE_ONLY"])
    if hypotheses and any(h.get("stage") == "HYPOTHESIS" and "INSUFFICIENT_INDEPENDENT_RUNS" in h["reason_codes"]
                          for h in hypotheses):
        all_rcodes.append("INSUFFICIENT_INDEPENDENT_RUNS")
    if semantic_blocked:
        all_rcodes.append("EVALUATION_SEMANTIC_PENDING")
    if negative_items:
        all_rcodes.append("COUNTEREXAMPLES_CITED")

    keep_preset = not bool(suggestions)
    if no_similar:
        state = "NO_SIMILAR_EVIDENCE"
        reason_codes = ["NO_SIMILAR_EXPERIENCE", "PRESET_RETAINED_UNKNOWN"]
        notice = ("无相似经验（明示无相似项）：在当前模型/语言/领域/硬件/部署目标约束与过滤条件下没有可引用的"
                  "兼容相似事实或经验，未编造建议或假设，已保留现有基线/预设。可显式调整过滤条件或切换计划内/全局查看。")
        if domain_fallback:
            reason_codes.extend(["OBJECTIVE_DOMAIN_FALLBACK", "CROSS_DOMAIN_REFERENCE_ONLY"])
            notice += (f" 另按显式 opt-in allow_domain_fallback 附列 {len(cross_hyp)} 条跨领域参考假设"
                       "（domain_fallback，仅作参考假设、非参数建议、不激活 SUGGESTED、不作晋级依据）。")
    elif suggestions:
        state = "SUGGESTED"
        reason_codes = _ordered_unique(["MULTI_RUN_POSITIVE_VERIFIED"] + all_rcodes)
        notice = (f"检索到 {len(positive_fresh)} 条 FRESH 硬件快照上的正向事实；部分参数由 ≥{min_distinct_runs} 个独立运行复验支持"
                  "形成建议（已引用正例与反例来源）。")
        notice += "建议可拒绝、可追溯，应用须显式确认与新预检；不自动执行、不授予训练或模型采纳权限。"
    else:
        state = "UNKNOWN"
        reason_codes = _ordered_unique(all_rcodes + ["PRESET_RETAINED_UNKNOWN"])
        parts = []
        if contradictions:
            parts.append("部分候选取值存在同条件相反证据冲突，冲突取值保留基线")
        if stale_pos_items:
            parts.append(f"有 {len(stale_pos_items)} 条正向事实的硬件快照已过期（stale），不作正向支持")
        if unknown_pos_items:
            parts.append(f"有 {len(unknown_pos_items)} 条正向事实的硬件新鲜度未知（UNKNOWN/无快照），不作正向支持")
        if rejected_suggestions:
            parts.append(f"{len(rejected_suggestions)} 项建议已被用户拒绝并抑制（原事实与正反证据未删改）")
        if any(a["state"] == "UNCHANGED" for a in assessments_out.values()):
            parts.append("部分候选取值与当前值相同（changes_current=false），不生成变更建议")
        if any(h.get("stage") == "HYPOTHESIS" for h in hypotheses):
            parts.append("仅有单次观察或独立运行复验不足（单次观察不直升推荐），候选仅列为假设")
        if semantic_blocked:
            parts.append("08A 语义评测待审（PENDING_REVIEW），严格门禁下不采纳")
        if domain_fallback:
            parts.append("使用了明示的领域降级引用（目标领域无精确匹配）")
        if not parts:
            parts.append("缺少满足条件的 FRESH 可比正向质量证据（未知不补零、SUCCEEDED 不推断质量收益）")
        notice = "；".join(parts) + "。已保留当前/基线或预设，未执行任何训练或计划。"

    refs, positive_refs, negative_refs = [], [], []
    seen_ref = set()

    def push_ref(r, bucket=None):
        key = (r["kind"], r.get("id"))
        if key in seen_ref:
            return
        seen_ref.add(key)
        refs.append(r)
        if bucket is not None:
            bucket.append(r)

    support_fids = {s["fact_id"] for sug in suggestions for s in sug["sources"]}
    stale_ids = {i["fact_id"] for i in stale_pos_items}
    unk_ids = {i["fact_id"] for i in unknown_pos_items}
    for i in items:
        if i["fact_id"] in {x["fact_id"] for x in positive_fresh}:
            r = _fact_citation(i, role=("SUPPORT" if i["fact_id"] in support_fids else "POSITIVE_OBSERVATION"),
                               polarity="positive", usable=True, reason="FRESH_POSITIVE_FACT")
            push_ref(r, positive_refs)
        elif i["fact_id"] in stale_ids:
            push_ref(_fact_citation(i, role="STALE_HARDWARE_CONTEXT", polarity="context", usable=False,
                                    reason="STALE_HARDWARE_SNAPSHOT"))
        elif i["fact_id"] in unk_ids:
            push_ref(_fact_citation(i, role="UNKNOWN_HARDWARE_CONTEXT", polarity="context", usable=False,
                                    reason="HARDWARE_FRESHNESS_UNKNOWN"))
        elif i["polarity"] == "NEGATIVE":
            r = _fact_citation(i, role="COUNTEREXAMPLE", polarity="negative", usable=False,
                               reason=i["polarity_kind"])
            push_ref(r, negative_refs)
        else:
            push_ref(_fact_citation(i, role="NEUTRAL_OBSERVATION", polarity="context", usable=False,
                                    reason=i["polarity_kind"]))

    cited_run_ids = {r["run_id"] for r in refs if r.get("run_id")}
    rx_refs_count = 0
    for rx in sorted(run_exps_valid, key=lambda x: (x.get("recorded_at") or 0, x["experience_id"])):
        if eff_pid is not None and rx.get("project_id") != eff_pid:
            continue
        if rx["run_id"] not in cited_run_ids or rx_refs_count >= 50:
            continue
        push_ref({
            "kind": "run_experience", "id": rx["experience_id"], "experience_id": rx["experience_id"],
            "digest": rx["experience_digest"], "project_id": rx["project_id"], "run_id": rx["run_id"],
            "polarity": "context", "role": "RUN_TERMINAL_EXPERIENCE", "usable_for_support": False,
            "reason": f"RUN_{rx['outcome']}_FACTUAL_CORE",
        })
        rx_refs_count += 1

    evaluation_counterexamples = []
    sc_ce_digests = set()
    for en in ev_in:
        pol = en["polarity"]
        for sc in en["scorecards"]:
            push_ref({
                "kind": "scorecard", "id": sc["scorecard_digest"], "digest": sc["scorecard_digest"],
                "scorecard_digest": sc["scorecard_digest"], "project_id": eff_pid,
                "evaluation_id": en["evaluation_id"],
                "decision_digest": en["decision_digest"], "outcome": en["outcome"],
                "polarity": pol, "usable_for_support": False, "adoption": en["adoption"],
                "role": "08A_SCORECARD_VERIFIED",
            })
        push_ref({
            "kind": "decision", "id": en["decision_digest"], "digest": en["decision_digest"],
            "decision_digest": en["decision_digest"], "project_id": eff_pid,
            "evaluation_id": en["evaluation_id"],
            "outcome": en["outcome"], "decision": en["decision_action"],
            "polarity": pol, "usable_for_support": False, "adoption": en["adoption"],
            "role": "08A_DECISION_VERIFIED",
        })
        if pol == "negative" and en["decision_digest"] not in sc_ce_digests:
            sc_ce_digests.add(en["decision_digest"])
            evaluation_counterexamples.append({
                "evidence_kind": "SCORECARD_DECISION", "kind": "SCORECARD_DECISION",
                "project_id": eff_pid, "evaluation_id": en["evaluation_id"],
                "decision_digest": en["decision_digest"],
                "outcome": en["outcome"], "decision": en["decision_action"],
                "scorecard_digests": list(en["scorecard_digests"]),
                "reasons": en["reasons"] or [en["outcome"]], "adoption": en["adoption"],
                "context_match": "PROJECT_AND_MODEL_FILTER_MATCH",
            })

    all_counterexamples = (
        [_counterexample_item(i, context_note="MATCHED_SCOPE_AND_FILTERS_NEGATIVE") for i in negative_items[:50]]
        + evaluation_counterexamples
    )
    positive_examples = [
        {
            "fact_id": i["fact_id"], "fact_digest": i["fact_digest"], "run_id": i["run_id"],
            "project_id": i["project_id"], "task_id": i["task_id"], "polarity": "positive",
            "quality_status": i["quality_status"], "quality_outcome": i["quality_outcome"],
            "candidate_parameters": _jcopy(i["candidate_parameters"]),
            "hardware_label": i["hardware_label"], "freshness_state": i["freshness"]["state"],
            "plan_digest": i["plan_digest"], "plan_id": i["plan_id"],
        }
        for i in positive_fresh[:50]
    ]

    # Deterministic RevisionRef shape candidates (order-independent, sorted before [:32]).
    rref_map = {}

    def try_rref(raw):
        if not isinstance(raw, dict):
            return
        item = {k: raw.get(k) for k in ("project_id", "kind", "id", "revision", "digest")}
        if not is_valid_chat_ref(item, eff_pid if eff_pid is not None else item.get("project_id")):
            return
        key = (item["kind"], item["id"], item["revision"], item["digest"])
        rref_map[key] = item

    for rc_key in sorted((run_contexts or {}).keys()) if isinstance(run_contexts, dict) else []:
        rc = run_contexts[rc_key]
        if isinstance(rc, dict) and isinstance(rc.get("revision_refs"), list):
            for rr in rc["revision_refs"]:
                try_rref(rr)
    for i in items:
        v = i.get("versions") or {}
        tid, tdg, trev = v.get("template_id"), v.get("template_digest"), v.get("template_revision")
        if isinstance(tid, str) and isinstance(tdg, str) and type(trev) is int and trev >= 1 and eff_pid:
            try_rref({"project_id": eff_pid, "kind": "template", "id": tid,
                      "revision": trev, "digest": tdg})
    rev_refs = [rref_map[k] for k in sorted(rref_map.keys())][:32]

    llm = dict(llm_descriptor) if isinstance(llm_descriptor, dict) else _default_llm_descriptor()
    llm.setdefault("real_llm", "NOT_RUN")
    llm.setdefault("mode", "DETERMINISTIC_OFFLINE")

    uncertainty_level = "LOW" if suggestions else "UNKNOWN"
    if suggestions and (negative_items or evaluation_counterexamples or domain_fallback):
        uncertainty_level = "MEDIUM"
    if suggestions and any(s["uncertainty"].get("level") == "HIGH" for s in suggestions):
        uncertainty_level = "HIGH"
    u_reasons = (list(reason_codes) if not suggestions else
                 _ordered_unique([r for s in suggestions for r in s["uncertainty"].get("reasons", [])]))
    u_reasons.append("HUMAN_CONFIRMATION_AND_FRESH_PREFLIGHT_REQUIRED")

    body = {
        "scope": R6_ADVICE_SCOPE, "advice_version": R6_ADVICE_VERSION,
        "project_id": eff_pid, "objective": _jcopy(norm_obj), "objective_digest": objective_digest,
        "filters": _jcopy(nf), "view_scope": scope, "plan_id": plan_id,
        "objective_constraints": {**_jcopy(retr.get("objective_filters") or {}),
                                  "domain_fallback_used": domain_fallback},
        "domain_fallback_used": domain_fallback, "domain_fallback": domain_fallback,
        "allow_domain_fallback": bool(allow_domain_fallback),
        "cross_domain_hypotheses_count": len(cross_hyp) if domain_fallback else 0,
        "rejection_scope_digest": rejection_scope_digest,
        "evaluated_at": now if _is_finite_number(now) else None,
        "min_distinct_runs": min_distinct_runs, "require_semantic_complete": require_semantic_complete,
        "include_evaluations": bool(include_evaluations),
        "baseline_parameters_input": _jcopy(baseline_parameters) if baseline_parameters is not None else None,
        "current_parameters_input": _jcopy(current_parameters) if current_parameters is not None else None,
        "chat_session_id": chat_session_id, "chat_intent": chat_intent,
        "state": state, "status": state, "no_similar_experience": no_similar,
        "similar_count": retr["similar_count"], "keep_preset": keep_preset,
        "suggestions": _jcopy(suggestions), "hypotheses": _jcopy(hypotheses),
        "parameter_assessments": _jcopy(assessments_out),
        "unknown_parameters": sorted([k for k, a in assessments_out.items() if a["state"] == "UNKNOWN"]),
        "unchanged_parameters": sorted([k for k, a in assessments_out.items() if a["state"] == "UNCHANGED"]),
        "baseline": {"parameters": _jcopy(baseline_params), "keep_preset": keep_preset},
        "current_parameters": _jcopy(current_params),
        "positive_examples": _jcopy(positive_examples),
        "counterexamples": _jcopy(all_counterexamples),
        "positive_refs": _jcopy(positive_refs), "negative_refs": _jcopy(negative_refs),
        "refs": _jcopy(refs), "revision_refs": _jcopy(rev_refs),
        "contradictions": _jcopy(contradictions),
        "stale_hardware": _jcopy([{
            "fact_id": i["fact_id"], "fact_digest": i["fact_digest"], "run_id": i["run_id"],
            "task_id": i["task_id"], "hardware_label": i["hardware_label"],
            "freshness": _jcopy(i["freshness"]), "reason": "STALE_HARDWARE_SNAPSHOT",
            "usable_for_support": False,
        } for i in stale_pos_items[:50]]),
        "unknown_hardware": _jcopy([{
            "fact_id": i["fact_id"], "run_id": i["run_id"], "task_id": i["task_id"],
            "hardware_label": i["hardware_label"], "freshness": _jcopy(i["freshness"]),
            "reason": "HARDWARE_FRESHNESS_UNKNOWN", "usable_for_support": False,
        } for i in unknown_pos_items[:50]]),
        "rejected_suggestions": _jcopy(rejected_suggestions),
        "rejections_applied_count": len(rj_records),
        "pending_reviews": _jcopy(pending_reviews),
        "evaluations_considered": len(ev_in),
        "run_contexts_considered_count": len({i["run_id"] for i in items}),
        "retrieval_summary": {
            "view_scope": scope, "plan_id": plan_id, "scanned_fact_count": retr["scanned_fact_count"],
            "in_scope_fact_count": retr["in_scope_fact_count"], "matched_count": retr["matched_count"],
            "excluded_count": retr["excluded_count"],
            "exclusion_reason_counts": _jcopy(retr["exclusion_reason_counts"]),
            "objective_exclusion_reason_counts": _jcopy(retr.get("objective_exclusion_reason_counts") or {}),
            "stale_matched_count": retr["stale_matched_count"],
            "domain_fallback_used": domain_fallback,
        },
        "filter_summary": {
            "input_fact_count": retr["scanned_fact_count"], "matched_count": retr["matched_count"],
            "positive_fresh_count": len(positive_fresh), "negative_count": len(negative_items),
            "stale_positive_excluded_count": len(stale_pos_items),
            "unknown_hardware_positive_excluded_count": len(unknown_pos_items),
            "no_similar_experience": no_similar,
        },
        "llm": _jcopy(llm), "real_llm": "NOT_RUN",
        "reason_codes": _jcopy(reason_codes), "uncertainty": {"level": uncertainty_level, "reasons": u_reasons},
        "recommendation_notice": notice,
        "adoption_policy": "HUMAN_DECISION_ONLY",
        **_advice_safety(),
    }
    body = _jcopy(_canon_numbers(body))
    return {**body, "advice_digest": _advice_digest_of(body)}


def _ordered_unique(items):
    out, seen = [], set()
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def verify_advice_digest(advice):
    """Verify canonical L2 `advice_digest` (`advice_digest`/`evaluated_at`/`age_seconds` excluded)."""
    try:
        if not isinstance(advice, dict) or advice.get("scope") != R6_ADVICE_SCOPE:
            return False
        dg = advice.get("advice_digest")
        if not _is_hex64(dg):
            return False
        return _advice_digest_of(advice) == dg
    except Exception:
        return False


def diff_advice(before, after):
    """Structured before/after difference (e.g. around user rejection)."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        _fail("advice", "before and after advice dicts required", "INVALID_DIFF_INPUT")

    def key_of(s):
        return s.get("suggestion_key") or s.get("suggestion_id")

    b_map = {key_of(s): s for s in before.get("suggestions") or [] if key_of(s)}
    a_map = {key_of(s): s for s in after.get("suggestions") or [] if key_of(s)}
    removed_keys = sorted(set(b_map) - set(a_map))
    added_keys = sorted(set(a_map) - set(b_map))
    common_keys = sorted(set(a_map) & set(b_map))
    unchanged = [k for k in common_keys if canonical(b_map[k]) == canonical(a_map[k])]
    modified = [k for k in common_keys if canonical(b_map[k]) != canonical(a_map[k])]

    def brief(s):
        return {"suggestion_key": s.get("suggestion_key"), "suggestion_id": s.get("suggestion_id"),
                "field": s.get("field"), "value": s.get("value")}

    pa_b = before.get("parameter_assessments") or {}
    pa_a = after.get("parameter_assessments") or {}
    params, changed_fields, params_by_task = {}, [], {}
    for k in sorted(set(pa_b.keys()) | set(pa_a.keys())):
        b = pa_b.get(k) or {}
        a = pa_a.get(k) or {}
        changed = any(canonical(b.get(k2)) != canonical(a.get(k2))
                      for k2 in ("value", "suggested_value", "state"))
        field = a.get("field") or b.get("field") or k
        entry = {
            "task_id": a.get("task_id") or b.get("task_id"),
            "before_value": b.get("value"), "after_value": a.get("value"),
            "before_suggested_value": b.get("suggested_value"),
            "after_suggested_value": a.get("suggested_value"),
            "before_state": b.get("state"), "after_state": a.get("state"),
            "changed": changed,
        }
        params_by_task[k] = entry
        # `parameters` and `changed_fields` are keyed by parameter field name (stable across tasks).
        if field not in params or changed:
            merged = dict(entry)
            if field in params and params[field]["changed"] and not changed:
                merged["changed"] = True
            params[field] = merged
        if changed and field not in changed_fields:
            changed_fields.append(field)
    changed_fields.sort()

    b_fids = {r["fact_id"] for r in (before.get("refs") or []) if r.get("fact_id")}
    a_fids = {r["fact_id"] for r in (after.get("refs") or []) if r.get("fact_id")}
    return {
        "before_advice_digest": before.get("advice_digest"),
        "after_advice_digest": after.get("advice_digest"),
        "digest_changed": before.get("advice_digest") != after.get("advice_digest"),
        "state": {"before": before.get("state"), "after": after.get("state"),
                  "changed": before.get("state") != after.get("state")},
        "keep_preset": {"before": before.get("keep_preset"), "after": after.get("keep_preset"),
                        "changed": before.get("keep_preset") != after.get("keep_preset")},
        "suggestions": {
            "before_count": len(b_map), "after_count": len(a_map),
            "removed": [brief(b_map[k]) for k in removed_keys],
            "added": [brief(a_map[k]) for k in added_keys],
            "unchanged": [brief(a_map[k]) for k in unchanged],
            "modified": [brief(a_map[k]) for k in modified],
            "changed": bool(removed_keys or added_keys or modified),
        },
        "parameters": params, "parameters_by_task": params_by_task, "changed_fields": changed_fields,
        "rejected_suggestions": {
            "before_count": len(before.get("rejected_suggestions") or []),
            "after_count": len(after.get("rejected_suggestions") or []),
            "added": [brief(s) for s in (after.get("rejected_suggestions") or [])
                      if key_of(s) not in {key_of(x) for x in (before.get("rejected_suggestions") or [])}],
        },
        "refs": {"before_count": len(before.get("refs") or []), "after_count": len(after.get("refs") or [])},
        "evidence_preserved": b_fids.issubset(a_fids),
        "execution_started": False, "training_authorized": False, "auto_executed": False,
    }


# ---------------------------------------------------------------------------
# Chat citation content (01D ChatStore import/post contract)
# ---------------------------------------------------------------------------

def build_advice_chat_content(advice, *, narrative_text=None):
    if not isinstance(advice, dict) or not _is_hex64(advice.get("advice_digest")):
        _fail("advice", "valid advice dict with advice_digest required", "INVALID_ADVICE")
    pid = advice.get("project_id")
    state = advice.get("state")
    pos_ex = [e for e in (advice.get("positive_examples") or []) if isinstance(e, dict) and e.get("fact_id")][:16]
    neg_ex = [e for e in (advice.get("counterexamples") or [])
              if isinstance(e, dict) and e.get("fact_id")][:16]
    sc_ex = [e for e in (advice.get("counterexamples") or [])
             if isinstance(e, dict) and e.get("evidence_kind") == "SCORECARD_DECISION"][:16]

    lines = [
        f"【09B 经验检索与建议 · {str(advice['advice_digest'])[:16]}】状态={state}；"
        f"独立运行复验门槛 ≥{advice.get('min_distinct_runs', 2)}；范围={advice.get('view_scope')}",
        "结论说明：" + str(advice.get("recommendation_notice") or ""),
    ]
    for s in (advice.get("suggestions") or [])[:8]:
        lines.append(f"建议项：{s.get('field')} = {s.get('value')}（独立运行 {s.get('distinct_run_count')} 个，"
                     f"当前/基线 {s.get('current_value')}；非自动执行）")
    for rs in (advice.get("rejected_suggestions") or [])[:4]:
        lines.append(f"已拒绝抑制项：{rs.get('field')}={rs.get('value')}（原因：{rs.get('rejection_reason') or '用户拒绝'}）")

    lines.append(f"正例（{len(pos_ex)} 条）：")
    if pos_ex:
        for e in pos_ex[:5]:
            lines.append(f"- fact_id={e['fact_id']}（run={str(e.get('run_id'))[:12]}，task={e.get('task_id')}，"
                         f"参数={canonical(e.get('candidate_parameters') or {}).decode('utf-8')[:200]}）")
    else:
        lines.append("- 当前条件下未检索到正向质量事实（未编造正例）。")

    lines.append(f"反例（{len(neg_ex)} 条）：")
    if neg_ex:
        for e in neg_ex[:5]:
            rsn = ",".join(str(x) for x in (e.get("negative_reasons") or e.get("reasons") or [])[:3])
            lines.append(f"- fact_id={e['fact_id']}（run={str(e.get('run_id'))[:12]}，task={e.get('task_id')}，"
                         f"原因={rsn or e.get('polarity_kind')}）")
    else:
        lines.append("当前过滤条件下未检索到反例事实，不代表不存在风险。")
    if sc_ex:
        lines.append(f"08A 非晋级评测反例（{len(sc_ex)} 条）：" + "；".join(
            f"outcome={c.get('outcome')}, decision_digest={str(c.get('decision_digest'))[:16]}"
            for c in sc_ex[:3]))
    st_count = len(advice.get("stale_hardware") or [])
    if st_count:
        lines.append(f"过期硬件：{st_count} 条事实的环境快照已过期（stale），仅作历史上下文展示，不作为正向支持。")
    lines.append("边界：确定性离线规则检索（或注入 provider 辅助文本），未调用真实外部 LLM（real_llm=NOT_RUN）；"
                 "引用可追溯到 09A Fact 与 08A Scorecard 摘要；草案与建议无执行权，须人工确认并重新预检。")

    if narrative_text is not None and str(narrative_text).strip():
        red = redact_text_secrets_and_paths(str(narrative_text), max_len=1500)
        lines.append("注入 provider 补充说明（已脱敏，仅供参考，不改变参数与引用）：" + red)

    text = "\n".join(lines)[:19000]
    proposal = {
        "proposal_kind": "r6_09b_experience_advice",
        "schema_version": R6_ADVICE_VERSION,
        "project_id": pid, "advice_digest": advice["advice_digest"],
        "objective_digest": advice.get("objective_digest"),
        "state": state, "advice_state": state,
        "no_similar_experience": bool(advice.get("no_similar_experience")),
        "keep_preset": bool(advice.get("keep_preset")),
        "min_distinct_runs": advice.get("min_distinct_runs", 2),
        "reason_codes": list(advice.get("reason_codes") or [])[:24],
        "suggestions": _jcopy((advice.get("suggestions") or [])[:16]),
        "hypotheses": _jcopy((advice.get("hypotheses") or [])[:16]),
        "positive_examples": _jcopy(pos_ex),
        "counterexamples": _jcopy(neg_ex),
        "scorecard_counterexamples": _jcopy(sc_ex),
        "rejected_suggestions": _jcopy((advice.get("rejected_suggestions") or [])[:16]),
        "revision_refs": _jcopy(advice.get("revision_refs") or [])[:32],
        "llm": _jcopy(advice.get("llm") or _default_llm_descriptor()),
        "real_llm": "NOT_RUN",
        "execution_policy": "DRAFT_ONLY_USER_CONFIRMATION_NO_EXECUTION",
        "adoption_policy": "HUMAN_DECISION_ONLY",
    }
    proposal = chat_safe_value(proposal)
    # Hard size guard (< ChatStore 262144 byte canonical cap).
    for limit in (8, 4, 2, 1):
        if len(canonical(proposal)) <= 250000:
            break
        for key in ("suggestions", "hypotheses", "positive_examples", "counterexamples",
                    "scorecard_counterexamples", "rejected_suggestions"):
            if isinstance(proposal.get(key), list):
                proposal[key] = proposal[key][:limit]
    refs = []
    for r in (advice.get("revision_refs") or [])[:32]:
        if is_valid_chat_ref(r, pid):
            refs.append({k: r[k] for k in ("project_id", "kind", "id", "revision", "digest")})
    return {"text": text, "proposal": proposal, "refs": refs}


# ---------------------------------------------------------------------------
# Template extraction (`run -> draft`): unbind resources, strip paths & secrets
# ---------------------------------------------------------------------------

_NODE_KEEP_KEYS = ("id", "kind", "capability", "input_ports", "output_ports")


def _clean_port_map(pmap):
    if not isinstance(pmap, dict):
        return None
    out = {}
    for pn, spec in pmap.items():
        if not isinstance(pn, str) or not isinstance(spec, dict):
            continue
        cspec = {}
        for pk in ("type", "role", "view", "required"):
            if pk in spec and spec[pk] is not None:
                val = spec[pk]
                if pk in ("role", "view", "type") and not isinstance(val, str):
                    continue
                if pk == "required" and type(val) is not bool:
                    continue
                cspec[pk] = val
        if "type" in cspec:
            out[pn] = cspec
    return out or None


def _base_node_id(raw):
    return str(raw or "").split("[")[0].strip()


def _base_endpoint(ep):
    s = str(ep or "").strip()
    if not s:
        return ""
    if s.startswith("slot."):
        return "input." + s[len("slot."):]
    if s.startswith("input."):
        return s
    node_part, sep, port = s.partition(".")
    base = _base_node_id(node_part)
    return base + (sep + port if sep else "")


def _clean_slots(raw_slots):
    out = []
    if isinstance(raw_slots, dict):
        for name in sorted(raw_slots.keys()):
            spec = raw_slots[name]
            if not isinstance(spec, dict):
                continue
            psrc = spec.get("port") if isinstance(spec.get("port"), dict) else spec
            port = {k: psrc[k] for k in ("type", "role", "view") if isinstance(psrc.get(k), str)}
            if not port.get("type"):
                port["type"] = "DatasetRevision"
            sname = str(name)
            if not ID_RE.fullmatch(sname):
                sname = sanitize_template_id(sname, "slot")
            out.append({"name": sname, "port": port, "required": bool(spec.get("required", True))})
    elif isinstance(raw_slots, list):
        for spec in raw_slots:
            if not isinstance(spec, dict) or "name" not in spec:
                continue
            psrc = spec.get("port") if isinstance(spec.get("port"), dict) else spec
            port = {k: psrc[k] for k in ("type", "role", "view") if isinstance(psrc.get(k), str)}
            if not port.get("type"):
                port["type"] = "DatasetRevision"
            sname = str(spec["name"])
            if not ID_RE.fullmatch(sname):
                sname = sanitize_template_id(sname, "slot")
            out.append({"name": sname, "port": port, "required": bool(spec.get("required", True))})
    # Dedupe by slot name.
    by_name = {}
    for s in out:
        by_name[s["name"]] = s
    return [by_name[k] for k in sorted(by_name)]


def chat_template_proposal(template_dict):
    """05B-compatible non-executing ChatStore proposal for a clean template."""
    t = {k: _jcopy(v) for k, v in template_dict.items()
         if k not in ("execution", "digest", "ref", "runnable", "training_authorized",
                      "autostart", "kind", "schema", "schema_version")}
    t["status"] = "TEMPLATE_DRAFT"
    t = chat_safe_value(t)
    return t


def build_template_draft_from_run(run, *, project_id=None, template_id=None, title=None,
                                  graph=None, facts=(), plan_body=None, base_template=None,
                                  revision=1, extra_notes=None):
    """Pure `run -> draft` template extraction.

    Input `run` is a run/DAG-run dict (cross-project `project_id` rejected with
    `CROSS_PROJECT_RUN`); `graph` defaults to `run["graph"]`. Facts attached to
    `evidence_refs` are validated 09A Facts belonging to this exact run (other-project
    facts raise `CROSS_PROJECT_EVIDENCE`; other-run facts are not cited for this run).
    """
    if not isinstance(run, dict):
        _fail("run", "run must be a dict", "INVALID_RUN_INPUT")
    rpid = run.get("project_id")
    pid = project_id or rpid
    if rpid is not None and project_id is not None and rpid != project_id:
        _fail("run", f"run project_id {rpid!r} differs from {project_id!r}", "CROSS_PROJECT_RUN")
    rid = run.get("run_id") or run.get("id")
    if not isinstance(rid, str) or not rid.strip():
        _fail("run", "run requires run_id or id", "INVALID_RUN_ID")
    rid = rid.strip()

    g = graph if graph is not None else run.get("graph")
    if not isinstance(g, dict) or not isinstance(g.get("nodes"), list) or not g.get("nodes"):
        _fail("graph", "run graph with nodes required for template extraction", "RUN_GRAPH_NOT_AVAILABLE")

    raw_revision = revision if (type(revision) is int and revision >= 1) else 1
    pb = plan_body if isinstance(plan_body, dict) else {}
    if pb.get("project_id") is not None and pid is not None and pb["project_id"] != pid:
        _fail("plan_body", "cross-project plan body for run draft", "CROSS_PROJECT_PLAN")

    base_tid = g.get("template_id")
    if not isinstance(base_tid, str) or not base_tid:
        bt = (pb.get("bindings") or {}).get("template") if isinstance(pb.get("bindings"), dict) else None
        if isinstance(bt, dict):
            base_tid = bt.get("template_id") or bt.get("id")
    derived_tid = sanitize_template_id(template_id or (f"{base_tid}-exp" if base_tid else "extracted-template"),
                                       "extracted-template")
    clean_title = redact_text_secrets_and_paths(title, max_len=120) if isinstance(title, str) and title.strip() else (
        f"从运行提取的模板草案（{derived_tid}）")

    raw_nodes = g["nodes"]
    clean_nodes, seen_node_ids = [], set()
    node_removed_entries = []
    unbound_param_names = set()
    node_param_default_candidates = {}

    for rn in raw_nodes:
        if not isinstance(rn, dict):
            continue
        bid = _base_node_id(rn.get("base_id") or rn.get("id"))
        if not ID_RE.fullmatch(bid):
            bid = sanitize_template_id(bid, "node")
        if bid in seen_node_ids:
            continue
        seen_node_ids.add(bid)
        node = {"id": bid, "kind": rn.get("kind") if isinstance(rn.get("kind"), str) else "capability"}
        if isinstance(rn.get("capability"), str) and rn["capability"]:
            node["capability"] = rn["capability"]
        if isinstance(rn.get("title"), str) and rn["title"].strip():
            node["title"] = redact_text_secrets_and_paths(rn["title"], max_len=120)
        ipm = _clean_port_map(rn.get("input_ports"))
        opm = _clean_port_map(rn.get("output_ports"))
        if ipm is not None:
            node["input_ports"] = ipm
        if opm is not None:
            node["output_ports"] = opm
        rp_res = redact_template_payload(rn.get("parameters") or {}, is_parameters_root=True)
        clean_p = rp_res["clean"] if isinstance(rp_res["clean"], dict) else {}
        for entry in rp_res["removed_fields"]:
            e = dict(entry)
            e["path"] = f"nodes.{bid}.parameters." + entry["path"]
            node_removed_entries.append(e)
        unbound_param_names.update(rp_res["unbound_fields"])
        # Concrete model/protocol/digest bindings must not be hardcoded into template nodes;
        # they are listed as unbound fields to bind at plan time.
        _CONCRETE_BIND_KEYS = {"model_id", "base_model_id", "model_digest", "protocol_digest",
                               "graph_digest", "plan_digest", "template_digest", "record_digest"}
        for pk in sorted(list(clean_p.keys())):
            pk_l = _norm_key_name(pk)
            if pk in _CONCRETE_BIND_KEYS or pk_l.endswith("_digest"):
                del clean_p[pk]
                sub = f"nodes.{bid}.parameters.{pk}"
                node_removed_entries.append({"path": sub, "key": pk, "category": "binding",
                                             "reason": "CONCRETE_RESOURCE_OR_DIGEST_UNBOUND"})
        for pk, pv in clean_p.items():
            if isinstance(pk, str) and _is_suggest_target_key(pk):
                if type(pv) in (int, float, bool):
                    node_param_default_candidates.setdefault(pk, pv)
        node["parameters"] = clean_p
        if rn.get("condition") is not None:
            cres = redact_template_payload(rn.get("condition"))
            if isinstance(cres["clean"], dict):
                node["condition"] = cres["clean"]
        if isinstance(rn.get("join"), str):
            node["join"] = rn["join"]
        retry = rn.get("retry")
        ma = retry.get("max_attempts") if isinstance(retry, dict) else None
        node["retry"] = {"max_attempts": ma if (type(ma) is int and 1 <= ma <= 16) else 1}
        if node.get("kind") == "human" and isinstance(rn.get("human"), dict):
            node["human"] = redact_template_payload(rn["human"])["clean"]
        if node.get("kind") == "external" and isinstance(rn.get("handoff"), dict):
            node["handoff"] = redact_template_payload(rn["handoff"])["clean"]
        clean_nodes.append(node)

    slots = _clean_slots(g.get("slots"))
    if not slots and isinstance(base_template, dict) and base_template.get("slots"):
        slots = _clean_slots(base_template["slots"])
    slot_names = {s["name"] for s in slots}
    node_ids = {n["id"] for n in clean_nodes}

    # Edges from compiled graph (both data and control edges present in compiled graph).
    edges, seen_edge = [], set()
    raw_edges = g.get("edges")
    if isinstance(raw_edges, list):
        for e in raw_edges:
            if not isinstance(e, dict):
                continue
            src = _base_endpoint(e.get("source", e.get("from")))
            tgt = _base_endpoint(e.get("target", e.get("to")))
            if not src or not tgt or src == tgt and src in node_ids:
                continue
            # Validate endpoints reference known slots / nodes (avoid dangling).
            src_ok = True
            if src.startswith("input."):
                src_ok = src[len("input."):] in slot_names
            else:
                s_node = src.split(".")[0]
                src_ok = s_node in node_ids
            t_node = tgt.split(".")[0]
            tgt_ok = (tgt.startswith("input.") and tgt[len("input."):] in slot_names) or t_node in node_ids
            if not (src_ok and tgt_ok):
                continue
            k = (src, tgt)
            if k in seen_edge:
                continue
            seen_edge.add(k)
            edges.append({"source": src, "target": tgt, "conditional": bool(e.get("conditional"))})

    # Also preserve dependencies map if edges were absent.
    deps_map = g.get("dependencies") if isinstance(g.get("dependencies"), dict) else {}
    pair_covered = {(e["source"].split(".")[0], e["target"].split(".")[0])
                    for e in edges if not e["source"].startswith("input.")}
    for tgt, srcs in deps_map.items():
        btgt = _base_node_id(tgt)
        if btgt not in node_ids or not isinstance(srcs, list):
            continue
        for s in srcs:
            bsrc = _base_node_id(s.get("node") if isinstance(s, dict) else s)
            if bsrc not in node_ids or bsrc == btgt or (bsrc, btgt) in pair_covered:
                continue
            pair_covered.add((bsrc, btgt))
            edges.append({"source": bsrc, "target": btgt, "conditional": False})

    # Top-level parameters schema: clean scalar knobs (never paths/secrets/digests; seed optional).
    plan_params_clean = redact_template_payload(pb.get("parameters") or g.get("parameters") or {})["clean"]
    top_params = {}
    for pk in sorted(set(list(plan_params_clean.keys()) if isinstance(plan_params_clean, dict) else [])):
        if not isinstance(pk, str) or not _PARAM_NAME_RE.fullmatch(pk) or not _is_suggest_target_key(pk):
            continue
        v = plan_params_clean[pk] if isinstance(plan_params_clean, dict) else None
        if type(v) is bool:
            top_params[pk] = {"type": "boolean", "default": v}
        elif type(v) is int:
            top_params[pk] = {"type": "integer", "default": v}
        elif type(v) is float and math.isfinite(v):
            top_params[pk] = {"type": "number", "default": v}

    # Protocol is bound at plan time (never hardcode run's concrete protocol_digest).
    protocol = None
    pdg = g.get("protocol_digest")
    if not (_is_hex64(pdg)) and isinstance(pb.get("graph"), dict):
        pdg = pb["graph"].get("protocol_digest")
    if isinstance(pdg, str) and pdg:
        node_removed_entries.append({"path": "protocol", "key": "protocol_digest",
                                     "category": "binding",
                                     "reason": "CONCRETE_PROTOCOL_UNBOUND"})

    metadata = {"extraction_scope": R6_RUN_DRAFT_SCOPE, "source_run_ids": [rid]}
    task_type = g.get("task_type") or pb.get("task_type")
    if isinstance(task_type, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,31}", task_type):
        metadata["task_type"] = task_type
    if _is_hex64(g.get("template_digest")):
        metadata["source_template_digest"] = g["template_digest"]
    elif _is_hex64(run.get("template_digest")):
        metadata["source_template_digest"] = run["template_digest"]
    if isinstance(g.get("template_id"), str) and g["template_id"]:
        metadata["source_template_id"] = sanitize_template_id(g["template_id"], "source")
    if _is_hex64(run.get("plan_digest") or pb.get("plan_digest")):
        metadata["source_plan_digest"] = run.get("plan_digest") or pb.get("plan_digest")

    notes = [
        "09B run→draft：从运行去绑定并移除绝对路径、密钥、运行状态、脚本字段与样本正文后生成；"
        "模型、数据、环境、协议等资源须在计划绑定时显式提供。",
        "保存或执行前必须通过模板校验与预检；本草案不授予执行、训练或采纳权限。",
    ]
    for en in _redact_text_list(extra_notes, max_items=4):
        notes.append(en)
    # Use base_template's declared notes when supplied (clean, sanitized; slots merged above).
    if isinstance(base_template, dict):
        for en in _redact_text_list(base_template.get("notes"), max_items=2):
            notes.append("参考基础模板说明（已脱敏）：" + en)
    metadata["hygiene_removed_count"] = len(node_removed_entries)

    plan_params_raw = pb.get("parameters") if isinstance(pb.get("parameters"), dict) else None
    plan_red = redact_template_payload(plan_params_raw, is_parameters_root=True) if plan_params_raw is not None else None
    all_removed = list(node_removed_entries)
    all_unbound = set(unbound_param_names)
    if plan_red is not None:
        for entry in plan_red["removed_fields"]:
            e = dict(entry)
            e["path"] = "plan.parameters." + entry["path"]
            all_removed.append(e)
        all_unbound.update(plan_red["unbound_fields"])

    raw_template = {
        "project_id": pid, "template_id": derived_tid, "revision": raw_revision,
        "title": clean_title, "status": "TEMPLATE_DRAFT", "parent": None,
        "slots": slots, "nodes": clean_nodes, "edges": edges,
        "parameters": top_params, "conditions": {}, "protocol": protocol,
        "eval_method": None, "selection_policy": None,
        "execution": dict(_SAFE_EXECUTION), "notes": notes, "metadata": metadata,
    }
    template_obj = TemplateRevision.from_dict(raw_template)
    template = template_obj.to_dict()
    validation = validate_template(template, strict=False)
    valid = bool(validation["valid"])

    chat_proposal = chat_template_proposal(template)
    # Verify ChatStore constraints strictly before returning.
    from ..workflow.extension_sdk import _chat_proposal as _check_chat_proposal
    _check_chat_proposal(chat_proposal)

    # Evidence refs: this run's verified facts + optional valid plan/template RevisionRefs.
    evidence_refs, ev_ids = [], set()
    for raw_f in facts or ():
        fd = validate_fact(raw_f).to_dict()
        if pid is not None and fd["project_id"] != pid:
            _fail("facts", "cross-project fact in run draft input", "CROSS_PROJECT_EVIDENCE")
        if fd["run_id"] != rid or fd["fact_id"] in ev_ids:
            continue
        ev_ids.add(fd["fact_id"])
        evidence_refs.append({
            "kind": "fact", "project_id": fd["project_id"], "id": fd["fact_id"],
            "fact_id": fd["fact_id"], "digest": fd["fact_digest"], "fact_digest": fd["fact_digest"],
            "run_id": fd["run_id"], "task_id": fd["task_id"], "attempt": fd["attempt"],
        })
    evidence_refs.sort(key=lambda r: r["fact_id"])

    revision_refs = []
    for cand in [pb.get("ref") if isinstance(pb.get("ref"), dict) else None,
                 (pb.get("bindings") or {}).get("template") if isinstance(pb.get("bindings"), dict)
                 and isinstance((pb.get("bindings") or {}).get("template"), dict) else None]:
        if cand is not None and is_valid_chat_ref(cand, pid):
            item = {k: cand[k] for k in ("project_id", "kind", "id", "revision", "digest")}
            if item not in revision_refs:
                revision_refs.append(item)

    source = {
        "run_id": rid, "plan_digest": run.get("plan_digest") or pb.get("plan_digest"),
        "plan_id": run.get("plan_id") or pb.get("plan_id"),
        "template_id": g.get("template_id") or template.get("template_id"),
        "template_digest": g.get("template_digest"),
        "protocol_digest": pdg if isinstance(pdg, str) and pdg else None,
        "graph_digest": g.get("graph_digest") or run.get("graph_digest"),
        "fact_count": len(evidence_refs),
    }
    counts = {}
    for e in all_removed:
        counts[e["category"]] = counts.get(e["category"], 0) + 1

    return {
        "scope": R6_RUN_DRAFT_SCOPE, "project_id": pid, "run_id": rid,
        "source": source, "template": template, "chat_proposal": chat_proposal,
        "validation": validation, "valid": valid,
        "removed_fields": all_removed, "removed": [e["path"] for e in all_removed],
        "redaction_summary": {
            "counts_by_category": counts, "total_removed": len(all_removed),
            "absolute_paths_and_secrets_removed": counts.get("path", 0) + counts.get("secret", 0),
            "removed_values_recorded": False,
        },
        "unbound_fields": sorted(all_unbound),
        "evidence_refs": evidence_refs, "revision_refs": revision_refs,
        "autostart": False, "execution_started": False, "adoption_policy": "HUMAN_DECISION_ONLY",
        **_advice_safety(),
    }
