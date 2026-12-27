"""R6 08A independent evaluation and selection: ``modelRefs + protocol -> Scorecards + Decision``.

Shared by the model library (HTTP API) and execution/data-evolution nodes (in-process
or HTTP). Builds on 04C ``ProtocolDigest``, ``score()``, ``compare_with_protocol``,
``scorecard_for``, ``rank_candidates`` and ``resolve_batch_size`` without modifying
their frozen semantics.

Hard boundaries:
- Evaluation roles are ``DEV_SELECTION``, ``INDEPENDENT_EVAL`` or ``RETENTION`` only.
  FIT, holdout and Test roles/splits are rejected before any scoring; optional FIT
  lineage overlap checks fail closed. Only ``DEV_SELECTION`` may emit a metric-level
  candidate recommendation; ``INDEPENDENT_EVAL``/``RETENTION`` are report-only.
- Missing COMET/performance values stay ``None`` (never 0) and missing semantics stay
  ``PENDING_REVIEW``. Metrics recommendation is never human adoption or deployment.
- Controlled fixture profiles/COMET are explicitly labeled ``engineering_fixture`` /
  ``CONTROLLED_LOCAL_FIXTURE`` / ``CONTROLLED_FIXTURE_COMET``; real model download,
  paid API, real COMET weights and real GPU execution are never performed here.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid

from ..contracts import ContractError, DatasetManifest, canonical, digest, loads, require
from ..contracts.identity import VIEWS, sha256
from ..contracts.recipe import FieldError
from .directional import (
    ALLOWED_BENCHMARK_BATCH_SIZES, DEFAULT_BATCH_SIZES,
    Scored, check_batch_equivalence, generate_batched, protocol_comparability, score,
)
from .protocol import (
    EVAL_ROLES, EvalMethod, ProtocolDigest, SelectionPolicy, compile_protocol,
    metric_value, rank_candidates, resolve_batch_size, scorecard_for,
)
from .lab import compare_with_protocol

RESULT_SCHEMA = "xmodel.r6.independent-evaluation-result.v1"
SCORECARD_SCHEMA = "xmodel.r6.independent-scorecard.v1"
DECISION_SCHEMA = "xmodel.r6.independent-decision.v1"

FORBIDDEN_SPLITS = frozenset({"fit", "train", "training", "holdout", "test"})
NAMESPACES = frozenset({"engineering_fixture", "application"})
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_PATH_FORBIDDEN_RE = re.compile(r"(?:^|[/\\._\-])(holdout|test)(?:$|[/\\._\-])", re.IGNORECASE)

PUBLIC_REF_KEYS = frozenset({
    "kind", "id", "model_id", "revision", "digest", "asset_id", "run_id", "task_id",
    "stage_id", "attempt", "label", "source", "profile", "model_digest", "fixture_only",
    "digest_basis", "library_ref",
})

FIXTURE_PROFILES = {
    "baseline": "基线：固定不完整度/少量差异的受控参考输出（非真实模型推理）",
    "candidate_improved": "候选：各方向更接近参考且全部 EOS（受控样例）",
    "candidate_no_gain": "候选：与基线输出完全一致，无收益（受控样例）",
    "candidate_regressed": "候选：各方向 chrF++ 退化（受控样例）",
    "bidirectional_opposite": "候选：zh-my 提升但 my-zh 退化，双向相反（受控样例）",
    "single_direction_up": "候选：仅单方向（或主方向）提升的对照样例",
    "candidate_truncated": "候选：部分样本触达 max_new_tokens 截断、未达 EOS（受控样例）",
    "candidate_semantic_degraded": "候选：显式标注 SEVERE 语义退化（受控样例）",
    "candidate_unreviewed_semantics": "候选：chrF++ 提升但语义评审未完成（受控样例）",
    "candidate_batch_unstable": "候选：batch>1 输出/EOS/截断偏离 batch 1（受控批量异常样例）",
    "candidate_batch_runtime_error": "候选：batch>1 抛执行异常，触发回退 batch 1 重试（受控样例）",
}


def _is_hex64(v):
    return isinstance(v, str) and _HEX64_RE.fullmatch(v) is not None


def _finite(v):
    return type(v) in (int, float) and isfinite(v)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _public_ref(ref):
    if not isinstance(ref, dict):
        return {"kind": "unknown"}
    out = {}
    for k in PUBLIC_REF_KEYS:
        if k not in ref:
            continue
        v = ref[k]
        if k == "library_ref" and isinstance(v, dict):
            out[k] = {kk: v.get(kk) for kk in ("id", "kind", "revision", "digest") if kk in v}
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
    return out


def fact_missing_rule(row, output):
    """Deterministic key-fact flag: True = violation (expected number/fact absent).

    Uses explicit ``fact_token`` when declared on the row, else digit tokens in
    ``source``. This is a deterministic flag, never a semantic truth oracle.
    """
    text = output.get("text", "") if isinstance(output, dict) else ""
    ft = row.get("fact_token")
    if isinstance(ft, str) and ft.strip():
        tokens = [ft.strip()]
    else:
        tokens = re.findall(r"\d+(?:\.\d+)?", str(row.get("source", "")))
    return any(tok not in text for tok in tokens)


def default_domain_rules(extra=None):
    rules = {"fact_missing": fact_missing_rule}
    if extra:
        rules.update(extra)
    return rules


def fixture_bundle(name="std", *, role="DEV_SELECTION", directions=("zh-my", "my-zh"),
                   domains=("medical", "general"), per_dir=8, namespace="engineering_fixture",
                   prefix="fx"):
    """Build a deterministic small evaluation bundle (no holdout/Test, role pinned)."""
    if role not in EVAL_ROLES:
        raise FieldError("dataset.role", "evaluation fixture role must be DEV_SELECTION, "
                         "INDEPENDENT_EVAL or RETENTION (never FIT/holdout/Test)",
                         None, code="INVALID_EVAL_ROLE", allowed=sorted(EVAL_ROLES))
    if namespace not in NAMESPACES:
        raise FieldError("dataset.namespace", "unsupported evaluation namespace",
                         None, code="INVALID_NAMESPACE")
    dirs = tuple(sorted({d for d in directions if isinstance(d, str) and d.strip()}))
    if not dirs:
        raise FieldError("dataset.directions", "at least one direction required")
    doms = tuple(sorted({d.strip() for d in domains if isinstance(d, str) and d.strip()})) or ("general",)
    per_dir = int(per_dir)
    if per_dir < 2 or per_dir > 500:
        raise FieldError("dataset.per_dir", "per_dir must be in [2, 500]")
    source_digest = digest({"fixture_bundle_source": name, "role": role, "dirs": list(dirs)})
    rows = []
    i = 0
    for d in dirs:
        for k in range(per_dir):
            dom = doms[i % len(doms)]
            fact = str(100 + (i % 37))
            rows.append({
                "id": f"{prefix}-{role.lower()}-{i:03d}", "group": f"{d}-fam-{k % 4}",
                "role": role, "direction": d, "domain": dom,
                "source": f"{d} synthetic source sample {i} item {fact}",
                "target": f"{d} 参考译文 编号{fact} 样本{i} 完整内容",
                "fact_token": fact,
            })
            i += 1
    view = {"DEV_SELECTION": "DEV_SELECTION_EVAL_ONLY",
            "INDEPENDENT_EVAL": "INDEPENDENT_EVAL_ONLY",
            "RETENTION": "RETENTION_ONLY"}[role]
    md = digest({"namespace": namespace, "role": role, "view": view,
                 "source": source_digest, "rows": rows})
    manifest = DatasetManifest(md, role, view, namespace)
    return {
        "bundle_id": name, "rows": rows, "role": role, "view": view,
        "namespace": namespace, "source_digest": source_digest, "manifest_digest": md,
        "manifest": manifest, "provenance": "CONTROLLED_LOCAL_FIXTURE",
        "per_dir": per_dir, "directions": list(dirs), "domains": list(doms),
    }


def public_dataset_summary(bundle):
    if bundle is None:
        return None
    d_counts, dom_counts = {}, {}
    for r in bundle["rows"]:
        d_counts[r["direction"]] = d_counts.get(r["direction"], 0) + 1
        dv = r.get("domain")
        dom_label = dv.strip() if isinstance(dv, str) and dv.strip() else "UNSPECIFIED"
        dom_counts[dom_label] = dom_counts.get(dom_label, 0) + 1
    return {
        "bundle_id": bundle.get("bundle_id"), "role": bundle["role"], "view": bundle["view"],
        "namespace": bundle["namespace"], "source_digest": bundle["source_digest"],
        "manifest_digest": bundle["manifest_digest"], "n": len(bundle["rows"]),
        "row_count": len(bundle["rows"]),
        "row_ids_digest": digest(sorted(r["id"] for r in bundle["rows"])),
        "direction_counts": dict(sorted(d_counts.items())),
        "domain_counts": dict(sorted(dom_counts.items())),
        "directions": sorted(d_counts), "domains": sorted(dom_counts),
        "provenance": bundle.get("provenance", "DECLARED_EVALUATION_ROWS"),
        "includes_reference_text": False, "includes_fit_rows": False,
    }


def make_dataset_bundle(raw_rows, *, role=None, view=None, namespace=None,
                        source_digest=None, bundle_id="inline"):
    """Validate caller rows and construct a DatasetManifest with exact score() digest."""
    require(isinstance(raw_rows, list) and bool(raw_rows), "evaluation rows must be a non-empty list")
    r0 = raw_rows[0]
    role_val = role or (r0.get("role") if isinstance(r0, dict) else None)
    if role_val not in EVAL_ROLES:
        raise FieldError("dataset.role", "role must be DEV_SELECTION, INDEPENDENT_EVAL or RETENTION; "
                         "FIT/holdout/Test evaluation is forbidden", None,
                         code="INVALID_EVAL_ROLE", allowed=sorted(EVAL_ROLES))
    ns = namespace or "engineering_fixture"
    if ns not in NAMESPACES:
        raise FieldError("dataset.namespace", "namespace must be engineering_fixture or application",
                         None, code="INVALID_NAMESPACE")
    default_views = {"DEV_SELECTION": "DEV_SELECTION_EVAL_ONLY",
                     "INDEPENDENT_EVAL": "INDEPENDENT_EVAL_ONLY",
                     "RETENTION": "RETENTION_ONLY"}
    v = view or default_views[role_val]
    from ..contracts.identity import VIEWS
    if v not in VIEWS[role_val]:
        raise FieldError("dataset.view", "view does not belong to evaluation role", None,
                         code="INVALID_EVAL_VIEW")
    seen = set()
    clean_rows = []
    for r in raw_rows:
        if not isinstance(r, dict):
            raise FieldError("dataset.rows", "each row must be an object")
        if r.get("role") != role_val:
            raise FieldError("dataset.rows.role", "row role differs from dataset role",
                             None, code="ROLE_MISMATCH")
        sp = r.get("split")
        if isinstance(sp, str) and sp.strip().lower() in FORBIDDEN_SPLITS:
            raise FieldError("dataset.rows.split", "FIT/holdout/Test split rows are forbidden in evaluation",
                             None, code="FORBIDDEN_SPLIT")
        rid = r.get("id")
        if not isinstance(rid, str) or not rid.strip() or rid in seen:
            raise FieldError("dataset.rows.id", "row id must be non-empty and unique")
        seen.add(rid)
        if not isinstance(r.get("group"), str) or not r["group"].strip():
            raise FieldError("dataset.rows.group", "scenario family group required")
        if not isinstance(r.get("direction"), str) or not r["direction"].strip():
            raise FieldError("dataset.rows.direction", "direction string required")
        for k in ("source", "target"):
            if not isinstance(r.get(k), str) or not r[k].strip():
                raise FieldError("dataset.rows." + k, "non-empty string required")
        clean_rows.append(dict(r))
    clean_rows = sorted(clean_rows, key=lambda r: r["id"])
    sd = source_digest or digest({"eval_sources": [[r["id"], r["source"]] for r in clean_rows]})
    sha256(sd)
    md = digest({"namespace": ns, "role": role_val, "view": v,
                 "source": sd, "rows": clean_rows})
    manifest = DatasetManifest(md, role_val, v, ns)
    return {
        "bundle_id": bundle_id, "rows": clean_rows, "role": role_val, "view": v,
        "namespace": ns, "source_digest": sd, "manifest_digest": md,
        "manifest": manifest, "provenance": "DECLARED_EVALUATION_ROWS",
    }


def check_fit_disjoint(bundle, fit_lineage):
    if fit_lineage is None:
        return
    if isinstance(fit_lineage, list):
        fit_lineage = {"group_ids": fit_lineage}
    if not isinstance(fit_lineage, dict):
        raise FieldError("fit_lineage", "fit_lineage must be an object")
    eval_ids = {r["id"] for r in bundle["rows"]}
    eval_groups = {r["group"] for r in bundle["rows"]}
    id_overlap = sorted(eval_ids & {x for x in fit_lineage.get("row_ids", []) if isinstance(x, str)})
    group_overlap = sorted(eval_groups & {x for x in fit_lineage.get("group_ids", []) if isinstance(x, str)})
    if id_overlap or group_overlap:
        raise FieldError("fit_lineage", "evaluation overlaps FIT row ids or scenario families: "
                         + "ids=" + str(len(id_overlap)) + ", groups=" + str(len(group_overlap)),
                         None, code="FIT_EVAL_OVERLAP")


def controlled_comet_scores(rows, outputs):
    """Deterministic controlled COMET stand-in (difflib ratio), NEVER real COMET."""
    by_id = {o["id"]: o for o in (outputs or []) if isinstance(o, dict) and "id" in o}
    scores = {}
    for r in rows:
        o = by_id.get(r["id"], {"text": "", "status": "FAILED"})
        text = o.get("text", "") if o.get("status") in ("COMPLETE", "EOS") else ""
        scores[r["id"]] = round(float(SequenceMatcher(None, text, r["target"]).ratio()), 6)
    info = {
        "model": "controlled-fixture-comet", "asset_digest": digest({"controlled_fixture_comet": "v1"}),
        "version": "fixture-1", "provenance": "CONTROLLED_FIXTURE_COMET", "real_local_comet": False,
    }
    return scores, info


def make_fixture_runner(profile):
    """Return deterministic ``generate_fn(chunk_rows, ctx)`` for a declared fixture profile.

    Controlled local strings only; no model weights, no network, no GPU. Labels are
    declared separately via ``fixture_severe_labels`` (never inferred from chrF++).
    """
    if profile not in FIXTURE_PROFILES and profile != "candidate_unreviewed_semantics":
        raise FieldError("modelRef.profile", "unknown controlled fixture profile: " + str(profile),
                         None, code="UNKNOWN_FIXTURE_PROFILE", allowed=sorted(FIXTURE_PROFILES))

    def gen(chunk_rows, ctx):
        items = []
        for idx, r in enumerate(chunk_rows):
            target = r["target"]
            fact = r.get("fact_token", "")
            eff_profile = profile
            if profile == "candidate_batch_unstable" and ctx["batch_size"] == 1:
                eff_profile = "candidate_improved"
            if profile == "candidate_batch_runtime_error" and ctx["batch_size"] > 1:
                raise RuntimeError("controlled batch runtime failure")

            status = "EOS"
            eos = True
            text = target
            if eff_profile == "baseline":
                text = target[:-3] + " 略"
            elif eff_profile == "candidate_improved":
                text = target
            elif eff_profile == "candidate_no_gain":
                text = target[:-3] + " 略"
            elif eff_profile == "candidate_regressed":
                text = "完全无关文本 " + str(idx) + " xyz"
            elif eff_profile == "bidirectional_opposite":
                text = target if r["direction"] == "zh-my" else ("偏离原意的译文 " + str(idx))
            elif eff_profile == "single_direction_up":
                text = target if r["direction"] == "zh-my" else (target[:-3] + " 略")
            elif eff_profile == "candidate_truncated":
                try:
                    rnum = int(str(r["id"]).rsplit("-", 1)[1])
                except (IndexError, ValueError):
                    rnum = idx
                if rnum % 3 == 0:
                    text = target[:5]
                    status = "LENGTH"
                    eos = False
                else:
                    text = target
            elif eff_profile in ("candidate_semantic_degraded", "candidate_unreviewed_semantics"):
                text = target
            elif eff_profile == "candidate_batch_unstable":
                # ctx["batch_size"] > 1 here: corrupt first item of each non-trivial chunk.
                if idx == 0:
                    text = target[:4]
                    status = "LENGTH"
                    eos = False
                else:
                    text = target
            max_new = int(ctx["max_new_tokens"])
            gt = max_new if status == "LENGTH" else min(12, max_new)
            if eos and gt >= max_new and max_new > 1:
                gt = max_new - 1
            items.append({
                "id": r["id"], "text": text, "status": status, "eos_reached": eos,
                "finish_reason": "length" if status == "LENGTH" else "stop",
                "generated_tokens": gt,
                "fact_token_checked": fact,
            })
        actual_controls = {k: ctx.get(k) for k in ("max_new_tokens", "do_sample",
                                                   "repetition_penalty", "eos_token_id", "num_beams")}
        return {"items": items, "actual_controls": actual_controls}

    return gen


def fixture_severe_labels(profile, rows):
    if profile in ("candidate_unreviewed_semantics",):
        ids = [r["id"] for r in rows]
        half = ids[:max(1, len(ids) // 2)]
        return {rid: "CLEAR" for rid in half}
    if profile == "candidate_semantic_degraded":
        out = {}
        for i, r in enumerate(rows):
            out[r["id"]] = "SEVERE" if i % 2 == 0 else "CLEAR"
        return out
    return {r["id"]: "CLEAR" for r in rows}


def make_eval_protocol(project_id="default", *, method_id="indep-eval-08a", role="DEV_SELECTION",
                       directions=("zh-my", "my-zh"), domains=("medical", "general"),
                       metrics=None, decoding=None, hard_constraints=None,
                       ranking=None, fallback=None, references=None,
                       method_project_id=None, policy_id="indep-sel-08a"):
    """Compile an EvalMethod + SelectionPolicy into a ProtocolDigest (04C)."""
    if metrics is None:
        metrics = [
            "chrfpp", "chrf",
            {"name": "comet"}, {"name": "eos_rate", "direction": "higher"},
            "severe_rate", "completion_rate", "length_cap_rate", "latency_ms_mean",
            {"name": "domain_flag_rate:fact_missing", "direction": "lower"},
        ]
    if decoding is None:
        decoding = {"max_new_tokens": 64, "do_sample": False, "batch_size": 4,
                    "repetition_penalty": 1.0, "eos_token_id": 2, "seed": 0}
    if hard_constraints is None:
        hard_constraints = [
            {"name": "no_length_cap_increase", "metric": "length_cap_rate", "mode": "DELTA",
             "direction": "lower", "value": 0.0},
            {"name": "min_completion_floor", "metric": "completion_rate", "mode": "ABSOLUTE",
             "op": ">=", "value": 1.0},
        ]
    em = EvalMethod(
        project_id=(method_project_id or project_id), method_id=method_id, title=method_id,
        role=role, metrics=metrics, references=references or {}, decoding=decoding,
        domains=list(domains) if domains != ("*",) else "*", directions=list(directions))
    sp = SelectionPolicy(
        project_id=(method_project_id or project_id), policy_id=policy_id, title=policy_id,
        hard_constraints=hard_constraints, ranking=ranking, fallback=fallback)
    return compile_protocol(em, sp)


def fixture_default_protocol(project_id="default", *, directions=("zh-my", "my-zh"),
                             domains=("medical", "general"), role="DEV_SELECTION",
                             pin_bundle=True, bundle_name="std", per_dir=8,
                             metrics=None, decoding=None, hard_constraints=None,
                             ranking=None, fallback=None):
    refs = None
    if pin_bundle:
        b = fixture_bundle(bundle_name, role=role, directions=directions, domains=domains, per_dir=per_dir)
        refs = {"manifest_digest": b["manifest_digest"], "source_digest": b["source_digest"]}
    return make_eval_protocol(
        project_id, role=role, directions=directions, domains=domains, metrics=metrics,
        decoding=decoding, hard_constraints=hard_constraints, ranking=ranking,
        fallback=fallback, references=refs)


def resolve_protocol(protocol, selection_policy=None, *, project_id=None, protocol_store=None):
    """Resolve ProtocolDigest | hex digest | store ref | inline EvalMethod/draft dict."""
    if isinstance(protocol, ProtocolDigest):
        return protocol
    if isinstance(protocol, str):
        if not _is_hex64(protocol):
            raise FieldError("protocol", "protocol string must be a hex64 protocol_digest", None,
                             code="INVALID_PROTOCOL_DIGEST")
        if protocol_store is None:
            raise FieldError("protocol", "hex64 protocol lookup requires EvaluationProtocolStore; "
                             "pass a ProtocolDigest object for in-process calls")
        matches = protocol_store.find_protocol_versions(project_id, protocol_digest_value=protocol, limit=100)
        if not matches:
            raise KeyError("evaluation protocol digest not found in project")
        specs = {canonical(m["specification"]) for m in matches}
        if len(specs) != 1:
            raise FieldError("protocol", "ambiguous protocol digest in store")
        body = matches[0]
        return ProtocolDigest(body["protocol_digest"], body["role"], body["specification"])
    if not isinstance(protocol, dict):
        raise FieldError("protocol", "protocol must be ProtocolDigest, hex64, ref object or EvalMethod dict")
    if "protocol_digest" in protocol and "specification" in protocol:
        return ProtocolDigest(protocol["protocol_digest"], protocol["role"], protocol["specification"])
    if protocol_store is not None:
        if isinstance(protocol.get("protocol_digest"), str):
            return resolve_protocol(protocol["protocol_digest"], project_id=project_id,
                                    protocol_store=protocol_store)
        pid = protocol.get("protocol_id") or (protocol.get("id") if "revision" in protocol else None)
        if isinstance(pid, str) and pid:
            return protocol_store.get_protocol_digest(project_id, pid, protocol.get("revision"))
    if "eval_method" in protocol:
        return compile_protocol(protocol["eval_method"], protocol.get("selection_policy") or selection_policy,
                                project_id=project_id)
    return compile_protocol(protocol, selection_policy, project_id=project_id)


def _protocol_comet_spec(pd):
    for m in pd.metrics:
        if m["name"] == "comet":
            return dict(m.get("params") or {})
    return None


def _protocol_declares(pd, name):
    return any(m["name"] == name for m in pd.metrics)


def _slice_comet_from_ids(ids, n, comet_scores, prov, info):
    vals = [comet_scores[i] for i in ids if i in comet_scores and _finite(comet_scores[i])]
    obs = len(vals)
    ok = type(n) is int and n > 0 and obs == n
    return {
        "comet": (sum(vals) / n) if ok else None,
        "comet_status": "MEASURED" if ok else ("PARTIAL" if obs else "NOT_MEASURED"),
        "comet_observed_n": obs, "comet_missing_count": (n - obs) if type(n) is int else None,
        "comet_provenance": prov,
        "comet_model": info.get("model"), "comet_asset_digest": info.get("asset_digest"),
        "comet_version": info.get("version"),
        "real_local_comet": bool(ok and prov == "LOCAL_COMET_OFFLINE"),
    }


def _fill_preserving_comet(sd):
    c = sd.get("comet")
    if not _finite(c):
        c = None
    sd["comet"] = c
    if sd.get("comet_status") not in ("MEASURED", "PARTIAL", "NOT_MEASURED"):
        sd["comet_status"] = "MEASURED" if c is not None else "NOT_MEASURED"
    n = sd.get("n")
    sd.setdefault("comet_observed_n", n if c is not None else 0)
    if type(n) is int:
        sd["comet_missing_count"] = max(0, n - sd["comet_observed_n"])
    else:
        sd.setdefault("comet_missing_count", None)
    sd.setdefault("comet_provenance", "NOT_MEASURED" if c is None else "DECLARED_NOT_AUTHENTICATED")
    sd["real_local_comet"] = bool(sd.get("real_local_comet") is True
                                  and c is not None and sd["comet_provenance"] == "LOCAL_COMET_OFFLINE")
    mv = dict(sd.get("metric_values") or {})
    mv["comet"] = c
    sd["metric_values"] = mv


def _apply_comet_to_report(report, rows, comet_scores, comet_info):
    """Set full-denominator COMET fields on direction/domain summaries and metric_values.

    When ``comet_scores`` is None, existing measured COMET fields on a precomputed
    report are preserved (never zeroed or invented).
    """
    rep = loads(canonical(report).decode("utf-8"))
    info = dict(comet_info or {})
    details = rep.get("rows") if isinstance(rep.get("rows"), list) else []
    row_dom = {}
    if rows is not None:
        for r in rows:
            dv = r.get("domain")
            row_dom[r["id"]] = (dv.strip() if isinstance(dv, str) and dv.strip() else "UNSPECIFIED")
    else:
        for r in details:
            dv = r.get("domain")
            row_dom[r["id"]] = (dv.strip() if isinstance(dv, str) and dv.strip() else "UNSPECIFIED")

    dirs = rep.get("directions") if isinstance(rep.get("directions"), dict) else {}
    doms = rep.get("domain_metrics") if isinstance(rep.get("domain_metrics"), dict) else {}
    prov = (str(info.get("provenance") or "DECLARED_NOT_AUTHENTICATED")
            if comet_scores is not None else "NOT_MEASURED")
    for d, sd in dirs.items():
        if comet_scores is not None:
            ids = [r["id"] for r in details if r.get("direction") == d and "id" in r]
            sd.update(_slice_comet_from_ids(ids, sd.get("n"), comet_scores, prov, info))
            mv = dict(sd.get("metric_values") or {})
            mv["comet"] = sd["comet"]
            sd["metric_values"] = mv
        else:
            _fill_preserving_comet(sd)
    for d, dmap in doms.items():
        if not isinstance(dmap, dict):
            continue
        for dom, dd in dmap.items():
            if comet_scores is not None:
                ids = [r["id"] for r in details
                       if r.get("direction") == d and row_dom.get(r.get("id"), "UNSPECIFIED") == dom]
                dd.update(_slice_comet_from_ids(ids, dd.get("n"), comet_scores, prov, info))
                mv = dict(dd.get("metric_values") or {})
                mv["comet"] = dd["comet"]
                dd["metric_values"] = mv
            else:
                _fill_preserving_comet(dd)
    states = {sd.get("comet_status", "NOT_MEASURED") for sd in dirs.values()}
    if comet_scores is not None or not isinstance(rep.get("comet_summary"), dict):
        rep["comet_summary"] = {
            "status": (next(iter(states)) if len(states) == 1 else ("MIXED" if states else "NOT_MEASURED")),
            "provenance": (prov if comet_scores is not None
                           else ("DECLARED_NOT_AUTHENTICATED" if any(_finite(sd.get("comet")) for sd in dirs.values())
                                 else "NOT_MEASURED")),
            "model": info.get("model") if comet_scores is not None else None,
            "asset_digest": info.get("asset_digest") if comet_scores is not None else None,
            "version": info.get("version") if comet_scores is not None else None,
            "real_local_comet": bool(comet_scores is not None and prov == "LOCAL_COMET_OFFLINE"),
        }
    return rep


def _finalize_metric_values(rep, pd):
    specs = list(pd.metrics)
    for sd in (rep.get("directions") or {}).values():
        if not isinstance(sd, dict):
            continue
        mv = dict(sd.get("metric_values") or {})
        for m in specs:
            name = m["name"]
            if name == "comet":
                mv[name] = sd.get("comet") if _finite(sd.get("comet")) else None
            elif name not in mv or mv[name] is None:
                mv[name] = metric_value(sd, name)
        sd["metric_values"] = mv
    for dmap in (rep.get("domain_metrics") or {}).values():
        if not isinstance(dmap, dict):
            continue
        for dd in dmap.values():
            if not isinstance(dd, dict):
                continue
            mv = dict(dd.get("metric_values") or {})
            for m in specs:
                name = m["name"]
                if name == "comet":
                    mv[name] = dd.get("comet") if _finite(dd.get("comet")) else None
                elif name not in mv or mv[name] is None:
                    mv[name] = metric_value(dd, name)
            dd["metric_values"] = mv
    return rep


def _outputs_from_predictions(pred, rows):
    if isinstance(pred, list):
        return [dict(o) for o in pred]
    if isinstance(pred, dict):
        out = []
        for r in rows:
            rid = r["id"]
            if rid not in pred:
                continue
            v = pred[rid]
            if isinstance(v, str):
                out.append({"id": rid, "text": v, "status": "EOS", "eos_reached": True})
            elif isinstance(v, dict):
                d = dict(v)
                d["id"] = rid
                out.append(d)
            else:
                raise FieldError("modelRef.predictions", "prediction values must be strings or output objects")
        return out
    raise FieldError("modelRef.predictions", "predictions must be a list or id->output mapping")


def _labels_for(item, key, md, global_labels, profile, rows):
    from .directional import SEVERITY_LABELS
    cand = None
    if isinstance(item, dict) and isinstance(item.get("severe_labels"), dict):
        cand = item["severe_labels"]
    elif isinstance(global_labels, dict):
        vals = list(global_labels.values())
        if all(isinstance(v, str) and v in SEVERITY_LABELS for v in vals):
            cand = global_labels
        elif isinstance(global_labels.get(key), dict):
            cand = global_labels[key]
        elif isinstance(global_labels.get(md), dict):
            cand = global_labels[md]
    if cand is not None:
        return dict(cand)
    if profile is not None:
        return fixture_severe_labels(profile, rows)
    return {}


def _run_comet(comet_evaluator, fixture_comet, rows, outputs, pd):
    if comet_evaluator is not None:
        by_id = {o["id"]: o for o in outputs if isinstance(o, dict) and "id" in o}
        srcs = [r["source"] for r in rows]
        hyps = [by_id.get(r["id"], {}).get("text", "") for r in rows]
        refs = [r["target"] for r in rows]
        res = comet_evaluator(srcs, hyps, refs, _protocol_comet_spec(pd))
        if not isinstance(res, dict) or "scores" not in res:
            raise FieldError("comet_evaluator", "comet_evaluator must return an object with scores")
        raw_scores = res["scores"]
        if isinstance(raw_scores, dict):
            smap = {k: (float(v) if _finite(v) else None) for k, v in raw_scores.items() if k in {r["id"] for r in rows}}
        elif isinstance(raw_scores, list) and len(raw_scores) == len(rows):
            smap = {r["id"]: (float(v) if _finite(v) else None) for r, v in zip(rows, raw_scores)}
        else:
            raise FieldError("comet_evaluator", "comet scores length must match evaluation denominator")
        prov = res.get("provenance")
        if not isinstance(prov, str) or not prov:
            prov = "DECLARED_LOCAL_COMET_UNVERIFIED"
        info = {"model": res.get("model"), "asset_digest": res.get("asset_digest"),
                "version": res.get("version"), "provenance": prov,
                "real_local_comet": bool(res.get("real_local_comet", True) and prov == "LOCAL_COMET_OFFLINE")}
        return smap, info
    if fixture_comet:
        return controlled_comet_scores(rows, outputs)
    return None, None


def _item_results(outputs):
    import hashlib
    out = []
    for o in outputs:
        text = o.get("text", "") if isinstance(o.get("text"), str) else ""
        out.append({
            "id": o.get("id"), "status": o.get("status"),
            "eos_reached": o.get("eos_reached") if type(o.get("eos_reached")) is bool else None,
            "generated_tokens": o.get("generated_tokens") if _finite(o.get("generated_tokens")) else None,
            "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text_length": len(text),
        })
    return out


def _score_with_bundle(bundle, pd, md, outputs, labels, rules, blind_read,
                       family_resamples, direction_contract):
    rows = bundle["rows"]
    route_digest = pd.references.get("route_digest") or digest({
        "route": "08A-independent-eval", "manifest": bundle["manifest_digest"]})
    sc = score(bundle["manifest"], rows, bundle["source_digest"], pd, md, outputs,
               route_digest=route_digest, controls=pd.controls, severe_labels=labels,
               domain_rules=rules, blind_read=blind_read, family_resamples=family_resamples,
               direction_contract=direction_contract, extended=True)
    return sc.report


def _run_generation_once(bundle, pd, bs, runner_fn, md, labels, rules, blind_read,
                         family_resamples, direction_contract, clk, timing_prov,
                         comet_evaluator, fixture_comet, static_comet_bundle,
                         static_comet_base_texts, checkpoint, on_checkpoint):
    rows = bundle["rows"]
    t0 = clk()
    g = generate_batched(rows, bs, runner_fn, controls=pd.controls, checkpoint=checkpoint,
                         on_checkpoint=on_checkpoint, clock=clk,
                         timing_provenance=timing_prov, fallback_batch_size=1)
    t_gen_done = clk()
    outputs = g["outputs"]
    smap, cinfo = _run_comet(comet_evaluator, fixture_comet, rows, outputs, pd)
    if smap is None and static_comet_bundle is not None:
        static_map, static_info = static_comet_bundle
        by_id_out = {o["id"]: o for o in outputs}
        if static_comet_base_texts is None:
            filtered = dict(static_map)
        else:
            filtered = {i: v for i, v in static_map.items()
                        if i in static_comet_base_texts
                        and by_id_out.get(i, {}).get("text") == static_comet_base_texts[i]}
        smap, cinfo = filtered, dict(static_info or {})
    sc = _score_with_bundle(bundle, pd, md, outputs, labels, rules, blind_read,
                            family_resamples, direction_contract)
    t_end = clk()
    run_timing = {
        "load_ms": g["timing"].get("load_ms"),
        "generation_ms": g["timing"].get("generation_ms"),
        "persist_ms": g["timing"].get("persist_ms"),
        "score_ms": max(0.0, (t_end - t_gen_done) * 1000.0),
        "end_to_end_ms": max(0.0, (t_end - t0) * 1000.0),
        "provenance": timing_prov, "device": "CPU", "real_gpu": False,
    }
    by_id_out = {o["id"]: o for o in outputs}
    from .directional import _run_performance_block
    rep = dict(sc)
    rep["performance"] = _run_performance_block(rows, by_id_out, rep["directions"], run_timing)
    rep = _apply_comet_to_report(rep, rows, smap, cinfo)
    return {
        "batch_size": bs, "report": rep, "outputs": outputs, "execution": g["execution"],
        "run_timing": run_timing, "performance": rep["performance"], "checkpoint": g["checkpoint"],
        "comet_scores": smap, "comet_info": cinfo,
    }


def _benchmark_model(bundle, pd, md, runner_fn, labels, rules, blind_read,
                     family_resamples, direction_contract, clk, timing_prov,
                     comet_evaluator, fixture_comet, static_comet_bundle,
                     batch_sizes, prefer_throughput, chrfpp_tolerance, comet_tolerance,
                     checkpoint_loader, checkpoint_saver, ckpt_scope):
    configured = int(pd.decoding["batch_size"])
    sizes_set = {1, configured}
    requested_grid = list(batch_sizes) if batch_sizes is not None else list(DEFAULT_BATCH_SIZES)
    for s in requested_grid:
        if type(s) is not int or s not in ALLOWED_BENCHMARK_BATCH_SIZES:
            raise FieldError("benchmark.batch_sizes",
                             "benchmark comparison grid batch sizes must be #100 [1, 4, 8] "
                             "(16 allowed only when explicitly requested); "
                             "protocol decoding.batch_size is evaluated separately as configured reference",
                             None, code="INVALID_BATCH_SIZE",
                             allowed=list(ALLOWED_BENCHMARK_BATCH_SIZES))
        sizes_set.add(s)
    sizes = sorted(sizes_set)
    runs = {}
    base_texts = None
    for bs in sizes:
        ck_key = digest({"scope": ckpt_scope, "batch_size": bs}) if ckpt_scope else None
        ckpt = checkpoint_loader(ck_key) if (checkpoint_loader and ck_key) else None
        on_ck = None
        if checkpoint_saver is not None and ck_key:
            def on_ck(snapshot, _k=ck_key, _bs=bs):
                checkpoint_saver(_k, _bs, snapshot)
        r = _run_generation_once(
            bundle, pd, bs, runner_fn, md, labels, rules, blind_read, family_resamples,
            direction_contract, clk, timing_prov, comet_evaluator, fixture_comet,
            static_comet_bundle, base_texts, ckpt, on_ck)
        runs[bs] = r
        if bs == 1:
            base_texts = {o["id"]: o["text"] for o in r["outputs"]}

    rows = bundle["rows"]
    n_all = len(rows)
    run_public = {}
    for bs in sizes:
        r = runs[bs]
        rep, dirs = r["report"], r["report"]["directions"]
        cs = r["comet_scores"]
        comet_all = (sum(cs[i] for i in (x["id"] for x in rows)) / n_all
                     if cs is not None and all(_finite(cs.get(x["id"])) for x in rows) and n_all else None)
        complete = sum(dirs[d].get("complete", 0) for d in dirs)
        cap = sum(dirs[d].get("length_cap_count", 0) for d in dirs)
        exec_pub = {k: v for k, v in r["execution"].items() if k != "fallback_applied"}
        exec_pub["chunk_fallback_applied"] = bool(r["execution"].get("fallback_applied"))
        comp = None if bs == 1 else check_batch_equivalence(
            {"report": runs[1]["report"], "execution": runs[1]["execution"]},
            {"report": r["report"], "execution": r["execution"]},
            chrfpp_tolerance=chrfpp_tolerance, comet_tolerance=comet_tolerance)
        run_public[bs] = {
            "batch_size": bs, "effective_batch_size": (1 if exec_pub["chunk_fallback_applied"] else bs),
            "n": n_all, "complete": complete,
            "completion_rate": (complete / n_all if n_all else None),
            "eos_count": rep["eos_summary"]["eos_count"], "eos_rate": rep["eos_summary"]["eos_rate"],
            "length_cap_count": cap, "length_cap_rate": (cap / n_all if n_all else None),
            "chrfpp_by_direction": {d: dirs[d].get("strict_chrfpp") for d in sorted(dirs)},
            "comet": comet_all, "comet_status": rep["comet_summary"]["status"],
            "performance": r["performance"], "execution": exec_pub,
            "comparison_vs_batch1": comp, "item_results": _item_results(r["outputs"]),
        }

    anomaly_reasons = set()
    batch_anomaly = False
    for bs in sizes:
        ex = runs[bs]["execution"]
        if ex.get("actual_controls_match") is False:
            batch_anomaly = True
            anomaly_reasons.add("BATCH_REPETITION_PENALTY_OR_CONTROLS_DIFF")
        if bs == 1:
            continue
        comp = run_public[bs]["comparison_vs_batch1"]
        if ex.get("fallback_applied"):
            batch_anomaly = True
            anomaly_reasons.add("BATCH_CHUNK_EXCEPTION_OR_RETRY_FALLBACK")
        if not comp["equivalent"]:
            batch_anomaly = True
            anomaly_reasons.update(comp["reasons"])
            if not comp["output_exact_match"]:
                anomaly_reasons.add("BATCH_OUTPUT_DIFF_VS_BATCH1")

    resolution = resolve_batch_size(pd, batch_anomaly=batch_anomaly)
    selected_bs = resolution["batch_size"]
    mode = "PROTOCOL_FIXED_WITH_BATCH1_FALLBACK"
    if prefer_throughput and not batch_anomaly:
        eligible_bs = [1] + [bs for bs in sizes if bs > 1 and run_public[bs]["comparison_vs_batch1"]["equivalent"]]

        def _tkey(k):
            sps = run_public[k]["performance"].get("sentences_per_s")
            return (float(sps) if _finite(sps) else -1.0, -k)
        selected_bs = max(eligible_bs, key=_tkey)
        mode = "THROUGHPUT_FIRST_PARITY_GATED"

    chosen = runs[selected_bs]
    exec_public = {k: v for k, v in chosen["execution"].items() if k != "fallback_applied"}
    exec_public["chunk_fallback_applied"] = bool(chosen["execution"].get("fallback_applied"))
    exec_public.update({
        "configured_batch_size": configured, "selected_batch_size": selected_bs,
        "batch_fallback_applied": bool(resolution["fallback_applied"]),
        "batch_fallback_reason": resolution["reason"],
        "item_results": _item_results(chosen["outputs"]),
    })
    summary_reasons = sorted(anomaly_reasons) if batch_anomaly else ["BATCH_PARITY_VERIFIED"]
    notes = []
    if all(run_public[bs]["comet"] is None for bs in sizes):
        notes.append("COMET_NOT_MEASURED_IN_BATCH_CHECK")
    summary = {
        "tested_batch_sizes": sizes, "default_reference_batch_sizes": list(DEFAULT_BATCH_SIZES),
        "batch_grid_contract": "comparison grid {1,4,8} (+16 explicit opt-in only); protocol decoding.batch_size also evaluated as configured reference",
        "configured_batch_size": configured, "selected_batch_size": selected_bs,
        "effective_batch_size": (1 if exec_public["chunk_fallback_applied"] else selected_bs),
        "batch_anomaly": batch_anomaly, "fallback_applied": bool(resolution["fallback_applied"]),
        "fallback_batch_size": resolution["batch_size"] if batch_anomaly else None,
        "fallback_reason": resolution["reason"], "selection_mode": mode,
        "protocol_batch_resolution": resolution, "runs": [run_public[bs] for bs in sizes],
        "reasons": summary_reasons, "notes": notes, "real_gpu": False,
        "speedup_claim_boundary": "2-5x is an unverified estimate (#100); speedup only computed from measured timings.",
        "includes_reference_text": False, "includes_output_text": False,
    }
    return chosen["report"], exec_public, summary


def _derived_protocol_for_overrides(pd, overrides, project_id):
    pid = project_id or "default"
    base_em = {k: loads(canonical(pd.specification[k]).decode("utf-8"))
               for k in ("role", "metrics", "references", "decoding", "domains",
                         "directions", "direction_contract_digest", "views")}
    for k, v in overrides.items():
        if k in ("decoding", "references") and isinstance(v, dict):
            base_em[k] = {**base_em[k], **v}
        else:
            base_em[k] = loads(canonical(v).decode("utf-8"))
    em = EvalMethod(project_id=pid, method_id="alt-protocol", title="alt-protocol", **base_em)
    sp = SelectionPolicy(
        project_id=pid, policy_id="alt-policy",
        hard_constraints=list(pd.hard_constraints),
        ranking={"mode": pd.ranking["mode"],
                 "criteria": [dict(c) for c in pd.ranking["criteria"]]},
        fallback=dict(pd.fallback))
    return compile_protocol(em, sp, project_id=pid)


def _identity_from_library_detail(detail):
    card = detail.get("card") if isinstance(detail, dict) else None
    if not isinstance(card, dict):
        return None, "MODEL_LIBRARY_RECORD", {}
    ident = card.get("identity") if isinstance(card.get("identity"), dict) else {}
    for key in ("artifact_digest", "manifest_digest", "record_digest"):
        if _is_hex64(ident.get(key)):
            return ident[key], "MODEL_LIBRARY_" + key.upper(), card.get("ref") or {}
    if _is_hex64(card.get("card_digest")):
        return card["card_digest"], "MODEL_CARD_DIGEST", card.get("ref") or {}
    return None, "MODEL_LIBRARY_RECORD", card.get("ref") or {}


def _static_comet_for(item, key, md, comet_by_model):
    raw = item.get("comet_scores") if isinstance(item, dict) else None
    info = item.get("comet_info") if isinstance(item, dict) else None
    if raw is None and isinstance(comet_by_model, dict):
        entry = comet_by_model.get(key) or comet_by_model.get(md)
        if isinstance(entry, dict) and "scores" in entry:
            raw, info = entry["scores"], entry.get("info") or info
        elif isinstance(entry, dict):
            raw = entry
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        raise FieldError("modelRef.comet_scores", "comet_scores must map row id to finite number or None")
    smap = {k: (float(v) if _finite(v) else None) for k, v in raw.items()}
    cinfo = dict(info or {"provenance": "DECLARED_NOT_AUTHENTICATED"})
    if cinfo.get("provenance") == "LOCAL_COMET_OFFLINE":
        # Only an actually invoked local COMET evaluator may claim offline local execution.
        cinfo["provenance"] = "DECLARED_STATIC_COMET"
        cinfo["real_local_comet"] = False
    cinfo["provenance"] = cinfo.get("provenance") or "DECLARED_NOT_AUTHENTICATED"
    return smap, cinfo


def _ensure_extended_precomputed(rep):
    from .directional import _eos_evidence_present, _eos_reached_flag
    details = rep.get("rows") if isinstance(rep.get("rows"), list) else []
    dirs = rep.get("directions") if isinstance(rep.get("directions"), dict) else {}
    n_all = len(details)
    for d, sd in dirs.items():
        if not isinstance(sd, dict):
            continue
        grp = [r for r in details if r.get("direction") == d]
        n = sd.get("n", len(grp))
        eobs = sum(int(_eos_evidence_present(r)) for r in grp)
        ecnt = sum(int(_eos_reached_flag(r)) for r in grp)
        if "eos_rate" not in sd:
            sd["eos_count"], sd["eos_observed_n"] = ecnt, eobs
            sd["eos_rate"] = (ecnt / n if eobs == n and type(n) is int and n > 0 else None)
        sd.setdefault("truncation_count", sd.get("length_cap_count", 0))
        sd.setdefault("truncation_rate", sd.get("length_cap_rate"))
    es_obs = sum(int(_eos_evidence_present(r)) for r in details)
    es_cnt = sum(int(_eos_reached_flag(r)) for r in details)
    if "eos_summary" not in rep:
        rep["eos_summary"] = {"n": n_all, "eos_count": es_cnt, "eos_observed_n": es_obs,
                              "eos_rate": (es_cnt / n_all if es_obs == n_all and n_all else None)}
    from .directional import _run_performance_block
    by_id = {r["id"]: r for r in details if "id" in r}
    proxy_rows = [{"id": r["id"]} for r in details if "id" in r]
    if "performance" not in rep:
        rep["performance"] = _run_performance_block(proxy_rows, by_id, dirs, None)
    return rep


def _evaluate_one_arm(i, entry, env):
    pd, bundle = env["pd"], env["bundle"]
    project_id = env["project_id"]
    pre_scored = None
    if isinstance(entry, Scored):
        pre_scored = entry
        item = {"kind": "score_receipt"}
    elif isinstance(entry, str):
        item = {"kind": ("model_digest" if _is_hex64(entry) else "model_ref_label"), "id": entry}
        if _is_hex64(entry):
            item["digest"] = entry
    elif isinstance(entry, dict):
        item = entry
        if isinstance(item.get("scored"), Scored):
            pre_scored = item["scored"]
    else:
        raise FieldError("modelRefs", "each modelRef must be an object, string or Scored record")

    key = "arm-" + str(i)
    label = item.get("label") if isinstance(item.get("label"), str) and item.get("label") else None
    explicit_md = item.get("model_digest") or item.get("artifact_digest")
    if explicit_md is not None and not _is_hex64(explicit_md):
        raise FieldError("modelRef.model_digest", "model_digest/artifact_digest must be hex64")
    profile = item.get("profile") or item.get("fixture_profile")
    score_report = item.get("score_report")
    if score_report is None and isinstance(item.get("report"), dict) and "directions" in item["report"]:
        score_report = item["report"]
    if (score_report is None and "directions" in item and "rows" in item
            and "protocol_digest" in item and "model_digest" in item):
        score_report = item
    predictions = item.get("predictions")
    if predictions is None:
        predictions = item.get("outputs")
    predictions_by_model = env.get("predictions_by_model") or {}
    if predictions is None and predictions_by_model:
        predictions = predictions_by_model.get(key, predictions_by_model.get(md_key(item, explicit_md)))

    ref = _public_ref(item)
    basis = "MODEL_REF_DIGEST"
    node_extra = {}
    is_node = (item.get("kind") in ("node_output", "node", "task", "dag_node", "stage")
               or ("run_id" in item and ("task_id" in item or "stage_id" in item)))

    if pre_scored is not None or score_report is not None:
        rep_raw = pre_scored.report if pre_scored is not None else score_report
        if (not isinstance(rep_raw, dict) or not isinstance(rep_raw.get("directions"), dict)
                or not isinstance(rep_raw.get("rows"), list)
                or not all(isinstance(v, dict) for v in rep_raw["directions"].values())
                or not all(isinstance(r, dict) for r in rep_raw["rows"])):
            raise FieldError("modelRef.score_report", "score_report must be a score report object with directions and rows")
        if not _is_hex64(rep_raw.get("model_digest")) or not isinstance(rep_raw.get("protocol_digest"), str):
            raise FieldError("modelRef.score_report", "score_report lacks hex64 model_digest or protocol_digest")
        if explicit_md is not None and explicit_md != rep_raw["model_digest"]:
            raise FieldError("modelRef.model_digest", "explicit model_digest differs from score_report model_digest",
                             None, code="MODEL_DIGEST_MISMATCH")
        md = rep_raw["model_digest"]
        ref = {**ref, "kind": item.get("kind") or "score_report_ref", "model_digest": md,
               "digest_basis": "SCORE_REPORT_MODEL_DIGEST"}
        label = label or md[:12]
    else:
        if is_node:
            nd = {}
            if env.get("node_resolver") is not None and (predictions is None and score_report is None):
                nd = env["node_resolver"](project_id, item)
                if not isinstance(nd, dict):
                    raise FieldError("modelRef.node", "node_resolver returned non-object")
            elif env.get("node_resolver") is not None and item.get("resolve_node_metadata", False):
                nd = env["node_resolver"](project_id, item)
            node_extra = nd
            if predictions is None:
                predictions = nd.get("predictions") or nd.get("outputs")
            if score_report is None and isinstance(nd.get("score_report"), dict):
                score_report = nd["score_report"]
            nd_md = nd.get("model_digest") or nd.get("artifact_digest")
            md = explicit_md or (nd_md if _is_hex64(nd_md) else
                                 digest({"node_ref": ref, "receipt_digest": nd.get("receipt_digest"), "ordinal": i}))
            basis = "EXPLICIT_MODEL_DIGEST" if explicit_md else ("NODE_REPORTED_MODEL_DIGEST" if _is_hex64(nd_md) else "NODE_RECEIPT_DIGEST")
            ref = {**ref, "kind": item.get("kind") or "node_output", "model_digest": md,
                   "source": "NODE", "digest_basis": basis}
        elif item.get("kind") in ("model", "artifact") and item.get("id") and env.get("model_resolver") is not None:
            detail = env["model_resolver"](project_id, item)
            md_lib, basis_lib, lib_ref = _identity_from_library_detail(detail)
            label = label or (detail.get("card") or {}).get("model_id") or item["id"]
            md = explicit_md or md_lib or digest({"model_ref": ref, "ordinal": i})
            basis = "EXPLICIT_MODEL_DIGEST" if explicit_md else basis_lib
            ref = {**ref, "model_digest": md, "source": "MODEL_LIBRARY",
                   "digest_basis": basis, "library_ref": lib_ref}
        elif isinstance(item.get("id"), str) and item.get("kind") == "model_digest":
            md = explicit_md or (item.get("digest") if _is_hex64(item.get("digest")) else digest({"model_digest_ref": item["id"]}))
            basis = "EXPLICIT_MODEL_DIGEST" if explicit_md else "DECLARED_MODEL_DIGEST"
            ref = {**ref, "model_digest": md, "digest_basis": basis}
        else:
            md = explicit_md or (
                digest({"controlled_fixture_profile": profile, "ordinal": i, "label": label or ""})
                if profile else digest({"model_ref": ref, "ordinal": i}))
            basis = ("EXPLICIT_MODEL_DIGEST" if explicit_md
                     else ("CONTROLLED_FIXTURE_PROFILE_DIGEST" if profile else "MODEL_REF_DIGEST"))
            ref = {**ref, "model_digest": md, "digest_basis": basis}
    if not _is_hex64(md):
        md = digest({"resolved_model_key": str(md), "ordinal": i})
    ref["model_digest"] = md
    if label:
        ref["label"] = label
    if profile:
        ref["profile"] = profile
        ref["fixture_only"] = True

    common_env = env
    if env.get("pre_reasons"):
        return {"index": i, "key": key, "ref": ref, "label": label or md[:12], "model_digest": md,
                "status": "REJECTED", "status_reasons": list(env["pre_reasons"]), "report": None,
                "performance": None, "batch_benchmark": None, "batch_execution": None,
                "evidence_class": "NOT_SCORED_PREFLIGHT_REJECTED", "real_comet_run": False}

    rules = common_env["rules"]
    labels_default = common_env.get("global_labels")
    blind_read = item.get("blind_read", common_env.get("blind_read"))
    family_resamples = env["family_resamples"]
    direction_contract = env.get("direction_contract")
    clk = env["clk"]
    timing_prov = env["timing_prov"]

    if pre_scored is not None or score_report is not None:
        rep_clean = loads(canonical(pre_scored.report if pre_scored is not None else score_report).decode("utf-8"))
        for row in rep_clean["rows"]:
            if isinstance(row, dict):
                for k in ("text", "source", "target"):
                    row.pop(k, None)
        _ensure_extended_precomputed(rep_clean)
        smap, cinfo = _static_comet_for(item, key, md, env.get("comet_by_model"))
        rep_final = _apply_comet_to_report(rep_clean, None, smap, cinfo)
        _finalize_metric_values(rep_final, pd)
        return {"index": i, "key": key, "ref": ref, "label": label or md[:12], "model_digest": md,
                "status": "SCORED", "status_reasons": [], "report": rep_final,
                "performance": rep_final.get("performance"), "batch_benchmark": None,
                "batch_execution": {"mode": "PRECOMPUTED_SCORE_REPORT", "item_results": []},
                "evidence_class": ("SCORE_REPORT_ENGINEERING_FIXTURE"
                                   if rep_final.get("namespace") == "engineering_fixture" else "DECLARED_SCORE_REPORT"),
                "real_comet_run": bool((rep_final.get("comet_summary") or {}).get("real_local_comet"))}

    if predictions is not None:
        if bundle is None:
            raise FieldError("dataset", "scoring supplied predictions requires evaluation dataset rows",
                             None, code="DATASET_REQUIRED_FOR_PREDICTIONS")
        outs = _outputs_from_predictions(predictions, bundle["rows"])
        labels = _labels_for(item, key, md, labels_default, None, bundle["rows"])
        pd_use = (_derived_protocol_for_overrides(pd, item["eval_method_overrides"], project_id)
                  if item.get("eval_method_overrides") else pd)
        smap, cinfo = _static_comet_for(item, key, md, env.get("comet_by_model"))
        if smap is None:
            fc = bool(item.get("fixture_comet", env.get("fixture_comet", False)))
            smap, cinfo = _run_comet(env.get("comet_evaluator"), fc, bundle["rows"], outs, pd_use)
        rep_final = _score_with_bundle(bundle, pd_use, md, outs, labels, rules, blind_read,
                                       family_resamples, direction_contract)
        if isinstance(item.get("timing"), dict):
            from .directional import _run_performance_block
            by_id_out = {o["id"]: o for o in outs}
            rt = dict(item["timing"])
            rt.setdefault("provenance", "DECLARED_RUN_TIMING")
            rt.setdefault("device", "CPU")
            rt.setdefault("real_gpu", False)
            rep_final["performance"] = _run_performance_block(bundle["rows"], by_id_out, rep_final["directions"], rt)
        rep_final = _apply_comet_to_report(rep_final, bundle["rows"], smap, cinfo)
        _finalize_metric_values(rep_final, pd)
        exec_pub = {"mode": "SUPPLIED_PREDICTIONS_NOT_GENERATED",
                    "configured_batch_size": pd.decoding["batch_size"],
                    "selected_batch_size": pd.decoding["batch_size"],
                    "effective_batch_size": pd.decoding["batch_size"],
                    "batch_fallback_applied": False, "item_results": _item_results(outs)}
        return {"index": i, "key": key, "ref": ref, "label": label or md[:12], "model_digest": md,
                "status": "SCORED", "status_reasons": [], "report": rep_final,
                "performance": rep_final.get("performance"), "batch_benchmark": None,
                "batch_execution": exec_pub,
                "evidence_class": ("CONTROLLED_FIXTURE_PREDICTIONS"
                                   if bundle["namespace"] == "engineering_fixture" else "SUPPLIED_PREDICTIONS"),
                "real_comet_run": bool((rep_final.get("comet_summary") or {}).get("real_local_comet"))}

    runner_fn = None
    if isinstance(env.get("runners"), dict):
        runner_fn = (env["runners"].get(key) or env["runners"].get(md)
                     or (env["runners"].get(profile) if profile else None))
    if runner_fn is None and profile is not None:
        runner_fn = make_fixture_runner(profile)
    if runner_fn is not None:
        if bundle is None:
            raise FieldError("dataset", "running an evaluator requires evaluation dataset rows",
                             None, code="DATASET_REQUIRED_FOR_EVALUATOR")
        labels = _labels_for(item, key, md, labels_default, profile, bundle["rows"])
        pd_use = (_derived_protocol_for_overrides(pd, item["eval_method_overrides"], project_id)
                  if item.get("eval_method_overrides") else pd)
        static_comet = _static_comet_for(item, key, md, env.get("comet_by_model"))
        fc = item.get("fixture_comet", env.get("fixture_comet"))
        fixture_comet = bool(fc) if fc is not None else (profile is not None)
        if static_comet[0] is not None or env.get("comet_evaluator") is not None:
            if item.get("fixture_comet") is None and env.get("fixture_comet") is None:
                fixture_comet = False
        comet_ev = env.get("comet_evaluator")
        do_bench = bool(item.get("benchmark", env.get("benchmark", False)))
        ckpt_scope = digest({
            "project_id": project_id, "model_digest": md,
            "protocol_digest": pd.protocol_digest, "manifest_digest": bundle["manifest_digest"],
            "profile": profile, "checkpoint_namespace": item.get("checkpoint_namespace", "default"),
        })
        ck_loader, ck_saver = env.get("checkpoint_loader"), env.get("checkpoint_saver")
        if do_bench:
            rep_final, exec_pub, b_sum = _benchmark_model(
                bundle, pd_use, md, runner_fn, labels, rules, blind_read, family_resamples,
                direction_contract, clk, timing_prov, comet_ev, fixture_comet,
                static_comet if static_comet[0] is not None else None,
                env.get("batch_sizes"), bool(env.get("prefer_throughput")),
                float(env.get("chrfpp_tolerance", 1e-9)), float(env.get("comet_tolerance", 1e-6)),
                ck_loader, ck_saver, ckpt_scope)
            rep_final = _finalize_metric_values(rep_final, pd)
            status_reasons = []
            if b_sum["fallback_applied"]:
                status_reasons.append("BATCH_ANOMALY_FALLBACK_TO_1")
            return {"index": i, "key": key, "ref": ref, "label": label or md[:12], "model_digest": md,
                    "status": "SCORED", "status_reasons": status_reasons, "report": rep_final,
                    "performance": rep_final.get("performance"), "batch_benchmark": b_sum,
                    "batch_execution": exec_pub,
                    "evidence_class": ("CONTROLLED_LOCAL_FIXTURE" if profile is not None else "DECLARED_RUNNER"),
                    "real_comet_run": bool((rep_final.get("comet_summary") or {}).get("real_local_comet"))}

        bs_cfg = resolve_batch_size(pd_use, batch_anomaly=False)["batch_size"]
        ck_key = digest({"scope": ckpt_scope, "batch_size": bs_cfg})
        ckpt = ck_loader(ck_key) if ck_loader else None

        def _saver(snapshot, _bs=bs_cfg):
            if ck_saver is not None:
                ck_saver(ck_key, _bs, snapshot)

        r = _run_generation_once(
            bundle, pd_use, bs_cfg, runner_fn, md, labels, rules, blind_read, family_resamples,
            direction_contract, clk, timing_prov, comet_ev, fixture_comet,
            static_comet if static_comet[0] is not None else None, None, ckpt,
            _saver if ck_saver is not None else None)
        fb_applied = bool(r["execution"].get("fallback_applied"))
        init_anomalies = list(r["execution"].get("batch_anomalies") or [])
        if fb_applied:
            fb_bs = resolve_batch_size(pd_use, batch_anomaly=True)["batch_size"]
            r1_key = digest({"scope": ckpt_scope, "batch_size": fb_bs})
            r1_ck = ck_loader(r1_key) if ck_loader else None

            def _saver1(snapshot):
                if ck_saver is not None:
                    ck_saver(r1_key, fb_bs, snapshot)

            r = _run_generation_once(
                bundle, pd_use, fb_bs, runner_fn, md, labels, rules, blind_read, family_resamples,
                direction_contract, clk, timing_prov, comet_ev, fixture_comet,
                static_comet if static_comet[0] is not None else None, None, r1_ck,
                _saver1 if ck_saver is not None else None)
        rep_final = _finalize_metric_values(dict(r["report"]), pd)
        exec_pub = {k: v for k, v in r["execution"].items() if k != "fallback_applied"}
        exec_pub.update({
            "mode": "BATCHED_RUNNER", "chunk_fallback_applied": bool(r["execution"].get("fallback_applied")),
            "configured_batch_size": bs_cfg,
            "selected_batch_size": (resolve_batch_size(pd_use, batch_anomaly=True)["batch_size"] if fb_applied else bs_cfg),
            "effective_batch_size": (1 if fb_applied or r["execution"].get("fallback_applied") else bs_cfg),
            "batch_fallback_applied": fb_applied,
            "batch_fallback_reason": ("BATCH_ANOMALY_FALLBACK_TO_1" if fb_applied else None),
            "initial_batch_anomalies": init_anomalies, "item_results": _item_results(r["outputs"]),
        })
        return {"index": i, "key": key, "ref": ref, "label": label or md[:12], "model_digest": md,
                "status": "SCORED", "status_reasons": (["BATCH_ANOMALY_FALLBACK_TO_1"] if fb_applied else []),
                "report": rep_final, "performance": rep_final.get("performance"),
                "batch_benchmark": None, "batch_execution": exec_pub,
                "evidence_class": ("CONTROLLED_LOCAL_FIXTURE" if profile is not None else "DECLARED_RUNNER"),
                "real_comet_run": bool((rep_final.get("comet_summary") or {}).get("real_local_comet"))}

    return {"index": i, "key": key, "ref": ref, "label": label or md[:12], "model_digest": md,
            "status": "NOT_RUN", "status_reasons": ["MODEL_EXECUTION_NOT_RUN", "REAL_GPU_NOT_RUN"],
            "report": None, "performance": None, "batch_benchmark": None,
            "batch_execution": {"mode": "NOT_RUN", "item_results": []},
            "evidence_class": "NOT_RUN", "real_comet_run": False}


def md_key(item, explicit_md):
    return explicit_md or (item.get("id") if isinstance(item, dict) else "") or ""


def _slice_view(sd, row_ids, pd):
    present = isinstance(sd, dict)
    mnames = [m["name"] for m in pd.metrics]
    metrics = {}
    for m in mnames:
        metrics[m] = metric_value(sd, m) if present else None
    n = sd.get("n") if present and type(sd.get("n")) is int else None
    comet = sd.get("comet") if present and _finite(sd.get("comet")) else None
    semantic_status = (sd.get("semantic_status") if present and sd.get("semantic_status") in
                       ("REVIEWED", "PENDING_REVIEW", "DEGRADED") else "PENDING_REVIEW")
    ref_count = sd.get("reference_count") if present and type(sd.get("reference_count")) is int else None
    miss_ref = (sd.get("missing_reference_count")
                if present and type(sd.get("missing_reference_count")) is int else None)
    rids_digest = None
    if row_ids is not None:
        rids_digest = digest(sorted(row_ids))
    elif present and isinstance(sd.get("row_ids_digest"), str):
        rids_digest = sd["row_ids_digest"]
    core_missing = []
    if not present or sd.get("strict_chrfpp") is None:
        core_missing.append("chrfpp")
    if comet is None:
        core_missing.append("comet")
    return {
        "present": present, "n": n,
        "reference_count": ref_count, "missing_reference_count": miss_ref,
        "row_ids_digest": rids_digest,
        "chrfpp": (sd.get("strict_chrfpp") if present and _finite(sd.get("strict_chrfpp")) else None),
        "chrf": (sd.get("strict_chrf") if present and _finite(sd.get("strict_chrf")) else None),
        "chrfpp_sentence_mean": (sd.get("strict_chrfpp_sentence_mean")
                                 if present and _finite(sd.get("strict_chrfpp_sentence_mean")) else None),
        "comet": comet,
        "comet_status": (sd.get("comet_status") if present and sd.get("comet_status") else "NOT_MEASURED"),
        "comet_observed_n": (sd.get("comet_observed_n") if present and type(sd.get("comet_observed_n")) is int else 0),
        "comet_missing_count": (sd.get("comet_missing_count") if present else None),
        "comet_provenance": (sd.get("comet_provenance") if present else "NOT_MEASURED"),
        "real_local_comet": bool(sd.get("real_local_comet") is True) if present else False,
        "semantic": {
            "status": semantic_status,
            "severe_rate": (sd.get("severe_rate") if present and _finite(sd.get("severe_rate")) else None),
            "severe_count": (sd.get("severe_count") if present and type(sd.get("severe_count")) is int else None),
            "disputed_rate": (sd.get("disputed_rate") if present and _finite(sd.get("disputed_rate")) else None),
            "disputed_count": (sd.get("disputed_count") if present and type(sd.get("disputed_count")) is int else None),
            "adjudicated": (sd.get("adjudicated") if present and type(sd.get("adjudicated")) is int else None),
            "adjudication_complete": bool(sd.get("adjudication_complete")) if present else False,
            "completion_rate": (sd.get("completion_rate") if present and _finite(sd.get("completion_rate")) else None),
        },
        "performance": {
            "completion_rate": (sd.get("completion_rate") if present and _finite(sd.get("completion_rate")) else None),
            "eos_rate": (sd.get("eos_rate") if present and _finite(sd.get("eos_rate")) else None),
            "eos_count": (sd.get("eos_count") if present and type(sd.get("eos_count")) is int else None),
            "length_cap_rate": (sd.get("length_cap_rate") if present and _finite(sd.get("length_cap_rate")) else None),
            "length_cap_count": (sd.get("length_cap_count") if present and type(sd.get("length_cap_count")) is int else None),
            "truncation_rate": (sd.get("truncation_rate") if present and _finite(sd.get("truncation_rate")) else None),
            "latency_ms_mean": metric_value(sd, "latency_ms_mean") if present else None,
            "generated_tokens_mean": metric_value(sd, "generated_tokens_mean") if present else None,
            "peak_vram_bytes": metric_value(sd, "peak_vram_bytes") if present else None,
            "sentences_per_s": (sd.get("sentences_per_s") if present and _finite(sd.get("sentences_per_s")) else None),
        },
        "metrics": metrics, "missing_metrics": sorted(k for k, v in metrics.items() if v is None),
        "missing_core": core_missing,
    }


def _scorecard_08a(arm, pd, is_baseline=False):
    rep = arm["report"]
    dirs_out, doms_out = {}, {}
    if rep is not None:
        raw_dirs = rep.get("directions") if isinstance(rep.get("directions"), dict) else {}
        raw_doms = rep.get("domain_metrics") if isinstance(rep.get("domain_metrics"), dict) else {}
        all_rows = rep.get("rows") if isinstance(rep.get("rows"), list) else []
        d_keys = sorted(set(pd.directions) | set(raw_dirs))
        for d in d_keys:
            rids = [r["id"] for r in all_rows if isinstance(r, dict) and r.get("direction") == d and "id" in r]
            dirs_out[d] = _slice_view(raw_dirs.get(d), rids, pd)
            dmap = raw_doms.get(d) if isinstance(raw_doms.get(d), dict) else {}
            dom_names = set(dmap) | (set(pd.domains) if pd.domains != ("*",) else set())
            doms_out[d] = {}
            for dom in sorted(dom_names):
                dd = dmap.get(dom)
                dom_rids = [r["id"] for r in all_rows
                            if isinstance(r, dict) and r.get("direction") == d
                            and (r.get("domain") if isinstance(r.get("domain"), str) and r.get("domain") else "UNSPECIFIED") == dom]
                doms_out[d][dom] = _slice_view(dd, dom_rids if dd is not None else None, pd)
        p_scorecard = scorecard_for(rep, pd)
        protocol_digest_obs = rep.get("protocol_digest")
        role_obs = rep.get("role")
        namespace_obs = rep.get("namespace")
        manifest_obs = rep.get("manifest_digest")
        controls_obs = rep.get("controls_digest")
        performance = rep.get("performance") if isinstance(rep.get("performance"), dict) else None
        comet_block = rep.get("comet_summary") if isinstance(rep.get("comet_summary"), dict) else None
        eos_block = rep.get("eos_summary") if isinstance(rep.get("eos_summary"), dict) else None
    else:
        for d in pd.directions:
            dirs_out[d] = _slice_view(None, None, pd)
            doms_out[d] = {}
        if pd.domains != ("*",):
            for d in pd.directions:
                for dom in pd.domains:
                    doms_out[d][dom] = _slice_view(None, None, pd)
        p_scorecard = None
        protocol_digest_obs = None
        role_obs = None
        namespace_obs = None
        manifest_obs = None
        controls_obs = None
        performance = None
        comet_block = None
        eos_block = None

    real_comet_run = bool(arm.get("real_comet_run"))
    body = {
        "schema": SCORECARD_SCHEMA, "kind": "INDEPENDENT_SCORECARD",
        "model_ref": arm["ref"], "model_digest": arm["model_digest"], "label": arm["label"],
        "is_baseline": bool(is_baseline), "input_ordinal": arm.get("index"),
        "status": arm["status"], "status_reasons": sorted(set(arm.get("status_reasons") or [])),
        "protocol_digest": protocol_digest_obs, "requested_protocol_digest": pd.protocol_digest,
        "protocol_matches_request": protocol_digest_obs == pd.protocol_digest if protocol_digest_obs else False,
        "role": role_obs, "requested_role": pd.role, "namespace": namespace_obs,
        "manifest_digest": manifest_obs, "controls_digest": controls_obs,
        "direction_contract_digest": (rep.get("direction_contract_digest") if rep else None),
        "metrics": [m["name"] for m in pd.metrics],
        "directions": dirs_out, "domains": doms_out,
        "protocol_scorecard": p_scorecard,
        "protocol_scorecard_digest": (p_scorecard.get("scorecard_digest") if p_scorecard else None),
        "performance": performance, "comet": comet_block, "eos_summary": eos_block,
        "batch_execution": arm.get("batch_execution"),
        "batch_benchmark": arm.get("batch_benchmark"),
        "evidence_provenance": {
            "evidence_class": arm.get("evidence_class"),
            "real_model_inference": ("NOT_RUN" if arm.get("evidence_class", "").startswith("CONTROLLED") or arm["status"] != "SCORED"
                                     else "SEE_ARM_INPUT_PROVENANCE"),
            "real_comet": ("EXECUTED_LOCAL_OFFLINE" if real_comet_run else "NOT_RUN"),
            "real_gpu": "NOT_RUN",
            "semantic_labels_authenticity": "DECLARED_NOT_AUTHENTICATED",
        },
        "includes_reference_text": False, "includes_output_text": False,
        "adoption": "NOT_DETERMINED", "auto_promote": False, "model_replaced": False,
        "training_authorized": False, "deployment_authorized": False,
        "authenticity": "DECLARED_NOT_AUTHENTICATED",
    }
    def _mproj(v):
        p = v.get("performance") or {}
        return {
            "present": v.get("present"), "n": v.get("n"),
            "reference_count": v.get("reference_count"),
            "missing_reference_count": v.get("missing_reference_count"),
            "row_ids_digest": v.get("row_ids_digest"),
            "chrfpp": v.get("chrfpp"), "chrf": v.get("chrf"),
            "chrfpp_sentence_mean": v.get("chrfpp_sentence_mean"),
            "comet": v.get("comet"), "comet_status": v.get("comet_status"),
            "semantic": v.get("semantic"),
            "quality_rates": {k: p.get(k) for k in ("completion_rate", "eos_rate", "length_cap_rate")},
        }
    metrics_projection = {
        "model_digest": body["model_digest"], "protocol_digest": body["protocol_digest"],
        "manifest_digest": body["manifest_digest"], "controls_digest": body["controls_digest"],
        "status": body["status"],
        "directions": {d: _mproj(v) for d, v in dirs_out.items()},
        "domains": {d: {dom: _mproj(v) for dom, v in dm.items()} for d, dm in doms_out.items()},
    }
    body["metrics_digest"] = digest(metrics_projection)
    # Canonical Scorecard identity: binds evaluated model_digest, protocol/reference/controls
    # digests and quality metrics only — excludes display labels, comparison role (baseline
    # vs candidate), caller ref wrapper, wall-clock timings and resume counters so model
    # library and node entry points produce identical canonical scorecard_digest.
    body["scorecard_digest_scope"] = "MODEL_PROTOCOL_DENOMINATOR_QUALITY_METRICS"
    body["execution_telemetry_digest"] = digest({
        "performance": performance, "batch_execution": arm.get("batch_execution"),
        "batch_benchmark": arm.get("batch_benchmark"),
    })
    return {**body, "scorecard_digest": digest(scorecard_canonical_payload(body))}


def scorecard_canonical_payload(sc):
    """Canonical fields bound by ``scorecard_digest`` (excludes labels, role tag, wall timings)."""
    return {
        "schema": sc["schema"], "kind": sc["kind"],
        "scorecard_digest_scope": sc["scorecard_digest_scope"],
        "model_digest": sc["model_digest"], "status": sc["status"],
        "protocol_digest": sc["protocol_digest"],
        "requested_protocol_digest": sc["requested_protocol_digest"],
        "role": sc["role"], "namespace": sc["namespace"],
        "manifest_digest": sc["manifest_digest"], "controls_digest": sc["controls_digest"],
        "direction_contract_digest": sc["direction_contract_digest"],
        "metrics": sc["metrics"], "metrics_digest": sc["metrics_digest"],
    }


def verify_scorecard_digest(sc):
    """Verify canonical scorecard_digest and per-run execution_telemetry_digest integrity."""
    require(type(sc) is dict, "scorecard dict required")
    require(sc.get("scorecard_digest") == digest(scorecard_canonical_payload(sc)),
            "scorecard_digest mismatch")
    require(sc.get("execution_telemetry_digest") == digest({
        "performance": sc.get("performance"),
        "batch_execution": sc.get("batch_execution"),
        "batch_benchmark": sc.get("batch_benchmark"),
    }), "execution_telemetry_digest mismatch")
    return True


def _comet_assets_in_report(rep):
    out = set()
    for sd in (rep.get("directions") or {}).values():
        if isinstance(sd, dict) and _finite(sd.get("comet")):
            out.add((sd.get("comet_model"), sd.get("comet_asset_digest"), sd.get("comet_version")))
    return out


def _metrics_dict_from_view(mv, pd):
    return {m["name"]: (mv.get(m["name"]) if isinstance(mv, dict) else None) for m in pd.metrics}


def _pair_view(base_arm, cand_arm, pd):
    b_rep, c_rep = base_arm["report"], cand_arm["report"]
    base_metrics_dir = {
        d: (_slice_view((b_rep.get("directions") or {}).get(d), None, pd)["metrics"] if b_rep is not None
            else _metrics_dict_from_view(None, pd))
        for d in pd.directions
    }
    if b_rep is None or c_rep is None:
        st_reasons = sorted(set((base_arm.get("status_reasons") or []) + (cand_arm.get("status_reasons") or [])))
        outcome = "NOT_RUN" if (base_arm["status"] == "NOT_RUN" or cand_arm["status"] == "NOT_RUN") else "INCOMPARABLE"
        decision = pd.fallback["on_incomparable"] if outcome == "INCOMPARABLE" else "HOLD"
        if decision == "RECOMMEND_CANDIDATE":
            decision = "RETAIN_BASELINE"
        reasons = sorted(set(st_reasons + ["PAIR_ARMS_NOT_BOTH_SCORED"]))
        dir_out = {}
        for d in pd.directions:
            bm = base_metrics_dir[d]
            cm = (_slice_view((c_rep.get("directions") or {}).get(d), None, pd)["metrics"]
                  if c_rep is not None else _metrics_dict_from_view(None, pd))
            bsd = (b_rep.get("directions") or {}).get(d) or {} if b_rep is not None else {}
            csd = (c_rep.get("directions") or {}).get(d) or {} if c_rep is not None else {}
            dir_out[d] = {"present_baseline": isinstance(bsd, dict) and bool(bsd),
                          "present_candidate": isinstance(csd, dict) and bool(csd),
                          "comparable": False, "n": None,
                          "baseline_n": bsd.get("n") if isinstance(bsd, dict) else None,
                          "candidate_n": csd.get("n") if isinstance(csd, dict) else None,
                          "baseline_metrics": bm, "candidate_metrics": cm,
                          "deltas": {k: None for k in bm}, "denominator": None}
        return {
            "baseline_model_digest": base_arm["model_digest"], "candidate_model_digest": cand_arm["model_digest"],
            "baseline_label": base_arm["label"], "candidate_label": cand_arm["label"],
            "protocol_digest": pd.protocol_digest, "role": pd.role,
            "comparable": False, "arms_matched": False, "outcome": outcome, "decision": decision,
            "gate_passed": False, "metric_recommended": False,
            "directions": dir_out, "domains": {}, "hard_constraints": None,
            "policy_gates": {"semantic_review_complete": False, "reference_complete": False},
            "reasons": reasons, "four_c_comparison_digest": None,
        }

    pair = compare_with_protocol(b_rep, c_rep, pd)
    extra_bad = set()
    if b_rep.get("role") != pd.role or c_rep.get("role") != pd.role:
        extra_bad.add("ROLE_MISMATCH")
    if b_rep.get("controls_digest") != pd.controls_digest or c_rep.get("controls_digest") != pd.controls_digest:
        extra_bad.add("DECODING_CONTROLS_MISMATCH")
    cs = _protocol_comet_spec(pd) or {}
    for rep in (b_rep, c_rep):
        for sd in (rep.get("directions") or {}).values():
            if not isinstance(sd, dict) or not _finite(sd.get("comet")):
                continue
            if cs.get("asset_digest") and sd.get("comet_asset_digest") != cs["asset_digest"]:
                extra_bad.add("COMET_ASSET_MISMATCH")
            if cs.get("model") and sd.get("comet_model") != cs["model"]:
                extra_bad.add("COMET_ASSET_MISMATCH")
    b_assets, c_assets = _comet_assets_in_report(b_rep), _comet_assets_in_report(c_rep)
    if b_assets and c_assets and b_assets != c_assets:
        extra_bad.add("COMET_ASSET_MISMATCH")

    arms_matched = bool(pair.get("arms_matched")) and not extra_bad
    comparable = arms_matched
    outcome = pair["outcome"]
    decision = pair["decision"]
    gate_passed = bool(pair.get("gate", {}).get("passed"))
    reasons = set(pair.get("reasons") or []) | set(extra_bad)
    if extra_bad:
        outcome = "INCOMPARABLE"
        decision = pd.fallback["on_incomparable"]
        gate_passed = False
    if decision not in ("RECOMMEND_CANDIDATE", "RETAIN_BASELINE", "HOLD"):
        decision = "RETAIN_BASELINE"

    dir_out = {}
    for d, m in (pair.get("directions") or {}).items():
        ok = bool(comparable and m.get("comparable", True))
        deltas = dict(m.get("deltas") or {})
        if not ok:
            deltas = {k: None for k in deltas}
        dir_out[d] = {
            "present_baseline": m.get("present_baseline"), "present_candidate": m.get("present_candidate"),
            "comparable": ok, "n": (m.get("n") if ok else None),
            "baseline_n": m.get("baseline_n"), "candidate_n": m.get("candidate_n"),
            "baseline_metrics": m.get("baseline_metrics"), "candidate_metrics": m.get("candidate_metrics"),
            "deltas": deltas, "denominator": (m.get("denominator") if ok else None),
            "baseline_semantic_status": m.get("baseline_semantic_status"),
            "candidate_semantic_status": m.get("candidate_semantic_status"),
            "direction_hard_constraints": m.get("direction_hard_constraints") or [],
        }
    for d in pd.directions:
        if d not in dir_out:
            dir_out[d] = {"present_baseline": False, "present_candidate": False, "comparable": False,
                          "n": None, "baseline_n": None, "candidate_n": None,
                          "baseline_metrics": _metrics_dict_from_view(None, pd),
                          "candidate_metrics": _metrics_dict_from_view(None, pd),
                          "deltas": {m["name"]: None for m in pd.metrics}, "denominator": None,
                          "direction_hard_constraints": []}

    domain_out = {}
    raw_doms = pair.get("domain_comparisons") or {}
    for d in sorted(set(raw_doms) | (set(pd.directions) if pd.domains != ("*",) else set())):
        bmap = raw_doms.get(d) or {}
        dom_names = sorted(set(bmap) | (set(pd.domains) if pd.domains != ("*",) else set()))
        domain_out[d] = {}
        for dom in dom_names:
            cell = bmap.get(dom) or {}
            ok = bool(comparable and cell.get("comparable"))
            deltas = dict(cell.get("deltas") or {m["name"]: None for m in pd.metrics})
            if not ok:
                deltas = {k: None for k in deltas}
            domain_out[d][dom] = {
                "comparable": ok,
                "baseline_n": cell.get("baseline_n"), "candidate_n": cell.get("candidate_n"),
                "baseline_metrics": cell.get("baseline_metrics") or _metrics_dict_from_view(None, pd),
                "candidate_metrics": cell.get("candidate_metrics") or _metrics_dict_from_view(None, pd),
                "deltas": deltas,
                "baseline_semantic_status": cell.get("baseline_semantic_status"),
                "candidate_semantic_status": cell.get("candidate_semantic_status"),
            }
    return {
        "baseline_model_digest": base_arm["model_digest"], "candidate_model_digest": cand_arm["model_digest"],
        "baseline_label": base_arm["label"], "candidate_label": cand_arm["label"],
        "protocol_digest": pd.protocol_digest, "role": pd.role,
        "observed_protocol_digests": sorted({x for x in (b_rep.get("protocol_digest"), c_rep.get("protocol_digest")) if isinstance(x, str)}),
        "comparable": bool(comparable), "arms_matched": bool(arms_matched),
        "all_protocol_checks_passed": bool(pair.get("comparable")) and not extra_bad,
        "outcome": outcome, "decision": decision, "gate_passed": gate_passed,
        "metric_recommended": decision == "RECOMMEND_CANDIDATE" and gate_passed and comparable,
        "directions": dir_out, "domains": domain_out,
        "direction_coverage_complete": pair.get("direction_coverage_complete"),
        "domain_coverage_complete": pair.get("domain_coverage_complete"),
        "reference_complete": pair.get("reference_complete"),
        "semantic_review_complete": pair.get("semantic_review_complete"),
        "hard_constraints": pair.get("hard_constraints"), "policy_gates": pair.get("policy_gates"),
        "ranking_trace": (pair.get("ranking") or {}).get("trace"),
        "fallback": pair.get("fallback"),
        "reasons": sorted(reasons), "four_c_comparison_digest": pair.get("comparison_digest"),
    }


_REASON_TEXT = [
    ("PROTOCOL_MISMATCH", "各模型 Scorecard 的评测协议摘要与固定协议不一致（协议不匹配，不可比）"),
    ("DECODING_CONTROLS_MISMATCH", "解码控制参数与固定协议不一致（不可直接比较）"),
    ("DENOMINATOR_MISMATCH", "各模型有效分母或样本行集合不一致（不可比，差异记为 null）"),
    ("REFERENCE_SET_MISMATCH", "参考集清单摘要与协议固定参考不一致"),
    ("NAMESPACE_MISMATCH", "证据命名空间不一致（工程样例与应用证据不混比）"),
    ("ROLE_MISMATCH", "数据角色与评测协议角色不一致"),
    ("DIRECTION_SET_MISMATCH", "方向集合不一致"),
    ("MISSING_REQUIRED_DIRECTION", "缺少协议必需的方向（不补零）"),
    ("MISSING_REQUIRED_DOMAIN", "缺少协议必需的领域切片"),
    ("MISSING_REFERENCE", "参考译文覆盖不完整，按 FAIL_CLOSED 处理（未补零）"),
    ("REFERENCE_COUNT_BELOW_MIN", "参考样本数低于协议下限"),
    ("SEMANTIC_PENDING_REVIEW", "语义评审待复核/未完成，禁止按自动指标晋级"),
    ("SEMANTIC_DEGRADED", "语义评审标记严重退化，硬门禁拦截"),
    ("HARD_CONSTRAINT", "硬约束未通过"),
    ("MISSING_METRIC:comet", "本地 COMET 未测量（保留为 null，未补 0），按协议回退策略处理"),
    ("MISSING_METRIC", "排序或约束所需指标缺失，差异记为 null"),
    ("COMET_ASSET_MISMATCH", "本地 COMET 资产/版本与协议或对照臂不一致，不可比"),
    ("COMET_NOT_MEASURED", "本地 COMET 未测量（real COMET NOT_RUN；分数为 null 而非 0）"),
    ("DIRECTION_MIXED_OUTCOME", "方向间收益不一致或双向相反，不用平均分掩盖退化"),
    ("PARTIAL_GAIN", "部分方向提升但未满足全部方向一致提升条件"),
    ("METRIC_REGRESSION", "排序指标在部分方向出现退化"),
    ("NO_SCORE_MARGIN", "指标无正向收益（增量未超过阈值）"),
    ("SINGLE_MODEL_NO_BASELINE_COMPARATOR", "仅提供单个模型引用，无基线对照，只输出独立 Scorecard，不作晋级"),
    ("MODEL_EXECUTION_NOT_RUN", "模型未执行推理/评分（未绑定本地执行器或预测，真实 GPU NOT_RUN）"),
    ("INDEPENDENT_EVAL_REPORT_ONLY", "INDEPENDENT_EVAL 盲评角色仅作独立报告，不用于选优或调参"),
    ("RETENTION_REPORT_ONLY", "RETENTION 角色仅作保持能力报告，不驱动选优晋级"),
]


def _build_rationale(reasons, outcome, decision, comparable):
    out = []
    for code, text in _REASON_TEXT:
        if any(r == code or r.startswith(code + ":") or (code == "HARD_CONSTRAINT" and r.startswith("HARD_CONSTRAINT_"))
               for r in reasons):
            out.append(text)
    if decision == "RECOMMEND_CANDIDATE" and outcome == "IMPROVED":
        out.insert(0, "全部非补偿门禁（协议/分母/参考完整/语义已审/硬约束）通过且排序指标在必需方向均有提升，给出指标层候选建议")
    elif decision == "RETAIN_BASELINE":
        out.append("决定：保留基线模型，不替换任何线上/计划模型")
    else:
        out.append("决定：HOLD（暂不晋级也不改换基线，需补充证据或人工复核）")
    out.append("指标建议 ≠ 人工采纳 ≠ 部署；adoption=NOT_DETERMINED，auto_promote=False，model_replaced=False")
    return out[:14]


def _build_decision(pd, base_arm, cand_arms, pair_views, scorecards, preflight_reasons):
    selection_permitted = pd.role == "DEV_SELECTION"
    role_policy = ("DEV_SELECTION_SELECTION_ALLOWED" if selection_permitted
                   else ("INDEPENDENT_EVAL_REPORT_ONLY" if pd.role == "INDEPENDENT_EVAL" else "RETENTION_REPORT_ONLY"))
    role_reasons = [] if selection_permitted else [role_policy]

    rk_full = None
    rk_public = {"ranked": [], "pareto_frontier": [], "best_metric_candidate": None, "entries": []}
    if (base_arm["report"] is not None and cand_arms
            and all(ca["report"] is not None for ca in cand_arms) and not preflight_reasons):
        rk_full = rank_candidates([ca["report"] for ca in cand_arms], pd, base_arm["report"])

    md_to_label = {ca["model_digest"]: ca["label"] for ca in cand_arms}
    md_to_rank = {}
    if rk_full is not None:
        rk_public["ranked"] = list(rk_full["ranked"])
        rk_public["pareto_frontier"] = list(rk_full["pareto_frontier"])
        rk_public["best_metric_candidate"] = rk_full["best_metric_candidate"]
        for pos, e in enumerate(rk_full["entries"]):
            md_to_rank[e["model_digest"]] = e
        rk_public["entries"] = [{
            "model_digest": e["model_digest"], "label": md_to_label.get(e["model_digest"], e["model_digest"][:12]),
            "eligible": e["eligible"], "outcome": e["outcome"], "reasons": list(e["reasons"]),
            "rank": (pos + 1 if e["eligible"] else None),
        } for pos, e in enumerate(rk_full["entries"])]
    else:
        for ca, pv in zip(cand_arms, pair_views):
            rk_public["entries"].append({
                "model_digest": ca["model_digest"], "label": ca["label"], "eligible": False,
                "outcome": pv["outcome"], "reasons": list(pv["reasons"]), "rank": None,
            })

    eligible_winner_digests = []
    for ca, pv in zip(cand_arms, pair_views):
        entry = md_to_rank.get(ca["model_digest"])
        rank_ok = bool(entry["eligible"]) if entry is not None else False
        if (selection_permitted and pv["comparable"] is True and pv["outcome"] == "IMPROVED"
                and pv["decision"] == "RECOMMEND_CANDIDATE" and pv["gate_passed"] and rank_ok):
            eligible_winner_digests.append(ca["model_digest"])

    winner_md = None
    if eligible_winner_digests:
        ordered_pool = [m for m in rk_public["ranked"] if m in eligible_winner_digests]
        winner_md = (ordered_pool[0] if ordered_pool else eligible_winner_digests[0])

    pref_reasons = set(preflight_reasons or [])
    all_pair_reasons = set()
    for pv in pair_views:
        all_pair_reasons.update(pv.get("reasons") or [])
    comet_declared = _protocol_declares(pd, "comet")
    comet_missing_any = False
    for sc in scorecards:
        for d in pd.directions:
            dv = (sc.get("directions") or {}).get(d) or {}
            if sc.get("status") == "SCORED" and dv.get("comet") is None:
                comet_missing_any = True
    if comet_declared and comet_missing_any:
        all_pair_reasons.add("COMET_NOT_MEASURED")

    single_model = len(cand_arms) == 0
    if pref_reasons:
        outcome = "INCOMPARABLE"
        decision = pd.fallback["on_incomparable"]
        comparable = False
        reasons = sorted(pref_reasons | all_pair_reasons)
    elif single_model:
        outcome = "SINGLE_MODEL_ONLY"
        decision = "HOLD"
        comparable = None
        reasons = sorted({"SINGLE_MODEL_NO_BASELINE_COMPARATOR"} | set(base_arm.get("status_reasons") or [])
                         | (all_pair_reasons & {"COMET_NOT_MEASURED"}))
    elif winner_md is not None:
        outcome = "IMPROVED"
        decision = "RECOMMEND_CANDIDATE"
        comparable = True
        win_pv = next(pv for pv in pair_views if pv["candidate_model_digest"] == winner_md)
        reasons = sorted(set(win_pv.get("reasons") or []) | set(role_reasons))
    else:
        comparable = bool(base_arm["report"] is not None and all(pv["comparable"] for pv in pair_views))
        non_not_run = [pv["outcome"] for pv in pair_views if pv["outcome"] != "NOT_RUN"]
        pool = non_not_run or ["NOT_RUN"]
        prio = ["INCOMPARABLE", "MISSING_DIRECTION", "MISSING_DOMAIN", "MISSING_REFERENCE",
                "PENDING_REVIEW", "HARD_CONSTRAINT_FAILED", "MISSING_METRIC",
                "PARTIAL_IMPROVEMENT", "REGRESSED", "NO_GAIN", "IMPROVED", "NOT_RUN"]
        outcome = next((o for o in prio if o in pool), pool[0])
        pair_decisions = [pv["decision"] for pv in pair_views]
        if outcome == "INCOMPARABLE":
            decision = pd.fallback["on_incomparable"]
        elif not selection_permitted:
            decision = "RETAIN_BASELINE"
        elif outcome in ("MISSING_METRIC", "NOT_RUN") and pair_decisions and all(d == "HOLD" for d in pair_decisions):
            decision = "HOLD"
        else:
            decision = "RETAIN_BASELINE"
        reasons = pref_reasons | all_pair_reasons | set(role_reasons) | {"NO_PROMOTABLE_CANDIDATE"}
        reasons.update(pv["outcome"] for pv in pair_views if pv["outcome"] in ("NO_GAIN", "REGRESSED"))
        reasons = sorted(reasons)
        if decision not in ("RECOMMEND_CANDIDATE", "RETAIN_BASELINE", "HOLD"):
            decision = "RETAIN_BASELINE"

    winner_ca = next((ca for ca in cand_arms if ca["model_digest"] == winner_md), None) if winner_md else None
    cand_summaries = []
    for ca, pv in zip(cand_arms, pair_views):
        entry = next((e for e in rk_public["entries"] if e["model_digest"] == ca["model_digest"]), None)
        cand_summaries.append({
            "model_digest": ca["model_digest"], "label": ca["label"], "model_ref": ca["ref"],
            "outcome": pv["outcome"], "decision": pv["decision"], "comparable": pv["comparable"],
            "gate_passed": pv["gate_passed"],
            "eligible": bool(entry["eligible"] and selection_permitted) if entry else False,
            "rank": entry.get("rank") if entry else None,
            "reasons": list(pv["reasons"]),
            "is_recommended": ca["model_digest"] == winner_md and decision == "RECOMMEND_CANDIDATE",
        })

    sem_gate_vals = [pv.get("semantic_review_complete") for pv in pair_views if "semantic_review_complete" in pv]
    ref_gate_vals = [pv.get("reference_complete") for pv in pair_views if "reference_complete" in pv]
    batch_notes = []
    for sc in scorecards:
        bb = sc.get("batch_benchmark")
        be = sc.get("batch_execution") or {}
        if (bb and bb.get("fallback_applied")) or be.get("batch_fallback_applied"):
            batch_notes.append("模型 " + str(sc.get("label")) + " 触发批量异常，已回退 batch_size=1 执行/评分")

    decision_class = ("METRIC_RECOMMENDATION_NOT_ADOPTION" if decision == "RECOMMEND_CANDIDATE"
                      else ("NON_PROMOTING_RETAIN_BASELINE" if decision == "RETAIN_BASELINE" else "NON_PROMOTING_HOLD"))
    body = {
        "schema": DECISION_SCHEMA, "kind": "INDEPENDENT_SELECTION_DECISION",
        "protocol_digest": pd.protocol_digest, "role": pd.role,
        "namespace": base_arm["report"].get("namespace") if base_arm["report"] else None,
        "manifest_digest": base_arm["report"].get("manifest_digest") if base_arm["report"] else None,
        "baseline_model_digest": base_arm["model_digest"], "baseline_model_ref": base_arm["ref"],
        "candidate_model_digests": [ca["model_digest"] for ca in cand_arms],
        "comparable": comparable, "single_model": single_model,
        "outcome": outcome, "decision": decision, "decision_class": decision_class,
        "metric_recommended": decision == "RECOMMEND_CANDIDATE",
        "selection_permitted": selection_permitted, "role_policy": role_policy,
        "gates": {
            "arms_protocol_denominator_comparable": comparable,
            "semantic_review_complete": (all(v is True for v in sem_gate_vals) if sem_gate_vals else None),
            "reference_complete": (all(v is True for v in ref_gate_vals) if ref_gate_vals else None),
        },
        "candidates": cand_summaries, "ranking": rk_public,
        "recommended_model_digest": (winner_md if decision == "RECOMMEND_CANDIDATE" else None),
        "recommended_model_ref": (winner_ca["ref"] if (winner_ca and decision == "RECOMMEND_CANDIDATE") else None),
        "retained_model_digest": (base_arm["model_digest"] if decision != "RECOMMEND_CANDIDATE" else None),
        "retained_model_ref": (base_arm["ref"] if decision != "RECOMMEND_CANDIDATE" else None),
        "scorecard_digests": [sc["scorecard_digest"] for sc in scorecards],
        "reasons": reasons, "rationale": _build_rationale(reasons, outcome, decision, comparable),
        "batch_notes": batch_notes,
        "adoption": "NOT_DETERMINED", "scientific_adoption": "NOT_DETERMINED",
        "human_adoption_required": True, "requires_user_confirmation": True,
        "auto_promote": False, "auto_adopt": False, "model_replaced": False,
        "training_authorized": False, "deployment_authorized": False,
        "includes_reference_text": False, "includes_output_text": False,
        "authenticity": "DECLARED_NOT_AUTHENTICATED",
    }
    return {**body, "decision_digest": digest(body)}


def _default_08a_metrics():
    return [
        "chrfpp", "chrf", {"name": "comet"}, {"name": "eos_rate", "direction": "higher"},
        "severe_rate", "completion_rate", "length_cap_rate", "latency_ms_mean",
        {"name": "domain_flag_rate:fact_missing", "direction": "lower"},
    ]


def _default_08a_hard_constraints():
    return [
        {"name": "no_length_cap_increase", "metric": "length_cap_rate", "mode": "DELTA",
         "direction": "lower", "value": 0.0},
        {"name": "min_completion_floor", "metric": "completion_rate", "mode": "ABSOLUTE",
         "op": ">=", "value": 1.0},
    ]


def _resolve_dataset_request(dataset, rows, source_digest, namespace, role, view,
                             dataset_path, path_loader, pd):
    ds = dataset
    if ds is None and rows is not None:
        ds = {"rows": rows, "source_digest": source_digest, "namespace": namespace,
              "role": role, "view": view}
    if ds is None and dataset_path is not None:
        ds = {"path": dataset_path}
    if isinstance(ds, str):
        ds = {"path": ds}
    if ds is None:
        return None
    if not isinstance(ds, dict):
        raise FieldError("dataset", "dataset must be an object with fixture, rows or path")

    bundle = None
    fname = ds.get("fixture") or ds.get("fixture_id")
    if fname is not None:
        if not isinstance(fname, str) or not fname.strip():
            raise FieldError("dataset.fixture", "fixture name must be a non-empty string")
        b_role = ds.get("role") or pd.role
        b_dirs = ds.get("directions") or list(pd.directions)
        raw_doms = ds.get("domains")
        if raw_doms is None:
            raw_doms = list(pd.domains) if pd.domains != ("*",) else ["medical", "general"]
        bundle = fixture_bundle(
            fname.strip(), role=b_role, directions=b_dirs, domains=raw_doms,
            per_dir=int(ds.get("per_dir", 8)), namespace=ds.get("namespace") or "engineering_fixture",
            prefix=ds.get("prefix") or "fx")
    elif ds.get("path") and not ds.get("rows"):
        p = ds["path"]
        if not isinstance(p, str) or not p.strip():
            raise FieldError("dataset.path", "dataset path must be a non-empty string")
        if _PATH_FORBIDDEN_RE.search(p):
            raise FieldError("dataset.path", "holdout/Test dataset paths are forbidden and never read",
                             None, code="FORBIDDEN_DATASET_PATH")
        if path_loader is None:
            raise FieldError("dataset.path", "file dataset loading requires service approved_roots path_loader",
                             None, code="PATH_LOADER_UNAVAILABLE")
        loaded = path_loader(p)
        loaded_sd = None
        if isinstance(loaded, dict) and "rows" in loaded:
            loaded_sd = loaded.get("source_digest")
            loaded_rows = loaded["rows"]
        elif isinstance(loaded, tuple) and len(loaded) == 2 and isinstance(loaded[0], list):
            loaded_rows, loaded_sd = loaded
        else:
            loaded_rows = loaded
        bundle = make_dataset_bundle(
            loaded_rows, role=ds.get("role"), view=ds.get("view"),
            namespace=ds.get("namespace") or "application",
            source_digest=ds.get("source_digest") or loaded_sd,
            bundle_id=ds.get("bundle_id") or "file:" + Path(p).name)
    elif ds.get("rows") is not None:
        bundle = make_dataset_bundle(
            ds["rows"], role=ds.get("role"), view=ds.get("view"),
            namespace=ds.get("namespace") or namespace or "engineering_fixture",
            source_digest=ds.get("source_digest") or source_digest,
            bundle_id=ds.get("bundle_id") or "inline")
    else:
        raise FieldError("dataset", "dataset must specify fixture, rows or path")
    return bundle


def evaluate_model_refs(model_refs, protocol, *,
                        selection_policy=None, baseline=None, dataset=None,
                        rows=None, source_digest=None, namespace=None, role=None, view=None,
                        dataset_path=None, path_loader=None,
                        severe_labels=None, domain_rules=None, blind_read=None,
                        predictions_by_model=None, comet_by_model=None, comet_evaluator=None,
                        runners=None, fixture_comet=None, benchmark=False, batch_sizes=None,
                        prefer_throughput=False, chrfpp_tolerance=1e-9, comet_tolerance=1e-6,
                        fit_lineage=None, family_resamples=0, direction_contract=None,
                        project_id=None, protocol_store=None,
                        model_resolver=None, node_resolver=None, clock=None,
                        timing_provenance=None, checkpoint_loader=None, checkpoint_saver=None):
    """Pure deterministic core of 08A: ``modelRefs + protocol -> Scorecards + Decision``.

    Never persists or executes network/GPU/training calls. Identical inputs produce
    identical ``scorecard_digest`` and ``decision_digest`` across model-library and
    node callers. Raw references and hypothesis text never appear in the result.
    """
    if isinstance(model_refs, (str, dict, Scored)):
        items = [model_refs]
    elif isinstance(model_refs, (list, tuple)):
        items = list(model_refs)
    else:
        raise FieldError("modelRefs", "modelRefs must be a non-empty list of model refs")
    if not items or len(items) > 64:
        raise FieldError("modelRefs", "modelRefs length must be in [1, 64]")
    pd = resolve_protocol(protocol, selection_policy, project_id=project_id, protocol_store=protocol_store)
    if not pd.directions:
        raise FieldError("protocol.directions", "protocol must declare at least one direction")

    bundle = _resolve_dataset_request(dataset, rows, source_digest, namespace, role, view,
                                      dataset_path, path_loader, pd)
    pre_reasons = []
    if bundle is not None:
        check_fit_disjoint(bundle, fit_lineage)
        if bundle["namespace"] == "application" and (
                pd.references.get("manifest_digest") is None
                or pd.references.get("source_digest") is None):
            raise FieldError("protocol.references", "application namespace evaluation requires "
                             "protocol-pinned references.manifest_digest and source_digest",
                             None, code="UNPINNED_APPLICATION_REFERENCE")
        if bundle["role"] != pd.role:
            pre_reasons.append("ROLE_MISMATCH")
        if (pd.references.get("manifest_digest") is not None
                and bundle["manifest_digest"] != pd.references["manifest_digest"]):
            pre_reasons.append("REFERENCE_SET_MISMATCH")
        if (pd.references.get("source_digest") is not None
                and bundle["source_digest"] != pd.references["source_digest"]):
            pre_reasons.append("REFERENCE_SET_MISMATCH")
    pre_reasons = sorted(set(pre_reasons))

    clk = clock or time.perf_counter
    timing_prov = timing_provenance or ("CONTROLLED_FIXTURE_CLOCK" if clock is not None else "MEASURED_WALL_CLOCK")
    env = {
        "pd": pd, "bundle": bundle, "project_id": project_id,
        "rules": default_domain_rules(domain_rules), "global_labels": severe_labels,
        "blind_read": blind_read, "family_resamples": family_resamples,
        "direction_contract": direction_contract, "clk": clk, "timing_prov": timing_prov,
        "comet_evaluator": comet_evaluator, "fixture_comet": fixture_comet,
        "predictions_by_model": predictions_by_model, "comet_by_model": comet_by_model,
        "runners": runners, "benchmark": benchmark, "batch_sizes": batch_sizes,
        "prefer_throughput": prefer_throughput, "chrfpp_tolerance": chrfpp_tolerance,
        "comet_tolerance": comet_tolerance, "pre_reasons": pre_reasons,
        "checkpoint_loader": checkpoint_loader, "checkpoint_saver": checkpoint_saver,
        "model_resolver": model_resolver, "node_resolver": node_resolver,
    }
    arms = [_evaluate_one_arm(i, item, env) for i, item in enumerate(items)]

    # Resolve baseline arm (default modelRefs[0]); external baseline dict supported.
    base_idx = None
    external_base_item = None
    if baseline is None:
        base_idx = 0
    elif type(baseline) is int:
        if not (0 <= baseline < len(arms)):
            raise FieldError("baseline", "baseline index out of range")
        base_idx = baseline
    elif isinstance(baseline, str):
        for idx_a, a in enumerate(arms):
            if a["model_digest"] == baseline or a["label"] == baseline or a["ref"].get("id") == baseline:
                base_idx = idx_a
                break
        if base_idx is None:
            raise FieldError("baseline", "baseline string matches no modelRef in list", None,
                             code="BASELINE_NOT_FOUND")
    elif isinstance(baseline, (dict, Scored)):
        b_md = baseline.receipt.model_digest if isinstance(baseline, Scored) else (
            baseline.get("model_digest") or baseline.get("artifact_digest"))
        b_id = None if isinstance(baseline, Scored) else baseline.get("id")
        for idx_a, a in enumerate(arms):
            if (b_md and a["model_digest"] == b_md) or (b_id and a["ref"].get("id") == b_id):
                base_idx = idx_a
                break
        if base_idx is None:
            external_base_item = baseline
    else:
        raise FieldError("baseline", "baseline must be index, model_digest/label string or modelRef")

    if external_base_item is not None:
        base_arm = _evaluate_one_arm(len(items), external_base_item, env)
        cand_arms = list(arms)
        # Reuse an identical arm as baseline if external baseline resolves to same digest.
        for a in arms:
            if a["model_digest"] == base_arm["model_digest"]:
                base_arm = a
                base_idx = a["index"]
                cand_arms = [x for x in arms if x["index"] != base_idx]
                break
    else:
        base_arm = arms[base_idx]
        cand_arms = [a for j, a in enumerate(arms) if j != base_idx]

    seen_md = set()
    for a in [base_arm] + cand_arms:
        if a["model_digest"] in seen_md:
            raise FieldError("modelRefs", "duplicate model_digest among baseline and candidates",
                             None, code="DUPLICATE_MODEL_DIGEST")
        seen_md.add(a["model_digest"])

    ordered_arms = [base_arm] + cand_arms
    scorecards = []
    for pos, a in enumerate(ordered_arms):
        sc = _scorecard_08a(a, pd, is_baseline=(pos == 0))
        scorecards.append(sc)

    pair_views = [_pair_view(base_arm, ca, pd) for ca in cand_arms]
    decision = _build_decision(pd, base_arm, cand_arms, pair_views, scorecards, pre_reasons)

    all_dirs = sorted(set(pd.directions) | {
        d for sc in scorecards for d in (sc.get("directions") or {})})
    denominators = {}
    for d in all_dirs:
        exp_n = None
        if bundle is not None:
            exp_n = sum(1 for r in bundle["rows"] if r["direction"] == d)
        per_model = []
        for sc in scorecards:
            dv = (sc.get("directions") or {}).get(d) or {}
            per_model.append({
                "model_digest": sc["model_digest"], "label": sc["label"],
                "n": dv.get("n") if dv.get("present") else None,
                "reference_count": dv.get("reference_count"),
                "missing_reference_count": dv.get("missing_reference_count"),
                "semantic_status": (dv.get("semantic") or {}).get("status"),
            })
        ns_vals = [pm["n"] for pm in per_model]
        consistent = (all(isinstance(n, int) and n > 0 for n in ns_vals)
                      and len({n for n in ns_vals}) == 1
                      and (exp_n is None or ns_vals[0] == exp_n))
        denominators[d] = {
            "expected_n": exp_n, "per_model": per_model, "consistent_n": consistent,
        }

    any_real_comet = any(arm.get("real_comet_run") for arm in ordered_arms)
    contains_fixture = bundle is not None and bundle["namespace"] == "engineering_fixture" or any(
        str(a.get("evidence_class", "")).startswith("CONTROLLED") for a in ordered_arms)
    real_comet_val = "EXECUTED_LOCAL_OFFLINE" if any_real_comet else "NOT_RUN"
    return {
        "schema": RESULT_SCHEMA, "scope": "INDEPENDENT_EVALUATION",
        "contract": "modelRefs+protocol->Scorecards+Decision",
        "protocol_digest": pd.protocol_digest,
        "protocol": {
            "protocol_digest": pd.protocol_digest, "role": pd.role,
            "directions": list(pd.directions), "domains": list(pd.domains),
            "metrics": [m["name"] for m in pd.metrics],
            "decoding_batch_size": pd.decoding["batch_size"],
        },
        "model_refs": [a["ref"] for a in arms],
        "baseline_model_digest": base_arm["model_digest"], "baseline_model_ref": base_arm["ref"],
        "scorecards": scorecards, "decision": decision, "comparisons": pair_views,
        "denominators": denominators, "dataset": public_dataset_summary(bundle),
        "preflight_reasons": pre_reasons,
        "boundaries": {
            "fit_data_used_for_scoring": False, "holdout_accessed": False, "test_accessed": False,
            "fit_eval_lineage_disjoint_verified": fit_lineage is not None,
            "fit_lineage_provided": fit_lineage is not None,
            "model_download": "NOT_RUN", "paid_api": "NOT_RUN", "real_gpu": "NOT_RUN",
            "real_comet": real_comet_val, "real_training": "NOT_RUN",
            "contains_controlled_fixture_evidence": bool(contains_fixture),
            "real_application_quality_proven": False,
            "auto_model_replacement": False, "human_adoption": "NOT_DETERMINED",
            "adoption": "NOT_DETERMINED", "auto_promote": False, "model_replaced": False,
            "training_authorized": False, "deployment_authorized": False,
        },
        "includes_reference_text": False, "includes_output_text": False,
    }


class IndependentEvaluationService:
    """Shared stateful 08A service for model library HTTP callers and plan nodes.

    Uses short-lived SQLite connections (no persistent handle to leak on close)
    and stores per-item batch outputs server-side for checkpoint/resume. Public
    run records contain Scorecards + Decision only (aggregate metrics and digests,
    never reference or hypothesis text).
    """

    def __init__(self, state_root, *, protocol_store=None, model_resolver=None,
                 node_resolver=None, path_loader=None, model_list_loader=None,
                 project_validator=None, clock=None, comet_evaluator=None,
                 timing_provenance=None):
        self.root = Path(state_root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "independent-evaluations.sqlite3"
        self.protocol_store = protocol_store
        self.model_resolver = model_resolver
        self.node_resolver = node_resolver
        self.path_loader = path_loader
        self.model_list_loader = model_list_loader
        self.project_validator = project_validator
        self.clock = clock
        self.comet_evaluator = comet_evaluator
        self.timing_provenance = timing_provenance
        self.instance_token = digest({"independent_eval_service_db": str(self.db_path)})
        self._init_lock = threading.Lock()
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._init_lock:
            with closing(self._connect()) as conn:
                with conn:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS independent_eval_runs(
                          evaluation_id TEXT PRIMARY KEY,
                          project_id TEXT NOT NULL,
                          created_at TEXT NOT NULL,
                          protocol_digest TEXT NOT NULL,
                          request_key TEXT,
                          request_digest TEXT NOT NULL,
                          result_json TEXT NOT NULL,
                          decision_digest TEXT NOT NULL,
                          outcome TEXT NOT NULL,
                          decision TEXT NOT NULL
                        )
                    """)
                    conn.execute("""
                        CREATE UNIQUE INDEX IF NOT EXISTS ux_independent_eval_request_key
                        ON independent_eval_runs(project_id, request_key)
                        WHERE request_key IS NOT NULL
                    """)
                    conn.execute("""
                        CREATE INDEX IF NOT EXISTS ix_independent_eval_project_created
                        ON independent_eval_runs(project_id, created_at DESC, evaluation_id DESC)
                    """)
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS independent_batch_items(
                          checkpoint_key TEXT NOT NULL,
                          project_id TEXT NOT NULL,
                          batch_size INTEGER NOT NULL,
                          item_id TEXT NOT NULL,
                          row_digest TEXT NOT NULL,
                          output_json TEXT NOT NULL,
                          updated_at TEXT NOT NULL,
                          PRIMARY KEY(checkpoint_key, item_id)
                        )
                    """)

    def _checkpoint_loader(self, project_id):
        def load(ck_key):
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT item_id, row_digest, output_json FROM independent_batch_items "
                    "WHERE checkpoint_key=? AND project_id=? ORDER BY item_id",
                    (ck_key, project_id)).fetchall()
            if not rows:
                return None
            return {r["item_id"]: {"row_digest": r["row_digest"], "output": loads(r["output_json"])}
                    for r in rows}
        return load

    def _checkpoint_saver(self, project_id):
        def save(ck_key, bs, snapshot):
            now = _utc_now()
            with closing(self._connect()) as conn:
                with conn:
                    for iid, entry in snapshot.items():
                        conn.execute(
                            "INSERT INTO independent_batch_items"
                            "(checkpoint_key, project_id, batch_size, item_id, row_digest, output_json, updated_at) "
                            "VALUES(?,?,?,?,?,?,?) ON CONFLICT(checkpoint_key, item_id) DO UPDATE SET "
                            "batch_size=excluded.batch_size, row_digest=excluded.row_digest, "
                            "output_json=excluded.output_json, updated_at=excluded.updated_at",
                            (ck_key, project_id, int(bs), str(iid), str(entry["row_digest"]),
                             canonical(entry["output"]).decode("utf-8"), now))
        return save

    def evaluate(self, project_id, model_refs=None, protocol=None, *, modelRefs=None,
                 request_key=None, persist=True, **options):
        from ..workflow.state import StateConflict
        if model_refs is not None and modelRefs is not None and model_refs != modelRefs:
            raise FieldError("modelRefs", "supply only one of model_refs or modelRefs")
        mrefs = modelRefs if modelRefs is not None else model_refs
        if mrefs is None:
            raise FieldError("modelRefs", "modelRefs is required", None, code="MISSING_MODEL_REFS")
        if not isinstance(project_id, str) or not project_id.strip():
            raise FieldError("project_id", "project_id must be a non-empty string")
        if self.project_validator is not None:
            self.project_validator(project_id)
        if request_key is not None:
            if not isinstance(request_key, str) or not (1 <= len(request_key.strip()) <= 128):
                raise FieldError("request_key", "request_key must be 1..128 characters")

        opts = dict(options)
        if self.protocol_store is not None:
            opts.setdefault("protocol_store", self.protocol_store)
        for k, attr in (("model_resolver", self.model_resolver), ("node_resolver", self.node_resolver),
                        ("path_loader", self.path_loader)):
            if opts.get(k) is None and attr is not None:
                opts[k] = attr
        if opts.get("comet_evaluator") is None and self.comet_evaluator is not None:
            opts["comet_evaluator"] = self.comet_evaluator
        if self.clock is not None:
            opts.setdefault("clock", self.clock)
        if self.timing_provenance is not None:
            opts.setdefault("timing_provenance", self.timing_provenance)
        opts["checkpoint_loader"] = opts.get("checkpoint_loader") or self._checkpoint_loader(project_id)
        opts["checkpoint_saver"] = opts.get("checkpoint_saver") or self._checkpoint_saver(project_id)

        rk_clean = request_key.strip() if request_key is not None else None
        fp_digest = None
        if rk_clean is not None:
            # request_key replay is only permitted with a verified deterministic fingerprint;
            # fingerprint failure must fail closed (400), never skip fingerprint and hit IntegrityError 500.
            try:
                fp_digest = digest(_fingerprintable({
                    "project_id": project_id, "model_refs": mrefs, "protocol": protocol,
                    "options": {k: v for k, v in options.items() if k not in ("checkpoint_loader", "checkpoint_saver")},
                }))
                require(_is_hex64(fp_digest), "fingerprint must be hex64")
            except Exception:
                raise FieldError("request_key", "request_key payload could not be fingerprinted deterministically",
                                 None, code="REQUEST_FINGERPRINT_FAILED")
        if rk_clean is not None and persist:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT request_digest, result_json FROM independent_eval_runs "
                    "WHERE project_id=? AND request_key=?", (project_id, rk_clean)).fetchone()
            if row is not None:
                if row["request_digest"] != fp_digest:
                    raise StateConflict("request_key already used with different 08A evaluation payload")
                out = loads(row["result_json"])
                out["replayed"] = True
                return out

        result = evaluate_model_refs(mrefs, protocol, project_id=project_id, **opts)
        evaluation_id = "ie-" + uuid.uuid4().hex[:24]
        created_at = _utc_now()
        public_result = {
            **result, "evaluation_id": evaluation_id, "created_at": created_at,
            "project_id": project_id, "persisted": bool(persist), "replayed": False,
            "shared_service": {
                "instance_token": self.instance_token, "service_class": type(self).__name__,
                "model_library_and_nodes_shared": True,
            },
        }
        # Re-validate canonical serializability and strip any accidental non-JSON values.
        encoded = canonical(public_result).decode("utf-8")
        clean_result = loads(encoded)
        if persist:
            try:
                with closing(self._connect()) as conn:
                    with conn:
                        if rk_clean is not None:
                            existing = conn.execute(
                                "SELECT request_digest, result_json FROM independent_eval_runs "
                                "WHERE project_id=? AND request_key=?", (project_id, rk_clean)).fetchone()
                            if existing is not None:
                                if existing["request_digest"] != fp_digest:
                                    raise StateConflict("request_key race with different 08A payload")
                                out = loads(existing["result_json"])
                                out["replayed"] = True
                                return out
                        conn.execute(
                            "INSERT INTO independent_eval_runs"
                            "(evaluation_id, project_id, created_at, protocol_digest, request_key, request_digest, "
                            "result_json, decision_digest, outcome, decision) VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (evaluation_id, project_id, created_at, clean_result["protocol_digest"],
                             rk_clean, fp_digest or digest({"no_request_key": evaluation_id}),
                             encoded, clean_result["decision"]["decision_digest"],
                             clean_result["decision"]["outcome"], clean_result["decision"]["decision"]))
            except sqlite3.IntegrityError:
                # Concurrent insert race (unique index on evaluation_id or project_id+request_key):
                # identical concurrent payload replays winner; any divergence raises 409, never 500.
                row = None
                if rk_clean is not None:
                    with closing(self._connect()) as conn:
                        row = conn.execute(
                            "SELECT request_digest, result_json FROM independent_eval_runs "
                            "WHERE project_id=? AND request_key=?", (project_id, rk_clean)).fetchone()
                if row is not None and row["request_digest"] == fp_digest:
                    out = loads(row["result_json"])
                    out["replayed"] = True
                    return out
                raise StateConflict("concurrent 08A evaluation unique-key conflict; re-read and retry explicitly")
        return clean_result

    def get_run(self, project_id, evaluation_id):
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT result_json FROM independent_eval_runs WHERE evaluation_id=? AND project_id=?",
                (evaluation_id, project_id)).fetchone()
        if row is None:
            raise KeyError("evaluation run not found in project")
        out = loads(row["result_json"])
        out["persisted"] = True
        return out

    def list_runs(self, project_id, *, cursor=None, limit=50):
        if type(limit) is not int or not (1 <= limit <= 200):
            raise FieldError("limit", "limit must be int in [1, 200]")
        offset = 0
        if cursor not in (None, ""):
            if not (isinstance(cursor, str) and cursor.isdigit()):
                raise FieldError("cursor", "cursor must be an offset integer string")
            offset = int(cursor)
            if offset > 1_000_000:
                raise FieldError("cursor", "cursor out of range")
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT result_json FROM independent_eval_runs WHERE project_id=? "
                "ORDER BY created_at DESC, evaluation_id DESC LIMIT ? OFFSET ?",
                (project_id, limit + 1, offset)).fetchall()
        more = len(rows) > limit
        page = rows[:limit]
        items = []
        for r in page:
            b = loads(r["result_json"])
            dec = b["decision"]
            items.append({
                "evaluation_id": b["evaluation_id"], "created_at": b["created_at"],
                "project_id": project_id, "protocol_digest": b["protocol_digest"],
                "decision_digest": dec["decision_digest"], "outcome": dec["outcome"],
                "decision": dec["decision"], "comparable": dec["comparable"],
                "baseline_model_digest": dec["baseline_model_digest"],
                "recommended_model_digest": dec["recommended_model_digest"],
                "retained_model_digest": dec["retained_model_digest"],
                "adoption": dec["adoption"], "model_count": len(b["scorecards"]),
                "model_labels": [sc["label"] for sc in b["scorecards"]],
                "evidence_class_summary": b["boundaries"]["contains_controlled_fixture_evidence"],
                "real_comet": b["boundaries"]["real_comet"], "real_gpu": b["boundaries"]["real_gpu"],
            })
        nxt = str(offset + limit) if more else None
        return {"items": items, "next": nxt, "limit": limit, "offset": offset}

    def count_persisted_batch_items(self, project_id):
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM independent_batch_items WHERE project_id=?",
                (project_id,)).fetchone()
        return int(row["c"])


def _fingerprintable(v, _depth=0, _path=None, _budget=None):
    """Total, deterministic JSON-safe fingerprint (cycle-guarded, depth- and budget-bounded).

    Never recurses into self-referential closures or expands unboundedly on shared DAGs;
    identical logical inputs produce identical fingerprints within fixed budget.
    """
    if _path is None:
        _path = set()
    if _budget is None:
        _budget = [8192]
    if _budget[0] <= 0:
        return {"fingerprint_truncated": "budget_exhausted"}
    _budget[0] -= 1
    if _depth > 6:
        return {"object_type": type(v).__name__, "depth_truncated": True}

    if isinstance(v, Scored):
        return {"score_receipt_digest": digest(v.report)}
    if isinstance(v, ProtocolDigest):
        return {"protocol_digest": v.protocol_digest}
    if isinstance(v, bool) or v is None or type(v) is int:
        return v
    if type(v) is float:
        return v if isfinite(v) else {"nonfinite_float": str(v)}
    if isinstance(v, str):
        return v

    vid = id(v)
    if vid in _path:
        return {"cycle_ref": type(v).__name__}
    _path.add(vid)
    try:
        if isinstance(v, (EvalMethod, SelectionPolicy)):
            return _fingerprintable(v.to_dict(), _depth + 1, _path, _budget)
        if isinstance(v, DatasetManifest):
            return {"manifest_digest": v.manifest_digest, "role": v.role, "view": v.view}
        if isinstance(v, dict):
            return {str(k): _fingerprintable(x, _depth + 1, _path, _budget) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
        if isinstance(v, (list, tuple, set)):
            items = [_fingerprintable(x, _depth + 1, _path, _budget) for x in v]
            if isinstance(v, set):
                return sorted(items, key=lambda x: canonical(x))
            return items
        if callable(v):
            entry = {"callable": str(getattr(v, "__module__", "")) + ":" + str(
                getattr(v, "__qualname__", getattr(v, "__name__", type(v).__name__)))}
            cells = []
            for c in (getattr(v, "__closure__", None) or ())[:8]:
                try:
                    cv = c.cell_contents
                except Exception:
                    cells.append({"cell_type": "unreadable"})
                    continue
                # Do not recurse into another callable cell (self-reference safe).
                if callable(cv):
                    cells.append({"callable_ref": getattr(cv, "__qualname__", type(cv).__name__)})
                else:
                    cells.append(_fingerprintable(cv, _depth + 1, _path, _budget))
            if cells:
                entry["closure"] = cells
            return entry
        if hasattr(v, "__dict__"):
            try:
                attrs = {str(k): _fingerprintable(val, _depth + 1, _path, _budget)
                         for k, val in sorted(vars(v).items(), key=lambda kv: str(kv[0]))
                         if not str(k).startswith("_")}
                return {"object_type": type(v).__name__, "attrs": attrs}
            except Exception:
                return {"object_type": type(v).__name__}
        return {"object_type": type(v).__name__}
    finally:
        _path.discard(vid)


def _jsonl_path_loader(app_service):
    def load(path):
        p = app_service.asset(path)  # resolves strictly inside approved_roots; 404/400 otherwise
        st = p.stat()
        if not p.is_file() or st.st_size > 16 * 1024 * 1024:
            raise FieldError("dataset.path", "dataset file must be regular and <= 16 MiB")
        raw = p.read_bytes().decode("utf-8")
        rows = []
        for ln_no, line in enumerate(raw.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = loads(line.encode("utf-8"))
            except Exception:
                raise FieldError("dataset.path", f"invalid JSONL at line {ln_no}")
            rows.append(obj)
            if len(rows) > 50000:
                raise FieldError("dataset.path", "dataset exceeds 50000 rows limit")
        return rows
    return load


def _extract_node_payload(value, depth=0):
    found = {}
    if depth > 4 or not isinstance(value, dict):
        return found
    preds = value.get("predictions")
    if isinstance(preds, list) and preds and all(isinstance(x, dict) and isinstance(x.get("id"), str) for x in preds):
        found["predictions"] = preds
    sr = value.get("score_report")
    if isinstance(sr, dict) and "directions" in sr:
        found["score_report"] = sr
    for k in ("model_digest", "artifact_digest"):
        if _is_hex64(value.get(k)) and k not in found:
            found[k] = value[k]
    if len(found) >= 2 and "predictions" in found:
        return found
    for v in value.values():
        if isinstance(v, dict):
            sub = _extract_node_payload(v, depth + 1)
            for k, sv in sub.items():
                found.setdefault(k, sv)
    return found


def get_independent_evaluation_service(app_service):
    """Return the single shared 08A service bound to an ``ApplicationService``.

    Both HTTP model-library routes and in-process node callers obtain this exact
    instance from ``app_service.__dict__`` (append-only cache attribute).
    """
    cached = app_service.__dict__.get("_r6_independent_eval_service")
    if cached is not None and cached.root == Path(app_service.root).resolve():
        return cached

    def _model_resolver(project_id, item):
        model_id = item.get("id") or item.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            raise KeyError("model id required for model library ref")
        rev = item.get("revision") if type(item.get("revision")) is int else None
        dg = item.get("digest") if isinstance(item.get("digest"), str) else None
        return app_service.model_revision(project_id, model_id, revision=rev, digest=dg)

    def _node_resolver(project_id, item):
        run_id = item.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise FieldError("modelRef.run_id", "node modelRef requires run_id")
        task_id = item.get("task_id")
        stage_id = item.get("stage_id")
        if task_id:
            # Trusted in-process read: scoring needs the real emitted values. The HTTP
            # default redacts execution text whole, including numeric counters such as
            # generated_tokens whose key merely contains "token".
            detail = app_service.dag_run_task_detail(project_id, run_id, task_id, redact=False)
            out = detail.get("output")
            t_out = (detail.get("task") or {}).get("output") if isinstance(detail.get("task"), dict) else None
            payload = {}
            for cand in (out, t_out, detail.get("task")):
                for k, v in _extract_node_payload(cand).items():
                    payload.setdefault(k, v)
            payload.update({
                "receipt_digest": detail.get("receipt_digest") if _is_hex64(detail.get("receipt_digest")) else None,
                "task_status": detail.get("status"), "run_state": detail.get("run_state"),
            })
            return payload
        if stage_id:
            app_service.project_run_status(project_id, run_id)  # project ownership gate first
            res = app_service.stage_result(run_id, stage_id)
            body = res.get("result") if isinstance(res, dict) else None
            payload = _extract_node_payload(body if isinstance(body, dict) else {})
            rec_sha = (res.get("receipt") or {}).get("sha256") if isinstance(res.get("receipt"), dict) else None
            payload["receipt_digest"] = rec_sha if _is_hex64(rec_sha) else None
            return payload
        raise FieldError("modelRef.task_id", "node modelRef requires task_id or stage_id")

    def _project_validator(project_id):
        app_service.store.project(project_id)

    svc = IndependentEvaluationService(
        app_service.root, protocol_store=app_service._evaluation_store(),
        model_resolver=_model_resolver, node_resolver=_node_resolver,
        path_loader=_jsonl_path_loader(app_service), project_validator=_project_validator)
    app_service.__dict__["_r6_independent_eval_service"] = svc
    return svc


def scenario_catalog(project_id):
    """JSON-safe scenario presets. Each expands to explicit modelRefs + protocol."""
    catalog = []

    def add(sid, title, desc, refs, *, dirs=("zh-my", "my-zh"), doms=("medical", "general"),
            metrics=None, decoding=None, hard_constraints=None, ranking=None, fallback=None,
            benchmark=False, fixture_comet=None):
        bundle_id = "std-" + sid
        per_dir = 8
        b = fixture_bundle(bundle_id, role="DEV_SELECTION", directions=dirs, domains=doms, per_dir=per_dir)
        em = {
            "project_id": project_id, "method_id": ("m-" + sid)[:64], "title": title,
            "role": "DEV_SELECTION", "directions": list(dirs), "domains": list(doms),
            "metrics": metrics if metrics is not None else _default_08a_metrics(),
            "decoding": decoding or {"max_new_tokens": 64, "do_sample": False, "batch_size": 4,
                                     "repetition_penalty": 1.0, "eos_token_id": 2, "seed": 0},
            "references": {"manifest_digest": b["manifest_digest"], "source_digest": b["source_digest"]},
        }
        sp = {
            "project_id": project_id, "policy_id": ("p-" + sid)[:64],
            "hard_constraints": hard_constraints if hard_constraints is not None else _default_08a_hard_constraints(),
        }
        if ranking is not None:
            sp["ranking"] = ranking
        if fallback is not None:
            sp["fallback"] = fallback
        dataset = {"fixture": bundle_id, "role": "DEV_SELECTION", "directions": list(dirs),
                   "domains": list(doms), "per_dir": per_dir}
        catalog.append({
            "id": sid, "title": title, "description": desc, "model_refs": refs,
            "protocol": {"eval_method": em, "selection_policy": sp},
            "dataset": dataset, "benchmark": benchmark, "fixture_comet": fixture_comet,
        })

    def mref(profile, label):
        return {"kind": "fixture_model", "profile": profile, "label": label, "fixture_only": True}

    add("single_direction", "单独比较（单方向提升）",
        "仅 zh-my 单方向：候选在固定协议下提升且语义已审，给出指标层建议（不等于人工采纳）",
        [mref("baseline", "基线 J"), mref("candidate_improved", "候选 S")],
        dirs=("zh-my",), fixture_comet=True)
    add("single_model_only", "单独模型评测（无对照）",
        "仅 1 个 modelRef：产出完整 Scorecard，Decision 为 HOLD，不因单模型直接晋级",
        [mref("candidate_improved", "独立被评模型")], fixture_comet=True)
    add("bidirectional_improve", "双向一致提升",
        "zh-my 与 my-zh 均提升、无截断且语义已审",
        [mref("baseline", "基线 J"), mref("candidate_improved", "候选 S")], fixture_comet=True)
    add("bidirectional_opposite", "双向相反（一升一降）",
        "zh-my 提升、my-zh 退化：不取平均掩盖方向退化，保留基线",
        [mref("baseline", "基线 J"), mref("bidirectional_opposite", "双向分裂候选")], fixture_comet=True)
    add("missing_comet", "缺 COMET（排序依赖 COMET）",
        "COMET 记为 null（不补 0）；因排序准则含 COMET，MISSING_METRIC 回退保留基线",
        [mref("baseline", "基线 J"), mref("candidate_improved", "候选 S")],
        ranking={"criteria": [{"metric": "comet", "direction": "higher", "min_delta": 0.0},
                              {"metric": "chrfpp", "direction": "higher", "min_delta": 0.0}]},
        fixture_comet=False)
    add("missing_comet_report_only", "缺 COMET（仅报告不排序）",
        "COMET 未测量保持 null 并列入 missing_metrics；协议排序仅用 chrfpp 时指标建议与 COMET 缺失分开呈现",
        [mref("baseline", "基线 J"), mref("candidate_improved", "候选 S")], fixture_comet=False)
    add("truncated", "截断 / EOS 未达上限",
        "候选部分样本触达 max_new_tokens 截断，length_cap_rate 上升且硬约束失败，保留基线",
        [mref("baseline", "基线 J"), mref("candidate_truncated", "截断候选")], fixture_comet=True)
    add("pending_semantics", "语义待审不采纳",
        "候选 chrF++ 更高，但部分行无评审标签（PENDING_REVIEW），非补偿门禁拦截，绝不采纳",
        [mref("baseline", "基线 J"), mref("candidate_unreviewed_semantics", "语义待审候选")], fixture_comet=True)
    add("semantic_degraded", "语义退化不采纳",
        "候选 chrF++ 提升但显式评审标注 SEVERE（DEGRADED），非补偿语义门禁拦截，保留基线",
        [mref("baseline", "基线 J"), mref("candidate_semantic_degraded", "语义退化候选")], fixture_comet=True)
    add("no_gain", "无收益保留基线",
        "候选输出与基线完全一致：NO_GAIN，保留基线模型",
        [mref("baseline", "基线 J"), mref("candidate_no_gain", "无收益候选")], fixture_comet=True)
    add("protocol_mismatch", "协议不匹配不可比",
        "候选在另一 decoding.batch_size 协议下产生真实评分报告：protocol_digest/controls_digest 不匹配，INCOMPARABLE 且差异全为 null",
        [mref("baseline", "基线 J"),
         {"kind": "fixture_model", "profile": "candidate_improved", "label": "异协议候选",
          "fixture_only": True, "eval_method_overrides": {"decoding": {"batch_size": 8}}}],
        fixture_comet=True)
    add("batch_parity", "#100 batch 1/4/8 与 EOS 核对（一致）",
        "固定分层集比较 batch 1/4/8：EOS、截断、重复惩罚、chrF++、COMET 与关键事实一致；按协议 batch=4 执行",
        [mref("baseline", "基线 J"), mref("candidate_improved", "候选 S")],
        benchmark=True, fixture_comet=True)
    add("batch_anomaly", "批量异常回退 batch 1",
        "候选 batch 4/8 改变 EOS/截断输出，触发 batch 等价核对失败并回退 batch_size=1",
        [mref("baseline", "基线 J"), mref("candidate_batch_unstable", "批量不稳定候选")],
        benchmark=True, fixture_comet=True)
    return catalog


def capabilities_payload(service, project_id):
    if service.project_validator is not None:
        service.project_validator(project_id)
    base = f"/api/v1/projects/{project_id}"
    real_comet = "NOT_RUN" if service.comet_evaluator is None else "LOCAL_RUNNER_REGISTERED_NOT_VERIFIED"
    return {
        "schema": "xmodel.r6.independent-eval-capabilities.v1",
        "contract": "modelRefs+protocol->Scorecards+Decision",
        "shared_service": {
            "instance_token": service.instance_token, "model_library_and_nodes_shared": True,
            "service_class": type(service).__name__,
        },
        "roles": {
            "allowed_evaluation_roles": sorted(EVAL_ROLES), "selection_roles": ["DEV_SELECTION"],
            "report_only_roles": ["INDEPENDENT_EVAL", "RETENTION"],
            "forbidden_roles": ["FIT", "HOLDOUT", "TEST"],
        },
        "metrics": {
            "primary": ["chrfpp", "comet", "semantic", "performance"],
            "chrfpp_implementation": "sacrebleu 2.6.0 char_order=6 word_order=2 beta=2 (pinned)",
            "comet_rule": "本地离线 COMET；未测量为 null（绝不补 0）；真实 COMET NOT_RUN（未绑定本地资产时）",
            "performance_fields": ["load_ms", "generation_ms", "persist_ms", "score_ms", "end_to_end_ms",
                                   "sentences_per_s", "tokens_per_s", "peak_vram_bytes",
                                   "latency_ms_mean", "eos_rate", "length_cap_rate"],
        },
        "batch": {
            "default_sizes": list(DEFAULT_BATCH_SIZES), "optional_batch_size": 16,
            "fallback_batch_size": 1, "eos_required": True,
            "checks": ["denominator", "eos", "truncation", "repetition_penalty",
                       "chrfpp", "comet", "key_facts", "per_item_resume"],
        },
        "boundaries": {
            "real_comet": real_comet, "real_gpu": "NOT_RUN", "model_download": "NOT_RUN",
            "paid_api": False, "holdout_test_access": False, "fit_as_eval_forbidden": True,
            "auto_model_replacement": False, "adoption": "NOT_DETERMINED",
        },
        "routes": {
            "compare": base + "/evaluation/compare",
            "runs": base + "/evaluation/runs",
            "saved_protocols": base + "/studio/eval/protocols",
            "model_library": base + "/models",
            "project_runs": base + "/runs",
        },
        "scenarios": scenario_catalog(project_id),
    }
