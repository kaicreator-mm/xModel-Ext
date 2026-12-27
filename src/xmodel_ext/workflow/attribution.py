"""Training-effect attribution over upstream evaluation reports (R6 delta, P1-03).

Pure functions, no I/O. The R41 selection (``C_select``) must be able to say *why* a
candidate is or is not preferred, with real controls behind every claim:

* ``C25 vs C0``  - data-increment gain (C0 is the matched history-only control).
* ``C25 vs J``   - net gain against the retained baseline (A1 evaluates ``input.base`` = J).
* ``C50 vs C25`` - conditional dose gain, only when C50 actually ran.

Every comparison refuses to produce a number unless the two reports are comparable (same
namespace, protocol, decoding controls, direction contract, direction set and row
denominators, and additionally the same evaluation set and role). When several conditions
differ between two arms the result is recorded as observational, never as a causal claim.
C0 is comparison-only: ``decide`` never lets it win, and when it is missing no data-gain
attribution is produced at all.
"""
import math

from ..contracts import digest

ATTRIBUTION_SCHEMA = "xmodel.r6.training-attribution.v1"
DECISION_SCHEMA = "xmodel.r6.selection-decision.v1"
PRIMARY_METRIC = "raw_chrfpp"
DEFAULT_BASELINE_LABEL = "J@3200"


# ---------------------------------------------------------------------------
# Report facts
# ---------------------------------------------------------------------------

def _is_report(value):
    return (type(value) is dict and type(value.get("directions")) is dict
            and type(value.get("rows")) is list and isinstance(value.get("protocol_digest"), str))


def report_metric(report, metric=PRIMARY_METRIC):
    """Row-weighted mean of one per-direction metric, or None when any direction is incomplete."""
    per, total_n, acc = {}, 0, 0.0
    for direction in sorted(report.get("directions") or {}):
        summary = report["directions"][direction]
        if type(summary) is not dict:
            return None
        value, n = summary.get(metric), summary.get("n")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return None
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            return None
        per[direction] = {"value": float(value), "n": n,
                          "strict_chrfpp": summary.get("strict_chrfpp"),
                          "sentence_mean": summary.get("raw_chrfpp_sentence_mean"),
                          "complete": summary.get("complete")}
        acc += float(value) * n
        total_n += n
    if not per:
        return None
    return {"name": metric, "aggregation": "row_weighted_mean", "value": acc / total_n,
            "rows": total_n, "per_direction": per}


def report_identity(report):
    """The fields that decide whether two reports may be compared, plus provenance."""
    if not _is_report(report):
        return None
    return {
        "namespace": report.get("namespace"), "role": report.get("role"),
        "protocol_digest": report.get("protocol_digest"), "manifest_digest": report.get("manifest_digest"),
        "controls_digest": report.get("controls_digest"), "route_digest": report.get("route_digest"),
        "direction_contract_digest": report.get("direction_contract_digest"),
        "model_digest": report.get("model_digest"), "directions": sorted(report.get("directions") or {}),
        "rows": len(report.get("rows") or []), "protocol_schema": report.get("protocol_schema"),
        "report_digest": digest({"scope": "evaluation-report", "report": {k: v for k, v in report.items() if k != "rows"}}),
    }


def training_identity(receipt=None, parameters=None):
    """Training conditions of one arm: base, data, method/parameters, steps, seed."""
    out = {"available": False}
    if type(receipt) is dict:
        # Native HF receipts nest the contracts.TrainingReceipt record (which carries the
        # training-budget identity) under ``training_receipt``; a top-level key wins.
        nested = receipt.get("training_receipt") if type(receipt.get("training_receipt")) is dict else {}
        out.update({k: (receipt[k] if receipt.get(k) is not None else nested.get(k)) for k in (
            "budget_digest", "base_digest", "manifest_digest", "artifact_digest", "actual_updates",
            "actual_tokens", "seed", "adapter_mode", "steps", "optimizer_steps", "learning_rate", "rank")})
        out["available"] = True
        out["receipt_digest"] = digest(receipt)
    if type(parameters) is dict and parameters:
        out["parameters"] = {k: parameters[k] for k in sorted(parameters)
                             if isinstance(parameters[k], (int, float, str, bool)) or parameters[k] is None}
        out["available"] = True
    return out


def arm_evidence(node_id, report, *, receipt=None, parameters=None, condition=None, status="SUCCEEDED"):
    """Everything known about one arm, in the shape the attribution record requires."""
    ident = report_identity(report) if status == "SUCCEEDED" else None
    return {
        "node": node_id, "status": status,
        "base_model": {"digest": (ident or {}).get("model_digest")},
        "evaluation_set": {"digest": (ident or {}).get("manifest_digest"), "rows": (ident or {}).get("rows")},
        "evaluation_protocol": {"digest": (ident or {}).get("protocol_digest"),
                                "controls_digest": (ident or {}).get("controls_digest"),
                                "directions": (ident or {}).get("directions"),
                                "metric": (ident or {}).get("protocol_schema")},
        "training": training_identity(receipt, parameters),
        "condition": dict(condition or {}),
        "raw_metric": report_metric(report) if status == "SUCCEEDED" else None,
        "report": ident,
    }


# ---------------------------------------------------------------------------
# Comparability gate
# ---------------------------------------------------------------------------

def comparability(*reports):
    """Gate for comparing two or more reports. Returns ``{"comparable", "reasons"}``."""
    reports = [r for r in reports if r is not None]
    if len(reports) < 2:
        return {"comparable": False, "reasons": ["INSUFFICIENT_REPORTS"]}
    reasons = set()
    if any(not _is_report(r) for r in reports):
        return {"comparable": False, "reasons": ["MALFORMED_REPORT"]}
    from ..evaluation.directional import protocol_comparability
    audit = protocol_comparability(*reports)
    reasons.update(audit.get("reasons") or [])
    if not audit.get("comparable"):
        reasons.add("PROTOCOL_COMPARABILITY_FAILED")
    # Stricter than the protocol audit: the evaluation set and role must be identical too.
    manifest = {r.get("manifest_digest") for r in reports}
    if len(manifest) != 1:
        reasons.add("EVAL_SET_MISMATCH")
    roles = {r.get("role") for r in reports}
    if len(roles) != 1:
        reasons.add("ROLE_MISMATCH")
    if any(report_metric(r) is None for r in reports):
        reasons.add("METRIC_INCOMPLETE")
    return {"comparable": not reasons, "reasons": sorted(reasons), "protocol_audit": audit}


# ---------------------------------------------------------------------------
# Pairwise comparison and attribution record
# ---------------------------------------------------------------------------

_CONDITION_KEYS = ()


_CONDITION_GROUPS = {
    # Fields that are facets of ONE experimental variable. C0 (6400 history / 0 mobile) and
    # C25 (4800 history / 1600 mobile) differ in both draw counts, but that is one changed
    # variable: the data composition.
    "mobile_percent": "data_composition", "history_draws_per_direction": "data_composition",
    "mobile_draws_per_direction": "data_composition",
    # Handler-recorded arm facts (workflow.handlers): every one of them is a facet of which
    # rows the arm trained on, including the pool's own manifest digest.
    "mobile_fraction": "data_composition", "actual_mobile_share": "data_composition",
    "rows_in_pool": "data_composition", "requested": "data_composition", "scope": "data_composition",
    "manifest_digest": "data_composition",
    "steps": "training_budget", "max_steps": "training_budget", "actual_updates": "training_budget",
    "budget_digest": "training_budget",
    # Supervised tokens are a function of WHICH rows were drawn (same step count, different
    # rows), so token counts belong to the data variable, not to a separate budget variable.
    "actual_tokens": "data_composition",
    "seed": "seed", "base_digest": "base_model",
    "adapter": "method", "rank": "method", "learning_rate": "method",
}


def _group(field):
    name = field.replace("training.", "").replace("param.", "")
    return _CONDITION_GROUPS.get(name, "other:" + name)


def _differing_conditions(a, b):
    """Which experimental conditions differ between two arms (explicit conditions first,
    then training identity fields). Unknown on either side is reported, never assumed equal."""
    diffs, unknown = [], []
    ca, cb = a.get("condition") or {}, b.get("condition") or {}
    for key in sorted(set(ca) | set(cb)):
        if ca.get(key) != cb.get(key):
            diffs.append({"field": key, "group": _group(key), "left": ca.get(key), "right": cb.get(key)})
    ta, tb = a.get("training") or {}, b.get("training") or {}
    for key in ("base_digest", "manifest_digest", "seed", "actual_updates", "budget_digest"):
        va, vb = ta.get(key), tb.get(key)
        if va is None or vb is None:
            if not (va is None and vb is None and not ta.get("available") and not tb.get("available")):
                unknown.append(key)
        elif va != vb:
            diffs.append({"field": "training." + key, "group": _group(key), "left": va, "right": vb})
    pa, pb = ta.get("parameters") or {}, tb.get("parameters") or {}
    for key in sorted(set(pa) | set(pb)):
        if pa.get(key) != pb.get(key):
            diffs.append({"field": "param." + key, "group": _group(key), "left": pa.get(key), "right": pb.get(key)})
    return diffs, unknown


def _causal_strength(diffs, unknown):
    groups = sorted({d["group"] for d in diffs})
    if not diffs:
        return "NO_CONDITION_DIFFERENCE" if not unknown else "UNKNOWN"
    if unknown:
        return "MULTI_VARIABLE_OBSERVATIONAL"
    return "SINGLE_VARIABLE" if len(groups) == 1 else "MULTI_VARIABLE_OBSERVATIONAL"


def compare_arms(label, candidate, reference, *, baseline_label=None):
    """One comparison with provenance. Refuses when the reports are not comparable."""
    entry = {"label": label, "candidate": candidate["node"],
             "reference": reference["node"] if baseline_label is None else baseline_label,
             "candidate_report": candidate.get("report"), "reference_report": reference.get("report"),
             "candidate_training": candidate.get("training"), "reference_training": reference.get("training")}
    if candidate.get("status") != "SUCCEEDED" or not _is_report(candidate.get("_report")):
        return {**entry, "status": "NOT_COMPUTABLE", "reasons": ["CANDIDATE_REPORT_MISSING"]}
    if reference.get("status") != "SUCCEEDED" or not _is_report(reference.get("_report")):
        return {**entry, "status": "NOT_COMPUTABLE", "reasons": ["REFERENCE_REPORT_MISSING"]}
    gate = comparability(candidate["_report"], reference["_report"])
    if not gate["comparable"]:
        return {**entry, "status": "REFUSED", "reasons": gate["reasons"]}
    cm, rm = candidate["raw_metric"], reference["raw_metric"]
    per_direction = {}
    for direction in sorted(set(cm["per_direction"]) | set(rm["per_direction"])):
        c, r = cm["per_direction"].get(direction), rm["per_direction"].get(direction)
        per_direction[direction] = {"candidate": c["value"] if c else None, "reference": r["value"] if r else None,
                                    "delta": (c["value"] - r["value"]) if c and r else None,
                                    "rows": {"candidate": c["n"] if c else None, "reference": r["n"] if r else None}}
    diffs, unknown = _differing_conditions(candidate, reference)
    return {**entry, "status": "COMPUTED",
            "metric": {"name": cm["name"], "aggregation": cm["aggregation"], "version": "sacrebleu==2.6.0 chrF++"},
            "language_directions": sorted(per_direction),
            "raw_metrics": {"candidate": cm["value"], "reference": rm["value"]},
            "delta": cm["value"] - rm["value"], "per_direction_delta": per_direction,
            "min_direction_delta": min(v["delta"] for v in per_direction.values() if v["delta"] is not None),
            "condition_differences": diffs, "unknown_conditions": unknown,
            "changed_variables": sorted({d["group"] for d in diffs}),
            "causal_strength": _causal_strength(diffs, unknown),
            "evidence_refs": [d for d in ((entry["candidate_report"] or {}).get("report_digest"),
                                          (entry["reference_report"] or {}).get("report_digest")) if d]}


def attribute_training_effect(*, baseline, control=None, candidate=None, dose=None):
    """Build the attribution record for one selection.

    ``baseline`` is the retained baseline report (J via A1), ``control`` the C0 report,
    ``candidate`` the C25 evidence and ``dose`` the optional C50 evidence. Each is an
    ``arm_evidence`` dict that also carries the raw report under ``_report``.
    """
    record = {
        "schema": ATTRIBUTION_SCHEMA,
        "comparisons": {},
        "data_gain": None, "net_gain": None, "dose_gain": None,
        "conclusion": None, "evidence_refs": [],
    }
    arms = {"baseline": baseline, "control": control, "candidate": candidate, "dose": dose}
    for name, arm in arms.items():
        if arm is not None and arm.get("report"):
            record["evidence_refs"].append({"arm": arm["node"], "report_digest": arm["report"].get("report_digest"),
                                            "model_digest": arm["report"].get("model_digest"),
                                            "manifest_digest": arm["report"].get("manifest_digest")})
    if candidate is None:
        record["conclusion"] = "NO_CANDIDATE_REPORT"
        return record
    if control is None or control.get("status") != "SUCCEEDED":
        # Frozen L2: data gain is C25 against C0. Without C0 there is no data-gain claim.
        record["comparisons"]["data_gain_vs_control"] = {
            "label": "C25_vs_C0", "candidate": candidate["node"], "reference": (control or {}).get("node"),
            "status": "NOT_COMPUTABLE", "reasons": ["CONTROL_MISSING"]}
    else:
        record["comparisons"]["data_gain_vs_control"] = compare_arms("C25_vs_C0", candidate, control)
    record["net_gain"] = compare_arms("C25_vs_J", candidate, baseline, baseline_label=baseline.get("baseline_label"))
    record["comparisons"]["net_gain_vs_baseline"] = record["net_gain"]
    if dose is not None and dose.get("status") == "SUCCEEDED":
        record["dose_gain"] = compare_arms("C50_vs_C25", dose, candidate)
    else:
        record["dose_gain"] = {"label": "C50_vs_C25", "candidate": (dose or {}).get("node", "C50"),
                               "reference": candidate["node"], "status": "NOT_APPLICABLE",
                               "reasons": ["DOSE_NOT_RUN" if dose is None else "DOSE_" + str(dose.get("status"))]}
    record["comparisons"]["dose_gain_vs_candidate"] = record["dose_gain"]
    record["data_gain"] = record["comparisons"]["data_gain_vs_control"]
    record["conclusion"] = _conclusion(record)
    record["attribution_digest"] = digest(record)
    return record


def _fmt(entry):
    if entry.get("status") != "COMPUTED":
        return entry.get("status", "NOT_COMPUTABLE") + "(" + ",".join(entry.get("reasons") or []) + ")"
    return f"{entry['delta']:+.4f} ({entry['causal_strength']})"


def _conclusion(record):
    dg, ng, xd = record["data_gain"], record["net_gain"], record["dose_gain"]
    parts = ["C25−C0 数据增益: " + _fmt(dg), "C25−J 净收益: " + _fmt(ng), "C50−C25 剂量增益: " + _fmt(xd)]
    if ng and ng.get("status") == "COMPUTED":
        if ng["delta"] > 0 and ng["min_direction_delta"] >= 0:
            parts.append("结论: C25 相对 J 有正向净收益" + ("，且相对 C0 的增量来自数据组成" if dg and dg.get("status") == "COMPUTED"
                                                  and dg["causal_strength"] == "SINGLE_VARIABLE" else ""))
        elif ng["delta"] < 0:
            parts.append("结论: C25 相对 J 质量下降（负经验）")
        else:
            parts.append("结论: C25 相对 J 无净收益，保留 J")
    elif ng and ng.get("status") == "REFUSED":
        parts.append("结论: 报告不可比，拒绝归因，保留 J")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Selection decision
# ---------------------------------------------------------------------------

def decide(*, selection, candidates, baseline, control=None, policy=None):
    """Apply ``J_or_safe_winner_include_C50_if_run`` over candidate evidence.

    ``candidates`` is a list of ``arm_evidence`` dicts in preference order (C25 before
    C50). ``control`` (C0) is comparison-only and can never be selected. The result
    carries the attribution record and an ``evaluation`` block the experience ledger
    understands (``negative_result``), so a regression becomes a negative experience.
    """
    policy = {"rule": "J_or_safe_winner_include_C50_if_run", "direction_tolerance": 0.0,
              "retained_baseline": DEFAULT_BASELINE_LABEL, "auto_promote": False,
              "adoption": "HUMAN_DECISION_ONLY", **(policy or {})}
    for key in ("auto_promote",):
        policy[key] = False  # a selection never promotes or adopts anything by itself
    ordered = [c for c in candidates if c is not None]
    control_nodes = {control["node"]} if control is not None else set()
    if any(c["node"] in control_nodes for c in ordered):
        raise ValueError("comparison-only control cannot be a selection candidate")
    dose = next((c for c in ordered if c is not None and c["node"] != ordered[0]["node"]), None) if len(ordered) > 1 else None
    attribution = attribute_training_effect(baseline=baseline, control=control,
                                            candidate=ordered[0] if ordered else None, dose=dose)
    comparisons = []
    for cand in ordered:
        cmp = compare_arms(cand["node"] + "_vs_J", cand, baseline, baseline_label=policy["retained_baseline"])
        comparisons.append(cmp)
    winner, reason, best = None, None, None
    evaluated = [c for c in comparisons if c["status"] == "COMPUTED"]
    if not ordered:
        reason = "NO_CANDIDATES"
    elif not evaluated:
        reason = "NOT_COMPARABLE_RETAIN_J"
    else:
        tol = float(policy["direction_tolerance"])
        safe = [c for c in evaluated if c["delta"] > 0 and c["min_direction_delta"] >= -tol]
        best = max(evaluated, key=lambda c: c["delta"])
        if safe:
            winner = max(safe, key=lambda c: c["delta"])["candidate"]
            reason = "CANDIDATE_WINS"
        elif best["delta"] < 0 or best["min_direction_delta"] < -tol:
            reason = "REGRESSION_RETAIN_J"
        else:
            reason = "NO_GAIN_RETAIN_J"
    negative = bool(best is not None and (best["delta"] < 0 or best["min_direction_delta"] < 0))
    decision = {
        "schema": DECISION_SCHEMA, "selection": selection, "rule": policy["rule"],
        "retained_baseline": policy["retained_baseline"],
        "winner": winner or policy["retained_baseline"], "reason": reason,
        "candidates_considered": [c["node"] for c in ordered],
        "comparison_only": sorted(control_nodes),
        "candidate_comparisons": comparisons,
        "attribution": attribution,
        "negative_result": negative,
        "evaluation": {
            "negative_result": negative,
            "quality_status": ("NEGATIVE" if negative else "POSITIVE" if reason == "CANDIDATE_WINS" else "NEUTRAL"),
            "delta_corpus_chrfpp": (best["delta"] if best is not None else None),
            "best_candidate": (best["candidate"] if best is not None else None),
            "net_gain_status": attribution["net_gain"]["status"] if attribution["net_gain"] else None,
            "data_gain_status": attribution["data_gain"]["status"] if attribution["data_gain"] else None,
            "attribution_digest": attribution.get("attribution_digest"),
        },
        "baseline_report": baseline.get("report") if baseline else None,
        "baseline_metric": baseline.get("raw_metric") if baseline else None,
        "training_authorized": False, "auto_promote": False, "adoption": policy["adoption"],
    }
    decision["decision_digest"] = digest(decision)
    return decision


def with_report(evidence, report):
    """Attach the raw report to an evidence dict (kept out of the persisted record shape)."""
    return {**evidence, "_report": report}
