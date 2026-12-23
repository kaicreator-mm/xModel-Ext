"""Scoped six-direction three-arm comparison contract (T07B).

Compares base (M0 original model, generation-only), zh_my_specialist (M1) and
trilingual_candidate (M2) over an explicit T07A DirectionSetContract. Never widens
legacy.DIRECTIONS, never averages away a single-direction regression, never
claims budget-verified improvement without verified training budgets, and never
treats missing denominators or unadjudicated semantics as non-regression.

Verification boundary (F3): all checks here are declared-receipt / metric payload
consistency checks, not independent authenticity certification of model origin,
human reading or native GPU training. ``training_balance`` is strictly for actual
training-receipt balance audits (``None`` -> ``NOT_ASSESSED``); planned schedule
balance belongs in separately named fields and is never inferred here.


Scores must be contract-bound ``Scored`` records produced by
``evaluation.directional.score``/``score_directional`` with the same
``direction_contract``. Default output is explicitly labeled synthetic /
contract-only unless callers hold real verified training receipts; adoption and
scientific_adoption remain NOT_DETERMINED and training_authorized False.
"""
from math import isfinite

from ..contracts import digest, require
from ..contracts.directional import DirectionSetContract
from .directional import Scored, reference_complete, development_gate, SEMANTIC_STATUSES
from .lab import compare_pair, feedback_requests, next_candidate_version_request

ARMS = ("base", "zh_my_specialist", "trilingual_candidate")
ARM_ROLES_IN_DESIGN = {
    "base": "ORIGINAL_MODEL_M0_GENERATION_ONLY",
    "zh_my_specialist": "ZH_MY_SPECIALIST_M1",
    "trilingual_candidate": "TRILINGUAL_CANDIDATE_M2",
}
PAIRS = (
    ("candidate_vs_specialist", "zh_my_specialist", "trilingual_candidate"),
    ("candidate_vs_base", "base", "trilingual_candidate"),
    ("specialist_vs_base", "base", "zh_my_specialist"),
)
PRIMARY_PAIR = "candidate_vs_specialist"
COMPARISON_SCHEMA = "xmodel-ext-six-direction-comparison-v1"
COMPARISON_SCOPE = "SIX_DIRECTION_COMPARISON"
OUTCOME_STATES = frozenset({"IMPROVED", "REGRESSED", "FLAT", "MIXED", "UNKNOWN"})
_TRAIN_BALANCE_STATES = frozenset({"BALANCED", "UNBALANCED", "MISSING_DIRECTION", "UNKNOWN_TOKENS"})


def _num(x):
    return x if type(x) in (int, float) and not isinstance(x, bool) and isfinite(x) else None


def _validate_scores(scores, contract, role, label):
    require(type(scores) is dict and set(scores) <= set(ARMS),
            label + " keys must be a subset of comparison arms " + repr(ARMS))
    reports = []
    for arm in ARMS:
        if arm not in scores or scores[arm] is None:
            continue
        s = scores[arm]
        require(isinstance(s, Scored), label + " values must be Scored records")
        r = s.report
        require(r.get("direction_contract_digest") == contract.contract_digest,
                label + " score must be bound to the exact direction_contract digest")
        require(r.get("role") == role and s.receipt.role == role,
                label + " score role mismatch (expected " + role + ")")
        require(r.get("data_admission") == "UNKNOWN" and r.get("training_authorized") is not True,
                label + " score must remain candidate-only")
        reports.append(r)
    if reports:
        first = reports[0]
        for r in reports[1:]:
            for k in ("namespace", "protocol_digest", "controls_digest"):
                require(r.get(k) == first.get(k),
                        label + " protocol/control/namespace identity mismatch: " + k)


def _denominator_digest(report, direction):
    rows = [r for r in report["rows"] if r.get("direction") == direction]
    return digest(sorted((r["id"], r["group"]) for r in rows))


def _arm_dir_entry(scores, arm, direction):
    s = scores.get(arm)
    base = {
        "arm": arm, "present": False, "state": "MISSING",
        "n": None, "family_count": None, "reference_count": None, "missing_reference_count": None,
        "reference_complete": None, "denominator_digest": None,
        "strict_chrfpp": None, "strict_chrfpp_sentence_mean": None,
        "complete": None, "completion_rate": None,
        "length_cap_count": None, "length_cap_rate": None,
        "severe_count": None, "severe_rate": None, "disputed_count": None,
        "semantic_status": None, "incomplete_markers": [],
        "resources": {"latency_ms_total": None, "latency_n": None, "generated_tokens": None,
                      "tokens_n": None, "peak_vram_bytes": None, "peak_n": None},
    }
    if s is None:
        base["state"] = "MISSING_ARM"
        return base, None
    sd = s.report["directions"].get(direction)
    if not isinstance(sd, dict):
        base.update({"n": 0, "family_count": 0, "reference_count": 0,
                     "denominator_digest": _denominator_digest(s.report, direction)})
        return base, None
    res = sd.get("resources") if isinstance(sd.get("resources"), dict) else {}
    sem = sd.get("semantic_status")
    base.update({
        "present": True, "state": "EVALUATED_ROWS",
        "n": _num(sd.get("n")), "family_count": sd.get("family_count", sd.get("groups")),
        "reference_count": _num(sd.get("reference_count")),
        "missing_reference_count": _num(sd.get("missing_reference_count")),
        "reference_complete": reference_complete(sd),
        "denominator_digest": _denominator_digest(s.report, direction),
        "strict_chrfpp": _num(sd.get("strict_chrfpp")),
        "strict_chrfpp_sentence_mean": _num(sd.get("strict_chrfpp_sentence_mean")),
        "complete": sd.get("complete") if type(sd.get("complete")) is int else None,
        "completion_rate": _num(sd.get("completion_rate")),
        "length_cap_count": sd.get("length_cap_count") if type(sd.get("length_cap_count")) is int else None,
        "length_cap_rate": _num(sd.get("length_cap_rate")),
        "severe_count": sd.get("severe_count") if type(sd.get("severe_count")) is int else None,
        "severe_rate": _num(sd.get("severe_rate")),
        "disputed_count": sd.get("disputed_count") if type(sd.get("disputed_count")) is int else None,
        "semantic_status": sem if sem in SEMANTIC_STATUSES else "PENDING_REVIEW",
        "incomplete_markers": [m for m in sd.get("incomplete_markers", []) if isinstance(m, str)]
        if isinstance(sd.get("incomplete_markers"), list) else [],
        "resources": {k: _num(res.get(k)) for k in base["resources"]},
    })
    if base["family_count"] is not None and type(base["family_count"]) is not int:
        base["family_count"] = None
    return base, sd


def _pair_direction_entry(direction, pair_key, ref_arm, cand_arm, b_entry, c_entry, bd, cd,
                          *, budget_matched):
    reasons = []
    out = {
        "pair": pair_key, "baseline_arm": ref_arm, "candidate_arm": cand_arm,
        "direction": direction, "state": "EVALUATED", "outcome": "NOT_COMPUTED",
        "n": None, "family_count": None,
        "baseline_chrfpp": None, "candidate_chrfpp": None,
        "baseline_sentence_chrfpp": None, "candidate_sentence_chrfpp": None,
        "delta_corpus_chrfpp": None, "delta_sentence_chrfpp": None, "delta_completion": None,
        "delta_severe_count": None, "regressed": None,
        "baseline_semantic_status": b_entry["semantic_status"],
        "candidate_semantic_status": c_entry["semantic_status"],
        "sentence_positive_corpus_negative": None,
        "development_gate": {"passed": False, "reasons": ["DIRECTION_NOT_EVALUATED"]},
        "reasons": reasons,
    }
    if not b_entry["present"] or not c_entry["present"]:
        out["state"] = "MISSING"
        if not b_entry["present"]:
            reasons.append("ARM_OR_DIRECTION_MISSING:" + ref_arm)
        if not c_entry["present"]:
            reasons.append("ARM_OR_DIRECTION_MISSING:" + cand_arm)
        out["development_gate"] = {"passed": False, "reasons": ["DIRECTION_NOT_EVALUATED"]}
        return out, b_entry, c_entry

    out["n"] = c_entry["n"] if isinstance(c_entry["n"], int) else None
    out["family_count"] = c_entry["family_count"]
    out["baseline_chrfpp"] = b_entry["strict_chrfpp"]
    out["candidate_chrfpp"] = c_entry["strict_chrfpp"]
    out["baseline_sentence_chrfpp"] = b_entry["strict_chrfpp_sentence_mean"]
    out["candidate_sentence_chrfpp"] = c_entry["strict_chrfpp_sentence_mean"]
    gate = development_gate(bd, cd, budget_matched=budget_matched)
    out["development_gate"] = gate
    reasons.extend(gate["reasons"])

    n_b, n_c = b_entry["n"], c_entry["n"]
    if (type(n_b) is not int or type(n_c) is not int or n_b <= 0 or n_b != n_c or
            b_entry["denominator_digest"] != c_entry["denominator_digest"]):
        out["state"] = "INCOMPARABLE"
        reasons.insert(0, "DENOMINATOR_OR_REFERENCE_MISMATCH")
        return out, b_entry, c_entry
    if not b_entry["reference_complete"] or not c_entry["reference_complete"]:
        out["state"] = "INCOMPARABLE"
        reasons.insert(0, "MISSING_REFERENCE")
        return out, b_entry, c_entry

    bc, cc = b_entry["strict_chrfpp"], c_entry["strict_chrfpp"]
    bs, cs = b_entry["strict_chrfpp_sentence_mean"], c_entry["strict_chrfpp_sentence_mean"]
    dc = (cc - bc) if (bc is not None and cc is not None) else None
    ds = (cs - bs) if (bs is not None and cs is not None) else None
    if dc is None:
        out["state"] = "INCOMPARABLE"
        reasons.insert(0, "METRIC_VALUE_MISSING")
        return out, b_entry, c_entry
    dcomp = (c_entry["completion_rate"] - b_entry["completion_rate"]
             if (c_entry["completion_rate"] is not None and b_entry["completion_rate"] is not None)
             else None)
    out.update({"delta_corpus_chrfpp": dc, "delta_sentence_chrfpp": ds, "delta_completion": dcomp})
    if type(b_entry["severe_count"]) is int and type(c_entry["severe_count"]) is int:
        out["delta_severe_count"] = c_entry["severe_count"] - b_entry["severe_count"]

    reg_reasons = []
    if dc < 0:
        reg_reasons.append("CORPUS_CHRFPP_REGRESSED")
    if ds is not None and ds < 0:
        reg_reasons.append("SENTENCE_CHRFPP_REGRESSED")
    if dcomp is not None and dcomp < 0:
        reg_reasons.append("COMPLETION_REGRESSED")
    if c_entry["semantic_status"] == "DEGRADED":
        reg_reasons.append("SEMANTIC_DEGRADED_REGRESSION")
    if (type(b_entry["severe_count"]) is int and type(c_entry["severe_count"]) is int
            and c_entry["severe_count"] > b_entry["severe_count"]):
        reg_reasons.append("SEVERE_COUNT_INCREASED")

    regressed = bool(reg_reasons)
    out["regressed"] = regressed
    for r in reversed(reg_reasons):
        if r not in reasons:
            reasons.insert(0, r)

    csem = c_entry["semantic_status"]
    components_complete = (ds is not None and dcomp is not None and dc is not None)
    if not components_complete and not regressed:
        # F4: never declare IMPROVED or FLAT (or non-regression) when sentence-mean
        # or completion components are unknown.
        out["outcome"] = "UNKNOWN"
        out["regressed"] = None
        reasons.insert(0, "SENTENCE_OR_COMPLETION_COMPONENT_MISSING")
        return out, b_entry, c_entry
    improved = (not regressed and dc is not None and ds is not None and dcomp is not None
                and dc > 0 and ds > 0 and csem == "REVIEWED" and c_entry["complete"] == n_c)
    if regressed:
        out["outcome"] = "REGRESSED"
    elif improved:
        out["outcome"] = "IMPROVED"
    elif dc == 0 and ds == 0 and dcomp == 0:
        out["outcome"] = "FLAT"
    else:
        out["outcome"] = "MIXED"
    return out, b_entry, c_entry


def _summarize_pair(pair_key, ref_arm, cand_arm, metrics, contract_dirs, *, budget_matched):
    evaluated = [d for d in contract_dirs if metrics[d]["state"] == "EVALUATED"]
    missing = [d for d in contract_dirs if metrics[d]["state"] == "MISSING"]
    incomp = [d for d in contract_dirs if metrics[d]["state"] == "INCOMPARABLE"]
    regressed = [d for d in contract_dirs if metrics[d]["outcome"] == "REGRESSED"]
    improved = [d for d in contract_dirs if metrics[d]["outcome"] == "IMPROVED"]
    flat = [d for d in contract_dirs if metrics[d]["outcome"] == "FLAT"]
    mixed = [d for d in contract_dirs if metrics[d]["outcome"] == "MIXED"]
    unknown = [d for d in contract_dirs if metrics[d]["outcome"] == "UNKNOWN"]
    ndirs = len(contract_dirs)
    coverage_complete = not missing and not incomp and len(evaluated) == ndirs

    if not evaluated:
        quality = "UNEVALUATED"
    elif len(incomp) == ndirs:
        quality = "INCOMPARABLE"
    elif not coverage_complete:
        quality = "MIXED" if evaluated else "UNEVALUATED"
    elif len(regressed) == ndirs:
        quality = "NEGATIVE"
    elif regressed or mixed or unknown:
        quality = "MIXED"
    elif len(improved) == ndirs:
        quality = "POSITIVE"
    else:
        quality = "MIXED"

    sem_counts = {"REVIEWED": 0, "PENDING_REVIEW": 0, "DEGRADED": 0, "UNKNOWN": 0}
    for d in contract_dirs:
        st = metrics[d]["candidate_semantic_status"]
        sem_counts[st if st in ("REVIEWED", "PENDING_REVIEW", "DEGRADED") else "UNKNOWN"] += 1
    gate_reasons = sorted({r for d in contract_dirs
                           for r in metrics[d]["development_gate"]["reasons"]})
    gate_passed = bool(coverage_complete and budget_matched and
                       all(metrics[d]["development_gate"]["passed"] for d in contract_dirs))
    summary = {
        "pair": pair_key, "baseline_arm": ref_arm, "candidate_arm": cand_arm,
        "direction_count": ndirs, "evaluated_count": len(evaluated),
        "coverage_complete": coverage_complete, "quality_status": quality,
        "training_budget_matched": bool(budget_matched),
        "regressed_directions": regressed, "improved_directions": improved,
        "flat_directions": flat, "mixed_directions": mixed, "unknown_directions": unknown,
        "missing_directions": missing, "incomparable_directions": incomp,
        "any_regression": bool(regressed), "one_direction_regression": bool(regressed),
        "all_directions_regressed": bool(ndirs and len(regressed) == ndirs),
        "development_gate": {"passed": gate_passed, "reasons": gate_reasons,
                             "budget_matched": bool(budget_matched)},
        "semantic_status_counts": sem_counts,
        "by_direction": {
            d: {k: metrics[d][k] for k in (
                "state", "outcome", "n", "family_count", "delta_corpus_chrfpp",
                "delta_sentence_chrfpp", "delta_completion", "regressed",
                "candidate_semantic_status", "baseline_semantic_status", "reasons")}
            for d in contract_dirs
        },
        "scientific_adoption": "NOT_DETERMINED",
        "training_authorized": False,
    }
    return summary


def _pair_resource_delta(b_res, c_res, n_b, n_c):
    out = {}
    for name, count_key in (("latency_ms_total", "latency_n"), ("generated_tokens", "tokens_n")):
        complete = (type(n_b) is int and n_b > 0 and n_b == n_c and
                    b_res.get(count_key) == c_res.get(count_key) == n_b and
                    b_res.get(name) is not None and c_res.get(name) is not None)
        out[name] = (c_res[name] - b_res[name]) if complete else None
    if b_res.get("peak_vram_bytes") is not None and c_res.get("peak_vram_bytes") is not None:
        out["peak_vram_bytes"] = c_res["peak_vram_bytes"] - b_res["peak_vram_bytes"]
    else:
        out["peak_vram_bytes"] = None
    return out


def _resources_block(arm_entries, contract_dirs, training_resources, arm):
    present = [arm_entries[d] for d in contract_dirs if arm_entries[d]["present"]]
    lat_obs, lat_n_obs, tok_obs = 0.0, 0, 0
    peaks = []
    complete_lat = bool(present)
    for e in present:
        r = e["resources"]
        if r["latency_ms_total"] is not None and r["latency_n"] is not None:
            lat_obs += r["latency_ms_total"]
            lat_n_obs += r["latency_n"]
        else:
            complete_lat = False
        if e["n"] is None or r["latency_n"] != e["n"]:
            complete_lat = False
        if r["peak_vram_bytes"] is not None:
            peaks.append(r["peak_vram_bytes"])
    if len(present) < len(contract_dirs):
        complete_lat = False
    tr = training_resources.get(arm) if isinstance(training_resources, dict) and isinstance(training_resources.get(arm), dict) else {}
    wall = _num(tr.get("wall_seconds"))
    tpeak = tr.get("peak_vram_bytes") if type(tr.get("peak_vram_bytes")) is int and tr.get("peak_vram_bytes") > 0 else None
    return {
        "eval_latency_ms_observed": lat_obs if lat_n_obs else None,
        "eval_latency_n_observed": lat_n_obs,
        "eval_latency_denominator_complete": bool(complete_lat and lat_n_obs),
        "eval_peak_vram_bytes_max_observed": max(peaks) if peaks else None,
        "training_wall_seconds": wall,
        "training_wall_seconds_verified": bool(wall is not None and tr.get("verified") is True),
        "training_peak_vram_bytes": tpeak,
        "training_peak_vram_bytes_verified": bool(tpeak is not None and tr.get("verified") is True),
    }


def _build_direction_table(scores, contract, *, budget_matched):
    contract_dirs = list(contract.directions)
    directions = {}
    pair_metrics = {pk: {} for pk, _, _ in PAIRS}
    arm_raw = {arm: {} for arm in ARMS}
    missing_by_arm = {arm: [] for arm in ARMS}

    for direction in contract_dirs:
        entries, raws = {}, {}
        for arm in ARMS:
            e, raw = _arm_dir_entry(scores, arm, direction)
            entries[arm] = e
            raws[arm] = raw
            arm_raw[arm][direction] = (e, raw)
            if not e["present"]:
                missing_by_arm[arm].append(direction)

        comparisons = {}
        for pk, ref_arm, cand_arm in PAIRS:
            pe, _, _ = _pair_direction_entry(
                direction, pk, ref_arm, cand_arm, entries[ref_arm], entries[cand_arm],
                raws[ref_arm], raws[cand_arm], budget_matched=budget_matched)
            comparisons[pk] = pe
            pair_metrics[pk][direction] = pe

        primary = comparisons[PRIMARY_PAIR]
        if any(not entries[arm]["present"] for arm in ARMS):
            d_state = "MISSING"
        elif any(comparisons[pk]["state"] == "INCOMPARABLE" for pk, _, _ in PAIRS):
            d_state = "INCOMPARABLE"
        else:
            d_state = "EVALUATED"

        reasons = []
        for pk, _, _ in PAIRS:
            for r in comparisons[pk]["reasons"]:
                if r not in reasons:
                    reasons.append(r)
        cvs_spec = comparisons["candidate_vs_specialist"]
        cvb = comparisons["candidate_vs_base"]
        cand_entry = entries["trilingual_candidate"]
        spec_res, cand_res = entries["zh_my_specialist"]["resources"], cand_entry["resources"]
        res_deltas = _pair_resource_delta(
            spec_res, cand_res,
            entries["zh_my_specialist"]["n"] if comparisons[PRIMARY_PAIR]["state"] != "MISSING" else None,
            cand_entry["n"] if comparisons[PRIMARY_PAIR]["state"] != "MISSING" else None)
        res_vs_base = _pair_resource_delta(entries["base"]["resources"], cand_res,
                                           entries["base"]["n"] if cvb["state"] != "MISSING" else None,
                                           cand_entry["n"] if cvb["state"] != "MISSING" else None)
        directions[direction] = {
            "direction": direction, "state": d_state,
            "n": cand_entry["n"] if cand_entry["present"] else None,
            "family_count": cand_entry["family_count"] if cand_entry["present"] else None,
            "denominators": {arm: entries[arm]["n"] for arm in ARMS},
            "family_counts": {arm: entries[arm]["family_count"] for arm in ARMS},
            "reference_complete": {arm: entries[arm]["reference_complete"] for arm in ARMS},
            "chrfpp_strict_corpus": {arm: entries[arm]["strict_chrfpp"] for arm in ARMS},
            "chrfpp_strict_sentence_mean": {arm: entries[arm]["strict_chrfpp_sentence_mean"] for arm in ARMS},
            "completion_rate": {arm: entries[arm]["completion_rate"] for arm in ARMS},
            "severe_count": {arm: entries[arm]["severe_count"] for arm in ARMS},
            "length_cap_count": {arm: entries[arm]["length_cap_count"] for arm in ARMS},
            "semantic_status": cand_entry["semantic_status"],
            "candidate_semantic_status": cand_entry["semantic_status"],
            "specialist_semantic_status": entries["zh_my_specialist"]["semantic_status"],
            "base_semantic_status": entries["base"]["semantic_status"],
            "semantic_statuses": {arm: entries[arm]["semantic_status"] for arm in ARMS},
            "incomplete_markers": list(cand_entry["incomplete_markers"]),
            "regressed": primary["regressed"],
            "outcome": primary["outcome"],
            "regressed_vs_specialist": cvs_spec["regressed"],
            "regressed_vs_base": cvb["regressed"],
            "delta_corpus_chrfpp": cvs_spec["delta_corpus_chrfpp"],
            "delta_sentence_chrfpp": cvs_spec["delta_sentence_chrfpp"],
            "delta_corpus_chrfpp_vs_base": cvb["delta_corpus_chrfpp"],
            "delta_sentence_chrfpp_vs_base": cvb["delta_sentence_chrfpp"],
            "delta_corpus_chrfpp_vs_specialist": cvs_spec["delta_corpus_chrfpp"],
            "delta_sentence_chrfpp_vs_specialist": cvs_spec["delta_sentence_chrfpp"],
            "resources": {arm: entries[arm]["resources"] for arm in ARMS},
            "resource_delta_vs_specialist": res_deltas,
            "resource_delta_vs_base": res_vs_base,
            "comparisons": comparisons,
            "reasons": reasons,
        }
    return directions, pair_metrics, arm_raw, missing_by_arm


def _migration_block(directions, contract):
    x = contract.x_language
    cd = set(contract.directions)

    def group(dirs, label_zh):
        present = [d for d in sorted(dirs) if d in cd]
        by_d = {}
        reg = []
        for d in present:
            row = directions[d]
            if row["regressed_vs_specialist"] is True:
                reg.append(d)
            by_d[d] = {
                "state": row["state"],
                "delta_corpus_chrfpp_vs_specialist": row["delta_corpus_chrfpp_vs_specialist"],
                "delta_sentence_chrfpp_vs_specialist": row["delta_sentence_chrfpp_vs_specialist"],
                "delta_corpus_chrfpp_vs_base": row["delta_corpus_chrfpp_vs_base"],
                "delta_sentence_chrfpp_vs_base": row["delta_sentence_chrfpp_vs_base"],
                "regressed_vs_specialist": row["regressed_vs_specialist"],
                "regressed_vs_base": row["regressed_vs_base"],
                "semantic_status": row["candidate_semantic_status"],
                "n": row["denominators"]["trilingual_candidate"],
            }
        return {
            "label": label_zh, "directions": present, "by_direction": by_d,
            "evaluated_count": sum(1 for v in by_d.values() if v["state"] == "EVALUATED"),
            "direction_count": len(present), "regressed_directions": reg,
            "any_regression": bool(reg), "averaged": False,
        }

    zh_x_label = "中缅方向迁移/回退" if x == "my" else ("zh–%s 方向迁移/回退" % x)
    en_x_label = "英缅方向变化" if x == "my" else ("en–%s 方向变化" % x)
    zh_x = group([f"zh-{x}", f"{x}-zh"], zh_x_label)
    en_x = group([f"en-{x}", f"{x}-en"], en_x_label)
    zh_en = group(["zh-en", "en-zh"], "中英方向保持")
    return {
        "x_language": x,
        "basis": "per_direction_candidate_vs_specialist_and_vs_base_never_averaged",
        "zh_x": zh_x, "en_x": en_x, "zh_en": zh_en,
        "zh_my_regression": zh_x if x == "my" else None,
        "en_my_change": en_x if x == "my" else None,
        "zh_en_retention": zh_en,
    }


def _retention_block(retention_scores, contract, scores):
    if not retention_scores:
        return {"state": "UNEVALUATED", "reasons": ["NO_SEPARATE_RETENTION_SCORES"],
                "by_direction": {}, "regressed_directions_vs_specialist": [],
                "includes_reference_text": False, "includes_output_text": False,
                "feeds_dev_feedback": False, "merged_into_dev_quality": False,
                "training_authorized": False}
    _validate_scores(retention_scores, contract, "RETENTION", "retention_scores")
    directions, pair_metrics, _, _ = _build_direction_table(
        retention_scores, contract, budget_matched=False)
    by_d = {}
    for d in contract.directions:
        row = directions[d]
        by_d[d] = {
            "state": row["state"],
            "delta_corpus_chrfpp_vs_specialist": row["delta_corpus_chrfpp_vs_specialist"],
            "delta_sentence_chrfpp_vs_specialist": row["delta_sentence_chrfpp_vs_specialist"],
            "delta_corpus_chrfpp_vs_base": row["delta_corpus_chrfpp_vs_base"],
            "regressed_vs_specialist": row["regressed_vs_specialist"],
            "regressed_vs_base": row["regressed_vs_base"],
            "candidate_semantic_status": row["candidate_semantic_status"],
            "denominators": row["denominators"],
        }
    return {"state": "REPORTED_SEPARATELY",
            "note": "RETENTION reported separately; never merged into DEV quality, feedback or adoption",
            "by_direction": by_d,
            "regressed_directions_vs_specialist": [
                d for d in contract.directions if by_d[d]["regressed_vs_specialist"] is True],
            "includes_reference_text": False, "includes_output_text": False,
            "feeds_dev_feedback": False, "merged_into_dev_quality": False,
            "training_authorized": False}


def _dev_feedback(scores, contract, coverage_complete, *, base_snapshot_digest=None):
    hold = {"state": "HOLD", "role": "DEV_SELECTION", "requests": [],
            "includes_reference_text": False, "includes_output_text": False,
            "training_authorized": False}
    if not coverage_complete or "zh_my_specialist" not in scores or "trilingual_candidate" not in scores:
        return {**hold, "reason": "INCOMPLETE_DIRECTION_COVERAGE_NO_DEV_FEEDBACK"}
    spec, cand = scores["zh_my_specialist"], scores["trilingual_candidate"]
    if spec.report["model_digest"] == cand.report["model_digest"]:
        return {**hold, "reason": "CANDIDATE_AND_SPECIALIST_MODEL_DIGEST_IDENTICAL"}
    try:
        pair = compare_pair(
            spec, cand,
            baseline_asset={"model_digest": spec.report["model_digest"]},
            candidate_asset={"model_digest": cand.report["model_digest"]})
        fb = feedback_requests(pair)
        out = {"state": "CANDIDATE_REQUESTS", "role": "DEV_SELECTION",
               "requests": fb["requests"], "source_comparison": fb["source_comparison"],
               "training_budget_matched": False,
               "note": "Aggregate DEV feedback only; requires new data admission and never auto-trains",
               "includes_reference_text": False, "includes_output_text": False,
               "training_authorized": False}
        if base_snapshot_digest is not None:
            out["next_candidate_version"] = next_candidate_version_request(
                pair, base_snapshot_digest=base_snapshot_digest, direction_contract=contract)
        return out
    except Exception as exc:
        return {**hold, "reason": "PAIR_NOT_COMPARABLE:" + type(exc).__name__}


def compare_six_directions(scores, *, contract, retention_scores=None,
                           budget_matched=False, training_balance=None,
                           training_resources=None, base_snapshot_digest=None,
                           synthetic_contract_only=True):
    """Three-arm six-direction comparison over explicit DirectionSetContract.

    ``scores`` maps ``base``/``zh_my_specialist``/``trilingual_candidate`` to
    DEV_SELECTION ``Scored`` records bound to ``contract``. ``base`` is M0
    generation-only (if a caller supplies training_balance evidence of base
    training updates that is flagged by the caller's audit). Missing arms or
    missing directions produce MISSING entries with ``regressed=None`` and null
    deltas (never fabricated zeros or False non-regression claims). Independent
    per-direction denominators come from each arm's own scored report.

    ``budget_matched`` defaults to False (unverified): development_gate.passed
    stays False unless an outer caller verified training budgets. Retention is
    computed separately under role=RETENTION and never merged into DEV quality.
    """
    require(isinstance(contract, DirectionSetContract),
            "explicit direction set contract (DirectionSetContract) required")
    require(type(budget_matched) is bool and type(synthetic_contract_only) is bool,
            "budget_matched and synthetic_contract_only must be bool")
    _validate_scores(scores, contract, "DEV_SELECTION", "scores")

    directions, pair_metrics, arm_raw, missing_by_arm = _build_direction_table(
        scores, contract, budget_matched=budget_matched)
    contract_dirs = list(contract.directions)
    pairs = {}
    for pk, ref_arm, cand_arm in PAIRS:
        pairs[pk] = _summarize_pair(pk, ref_arm, cand_arm, pair_metrics[pk], contract_dirs,
                                    budget_matched=budget_matched)
    primary = pairs[PRIMARY_PAIR]
    missing_directions = [d for d in contract_dirs if directions[d]["state"] == "MISSING"]
    incomparable_directions = [d for d in contract_dirs if directions[d]["state"] == "INCOMPARABLE"]
    coverage_complete = bool(not missing_directions and not incomparable_directions
                             and set(ARMS) <= set(scores))
    arms_present = [arm for arm in ARMS if arm in scores and scores[arm] is not None]

    if training_balance is None:
        tb = {"state": "NOT_ASSESSED", "reasons": ["TRAINING_BALANCE_AUDIT_NOT_PROVIDED"]}
        tb_state = "NOT_ASSESSED"
    else:
        require(isinstance(training_balance, dict), "training_balance must be a dict")
        tb_state = str(training_balance.get("state") or training_balance.get("balance_status") or "UNKNOWN")
        require(tb_state in _TRAIN_BALANCE_STATES or tb_state in ("NOT_ASSESSED", "UNKNOWN"),
                "unsupported training_balance state: " + tb_state)
        tb = dict(training_balance)

    status_flags = []
    if missing_directions or missing_by_arm["trilingual_candidate"] or tb_state == "MISSING_DIRECTION":
        status_flags.append("MISSING_DIRECTION")
    if incomparable_directions:
        status_flags.append("INCOMPARABLE_DIRECTIONS")
    if tb_state == "UNBALANCED":
        status_flags.append("UNBALANCED_TRAINING")
    elif tb_state == "NOT_ASSESSED":
        status_flags.append("ACTUAL_TRAINING_BALANCE_NOT_ASSESSED")
    elif tb_state in ("UNKNOWN_TOKENS", "UNKNOWN"):
        status_flags.append("TRAINING_TOKEN_ACCOUNTING_UNKNOWN")
    reg_vs_base = list(pairs["candidate_vs_base"]["regressed_directions"])
    if primary["regressed_directions"] or reg_vs_base:
        status_flags.append("DIRECTION_REGRESSION")
    cand_sem = {d: directions[d]["candidate_semantic_status"] for d in contract_dirs}
    if any(v == "DEGRADED" for v in cand_sem.values()):
        status_flags.append("SEMANTIC_DEGRADED")
    if any(v != "REVIEWED" for v in cand_sem.values()):
        status_flags.append("SEMANTIC_PENDING_REVIEW")
    if not budget_matched:
        status_flags.append("TRAINING_BUDGET_NOT_VERIFIED_MATCHED")
    if synthetic_contract_only:
        status_flags.append("SYNTHETIC_CONTRACT_ONLY_NOT_REAL_TRAINING")

    resources_summary = {}
    unmeasured = ["SECOND_X_QUALITY_TRANSFER", "INDEPENDENT_EVAL_SEALED"]
    for arm in ARMS:
        arm_entries = {d: _arm_dir_entry(scores, arm, d)[0] for d in contract_dirs}
        resources_summary[arm] = _resources_block(
            arm_entries, contract_dirs, training_resources, arm)
        if resources_summary[arm]["training_wall_seconds"] is None:
            if "TRAINING_WALL_SECONDS" not in unmeasured:
                unmeasured.append("TRAINING_WALL_SECONDS")
        if resources_summary[arm]["training_peak_vram_bytes"] is None:
            if "TRAINING_PEAK_VRAM_BYTES" not in unmeasured:
                unmeasured.append("TRAINING_PEAK_VRAM_BYTES")
        if resources_summary[arm]["eval_peak_vram_bytes_max_observed"] is None:
            if "EVALUATION_PEAK_VRAM_BYTES" not in unmeasured:
                unmeasured.append("EVALUATION_PEAK_VRAM_BYTES")
    if synthetic_contract_only or not budget_matched:
        unmeasured.append("REAL_GPU_TRAINING_RUNS")
    unmeasured = list(dict.fromkeys(unmeasured))

    retention = _retention_block(retention_scores, contract, scores)
    feedback = _dev_feedback(scores, contract, primary["coverage_complete"],
                             base_snapshot_digest=base_snapshot_digest)
    ns = next((scores[a].report["namespace"] for a in ARMS
               if a in scores and scores[a] is not None), None)

    body = {
        "schema": COMPARISON_SCHEMA, "scope": COMPARISON_SCOPE,
        "direction_contract_digest": contract.contract_digest,
        "contract_version": contract.version, "x_language": contract.x_language,
        "languages": list(contract.languages),
        "expected_directions": contract_dirs, "all_six_directions": list(contract.all_directions),
        "excluded_directions": list(contract.excluded_directions),
        "role": "DEV_SELECTION", "namespace": ns,
        "arm_roles_in_design": dict(ARM_ROLES_IN_DESIGN),
        "arms_present": arms_present,
        "arms_missing": [arm for arm in ARMS if arm not in arms_present],
        "arms": {
            arm: {"arm": arm, "present": arm in arms_present,
                  "role_in_design": ARM_ROLES_IN_DESIGN[arm],
                  "trained_expected": arm != "base",
                  "model_digest": scores[arm].report["model_digest"] if arm in arms_present else None,
                  "missing_reference_directions": missing_by_arm[arm],
                  "report_missing_directions": list(scores[arm].report.get("missing_directions") or [])
                  if arm in arms_present else list(contract_dirs)}
            for arm in ARMS
        },
        "directions": directions,
        "missing_directions": missing_directions,
        "incomparable_directions": incomparable_directions,
        "coverage_complete": coverage_complete,
        "direction_coverage_complete": coverage_complete,
        "evaluated_directions": [d for d in contract_dirs if directions[d]["state"] == "EVALUATED"],
        "quality_status": primary["quality_status"],
        "quality_basis": "trilingual_candidate_minus_zh_my_specialist_primary_pair",
        "evaluation_status": ("EVALUATED" if coverage_complete else
                              "PARTIAL" if primary["evaluated_count"] > 0 else "UNEVALUATED"),
        "regressed_directions": list(primary["regressed_directions"]),
        "regressed_directions_vs_base": reg_vs_base,
        "training_balance": tb, "training_balance_status": tb_state,
        "training_balance_basis": "ACTUAL_TRAINING_RECEIPT_BALANCE_ONLY_PLANNED_BALANCE_NOT_INFERRED",
        "budget_matched": bool(budget_matched), "training_budget_matched": bool(budget_matched),
        "status_flags": status_flags,
        "pairs": pairs,
        "primary_pair": PRIMARY_PAIR,
        "migration": _migration_block(directions, contract),
        "resources_summary": resources_summary,
        "retention": retention,
        "feedback": feedback,
        "unmeasured": unmeasured, "not_tested": list(unmeasured),
        "second_x": {"x_language": None, "status": "NOT_TESTED", "extrapolated": False,
                     "support_claim": "NONE",
                     "policy": "second X requires its own assets and separate measurement; never extrapolated"},
        "migration_limits": [
            "SCOPE_LIMITED_TO_EXPLICIT_DECLARED_X_AND_CONTRACT_DIRECTIONS",
            "NO_PIVOT_OR_REVERSE_SUBSTITUTION_FOR_MISSING_EDGES",
            "SECOND_X_NOT_EXTRAPOLATED_REQUIRES_SEPARATE_MEASUREMENT",
            "RETENTION_INDEPENDENT_EVAL_NEVER_FEED_DEV_TRAINING",
            "DECLARED_NOT_AUTHENTICATED_SCORES_UNLESS_SERVICE_RECEIPT_BOUND",
        ],
        "evidence_class": "SYNTHETIC_CONTRACT_ONLY" if synthetic_contract_only else "DECLARED_RECEIPTS_CONTRACT_ONLY",
        "synthetic_contract_only": bool(synthetic_contract_only),
        "real_training_evidence": False,
        "scientific_adoption": "NOT_DETERMINED", "adoption": "NOT_DETERMINED",
        "adoption_status": "NOT_DETERMINED",
        "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False,
        "includes_reference_text": False, "includes_output_text": False,
        "includes_row_data": False, "sealed_independent_eval_read": False,
        "authenticity": "DECLARED_NOT_AUTHENTICATED",
    }
    return {**body, "report_digest": digest(body)}


def verify_six_direction_comparison_integrity(report):
    """Recompute report_digest self-consistency check (used by service reload/tests)."""
    require(isinstance(report, dict) and report.get("scope") == COMPARISON_SCOPE,
            "six-direction comparison report required")
    d = report.get("report_digest")
    require(isinstance(d, str) and len(d) == 64 and
            d == digest({k: v for k, v in report.items() if k != "report_digest"}),
            "six-direction comparison report digest mismatch")
    return True
