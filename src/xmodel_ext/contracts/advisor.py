"""ST06 evidence-aware advisory layer and R4.5 T06B parameter advice; no execution grants."""
import hashlib

from .studio import plan_goal, resolve_template, describe_template
from .legacy import digest, require, canonical, loads
from . import experience as _exp
from .experience import (
    LIBRARY,
    LOCAL,
    Experience,
    PROVENANCE_LOCAL_RUN,
    PROVENANCE_SYNTHETIC_FIXTURE,
    positive_quality_assessment,
    normalize_advisor_conditions,
    match_structured_experience,
    validate_structured_experience,
    verify_structured_source,
    structured_experience_spec,
)

def advise_goal(domain,goals,*,inspection,backend,teacher="deepseek-flash",teacher_available=None,
                evaluation_gap=None,base_parameters=None,target_parameters=None,target_bytes=None,available_bytes=None):
    require(type(inspection) is dict and inspection.get("scope")=="HEADER_METADATA_ONLY"
            and inspection.get("inspection_digest")==digest({k:v for k,v in inspection.items() if k!="inspection_digest"}),"invalid inspector report")
    require(type(backend) is dict and backend.get("scope")=="BACKEND_METADATA_ONLY","backend inventory required")
    require(teacher_available is None or type(teacher_available) is bool,"invalid teacher observation")
    require(evaluation_gap is None or type(evaluation_gap) is dict,"invalid evaluation gap")
    if evaluation_gap is not None:
        require(set(evaluation_gap)<={"direction","kind","observed_count"} and
                evaluation_gap.get("direction") in {"zh-my","my-zh"} and
                evaluation_gap.get("kind") in {"COMPLETION_GAP","QUALITY_REGRESSION"} and
                type(evaluation_gap.get("observed_count")) is int and evaluation_gap["observed_count"]>0,"aggregate development gap required")
    p=plan_goal(domain,goals,teacher=teacher,base_parameters=base_parameters,target_parameters=target_parameters,
        target_bytes=target_bytes,available_bytes=available_bytes)
    p.pop("proposal_id")
    structure=inspection["structure"];arch=structure["model_type"]
    plain=inspection["state"]=="COMPLETE_METADATA" and inspection["quantized_or_non_float"] is False and not inspection["issues"]
    reasons=[]
    for step in p["steps"]:
        method=step["method"];reason=[]
        route=None
        if not plain:reason.append("MODEL_METADATA_NOT_COMPATIBLE")
        if method=="structured_prune":
            route={"qwen3":"native_dense_depth","qwen3_moe":"native_expert_prune"}.get(arch)
            if route is None:reason.append("NATIVE_ARCHITECTURE_UNSUPPORTED")
        elif method=="ptq":
            route="x86_dynamic_int8" if arch=="qwen3" and backend.get("cpu_engine") in {"x86","onednn"} else None
            if route is None:reason.append("NATIVE_QUANT_BACKEND_UNAVAILABLE")
        elif method=="lora_sft":
            route="native_peft_cpu"
            if not inspection.get("lora_target_candidates"):reason.append("NO_OBSERVED_LORA_TARGET")
        elif method=="response_kd":
            route="controlled_deepseek_transport" if teacher=="deepseek-flash" else "local_teacher"
            if teacher_available is not True:reason.append("TEACHER_AVAILABILITY_UNVERIFIED")
        else:route="directional_evaluation"
        if available_bytes is None:reason.append("RESOURCE_BUDGET_UNKNOWN")
        elif inspection.get("estimated_weight_bytes",{}).get("fp32",0)>available_bytes:reason.append("FP32_WEIGHTS_EXCEED_BUDGET")
        step.update(candidate_route=route,state="HOLD" if reason else "CANDIDATE_NATIVE_ROUTE",
                    reason="; ".join(reason) if reason else "Representative engineering witness only; selected assets and Recipe route not qualified")
        reasons.extend(reason)
    p["blockers"]=sorted(set(p["blockers"]+reasons))
    p["inspection_digest"]=inspection["inspection_digest"]
    p["backend_digest"]=digest(backend)
    p["evaluation_gap"]=evaluation_gap
    p["requires_user_confirmation"]=True
    return {**p,"proposal_id":digest(p)}


# ---------------------------------------------------------------------------
# R4.5 T06B evidence-bounded parameter suggestions (CPU contract, no execution).
#
# Contract summary for Studio service/UI (T05B):
#   1) advise_parameters(...) filters structured records by the five structured
#      conditions (model+version, directions, backend, data_distribution, budget),
#      THEN explains suggestions using direction & semantic outcomes.
#   2) Historical Experience text rows and EXTERNAL records only explain risk.
#      Numeric values come ONLY from structured comparable LOCAL positive records.
#      Synthetic records (provenance=SYNTHETIC_UNIT_FIXTURE) are ignored by default
#      and only admitted for explicitly labeled unit fixtures when
#      allow_synthetic_fixtures=True, which is flagged throughout the output.
#   3) Insufficient/conflicting evidence fails closed: state="UNKNOWN", no numeric
#      suggestions, existing preset overrides kept. Nothing auto-executes and no
#      training/run admission is granted (runnable/training_authorized stay False).
#   4) Applying an explicitly accepted suggestion calls T01 resolve_template to
#      create a NEW snapshot/plan with a different digest. Prior preflights never
#      carry over; preflight_request + verify_applied_preflight bind a fresh
#      preflight observation to the new snapshot without granting run authority.
# ---------------------------------------------------------------------------

ADVICE_SCOPE = "STUDIO_PARAMETER_ADVICE_T06B"
ADVICE_VERSION = "r45-advisor-t06b-v1"
APPLY_SCOPE = "STUDIO_PARAMETER_SUGGESTION_APPLY_T06B"
TEXT_RISK_POLICY = "HISTORICAL_AND_EXTERNAL_TEXT_RISK_ONLY_NEVER_NUMERIC_SOURCE"
_CONDITION_NAMES = ("model", "directions", "backend", "data_distribution", "budget")
_SAFETY_FLAGS = {
    "runnable": False,
    "training_authorized": False,
    "training_admission_granted": False,
    "run_authorized": False,
    "execution_authorized": False,
    "selected_model_qualified": False,
    "requires_user_confirmation": True,
    "requires_fresh_preflight": True,
}


def _jcopy(value):
    return loads(canonical(value).decode("utf-8"))


def _safety():
    return dict(_SAFETY_FLAGS)


def _unwrap_proposal(proposal):
    if proposal is None:
        return {"obj": None, "snap": None, "identity": None,
                "bytes": None, "sha256": None, "kind": None}
    if isinstance(proposal, (bytes, bytearray)):
        raw = bytes(proposal)
        try:
            obj = loads(raw.decode("utf-8"))
        except Exception as exc:
            require(False, f"proposal bytes are not valid UTF-8 JSON: {exc}")
        kind = "bytes"
    elif isinstance(proposal, dict):
        obj = _jcopy(proposal)
        raw = canonical(obj)
        kind = "dict"
    elif hasattr(proposal, "snapshot") and isinstance(proposal.snapshot, dict):
        obj = _jcopy(proposal.snapshot)
        raw = canonical(obj)
        kind = "resolved_template"
    else:
        require(False, "proposal must be a dict, JSON bytes or ResolvedTemplate")

    require(isinstance(obj, dict), "proposal JSON must be an object")
    require(obj.get("runnable") is not True and obj.get("training_authorized") is not True,
            "proposal with claimed runnable/training_authorized status is not accepted")
    if obj.get("proposal_id") is not None:
        require(isinstance(obj["proposal_id"], str) and len(obj["proposal_id"]) == 64
                and all(c in "0123456789abcdef" for c in obj["proposal_id"]),
                "proposal_id must be a 64-hex sha256 digest")
        expected_pid = digest({k: v for k, v in obj.items() if k != "proposal_id"})
        require(obj["proposal_id"] == expected_pid,
                "proposal_id does not match digest of proposal body (tampered proposal)")

    snap = None
    if isinstance(obj.get("snapshot"), dict) and "snapshot_digest" in obj["snapshot"]:
        snap = obj["snapshot"]
    elif "snapshot_digest" in obj and "template_id" in obj and "parameters" in obj:
        snap = obj
    identity = obj.get("proposal_id") or obj.get("snapshot_digest") or digest(obj)
    if not isinstance(identity, str):
        identity = digest(obj)
    return {
        "obj": obj, "snap": snap, "identity": identity, "bytes": raw,
        "sha256": hashlib.sha256(raw).hexdigest(), "input_kind": kind,
        "kind": "template_snapshot" if snap is not None else ("goal_proposal" if "proposal_id" in obj else "mapping"),
    }


def _proposal_live_bytes(proposal, input_kind):
    if input_kind == "bytes":
        return bytes(proposal)
    if input_kind == "resolved_template":
        return canonical(proposal.snapshot)
    return canonical(proposal)


def _dedupe_seq(items):
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _bump(level, minimum):
    order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    return level if order[level] >= order[minimum] else minimum


def _historical_rows(historical_records, method_id):
    if historical_records is None:
        rows = list(LIBRARY.values())
    else:
        require(not isinstance(historical_records, (str, bytes, dict)),
                "historical_records must be an iterable of Experience or library records")
        by_id = {}
        for item in historical_records:
            if isinstance(item, Experience):
                row = LIBRARY.get(item.identity)
            elif isinstance(item, dict) and isinstance(item.get("experience_id"), str):
                row = LIBRARY.get(item["experience_id"])
            else:
                row = None
            require(row is not None, "historical_records entries must be known Experience records")
            by_id[row.identity] = row
        rows = list(by_id.values())
    uniq = {r.identity: r for r in rows if method_id in r.methods}
    return [uniq[k] for k in sorted(uniq)]


def _historical_risk_note(r):
    is_df13 = ("R44-DF13" in r.witness_id) or ("DF13" in r.condition)
    return {
        "source_kind": "HISTORICAL_TEXT", "evidence_kind": "HISTORICAL_TEXT",
        "experience_id": r.identity, "canonical_witness_id": r.canonical_witness_id,
        "canonical_reference": r.canonical_reference, "witness_id": r.witness_id,
        "witness_commit": r.witness_commit, "witness_ref": r.witness_ref,
        "witness_url": r.witness_url, "origin": r.origin, "origin_repo": r.origin_repo,
        "outcome": r.outcome, "methods": list(r.methods), "condition": r.condition,
        "lesson": r.lesson, "source_commit": r.source_commit, "source_path": r.source_path,
        "source_sha256": r.source_sha256, "source_url": r.source_url,
        "role": "RISK_EXPLANATION_ONLY", "numeric_suggestion_allowed": False,
        "structured_condition_matched": False, "is_df13_negative": bool(is_df13 and r.outcome == "NEGATIVE"),
    }


def _historical_counterexample(r):
    n = _historical_risk_note(r)
    return {
        "kind": "HISTORICAL_TEXT_NEGATIVE", "evidence_kind": "HISTORICAL_TEXT",
        "experience_id": n["experience_id"], "canonical_witness_id": n["canonical_witness_id"],
        "witness_url": n["witness_url"], "source_url": n["source_url"],
        "source": {"experience_id": n["experience_id"], "canonical_witness_id": n["canonical_witness_id"],
                   "source_commit": n["source_commit"], "source_path": n["source_path"],
                   "source_sha256": n["source_sha256"], "source_url": n["source_url"],
                   "witness_commit": n["witness_commit"]},
        "origin": n["origin"], "outcome": n["outcome"], "condition": n["condition"],
        "lesson": n["lesson"], "is_df13_negative": n["is_df13_negative"],
        "numeric_suggestion_allowed": False,
        "context_match": "METHOD_ONLY_TEXT_CONDITIONS_UNVERIFIED",
    }


def _direction_metric_brief(m):
    return {k: m[k] for k in ("n", "complete", "delta_corpus_chrfpp", "delta_sentence_chrfpp",
                              "candidate_semantic_status") if k in m}


def _structured_counterexample(r, assessment, *, kind="STRUCTURED_LOCAL_NONPOSITIVE",
                               counterexample_reason=None, observed_parameter_value=None,
                               reasons=None):
    ev = r["evaluation"]
    item = {
        "kind": kind, "evidence_kind": "STRUCTURED", "record_digest": r["record_digest"],
        "origin": r["origin"], "provenance": r["provenance"],
        "outcome": assessment["effective_outcome"], "declared_outcome": r["outcome"],
        "seed": r["seed"], "parameters": _jcopy(r["parameters"]), "directions": list(r["directions"]),
        "direction_metrics": {d: _direction_metric_brief(ev["directions"][d]) for d in r["directions"]
                              if d in ev["directions"]},
        "reasons": list(assessment["reasons"] if reasons is None else reasons),
        "source": _jcopy(r["source"]), "numeric_suggestion_allowed": False,
        "context_match": "MATCHED_STRUCTURED_CONDITIONS",
    }
    if counterexample_reason is not None:
        item["counterexample_reason"] = counterexample_reason
    if observed_parameter_value is not None:
        item["observed_parameter_value"] = observed_parameter_value
    return item


def _direction_evidence(supporters, directions):
    out = {}
    for d in directions:
        metrics = [r["evaluation"]["directions"][d] for r in supporters if d in r["evaluation"]["directions"]]
        if not metrics:
            continue
        corpus = [m["delta_corpus_chrfpp"] for m in metrics]
        sent = [m["delta_sentence_chrfpp"] for m in metrics if m["delta_sentence_chrfpp"] is not None]
        sev = [m["severe_count_delta"] for m in metrics]
        out[d] = {
            "direction": d, "sample_count": len(metrics),
            "denominators": sorted({m["n"] for m in metrics}),
            "corpus_chrfpp_delta": {"min": min(corpus), "max": max(corpus),
                                    "mean": sum(corpus) / len(corpus), "values": list(corpus)},
            "sentence_chrfpp_delta": ({"min": min(sent), "max": max(sent),
                                       "mean": sum(sent) / len(sent), "values": list(sent)} if sent else None),
            "semantic_statuses": sorted({m["candidate_semantic_status"] for m in metrics}),
            "severe_count_delta": {"min": min(sev), "max": max(sev)},
        }
    return out


def advise_parameters(conditions=None, *, model=None, directions=None, backend=None,
                      data_distribution=None, budget=None, proposal=None, template_id=None,
                      base_overrides=None, overrides=None, version=None, model_ref=None,
                      data_refs=None, structured_records=None, historical_records=None,
                      trusted_receipts=None, allow_synthetic_fixtures=False):
    """Compute evidence-bounded editable parameter suggestions (never auto-applied).

    Required structured filter inputs (direct kwargs or one ``conditions`` dict):
      model={"model_id": str, "version": str, ...optional digests...},
      directions=["zh-my", ...], backend={"route": str, "dtype": str, ...},
      data_distribution={"dataset_id": str, "version": str, "role": "FIT",
                         "direction_counts": {dir: int}, "unique_rows": int, ...},
      budget={"max_steps": int, ...optional token_budget/tolerances...}.
    Matching rules (after canonical normalization): model model_id/version exact
    (plus query-specified digests), directions exact set, backend/data_distribution/
    budget match on all query-normalized fields. Seed and parameters are NOT filter
    inputs: they are compared after filtering to detect cross-seed conflicts.

    Authenticity boundary (fail closed):
      - provenance=LOCAL_RUN records yield numeric support ONLY when verified via
        verify_structured_source(record, trusted_receipts=...) against unique,
        digest-sealed trusted receipts bound by exact run_id and canonical
        record_digest. Raw unverified LOCAL_RUN dicts are risk-only context and
        excluded from both positive support and failure/conflict pools.
      - provenance=SYNTHETIC_UNIT_FIXTURE records are ignored unless the caller
        explicitly passes allow_synthetic_fixtures=True (unit fixtures only), and
        outputs are prominently marked as synthetic-only, never real recommendations.

    Only editable T01 parameters (rank, learning_rate, max_steps for
    teacher-assisted-lora) are ever suggested. Positive eligibility also requires
    explicit non-null retention_regressed=False and explicit disputed_count_delta<=0
    in every direction (unknown fails closed). Historical Experience text rows and
    EXTERNAL records only explain risk/counterexamples. No-match, unverified-only,
    external-only, failures-only and cross-seed conflicts return state="UNKNOWN"
    with existing preset kept.
    """
    require(type(allow_synthetic_fixtures) is bool, "allow_synthetic_fixtures must be a bool")
    vals = {"model": model, "directions": directions, "backend": backend,
            "data_distribution": data_distribution, "budget": budget}
    if conditions is not None:
        require(isinstance(conditions, dict), "conditions must be an object")
        bad_keys = sorted(str(k) for k in set(conditions) - set(_CONDITION_NAMES))
        require(not bad_keys, f"unknown advisor condition fields: {', '.join(bad_keys)}")
        for k in _CONDITION_NAMES:
            cv = conditions.get(k)
            if vals[k] is None:
                vals[k] = cv
            elif cv is not None:
                require(vals[k] == cv, f"conflicting {k} between conditions dict and keyword argument")
    missing = [k for k in _CONDITION_NAMES if vals[k] is None]
    require(not missing, "missing required structured conditions: " + ", ".join(missing))
    q = normalize_advisor_conditions(**vals)
    conditions_digest = digest(q)

    # Baseline / current preset resolution through T01 resolve_template.
    pinfo = _unwrap_proposal(proposal)
    pobj, snap = pinfo["obj"], pinfo["snap"]
    raw_tid = template_id or (snap.get("template_id") if snap else None) or "teacher-assisted-lora"
    desc = describe_template(raw_tid)
    tid = desc["template_id"]
    method_id = desc["method_id"]
    editable = list(desc["editable_parameters"])

    resolve_ver = version if version is not None else (snap.get("source_template_version") if snap else None)
    rb = (snap.get("resource_bindings") or {}) if snap else {}
    mref = model_ref if model_ref is not None else rb.get("model_ref")
    dref = data_refs if data_refs is not None else rb.get("data_refs")

    for label, mapping in (("base_overrides", base_overrides), ("overrides", overrides)):
        require(mapping is None or type(mapping) is dict, f"{label} must be a dict or None")
    prop_ov = dict(snap.get("overrides") or {}) if snap else {}
    prop_base_ov = dict(snap.get("base_overrides") or {}) if snap else {}
    current_base = {**prop_base_ov, **prop_ov, **(base_overrides or {}), **(overrides or {})}
    preset_res = resolve_template(tid, {}, version=resolve_ver, model_ref=mref, data_refs=dref)
    current_res = resolve_template(tid, current_base, version=resolve_ver, model_ref=mref, data_refs=dref)
    preset_values = {p: preset_res.parameters[p] for p in editable}
    current_values = {p: current_res.parameters[p] for p in editable}
    preset_overrides = _jcopy(current_res.overrides)

    baseline = {
        "template_id": tid, "version": current_res.snapshot["version"],
        "overrides": preset_overrides, "base_overrides": {},
        "parameters": _jcopy(current_res.parameters),
        "snapshot_digest": current_res.snapshot["snapshot_digest"],
        "recipe_digest": current_res.recipe.identity,
        "proposal_snapshot_digest": (snap.get("snapshot_digest") if snap else None),
    }

    # Historical text context (risk only; never numeric).
    hist_rows = _historical_rows(historical_records, method_id)
    risk_notes = [_historical_risk_note(r) for r in hist_rows]
    historical_ce = [_historical_counterexample(r) for r in hist_rows if r.outcome in ("NEGATIVE", "BLOCKED")]

    # Structured evidence validation, dedupe and step-1 condition filtering.
    require(not isinstance(structured_records, (str, bytes, dict)), "structured_records must be an iterable of records")
    raw_list = [] if structured_records is None else list(structured_records)
    by_id = {}
    for item in raw_list:
        row = validate_structured_experience(item)
        by_id[row.record_digest] = row
    input_count = len(raw_list)
    ordered_rows = [by_id[k] for k in sorted(by_id)]

    matched_raw, condition_excluded = [], []
    for row in ordered_rows:
        m = match_structured_experience(
            row, model=q["model"], directions=q["directions"], backend=q["backend"],
            data_distribution=q["data_distribution"], budget=q["budget"],
            method=method_id, template_id=tid,
        )
        if m["matched"]:
            matched_raw.append(row.to_dict())
        else:
            rd = row.data
            condition_excluded.append({
                "record_digest": row.record_digest, "reasons": m["reasons"], "details": m["details"],
                "origin": rd["origin"], "provenance": rd["provenance"], "outcome": rd["outcome"],
            })

    synthetic_excluded = []
    M = []
    for r in matched_raw:
        if r["provenance"] == PROVENANCE_SYNTHETIC_FIXTURE and not allow_synthetic_fixtures:
            synthetic_excluded.append({
                "record_digest": r["record_digest"], "origin": r["origin"],
                "provenance": r["provenance"], "outcome": r["outcome"],
                "reasons": ["SYNTHETIC_FIXTURE_NOT_ALLOWED"],
            })
        else:
            M.append(r)

    assessments_map = {r["record_digest"]: positive_quality_assessment(r) for r in M}
    source_verifications = {}
    eligible_local = []
    unverified_local = []
    for r in M:
        if r["origin"] != LOCAL:
            continue
        if r["provenance"] == PROVENANCE_LOCAL_RUN:
            sv = verify_structured_source(r, trusted_receipts=trusted_receipts)
            source_verifications[r["record_digest"]] = sv
            if sv["verified"]:
                eligible_local.append(r)
            else:
                unverified_local.append(r)
        else:
            # Reaches here only for explicitly allowed SYNTHETIC_UNIT_FIXTURE records.
            eligible_local.append(r)

    P_all = [r for r in eligible_local if assessments_map[r["record_digest"]]["positive"]]
    N_local = [r for r in eligible_local if not assessments_map[r["record_digest"]]["positive"]]
    E_matched = [r for r in M if r["origin"] != LOCAL]

    # External matched records: risk context / external counterexamples only.
    external_negative_ce = []
    for r in E_matched:
        if r["outcome"] == "POSITIVE" and r["execution"]["training_completed"] and r["execution"]["reload_ok"]:
            note = r.get("notes") or (
                "External structured record matched structured conditions and reported positive outcome, "
                "but origin is EXTERNAL; it explains context only and cannot supply numeric parameter values.")
            risk_notes.append({
                "source_kind": "STRUCTURED_EXTERNAL", "evidence_kind": "STRUCTURED_EXTERNAL",
                "record_digest": r["record_digest"], "origin": "EXTERNAL",
                "outcome": r["outcome"], "lesson": note,
                "condition": f"{r['method']} external structured evidence (run_id={r['source'].get('run_id')})",
                "source": _jcopy(r["source"]), "role": "RISK_CONTEXT_ONLY",
                "numeric_suggestion_allowed": False, "structured_condition_matched": True,
                "is_df13_negative": False,
            })
        else:
            item = _structured_counterexample(
                r, assessments_map[r["record_digest"]], kind="STRUCTURED_EXTERNAL_RISK",
                reasons=["EXTERNAL_EVIDENCE_RISK_ONLY"] + assessments_map[r["record_digest"]]["reasons"],
            )
            item["evidence_kind"] = "STRUCTURED_EXTERNAL"
            external_negative_ce.append(item)

    # Unverified raw LOCAL_RUN dicts: risk-only context, never support or failure evidence.
    unverified_excluded = []
    for r in unverified_local:
        sv = source_verifications[r["record_digest"]]
        unverified_excluded.append({
            "record_digest": r["record_digest"], "origin": r["origin"],
            "provenance": r["provenance"], "outcome": r["outcome"],
            "reasons": ["UNVERIFIED_LOCAL_SOURCE"] + list(sv["reasons"]),
            "verification_reasons": list(sv["reasons"]),
        })
        risk_notes.append({
            "source_kind": "UNVERIFIED_STRUCTURED_RECORD",
            "evidence_kind": "UNVERIFIED_STRUCTURED",
            "record_digest": r["record_digest"], "origin": r["origin"],
            "outcome": r["outcome"], "role": "UNVERIFIED_RISK_CONTEXT_ONLY",
            "lesson": ("Unverified LOCAL_RUN structured record did not match a trusted digest-sealed "
                       "receipt; excluded from numeric support and from verified failure/conflict pools."),
            "condition": "unverified provenance (verification codes: " + ", ".join(sv["reasons"]) + ")",
            "reasons": list(sv["reasons"]), "source": _jcopy(r["source"]),
            "numeric_suggestion_allowed": False, "verified_source": False,
            "structured_condition_matched": True, "is_df13_negative": False,
        })

    # Cross-seed / same-config outcome conflicts on the same structured conditions.
    global_codes = []
    conflict_details = []
    cross_pairs = []
    same_config_pairs = []
    for pr in P_all:
        for nr in N_local:
            if pr["seed"] != nr["seed"]:
                cross_pairs.append((pr, nr))
            if pr["parameters"] == nr["parameters"]:
                same_config_pairs.append((pr, nr))
    if cross_pairs:
        global_codes.append("SAME_CONDITION_DIFFERENT_SEED_CONFLICT")
        for pr, nr in cross_pairs[:20]:
            conflict_details.append({
                "type": "DIFFERENT_SEED_OUTCOME_CONFLICT",
                "positive_record_digest": pr["record_digest"], "positive_seed": pr["seed"],
                "nonpositive_record_digest": nr["record_digest"], "nonpositive_seed": nr["seed"],
                "positive_parameters": _jcopy(pr["parameters"]),
                "nonpositive_parameters": _jcopy(nr["parameters"]),
            })
    if same_config_pairs:
        global_codes.append("SAME_CONDITION_OUTCOME_CONFLICT")
        for pr, nr in same_config_pairs[:20]:
            conflict_details.append({
                "type": "SAME_CONFIG_OUTCOME_CONFLICT",
                "positive_record_digest": pr["record_digest"], "positive_seed": pr["seed"],
                "nonpositive_record_digest": nr["record_digest"], "nonpositive_seed": nr["seed"],
                "parameters": _jcopy(pr["parameters"]),
            })
    global_blocked = bool(global_codes)

    base_local_ce = [_structured_counterexample(r, assessments_map[r["record_digest"]]) for r in N_local]
    report_counterexamples = (
        list(base_local_ce) + external_negative_ce
        + sorted(historical_ce, key=lambda x: x["experience_id"])
    )
    report_counterexamples.sort(key=lambda x: (x.get("evidence_kind", ""),
                                               x.get("record_digest") or x.get("experience_id") or ""))

    assessments = {}
    for p in editable:
        current_v, preset_v = current_values[p], preset_values[p]
        ce = list(base_local_ce) + list(external_negative_ce) + list(historical_ce)
        ce.sort(key=lambda x: (x.get("evidence_kind", ""),
                               x.get("record_digest") or x.get("experience_id") or "",
                               str(x.get("observed_parameter_value", ""))))
        row = {
            "field": p, "parameter": p, "suggestion_id": None, "state": "UNKNOWN",
            "current_value": current_v, "preset_value": preset_v,
            "suggested_value": None, "value": current_v, "changes_current": False,
            "sample_count": 0, "record_count": 0, "seed_count": 0, "seeds": [],
            "distinct_run_count": 0, "sources": [], "source": None,
            "counterexamples": ce, "counterexample_count": len(ce),
            "direction_evidence": {}, "explanation": "",
            "reason_codes": [], "reasons": [],
            "uncertainty": {"level": "UNKNOWN", "reasons": [], "reason_codes": []},
            "editable": True, "runnable": False, "training_authorized": False,
        }

        if global_blocked:
            codes = list(global_codes) + ["PRESET_RETAINED_UNKNOWN"]
            row["reason_codes"] = row["reasons"] = codes
            row["explanation"] = ("Conflicting outcomes across seeds/identical configurations at the same "
                                  "structured conditions; existing preset retained and parameter marked UNKNOWN.")
            row["uncertainty"] = {"level": "UNKNOWN", "reasons": codes, "reason_codes": codes}
            assessments[p] = row
            continue

        pool = [r for r in P_all if p in r["parameters"]]
        if not P_all:
            codes = []
            if not matched_raw:
                codes.append("NO_MATCHING_STRUCTURED_RECORDS")
            elif not M:
                codes.append("SYNTHETIC_FIXTURES_EXCLUDED")
            if E_matched and not N_local:
                codes.append("EXTERNAL_EVIDENCE_ONLY")
            if N_local:
                codes.append("FAILURES_ONLY")
            if synthetic_excluded and "SYNTHETIC_FIXTURES_EXCLUDED" not in codes:
                codes.append("SYNTHETIC_FIXTURES_EXCLUDED")
            if unverified_local:
                codes.append("UNVERIFIED_LOCAL_SOURCE_EXCLUDED")
            codes.append("NO_COMPARABLE_LOCAL_POSITIVE")
            codes.append("PRESET_RETAINED_UNKNOWN")
            row["reason_codes"] = row["reasons"] = codes
            row["explanation"] = ("No comparable local positive structured evidence supports a numeric value; "
                                  "existing preset retained and UNKNOWN reported.")
            row["uncertainty"] = {"level": "UNKNOWN", "reasons": codes, "reason_codes": codes}
            assessments[p] = row
            continue

        if not pool:
            codes = ["PARAMETER_NOT_OBSERVED_IN_POSITIVE_EVIDENCE", "PRESET_RETAINED_UNKNOWN"]
            row["reason_codes"] = row["reasons"] = codes
            row["explanation"] = f"Matched local positive records did not record {p}; preset value kept."
            row["uncertainty"] = {"level": "UNKNOWN", "reasons": codes, "reason_codes": codes}
            assessments[p] = row
            continue

        values = sorted({r["parameters"][p] for r in pool})
        if len(values) > 1:
            seeds_pool = {r["seed"] for r in pool}
            disagree_code = "SEED_PARAMETER_DISAGREEMENT" if len(seeds_pool) > 1 else "PARAMETER_VALUE_DISAGREEMENT"
            codes = [disagree_code, "PRESET_RETAINED_UNKNOWN"]
            disagree_ce = [
                _structured_counterexample(
                    r, assessments_map[r["record_digest"]], kind="STRUCTURED_LOCAL_DISAGREEMENT",
                    counterexample_reason="DISAGREES_WITH_OTHER_RECORDS",
                    observed_parameter_value=r["parameters"][p],
                    reasons=[disagree_code],
                )
                for r in pool
            ]
            all_ce = disagree_ce + list(ce)
            row["counterexamples"] = all_ce
            row["counterexample_count"] = len(all_ce)
            row["reason_codes"] = row["reasons"] = codes
            row["explanation"] = (f"Matched positive records disagree on {p} values {values}; "
                                  "preset value kept and UNKNOWN reported.")
            row["uncertainty"] = {"level": "UNKNOWN", "reasons": codes, "reason_codes": codes}
            assessments[p] = row
            continue

        v = values[0]
        supporters = pool  # already sorted by record_digest and all sharing value v
        sources = []
        for r in supporters:
            dm = r["evaluation"]["directions"]
            sv = source_verifications.get(r["record_digest"])
            verified_flag = bool(sv and sv["verified"])
            sources.append({
                "record_digest": r["record_digest"], "origin": r["origin"],
                "provenance": r["provenance"], "run_id": r["source"].get("run_id"),
                "seed": r["seed"], "method": r["method"], "parameter": p, "value": v,
                "parameters": _jcopy(r["parameters"]), "source": _jcopy(r["source"]),
                "verified_source": verified_flag,
                "verified_receipt_digest": sv["receipt_digest"] if verified_flag else None,
                "direction_results": {d: _direction_metric_brief(dm[d]) for d in q["directions"] if d in dm},
            })
        sample_count = len(supporters)
        seeds = sorted({r["seed"] for r in supporters})
        run_id_values = [r["source"].get("run_id") for r in supporters]
        missing_run_ids = sum(1 for x in run_id_values if x is None)
        present_run_ids = {x for x in run_id_values if x is not None}
        distinct_runs = len(present_run_ids)  # missing run_id is never counted as a distinct run
        synthetic_support = any(r["provenance"] == PROVENANCE_SYNTHETIC_FIXTURE for r in supporters)
        de = _direction_evidence(supporters, q["directions"])

        ureasons = []
        level = "LOW"
        if sample_count < 2:
            level = _bump(level, "MEDIUM")
            ureasons.append("SMALL_SAMPLE_SIZE")
        if len(seeds) < 2:
            level = _bump(level, "MEDIUM")
            ureasons.append("SINGLE_SEED_SUPPORT")
        if synthetic_support:
            level = _bump(level, "MEDIUM")
            ureasons.append("SYNTHETIC_UNIT_FIXTURE_EVIDENCE_NOT_REAL_MODEL_DATA")
        if N_local:
            level = _bump(level, "HIGH")
            ureasons.append("NONPOSITIVE_LOCAL_COUNTEREXAMPLES_AT_SAME_CONDITIONS")
        if distinct_runs < sample_count:
            level = _bump(level, "MEDIUM")
            if missing_run_ids:
                ureasons.append("RUN_ID_MISSING_RUN_INDEPENDENCE_UNKNOWN")
            if distinct_runs < sample_count - missing_run_ids:
                ureasons.append("MULTIPLE_RECORDS_SHARE_RUN_ID")
        if any((m.get("corpus_delta_interval") or {}).get("low", 1.0) <= 0
               for r in supporters for m in r["evaluation"]["directions"].values()):
            level = _bump(level, "MEDIUM")
            ureasons.append("DELTA_INTERVAL_CROSSES_ZERO")
        if any(len(de[d]["denominators"]) > 1 for d in de):
            level = _bump(level, "MEDIUM")
            ureasons.append("EVALUATION_DENOMINATOR_VARIATION")
        if len({canonical(r["parameters"]).decode("utf-8") for r in supporters}) > 1:
            level = _bump(level, "MEDIUM")
            ureasons.append("OTHER_PARAMETERS_VARIED_ACROSS_SUPPORTERS")
        ureasons.append("HISTORICAL_AND_TEXT_RISK_IS_CONTEXT_ONLY")

        explanation = (
            f"{p}={v} is supported by {sample_count} comparable local positive record(s) across "
            f"{len(seeds)} seed(s) matching exact model/version, task directions, backend, FIT data "
            f"distribution and budget. All requested directions ({', '.join(q['directions'])}) show positive "
            f"corpus and sentence chrF++ deltas with REVIEWED semantic status and complete denominators."
        )
        if synthetic_support:
            explanation += " Evidence provenance is SYNTHETIC UNIT FIXTURE (unit-test fixture, not real model measurements)."

        row.update({
            "state": "SUGGESTED", "suggested_value": v, "value": v,
            "changes_current": (v != current_v),
            "sample_count": sample_count, "record_count": sample_count,
            "seed_count": len(seeds), "seeds": seeds, "distinct_run_count": distinct_runs,
            "sources": sources,
            "source": {
                "origin": "LOCAL", "evidence_kind": "STRUCTURED_LOCAL_POSITIVE",
                "evidence_role": "NUMERIC_SUPPORT", "method": method_id, "template_id": tid,
                "provenances": sorted({r["provenance"] for r in supporters}),
                "synthetic_fixture": synthetic_support,
                "verified_local_receipt_count": sum(1 for s in sources if s["verified_source"]),
                "record_digests": [s["record_digest"] for s in sources],
                "run_ids": sorted({s["run_id"] for s in sources if s["run_id"] is not None}),
                "seeds": seeds,
            },
            "direction_evidence": de, "explanation": explanation,
            "reason_codes": ["COMPARABLE_LOCAL_POSITIVE_SUPPORT"], "reasons": ["COMPARABLE_LOCAL_POSITIVE_SUPPORT"],
            "uncertainty": {
                "level": level, "reasons": ureasons, "reason_codes": list(ureasons),
                "sample_count": sample_count, "seed_count": len(seeds),
            },
        })
        assessments[p] = row

    suggestions = []
    for p in editable:
        a = assessments[p]
        if a["state"] == "SUGGESTED" and a["changes_current"]:
            item = {
                "suggestion_id": None,
                "field": p, "parameter": p,
                "value": a["value"], "suggested_value": a["value"],
                "current_value": a["current_value"], "preset_value": a["preset_value"],
                "overrides": {p: a["value"]}, "changes_current": True, "state": "SUGGESTED",
                "method": method_id, "template_id": tid, "directions": list(q["directions"]),
                "conditions_digest": conditions_digest,
                "source": _jcopy(a["source"]), "sources": _jcopy(a["sources"]),
                "sample_count": a["sample_count"], "record_count": a["record_count"],
                "seed_count": a["seed_count"], "seeds": list(a["seeds"]),
                "distinct_run_count": a["distinct_run_count"],
                "counterexamples": _jcopy(a["counterexamples"]),
                "counterexample_count": a["counterexample_count"],
                "direction_evidence": _jcopy(a["direction_evidence"]),
                "explanation": a["explanation"], "reason_codes": list(a["reason_codes"]),
                "uncertainty": _jcopy(a["uncertainty"]),
                "editable": True, "auto_apply": False, "auto_execute": False,
                "runnable": False, "training_authorized": False, "training_admission_granted": False,
                "requires_user_confirmation": True, "requires_fresh_preflight": True,
            }
            item["suggestion_id"] = digest({
                "scope": ADVICE_SCOPE, "advice_version": ADVICE_VERSION,
                "field": p, "value": item["value"], "template_id": tid,
                "conditions_digest": conditions_digest,
                "baseline_parameters_digest": digest(current_res.parameters),
                "supporting_record_digests": item["source"]["record_digests"],
            })
            a["suggestion_id"] = item["suggestion_id"]
            suggestions.append(item)

    state = "SUGGESTED" if suggestions else "UNKNOWN"
    if suggestions:
        report_codes = ["COMPARABLE_LOCAL_POSITIVE_PRESENT"]
        synthetic_used = any(s["source"]["synthetic_fixture"] for s in suggestions)
        if synthetic_used:
            report_codes.append("SYNTHETIC_FIXTURE_EVIDENCE")
        if any(assessments[p]["state"] == "UNKNOWN" for p in editable):
            report_codes.append("SOME_PARAMETERS_UNKNOWN_PRESET_RETAINED")
        ulevel = "LOW"
        ureasons = []
        for s in suggestions:
            lv = s["uncertainty"]["level"]
            if {"LOW": 0, "MEDIUM": 1, "HIGH": 2}[lv] > {"LOW": 0, "MEDIUM": 1, "HIGH": 2}[ulevel]:
                ulevel = lv
            ureasons.extend(s["uncertainty"]["reasons"])
        ureasons = _dedupe_seq(ureasons)
        report_uncertainty = {"level": ulevel, "reasons": ureasons, "reason_codes": list(ureasons)}
    else:
        synthetic_used = False
        report_codes = _dedupe_seq(
            (global_codes if global_blocked else [])
            + [c for p in editable for c in assessments[p]["reason_codes"] if c != "PRESET_RETAINED_UNKNOWN"]
            + ["PRESET_RETAINED_UNKNOWN"]
        )
        report_uncertainty = {"level": "UNKNOWN", "reasons": list(report_codes), "reason_codes": list(report_codes)}

    all_sources_map = {}
    for s in suggestions:
        for src in s["sources"]:
            all_sources_map[src["record_digest"]] = src
    all_sources = [all_sources_map[k] for k in sorted(all_sources_map)]

    if synthetic_used:
        notice = ("SYNTHETIC UNIT FIXTURE EVIDENCE ONLY: numeric suggestions were computed from explicitly "
                  "labeled unit-test fixtures, NOT real model training measurements or real model recommendations. "
                  "Do not treat fixture values as validated hyperparameters; nothing is executed automatically.")
    elif suggestions:
        notice = ("Editable suggestions derived from matching structured local positive evidence. Review sources, "
                  "sample counts, counterexamples and uncertainty; applying a selection creates a new T01 template "
                  "snapshot and requires fresh preflight plus explicit user confirmation. No run authority is granted.")
    else:
        notice = ("Insufficient or conflicting comparable local positive evidence: existing preset retained and "
                  "unsupported parameters reported as UNKNOWN. Historical/external text explains risk only. "
                  "Nothing is auto-executed and no training admission is granted.")

    body = {
        "scope": ADVICE_SCOPE, "advice_version": ADVICE_VERSION,
        "template_id": tid, "template_version": baseline["version"], "method_id": method_id,
        "editable_parameters": list(editable),
        "conditions": _jcopy(q), "conditions_digest": conditions_digest,
        "proposal_digest": pinfo["identity"], "proposal_kind": pinfo["kind"],
        "state": state, "status": state, "reason_codes": report_codes,
        "suggestions": suggestions, "parameter_assessments": assessments,
        "unknown_parameters": [p for p in editable if assessments[p]["state"] == "UNKNOWN"],
        "baseline": baseline,
        "preset_overrides": _jcopy(preset_overrides),
        "effective_overrides": _jcopy(preset_overrides),
        "current_overrides": _jcopy(preset_overrides),
        "keep_preset": not suggestions,
        "auto_apply": False, "auto_execute": False, "auto_executed": False,
        "proposal_mutated": False, "original_proposal_preserved": True,
        "filter_summary": {
            "input_count": input_count, "unique_record_count": len(by_id),
            "duplicate_input_count": input_count - len(by_id),
            "matched_count": len(matched_raw), "eligible_matched_count": len(M),
            "matched_local_positive_count": len(P_all),
            "matched_local_nonpositive_count": len(N_local),
            "matched_external_count": len(E_matched),
            "excluded_count": len(condition_excluded), "excluded": condition_excluded,
            "synthetic_excluded_count": len(synthetic_excluded), "synthetic_excluded": synthetic_excluded,
            "ignored_synthetic_fixture_count": len(synthetic_excluded),
            "unverified_excluded_count": len(unverified_excluded), "unverified_excluded": unverified_excluded,
            "verified_local_receipt_record_count": sum(1 for r in P_all + N_local
                                                     if r["provenance"] == PROVENANCE_LOCAL_RUN),
        },
        "matched_local_positive_count": len(P_all),
        "sample_count": len(P_all),
        "sources": all_sources,
        "counterexamples": report_counterexamples,
        "risk_notes": risk_notes,
        "historical_text_policy": TEXT_RISK_POLICY,
        "numeric_source_authenticity_policy": (
            "LOCAL_RUN numeric support requires verify_structured_source against trusted_receipts; "
            "unverified LOCAL_RUN records are risk-only; synthetic fixtures require explicit "
            "allow_synthetic_fixtures=True and are labeled synthetic-only"
        ),
        "conflicts": {"blocked": global_blocked, "codes": list(global_codes),
                      "pair_count": len(cross_pairs), "details": conflict_details},
        "uncertainty": report_uncertainty,
        "synthetic_fixture_evidence": synthetic_used,
        "real_evidence_backed": bool(suggestions) and not synthetic_used,
        "recommendation_notice": notice,
        "adoption": "NOT_DETERMINED",
        "next_step": "USER_REVIEW_SUGGESTIONS_THEN_T01_RESOLVE_THEN_FRESH_PREFLIGHT",
        "preflight_required": True,
        **_safety(),
    }
    report = {**body, "advice_digest": digest(body)}
    return _jcopy(report)


def _select_suggestions(advice, suggestion_ids, suggestions):
    available = {}
    for s in advice.get("suggestions", []):
        if isinstance(s, dict) and isinstance(s.get("suggestion_id"), str):
            available[s["suggestion_id"]] = s
    selected_map = {}
    if suggestion_ids is not None:
        require(isinstance(suggestion_ids, (list, tuple)), "suggestion_ids must be a list of strings")
        for sid in suggestion_ids:
            require(isinstance(sid, str) and sid in available, "unknown suggestion_id for this advice report")
            selected_map[sid] = available[sid]
    if suggestions is not None:
        require(isinstance(suggestions, (list, tuple)), "suggestions must be a list of advisor suggestion dicts")
        for item in suggestions:
            require(isinstance(item, dict) and item.get("suggestion_id") in available,
                    "suggestion object is not part of this advice report")
            canonical_obj = available[item["suggestion_id"]]
            require(canonical(item) == canonical(canonical_obj),
                    "suggestion object differs from advisor-issued suggestion (tampered value/source)")
            selected_map[item["suggestion_id"]] = canonical_obj
    require(bool(selected_map), "explicit non-empty suggestion selection is required; never auto-applied")
    return [selected_map[k] for k in sorted(selected_map)]


def apply_parameter_suggestions(proposal, advice, *, suggestion_ids=None, suggestions=None,
                                accepted=False, extra_overrides=None, overrides=None,
                                version=None, model_ref=None, data_refs=None,
                                project_id=None, prior_preflight=None):
    """Apply explicitly accepted suggestions via T01 resolve_template into a NEW snapshot.

    Requires accepted=True (strict bool), an intact advisor report bound to this
    proposal's current parameters, and non-empty explicit suggestion selection.
    Never mutates or rewrites the original proposal, never carries over prior
    preflight authority, never executes training and never grants run admission.
    """
    require(accepted is True, "explicit user acceptance (accepted=True) is required; suggestions never auto-apply")
    require(isinstance(advice, dict) and advice.get("scope") == ADVICE_SCOPE, "invalid T06B advisor report")
    adv_body = {k: v for k, v in advice.items() if k != "advice_digest"}
    require(digest(adv_body) == advice.get("advice_digest"), "advice_digest mismatch (tampered advisor report)")

    pinfo = _unwrap_proposal(proposal)
    snap = pinfo["snap"]
    tid = advice["template_id"]
    desc = describe_template(tid)
    editable = list(desc["editable_parameters"])
    editable_set = set(editable)

    if advice.get("proposal_digest") is not None:
        require(advice["proposal_digest"] == pinfo["identity"], "advice is bound to a different proposal")
    if snap is not None and snap.get("template_id") is not None:
        require(describe_template(snap["template_id"])["template_id"] == tid,
                "proposal template_id does not match advice template_id")

    if snap is not None:
        advice_params = (advice.get("baseline") or {}).get("parameters")
        if isinstance(snap.get("parameters"), dict) and isinstance(advice_params, dict):
            require(snap["parameters"] == advice_params,
                    "proposal parameters changed since advice was generated; re-run advice before applying")

    selected = _select_suggestions(advice, suggestion_ids, suggestions)
    order_index = {p: i for i, p in enumerate(editable)}
    selected.sort(key=lambda s: (order_index.get(s.get("field"), 999), str(s.get("field"))))

    applied_overrides = {}
    for s in selected:
        require(s.get("state") == "SUGGESTED", "only SUGGESTED suggestions may be applied")
        f = s.get("field")
        require(isinstance(f, str) and f in editable_set,
                f"field {f!r} is not an editable T01 template parameter")
        require(s.get("overrides") == {f: s.get("value")},
                "suggestion overrides must be exactly {field: value}")
        require(isinstance(s.get("sources"), list) and bool(s["sources"])
                and type(s.get("sample_count")) is int and s["sample_count"] >= 1,
                "suggestion lacks traceable evidence sources/sample_count")
        require(isinstance(s.get("source"), dict) and s["source"].get("origin") == LOCAL,
                "suggestion numeric source must be LOCAL evidence")
        if s["source"].get("synthetic_fixture") is not True:
            require(all(src.get("verified_source") is True and src.get("verified_receipt_digest")
                        for src in s["sources"]),
                    "non-synthetic LOCAL suggestion sources must be verified against trusted receipts")
        if f in applied_overrides:
            require(applied_overrides[f] == s["value"], "conflicting selected suggestions for the same field")
        applied_overrides[f] = s["value"]

    for label, m in (("overrides", overrides), ("extra_overrides", extra_overrides)):
        require(m is None or type(m) is dict, f"{label} must be a dict or None")
    if overrides is not None and extra_overrides is not None:
        require(overrides == extra_overrides, "pass either overrides or extra_overrides, not conflicting values")
    extra = dict(extra_overrides if extra_overrides is not None else (overrides or {}))

    if snap is not None:
        base_merged = {**dict(snap.get("base_overrides") or {}), **dict(snap.get("overrides") or {})}
    else:
        base_merged = dict((advice.get("baseline") or {}).get("overrides") or {})
    merged_overrides = {**base_merged, **applied_overrides, **extra}

    resolve_ver = version if version is not None else (snap.get("source_template_version") if snap else None)
    rb = (snap.get("resource_bindings") or {}) if snap else {}
    mref = model_ref if model_ref is not None else rb.get("model_ref")
    dref = data_refs if data_refs is not None else rb.get("data_refs")

    # T01 resolve_template validates native ranges and editable allowlist; FieldError propagates.
    new_resolved = resolve_template(tid, merged_overrides, version=resolve_ver, model_ref=mref, data_refs=dref)
    new_snapshot = new_resolved.to_dict()
    new_digest = new_snapshot["snapshot_digest"]

    old_snapshot_digest = snap.get("snapshot_digest") if snap else None
    previous_digest = old_snapshot_digest or pinfo["identity"]
    require(new_digest != previous_digest, "suggestion application must create a new snapshot with a different digest")
    if snap is not None:
        require(new_snapshot["parameters"] != snap.get("parameters"),
                "suggestion application must change the resolved plan parameters")
    require(all(new_snapshot["parameters"].get(s["field"]) == s["value"] for s in selected),
            "new snapshot does not consume all applied suggestion values")

    # Prove caller's original proposal bytes were never mutated.
    require(_proposal_live_bytes(proposal, pinfo["input_kind"]) == pinfo["bytes"],
            "original proposal bytes were mutated during suggestion application")

    kwargs = {
        "plan": _jcopy(new_snapshot),
        "expected_snapshot_digest": new_digest,
    }
    if project_id is not None:
        kwargs["project_id"] = project_id
    studio_kwargs = {
        "template_id": tid, "overrides": _jcopy(merged_overrides),
        "version": resolve_ver if resolve_ver is not None else new_snapshot["source_template_version"],
        "model_ref": _jcopy(mref), "data_refs": _jcopy(dref),
        "expected_snapshot_digest": new_digest,
    }

    body = {
        "scope": APPLY_SCOPE,
        "applied": True, "accepted_by_user": True,
        "applied_suggestion_ids": [s["suggestion_id"] for s in selected],
        "applied_overrides": _jcopy(applied_overrides),
        "extra_overrides": _jcopy(extra),
        "plan": _jcopy(new_snapshot), "snapshot": _jcopy(new_snapshot),
        "snapshot_digest": new_digest, "new_snapshot_digest": new_digest,
        "previous_snapshot_digest": old_snapshot_digest,
        "previous_proposal_digest": pinfo["identity"],
        "template_id": tid, "version": new_snapshot["version"], "overrides": _jcopy(merged_overrides),
        "model_ref": _jcopy(mref), "data_refs": _jcopy(dref), "project_id": project_id,
        "resolver": "xmodel_ext.contracts.studio.resolve_template",
        "advice_digest": advice["advice_digest"],
        "preflight_request": {
            "method": "service.plan_preflight",
            "kwargs": kwargs,
            "studio_method": "service.studio_plan_preflight(project_id, **studio_kwargs)",
            "studio_kwargs": studio_kwargs,
            "fresh_preflight_required": True,
            "note": ("Run a fresh preflight on this new plan/snapshot. Any preflight for the previous proposal "
                     "is stale. Even a fresh PLANNABLE preflight is an observation and never grants run authority."),
        },
        "prior_preflight_reused": False,
        "prior_preflight_reusable": False,
        "prior_preflight_invalidated": True,
        "prior_preflight_digest": prior_preflight.get("preflight_digest") if isinstance(prior_preflight, dict) else None,
        "preflight_required": True, "preflight_performed": False, "preflight_passed": False,
        "auto_executed": False, "auto_execute": False,
        "execution_started": False, "training_started": False,
        "original_proposal_preserved": True,
        "original_proposal_sha256": pinfo["sha256"],
        "original_proposal_byte_count": len(pinfo["bytes"]),
        "adoption": "NOT_DETERMINED",
        "fresh_preflight_required": True,
        **_safety(),
    }
    result = {**body, "applied_digest": digest(body)}
    return _jcopy(result)


def apply_parameter_suggestion(proposal, advice, suggestion=None, *, suggestion_id=None,
                               accepted=False, **kwargs):
    """Single-suggestion convenience wrapper around apply_parameter_suggestions."""
    sids, sugs = None, None
    if suggestion_id is not None:
        sids = [suggestion_id]
    elif isinstance(suggestion, str):
        sids = [suggestion]
    elif isinstance(suggestion, dict):
        sugs = [suggestion]
    elif isinstance(suggestion, (list, tuple)):
        items = list(suggestion)
        if items and all(isinstance(x, str) for x in items):
            sids = items
        else:
            sugs = items
    return apply_parameter_suggestions(proposal, advice, suggestion_ids=sids, suggestions=sugs,
                                       accepted=accepted, **kwargs)


def verify_applied_preflight(applied, receipt):
    """Contract check binding a fresh preflight receipt to an applied new snapshot.

    Observation-only: even a matching PLANNABLE receipt keeps runnable and
    training_authorized False and still requires explicit user run confirmation.
    """
    require(isinstance(applied, dict) and applied.get("scope") == APPLY_SCOPE,
            "applied suggestion result required")
    a_body = {k: v for k, v in applied.items() if k != "applied_digest"}
    applied_intact = digest(a_body) == applied.get("applied_digest")

    binding_reasons, state_reasons = [], []
    if not applied_intact:
        binding_reasons.append("APPLIED_RECORD_DIGEST_MISMATCH")
    if not isinstance(receipt, dict) or receipt.get("scope") != "STUDIO_PLAN_PREFLIGHT":
        binding_reasons.append("NOT_A_PLAN_PREFLIGHT_RECEIPT")
        state_reasons.append("PREFLIGHT_STATE_UNKNOWN")
    else:
        r_body = {k: v for k, v in receipt.items() if k != "preflight_digest"}
        if digest(r_body) != receipt.get("preflight_digest"):
            binding_reasons.append("PREFLIGHT_DIGEST_MISMATCH")
        if receipt.get("snapshot_digest") != applied.get("snapshot_digest"):
            binding_reasons.append("SNAPSHOT_DIGEST_MISMATCH")
        summary_params = (receipt.get("plan_summary") or {}).get("parameters")
        if summary_params != (applied.get("snapshot") or {}).get("parameters"):
            binding_reasons.append("PARAMETER_SUMMARY_MISMATCH")
        if applied.get("project_id") is not None and receipt.get("project_id") != applied["project_id"]:
            binding_reasons.append("PROJECT_ID_MISMATCH")
        if receipt.get("state") != "PLANNABLE" or receipt.get("plannable") is not True:
            state_reasons.append("PREFLIGHT_NOT_PLANNABLE")

    bound = not binding_reasons
    return {
        "scope": "T06B_APPLIED_PREFLIGHT_CHECK",
        "bound_to_new_plan": bound, "matches_new_plan": bound,
        "fresh_preflight_for_new_plan": bound and not state_reasons,
        "preflight_state": receipt.get("state") if isinstance(receipt, dict) else None,
        "reasons": binding_reasons + state_reasons,
        "still_requires_user_run_confirmation": True,
        "training_admission_granted": False, "runnable": False,
        "training_authorized": False, "run_authorized": False, "execution_authorized": False,
    }


def describe_parameter_advisor():
    """Machine-readable T06B contract descriptor for Studio service/UI wiring."""
    desc = describe_template("teacher-assisted-lora")
    return {
        "scope": "T06B_PARAMETER_ADVISOR_CONTRACT", "advice_version": ADVICE_VERSION,
        "template_id": desc["template_id"], "method_id": desc["method_id"],
        "editable_parameters": list(desc["editable_parameters"]),
        "input_conditions": {
            "model": "dict {model_id, version, optional content_digest/tokenizer_digest}",
            "directions": "non-empty list of direction strings, e.g. ['zh-my', 'my-zh']",
            "backend": "dict {route, dtype, optional device, backend_id}",
            "data_distribution": "dict {dataset_id, version, role:'FIT', direction_counts, unique_rows, optional supervised_tokens/family_mix_digest}",
            "budget": "dict {max_steps, optional token_budget, token_tolerance, update_tolerance}",
        },
        "entrypoints": {
            "advise": "advise_parameters(conditions=None, *, model=..., directions=..., backend=..., data_distribution=..., budget=..., proposal=None, template_id=None, base_overrides=None, overrides=None, version=None, model_ref=None, data_refs=None, structured_records=None, historical_records=None, trusted_receipts=None, allow_synthetic_fixtures=False)",
            "apply_one": "apply_parameter_suggestion(proposal, advice, suggestion_or_id, *, suggestion_id=None, accepted=True, extra_overrides=None, prior_preflight=None)",
            "apply_selected": "apply_parameter_suggestions(proposal, advice, *, suggestion_ids=[...], accepted=True, extra_overrides=None, prior_preflight=None)",
            "verify_preflight": "verify_applied_preflight(applied_result, preflight_receipt)",
            "verify_source": "verify_structured_source(record, *, trusted_receipts=None)",
            "build_trusted_receipt": "build_trusted_receipt(record, *, run_id=None)",
        },
        "evidence_policy": {
            "numeric_source": "structured comparable LOCAL positive evidence verified against trusted_receipts, or explicitly enabled synthetic unit fixtures",
            "trusted_receipts_required_for_local_run_numeric_support": True,
            "unverified_local_run_disposition": "RISK_ONLY_CONTEXT_AND_UNKNOWN (never numeric support, never failure pool)",
            "explicit_retention_and_disputed_required_for_positive": True,
            "text_history_policy": TEXT_RISK_POLICY,
            "external_numeric_support_allowed": False,
            "historical_text_numeric_support_allowed": False,
            "synthetic_fixtures_default_allowed": False,
            "synthetic_fixture_label": PROVENANCE_SYNTHETIC_FIXTURE,
            "local_run_label": PROVENANCE_LOCAL_RUN,
        },
        "apply_contract": {
            "resolver": "xmodel_ext.contracts.studio.resolve_template (T01 resolve_template)",
            "explicit_acceptance_required": True,
            "creates_new_snapshot_digest": True,
            "preserves_original_proposal_bytes": True,
            "requires_fresh_preflight": True,
            "grants_training_admission": False,
            "auto_executes": False,
        },
        "structured_experience_spec": structured_experience_spec(),
        "runnable": False, "training_authorized": False, "training_admission_granted": False,
        "requires_user_confirmation": True, "requires_fresh_preflight": True,
    }


# ---------------------------------------------------------------------------
# R6 09B experience retrieval, evidence-bounded advice and run->template draft.
# Pure contract entrypoints live in `.advisor_r6` (re-exported here so the L3
# 09B landing file exposes them). Store/ChatStore/HTTP wiring is in
# `xmodel_ext.workflow.experience_advisor` (never imported here to avoid cycles).
# ---------------------------------------------------------------------------

from .advisor_r6 import (  # noqa: E402
    ADVICE_STATES as R6_ADVICE_STATES,
    R6_ADVICE_SCOPE,
    R6_ADVICE_VERSION,
    R6_RUN_DRAFT_SCOPE,
    advise_from_objective_facts,
    build_advice_chat_content,
    build_template_draft_from_run,
    diff_advice as diff_experience_advice,
    hardware_freshness,
    normalize_advisor_filters as normalize_experience_filters,
    normalize_objective as normalize_experience_objective,
    redact_template_payload,
    retrieve_facts as retrieve_experiences,
    verify_advice_digest,
)


def advise_experience(objective, facts, **kwargs):
    """R6 09B pure `objective + facts -> Advice + refs` (never auto-executes or adopts)."""
    return advise_from_objective_facts(objective, facts, **kwargs)


def extract_template_from_run(run, **kwargs):
    """R6 09B pure `run -> draft` after removing paths, secrets, runtime state and samples."""
    return build_template_draft_from_run(run, **kwargs)


def describe_experience_advisor():
    """Machine-readable R6 09B contract summary for integrator and UI capability views."""
    return {
        "scope": R6_ADVICE_SCOPE, "advice_version": R6_ADVICE_VERSION,
        "template_draft_scope": R6_RUN_DRAFT_SCOPE,
        "interface": {"advice": "objective+facts -> Advice+refs", "template": "run -> draft"},
        "states": list(R6_ADVICE_STATES),
        "filter_fields": ["model", "language", "domain", "hardware", "deployment"],
        "min_distinct_runs": 2, "single_observation_promotes": False,
        "pure_entrypoints": {
            "advise": "xmodel_ext.contracts.advisor.advise_experience / advise_from_objective_facts",
            "retrieve": "xmodel_ext.contracts.advisor.retrieve_experiences / retrieve_facts",
            "draft": "xmodel_ext.contracts.advisor.extract_template_from_run / build_template_draft_from_run",
            "chat_content": "xmodel_ext.contracts.advisor.build_advice_chat_content",
            "diff": "xmodel_ext.contracts.advisor.diff_experience_advice / diff_advice",
        },
        "service_entrypoint": "xmodel_ext.workflow.experience_advisor.ExperienceAdvisorService",
        "router_factory": "xmodel_ext.workflow.experience_advisor.create_experience_advisor_router",
        "real_llm": "NOT_RUN", "real_gpu": "NOT_RUN",
        "runnable": False, "training_authorized": False, "adoption": "NOT_DETERMINED",
    }
