"""DF13 matched data contribution boundary; never an adoption decision.

Call from the trusted native training/evaluation service with actual receipts.
No training, reference access, or teacher dispatch occurs here.
"""
from ..contracts import MatchedBudgetPlan,TrainingReceipt,record_identity,digest,require
from ..contracts.directional import DirectionSetContract
from .directional import Scored,reference_complete
from .lab import bind_budget_gate,compare_pair,evaluation_summary,feedback_requests,next_candidate_version_request

def compare_data_arms(budget,baseline_training,candidate_training,baseline_dev,candidate_dev,
                      baseline_retention,candidate_retention,*,controls,baseline_actual_controls,candidate_actual_controls,
                      direction_contract=None):
    """Same student, actual matched update/token budgets, DEV-only feedback.

    An incomparable or non-improving experiment remains recorded. Evaluation
    references and row-level predictions are never forwarded to generation.
    Only budget-matched, reference-complete comparisons emit DEV aggregate
    feedback and a next-candidate-version request bound to budget.common_fit_digest
    (the base snapshot digest, preserved as immutable parent lineage). Retention
    capability is reported separately and never feeds DEV requests. When
    direction_contract is supplied, all four Scored reports (both DEV and both
    RETENTION) must carry that exact direction_contract_digest.
    """
    require(isinstance(budget,MatchedBudgetPlan) and all(isinstance(t,TrainingReceipt) for t in
            (baseline_training,candidate_training)),"typed training receipts required")
    require(all(isinstance(s,Scored) for s in (baseline_dev,candidate_dev,baseline_retention,candidate_retention)),
            "actual scored records required")
    require(isinstance(controls,dict) and digest(controls)==budget.parameters_digest,"budget control mismatch")
    if direction_contract is not None:
        require(isinstance(direction_contract,DirectionSetContract),"explicit direction set contract required")
        for s in (baseline_dev,candidate_dev,baseline_retention,candidate_retention):
            require(s.report.get("direction_contract_digest")==direction_contract.contract_digest,
                    "direction contract mismatch: all DEV and RETENTION scores must bind to direction_contract")
    require(all(type(controls.get(k)) is int for k in ("seed","max_steps","token_tolerance","update_tolerance")),
            "explicit matched controls required")
    require(controls["max_steps"]>0 and controls["token_tolerance"]>=0 and controls["update_tolerance"]>=0,
            "invalid matched controls")
    require(baseline_dev.receipt.role==candidate_dev.receipt.role=="DEV_SELECTION" and
            baseline_retention.receipt.role==candidate_retention.receipt.role=="RETENTION","DEV and retention roles required")
    r,c=baseline_training,candidate_training
    reasons=[]
    def check(ok,code):
        if not ok:reasons.append(code)
    check(r.namespace==c.namespace==budget.namespace==baseline_dev.receipt.namespace==candidate_dev.receipt.namespace==
          baseline_retention.receipt.namespace==candidate_retention.receipt.namespace,"NAMESPACE")
    check(r.budget_digest==c.budget_digest==record_identity(budget),"BUDGET")
    check(r.base_digest==c.base_digest==budget.base_digest,"BASE")
    check(r.manifest_digest==budget.reference_manifest_digest and c.manifest_digest==budget.teacher_manifest_digest
          and r.manifest_digest!=c.manifest_digest,"DATA_ARMS")
    check(r.artifact_digest==baseline_dev.receipt.model_digest==baseline_retention.receipt.model_digest and
          c.artifact_digest==candidate_dev.receipt.model_digest==candidate_retention.receipt.model_digest and
          r.artifact_digest!=c.artifact_digest,"MODEL_LINEAGE")
    check(r.seed==c.seed==controls["seed"],"SEED")
    check(baseline_actual_controls==candidate_actual_controls==controls,"ACTUAL_CONTROLS")
    check(r.actual_updates>0 and c.actual_updates>0 and
          max(abs(r.actual_updates-controls["max_steps"]),abs(c.actual_updates-controls["max_steps"]),
              abs(r.actual_updates-c.actual_updates))<=controls["update_tolerance"],"UPDATES")
    check(r.actual_tokens>0 and c.actual_tokens>0 and abs(r.actual_tokens-c.actual_tokens)<=controls["token_tolerance"],"TOKENS")
    check(all(reference_complete(s.report["directions"][d])
              for s in (baseline_dev,candidate_dev,baseline_retention,candidate_retention)
              for d in s.report["directions"]),"MISSING_REFERENCE")
    result={"scope":"DATA_CONTRIBUTION_CANDIDATE","budget":record_identity(budget),
            "baseline_training":record_identity(r),"candidate_training":record_identity(c),
            "tokens":{"baseline":r.actual_tokens,"candidate":c.actual_tokens},
            "updates":{"baseline":r.actual_updates,"candidate":c.actual_updates},
            "comparable":not reasons,"reasons":reasons,"dev":None,"retention":None,
            "feedback":{"state":"HOLD","requests":[]},
            "next_candidate_version":None,"retention_capability":None,
            "adoption":"NOT_DETERMINED","training_authorized":False,"includes_reference_text":False}
    if not reasons:
        def pair(a,b):
            return compare_pair(a,b,baseline_asset={"model_digest":r.artifact_digest},
                                candidate_asset={"model_digest":c.artifact_digest})
        dev=pair(baseline_dev,candidate_dev);ret=pair(baseline_retention,candidate_retention)
        # Only here are training budgets actually verified above (BUDGET, UPDATES, TOKENS,
        # ACTUAL_CONTROLS). Rebind the evaluation-only pair gates to that verified result.
        verified_budget=not reasons
        dev=bind_budget_gate(dev,baseline_dev,candidate_dev,budget_matched=verified_budget)
        ret=bind_budget_gate(ret,baseline_retention,candidate_retention,budget_matched=verified_budget)
        summary=evaluation_summary(dev,ret)
        ret_cap={"by_direction":{},"regressed":False}
        for direction,rm in ret["metrics"].items():
            dc,ds=rm["delta_corpus_chrfpp"],rm["delta_sentence_chrfpp"]
            regressed=bool(dc<0 or (ds is not None and ds<0))
            ret_cap["by_direction"][direction]={"delta_corpus_chrfpp":dc,"delta_sentence_chrfpp":ds,
                                               "regressed":regressed,
                                               "candidate_semantic_status":rm["candidate_semantic_status"]}
            ret_cap["regressed"]=ret_cap["regressed"] or regressed
        next_req=next_candidate_version_request(dev,base_snapshot_digest=budget.common_fit_digest,
                                                direction_contract=direction_contract)
        result.update(dev=dev,retention=ret,feedback=feedback_requests(dev),
                      summary_digest=summary["summary_digest"],
                      retention_capability=ret_cap,next_candidate_version=next_req)
    if direction_contract is not None:
        result["direction_contract_digest"]=direction_contract.contract_digest
    return {**result,"report_id":digest(result)}


def select_data_evolution_models(arms, protocol, *, baseline=None, evaluation_service=None,
                                 project_id="default", dataset=None, retention_dataset=None,
                                 budget=None, controls=None, persist=False, **options):
    """08A bridge: route data-evolution candidate arms through shared modelRefs+protocol selection.

    Model-library comparison and node/data-evolution selection use the exact same
    ``IndependentEvaluationService`` (or pure ``evaluate_model_refs``). Each arm may
    carry ``training`` (TrainingReceipt) to bind ``model_digest`` to its actual
    artifact_digest. RETENTION (``retention_dataset``) is scored separately and is
    report-only; this bridge NEVER emits FIT feedback requests and never authorizes
    training or automatic model replacement.

    ``baseline`` may be an arm label/id (e.g. ``"J"`` or ``"C0"``), model_digest or index;
    default prefers ``"J"`` when present (net gain vs J; pass ``baseline="C0"`` for the
    data-gain control comparison).
    """
    from ..contracts.recipe import FieldError
    from .independent import evaluate_model_refs, resolve_protocol
    require(type(arms) in (list, tuple) and bool(arms), "non-empty data-evolution arms required")
    pd = resolve_protocol(protocol, options.get("selection_policy"),
                          project_id=project_id,
                          protocol_store=(evaluation_service.protocol_store if evaluation_service is not None else None))
    options.pop("selection_policy", None)
    mrefs = []
    lineage = []
    lineage_reasons = []
    for i, arm in enumerate(arms):
        require(type(arm) is dict or isinstance(arm, Scored), "arm must be dict or Scored")
        tr = arm.get("training") if type(arm) is dict else None
        if tr is not None:
            require(isinstance(tr, TrainingReceipt), "arm training receipt must be TrainingReceipt")
        if isinstance(arm, Scored):
            m = {"kind": "score_receipt_ref", "scored": arm, "label": "arm-" + str(i)}
        else:
            base_ref = arm.get("modelRef") or arm.get("model_ref")
            m = dict(base_ref) if type(base_ref) is dict else {}
            for k, v in arm.items():
                if k in ("modelRef", "model_ref", "training"):
                    continue
                m[k] = v
        label = (arm.get("label") or arm.get("arm_id") or arm.get("id")) if type(arm) is dict else None
        label = label or m.get("label") or m.get("id") or ("arm-" + str(i))
        m["label"] = str(label)
        if tr is not None:
            explicit_md = m.get("model_digest") or m.get("artifact_digest")
            if explicit_md is not None and explicit_md != tr.artifact_digest:
                lineage_reasons.append("MODEL_RECEIPT_MISMATCH:" + m["label"])
            m["model_digest"] = tr.artifact_digest
            if budget is not None and isinstance(budget, MatchedBudgetPlan):
                if tr.budget_digest != record_identity(budget):
                    lineage_reasons.append("BUDGET_DIGEST_MISMATCH:" + m["label"])
                if controls is not None and digest(controls) != budget.parameters_digest:
                    lineage_reasons.append("BUDGET_CONTROLS_MISMATCH")
        lineage.append({"label": m["label"], "model_digest": m.get("model_digest") or m.get("artifact_digest"),
                        "has_training_receipt": tr is not None,
                        "training_artifact_digest": tr.artifact_digest if tr is not None else None})
        mrefs.append(m)
    if baseline is None:
        baseline = next((l["label"] for l in lineage if l["label"] == "J"), None)

    common_opts = dict(options)
    common_opts.update(dataset=dataset, baseline=baseline)
    if evaluation_service is not None:
        result = evaluation_service.evaluate(project_id, model_refs=mrefs, protocol=pd,
                                             persist=persist, **common_opts)
    else:
        result = evaluate_model_refs(mrefs, pd, **common_opts)

    if lineage_reasons:
        dec = dict(result["decision"])
        body = {k: v for k, v in dec.items() if k != "decision_digest"}
        body.update(outcome="INCOMPARABLE", decision="RETAIN_BASELINE", comparable=False,
                    metric_recommended=False, recommended_model_digest=None,
                    recommended_model_ref=None,
                    retained_model_digest=result["baseline_model_digest"],
                    retained_model_ref=result["baseline_model_ref"])
        body["reasons"] = sorted(set(body.get("reasons", []) + lineage_reasons + ["LINEAGE_MISMATCH"]))
        dec = {**body, "decision_digest": digest(body)}
        comparisons = []
        for pv in result["comparisons"]:
            pv2 = dict(pv)
            pv2.update(outcome="INCOMPARABLE", decision="RETAIN_BASELINE", comparable=False, gate_passed=False)
            pv2["directions"] = {d: {**cell, "deltas": {k: None for k in (cell.get("deltas") or {})},
                                     "comparable": False}
                                 for d, cell in (pv.get("directions") or {}).items()}
            comparisons.append(pv2)
        result = {**result, "decision": dec, "comparisons": comparisons}

    retention_out = None
    if retention_dataset is not None:
        ret_res = (evaluation_service.evaluate(project_id, model_refs=mrefs, protocol=pd,
                                               dataset=retention_dataset, benchmark=False,
                                               fixture_comet=options.get("fixture_comet"), persist=persist)
                   if evaluation_service is not None else
                   evaluate_model_refs(mrefs, pd, dataset=retention_dataset, baseline=baseline,
                                       project_id=project_id, benchmark=False,
                                       fixture_comet=options.get("fixture_comet")))
        ret_deltas = []
        for pv in ret_res["comparisons"]:
            dirs = {}
            for d, cell in (pv.get("directions") or {}).items():
                dc = cell["deltas"].get("chrfpp")
                dirs[d] = {"delta_chrfpp": dc, "regressed": bool(dc is not None and dc < 0),
                           "semantic_status": cell.get("candidate_semantic_status")}
            ret_deltas.append({"candidate_model_digest": pv["candidate_model_digest"],
                               "candidate_label": pv["candidate_label"], "by_direction": dirs,
                               "regressed": any(v["regressed"] for v in dirs.values())})
        retention_out = {"role": "RETENTION", "separate_from_selection": True,
                         "adoption": "NOT_DETERMINED", "scorecards": ret_res["scorecards"],
                         "candidate_regressions": ret_deltas,
                         "never_feeds_fit_requests": True}

    bridge_body = {
        **result, "adoption": "NOT_DETERMINED", "training_authorized": False,
        "auto_promote": False, "model_replaced": False,
        "feedback": {"state": "HOLD", "reason": "08A_INDEPENDENT_SELECTION_NO_AUTO_FIT_FEEDBACK",
                     "requests": []},
        "arm_lineage": lineage, "lineage_reasons": sorted(set(lineage_reasons)),
        "retention": retention_out, "selection_protocol_digest_verified": pd.protocol_digest == result["protocol_digest"],
    }
    return bridge_body
