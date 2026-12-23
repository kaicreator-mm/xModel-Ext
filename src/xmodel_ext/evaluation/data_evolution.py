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
