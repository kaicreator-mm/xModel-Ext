"""DF13 matched data contribution boundary; never an adoption decision.

Call from the trusted native training/evaluation service with actual receipts.
No training, reference access, or teacher dispatch occurs here.
"""
from ..contracts import MatchedBudgetPlan,TrainingReceipt,record_identity,digest,require
from .directional import Scored
from .lab import compare_pair,evaluation_summary,feedback_requests

def compare_data_arms(budget,baseline_training,candidate_training,baseline_dev,candidate_dev,
                      baseline_retention,candidate_retention,*,controls,baseline_actual_controls,candidate_actual_controls):
    """Same student, actual matched update/token budgets, DEV-only feedback.

    An incomparable or non-improving experiment remains recorded. Evaluation
    references and row-level predictions are never forwarded to generation.
    """
    require(isinstance(budget,MatchedBudgetPlan) and all(isinstance(t,TrainingReceipt) for t in
            (baseline_training,candidate_training)),"typed training receipts required")
    require(all(isinstance(s,Scored) for s in (baseline_dev,candidate_dev,baseline_retention,candidate_retention)),
            "actual scored records required")
    require(isinstance(controls,dict) and digest(controls)==budget.parameters_digest,"budget control mismatch")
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
    result={"scope":"DATA_CONTRIBUTION_CANDIDATE","budget":record_identity(budget),
            "baseline_training":record_identity(r),"candidate_training":record_identity(c),
            "tokens":{"baseline":r.actual_tokens,"candidate":c.actual_tokens},
            "updates":{"baseline":r.actual_updates,"candidate":c.actual_updates},
            "comparable":not reasons,"reasons":reasons,"dev":None,"retention":None,
            "feedback":{"state":"HOLD","requests":[]},
            "adoption":"NOT_DETERMINED","training_authorized":False,"includes_reference_text":False}
    if not reasons:
        def pair(a,b):
            return compare_pair(a,b,baseline_asset={"model_digest":r.artifact_digest},
                                candidate_asset={"model_digest":c.artifact_digest})
        dev=pair(baseline_dev,candidate_dev);ret=pair(baseline_retention,candidate_retention)
        summary=evaluation_summary(dev,ret)
        result.update(dev=dev,retention=ret,feedback=feedback_requests(dev),
                      summary_digest=summary["summary_digest"])
    return {**result,"report_id":digest(result)}
