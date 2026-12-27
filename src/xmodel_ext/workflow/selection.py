"""Service-owned actual fixture inference and DEV selection. No caller-supplied scores."""
from ..contracts import digest,record_identity,require
from ..models.selection import Candidate,PairPolicy,assess_pairs
from ..data.generation import GenerationRequest,TransformersAdapter
from ..evaluation.directional import score
from .fixture import _fixture_inputs,_fixture_data,_render,_model_digest
from .state import StateConflict


def evaluate_fixture_candidates(service,project_id,max_new_tokens=4):
    service.store.project(project_id)
    require(type(max_new_tokens) is int and 2<=max_new_tokens<=8,"fixture token limit")
    if service.store.busy():raise StateConflict("CPU resource busy")
    teacher,student,_,tok,tr,sr,_,versions,route=_fixture_inputs(4,.0001,4)
    _,dev,protocol=_fixture_data(service,True,max_new_tokens)
    # For this deliberately poor synthetic baseline, allow measured incomplete
    # and severe output in the candidate pool; require actual positive teacher
    # margin. The full recipe independently enforces its stricter teacher floor.
    # This fixture-only policy is never used for application qualification.
    policy=PairPolicy(1,1.,0.,1.)
    data_id=digest({"manifest":record_identity(dev.manifest),"source":dev.source_digest,
                    "protocol":record_identity(protocol),"scope":"constructed-engineering-only"})
    candidates=[]; evidence={}
    for model,ref in ((teacher,tr),(student,sr)):
        require(_model_digest(model)==ref.content_digest,"model identity mismatch")
        adapter=TransformersAdapter(model,tok,ref,route(ref))
        outputs=[adapter.generate(GenerationRequest(ref,route(ref),r["id"],_render(r),max_new_tokens)) for r in dev.rows]
        by={r["id"]:r for r in dev.rows}
        labels={o["id"]:"CLEAR" if o["status"]=="COMPLETE" and o["text"].strip()==by[o["id"]]["target"] else "SEVERE" for o in outputs}
        measured=score(dev.manifest,dev.rows,dev.source_digest,protocol,ref.content_digest,outputs,
                       route_digest=route(ref),controls={"max_new_tokens":max_new_tokens,"do_sample":False},severe_labels=labels)
        witness=digest({"model":record_identity(ref),"route":route(ref),"outputs":outputs,"versions":versions})
        c=Candidate(ref,route(ref),witness,measured);candidates.append(c)
        evidence[c.identity]={"witness":witness,"report":measured.report,"receipt":record_identity(measured.receipt)}
    report=assess_pairs(candidates,dev.manifest,protocol,policy,data_evidence_digest=data_id,
        verify_data=lambda m,p,pol,e: m==dev.manifest and p==protocol and pol==policy and e==data_id,
        verify_inference=lambda c: c.identity in evidence and evidence[c.identity]["witness"]==c.inference_evidence_digest,
        verify_score=lambda c,m,p: c.identity in evidence and evidence[c.identity]["receipt"]==record_identity(c.score.receipt))
    # Preserve the strict teacher floor of the actual fixture Recipe.
    # The permissive baseline pool cannot turn an incomplete teacher into a pair.
    td=candidates[0].score.report["directions"]
    if any(d["completion_rate"]!=1 or d["severe_rate"]!=0 for d in td.values()):
        for pair in report["pairs"]:
            if pair["state"]=="CANDIDATE":
                pair["state"]="NO_MARGIN_OR_FLOOR"
                pair["reasons"]=[["fixture","STRICT_TEACHER_FLOOR"]]
        report["state"]="NO_ELIGIBLE_PAIR"
    # Bind actual evaluation evidence into the server-owned assessment identity.
    report.pop("assessment_digest")
    report["evidence"]=evidence
    report["fixture_only"]=True
    report["max_new_tokens"]=max_new_tokens
    report["assessment_digest"]=digest(report)
    service.store.save_selection_assessment(project_id,report)
    return report


# ---------------------------------------------------------------------------
# R6 08B candidate registration, merge and quantization entry points.
#
# Kept separate from evaluate_fixture_candidates above: these functions never
# auto-adopt or replace a base model and never read protected/holdout data.
# ---------------------------------------------------------------------------

def get_candidate_service(registry, output_root, *, authorize_project=None,
                          allow_unscoped_projects=False, allow_adapter_path=True, threshold_policy=None):
    """Construct a CandidateModelService (fail-closed on authorize_project unless explicit offline opt-in)."""
    from ..models.registry.candidates import CandidateModelService
    return CandidateModelService(
        registry, output_root, authorize_project=authorize_project,
        allow_unscoped_projects=allow_unscoped_projects, allow_adapter_path=allow_adapter_path,
        threshold_policy=threshold_policy)


def run_candidate_transform(candidate, transform, *, registry, output_root, project_id=None,
                            expected_revision=None, request_key=None, authorize_project=None,
                            allow_unscoped_projects=False, allow_adapter_path=True, threshold_policy=None):
    """candidate+transform -> ModelRevision+Lineage (via CandidateTransformResult).

    The returned CandidateTransformResult exposes ``.revision`` (primary
    ModelRevision), ``.lineage`` (08B Lineage dict embedding 02B ModelLineage),
    ``.revisions`` (ordered bundle revisions) and ``.receipt`` (sealed receipt),
    and also unpacks directly as ``revision, lineage = result``.
    Requires explicit ``authorize_project`` unless ``allow_unscoped_projects=True``
    is explicitly set for isolated offline tooling. Trial, manual adoption and
    export remain separate service calls.
    """
    from ..models.registry.candidates import CandidateModelService
    svc = CandidateModelService(
        registry, output_root, authorize_project=authorize_project,
        allow_unscoped_projects=allow_unscoped_projects, allow_adapter_path=allow_adapter_path,
        threshold_policy=threshold_policy)
    return svc.execute(candidate, transform, project_id=project_id,
                       expected_revision=expected_revision, request_key=request_key)
