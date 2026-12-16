"""Role-specific pair comparison on a common DEV protocol.

This module consumes real evaluation results from the service. It does not load
models, grant data/runtime authority, auto-select a pair or launch training.
"""
from dataclasses import dataclass, asdict
from math import isfinite
from ...contracts import (ModelRef, ProviderModelRef, model_subject_digest, DatasetManifest, EvaluationProtocol, SelectionReceipt,
                          digest, record_identity, require, DIRECTIONS)
from ...contracts.identity import sha256
from ...evaluation.directional import Scored, teacher_qualification


@dataclass(frozen=True, slots=True)
class Candidate:
    model: ModelRef | ProviderModelRef
    route_digest: str
    inference_evidence_digest: str | None
    score: Scored | None
    excluded: bool = False

    def __post_init__(self):
        require(isinstance(self.model,(ModelRef,ProviderModelRef)),"model reference required")
        sha256(self.route_digest)
        require(type(self.excluded) is bool,"explicit exclusion required")
        if self.inference_evidence_digest is not None:sha256(self.inference_evidence_digest)
        if self.score is not None:
            require(isinstance(self.score,Scored) and self.score.receipt.model_digest==model_subject_digest(self.model)
                    and self.score.report["route_digest"]==self.route_digest,"candidate score subject mismatch")

    @property
    def identity(self):
        return digest({"model":record_identity(self.model),"route":self.route_digest,
                       "inference":self.inference_evidence_digest,
                       "score":record_identity(self.score.receipt) if self.score is not None else None,
                       "excluded":self.excluded})


@dataclass(frozen=True, slots=True)
class PairPolicy:
    min_groups: int
    min_margin: float
    completion_floor: float
    severe_ceiling: float

    def __post_init__(self):
        require(type(self.min_groups) is int and self.min_groups>0,"positive group floor required")
        require(all(type(x) in (int,float) and isfinite(x) for x in
                    (self.min_margin,self.completion_floor,self.severe_ceiling)),"invalid thresholds")
        require(0<self.min_margin<=100 and 0<=self.completion_floor<=1 and 0<=self.severe_ceiling<=1,
                "invalid thresholds")


def assess_pairs(candidates,dev,protocol,policy,*,data_evidence_digest=None,
                 verify_data,verify_inference,verify_score):
    """Service-owned evidence checks must authenticate exact subjects.

    Callbacks are trusted service dependencies, never user-provided claims.
    All quality results remain DEV-only. A positive comparison is a candidate
    recommendation, not user confirmation or selected-model GPU qualification.
    """
    require(isinstance(dev,DatasetManifest) and dev.role=="DEV_SELECTION","DEV manifest required")
    require(isinstance(protocol,EvaluationProtocol) and protocol.role=="DEV_SELECTION","DEV protocol required")
    require(isinstance(policy,PairPolicy),"predeclared policy required")
    require(type(candidates) in (list,tuple) and all(isinstance(c,Candidate) for c in candidates),"candidate list required")
    ids=[c.identity for c in candidates]
    require(len(set(ids))==len(ids),"duplicate candidate evidence")
    if data_evidence_digest is not None:sha256(data_evidence_digest)
    identity={"dev":dev.manifest_digest,"protocol":protocol.protocol_digest,"namespace":dev.namespace,
              "policy":asdict(policy),"data_evidence":data_evidence_digest,"candidates":sorted(ids)}
    def result(state,pairs,rows):
        report={**identity,"state":state,"candidates_status":rows,"pairs":pairs,
                "scope":"DEV_SELECTION_ONLY","acquisition_policy":"NEVER","training_authorized":False}
        return {**report,"assessment_digest":digest(report)}
    if data_evidence_digest is None or verify_data(dev,protocol,policy,data_evidence_digest) is not True:
        return result("HOLD_DATA",[],[])
    rows=[];eligible=[]
    for c in candidates:
        reasons=[]
        if c.excluded:reasons.append("OWNER_EXCLUDED")
        if c.inference_evidence_digest is None or verify_inference(c) is not True:reasons.append("INFERENCE_UNVERIFIED")
        if c.score is None:reasons.append("DEV_NOT_RUN")
        else:
            s=c.score.receipt;r=c.score.report
            if (s.namespace,s.role,s.manifest_digest,s.protocol_digest)!=(dev.namespace,dev.role,dev.manifest_digest,protocol.protocol_digest):
                reasons.append("DEV_IDENTITY_MISMATCH")
            elif verify_score(c,dev,protocol) is not True:reasons.append("SCORE_UNAUTHENTICATED")
            else:
                ds=r["directions"]
                if set(ds)!=set(DIRECTIONS):reasons.append("DIRECTION_COVERAGE")
                for d in ds.values():
                    if d["groups"]<policy.min_groups:reasons.append("GROUP_COVERAGE")
                    if d["completion_rate"]<policy.completion_floor:reasons.append("COMPLETION")
                    if d["severe_rate"] is None:reasons.append("ADJUDICATION_UNKNOWN")
                    elif d["severe_rate"]>policy.severe_ceiling:reasons.append("SEVERE_ERROR")
        rows.append({"id":c.identity,"model_id":c.model.model_id,"role":c.model.role,
                     "state":"ELIGIBLE_DEV" if not reasons else "HOLD","reasons":sorted(set(reasons))})
        if not reasons:eligible.append(c)
    pairs=[]
    for t in (c for c in eligible if c.model.role=="teacher"):
        for s in (c for c in eligible if c.model.role=="student"):
            if model_subject_digest(t.model)==model_subject_digest(s.model):continue
            selection=SelectionReceipt(dev.namespace,model_subject_digest(t.model),model_subject_digest(s.model),
                protocol.protocol_digest,digest({"teacher":t.route_digest,"student":s.route_digest}),dev.manifest_digest)
            try:
                q,report=teacher_qualification(t.score,s.score,selection,min_margin=policy.min_margin,
                                completion_floor=policy.completion_floor,severe_ceiling=policy.severe_ceiling)
            except ValueError:
                pairs.append({"teacher":t.identity,"student":s.identity,"state":"INCOMPARABLE","reason":"DEV_CONTROL_OR_DENOMINATOR_MISMATCH"})
                continue
            pairs.append({"teacher":t.identity,"student":s.identity,"state":"CANDIDATE" if q.qualified else "NO_MARGIN_OR_FLOOR",
                          "selection":asdict(selection),"qualification_evidence":q.evidence_digest,
                          "reasons":report["reasons"],"directional_margin":{
                              d:t.score.report["directions"][d]["strict_chrfpp"]-s.score.report["directions"][d]["strict_chrfpp"]
                              for d in DIRECTIONS}})
    return result("PAIR_CONFIRMATION_REQUIRED" if any(p["state"]=="CANDIDATE" for p in pairs) else "NO_ELIGIBLE_PAIR",pairs,rows)


def confirm_pair(assessment,teacher_id,student_id,*,expected_digest,verify_confirmation):
    """Consume a service-verified explicit choice bound to the exact assessment.

    The returned receipt is selection identity only; X01/D03 remain required.
    """
    require(type(assessment) is dict and assessment.get("assessment_digest")==expected_digest,"assessment changed")
    require(digest({k:v for k,v in assessment.items() if k!="assessment_digest"})==expected_digest,"assessment integrity")
    pair=next((p for p in assessment["pairs"] if p["teacher"]==teacher_id and
               p["student"]==student_id and p["state"]=="CANDIDATE"),None)
    require(pair is not None,"eligible pair required")
    require(verify_confirmation(expected_digest,teacher_id,student_id) is True,"explicit confirmed choice required")
    return SelectionReceipt(**pair["selection"])
