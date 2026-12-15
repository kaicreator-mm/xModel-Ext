"""Native directional evaluation and exact matched-arm comparison.

Scores and declared receipts are not data admission or authenticated service evidence.
"""
from dataclasses import dataclass
from collections import Counter
from math import isfinite
from typing import Callable
from ..contracts import (DatasetManifest, EvaluationProtocol, EvaluationReport,
                         SelectionReceipt, TeacherQualificationReceipt, MatchedBudgetPlan,
                         TrainingReceipt, ComparisonReport, digest, canonical, loads,
                         record_identity, require, DIRECTIONS)
from ..contracts.identity import sha256

ROLES = {"DEV_SELECTION", "INDEPENDENT_EVAL", "RETENTION"}
COMPLETE = {"COMPLETE", "EOS"}
STATUSES = COMPLETE | {"LENGTH", "FAILED", "UNKNOWN", "CANCELLED", "BLOCKED"}
SEVERE = {"SEVERE", "CLEAR", "UNKNOWN"}


@dataclass(frozen=True, slots=True)
class Scored:
    receipt: EvaluationReport
    report_json: str

    def __post_init__(self):
        report = loads(self.report_json)
        require(canonical(report).decode() == self.report_json, "noncanonical report")
        require(digest(report) == self.receipt.result_digest, "score report digest mismatch")
        for field in ("namespace", "role", "protocol_digest", "model_digest", "manifest_digest"):
            require(report[field] == getattr(self.receipt, field), "score identity mismatch")

    @property
    def report(self):
        return loads(self.report_json)


def _finite(x):
    return type(x) in (int, float) and isfinite(x)


def protocol_for(role, specification):
    require(role in ROLES and isinstance(specification, dict) and specification, "evaluation specification required")
    return EvaluationProtocol(digest({"role": role, "specification": specification}), role)


def score(manifest, rows, source_digest, protocol, model_digest, outputs, *,
          route_digest, controls, severe_labels=None, domain_rules=None):
    """Score every expected row. Missing/failed outputs count as incomplete."""
    from sacrebleu.metrics import CHRF
    require(isinstance(manifest, DatasetManifest) and manifest.role in ROLES,
            "evaluation-role manifest required")
    require(isinstance(protocol, EvaluationProtocol) and protocol.role == manifest.role,
            "protocol role mismatch")
    for x in (source_digest, model_digest, route_digest):
        sha256(x)
    require(type(rows) is list and bool(rows), "empty evaluation")
    require(manifest.manifest_digest == digest({"namespace": manifest.namespace,
            "role": manifest.role, "view": manifest.view, "source": source_digest, "rows": rows}),
            "reference manifest digest mismatch")
    require(type(controls) is dict and bool(controls), "declared decoding controls required")
    refs = {}
    for r in rows:
        require(type(r) is dict and r.get("role") == manifest.role and
                r.get("direction") in DIRECTIONS and all(isinstance(r.get(k), str) and r[k].strip()
                for k in ("id", "group", "source", "target")), "invalid reference row")
        require(r["id"] not in refs, "duplicate reference id")
        refs[r["id"]] = r
    require(type(outputs) is list, "output list required")
    by_id = {}
    for o in outputs:
        require(type(o) is dict and isinstance(o.get("id"), str) and o["id"] in refs and
                o["id"] not in by_id, "unexpected or duplicate output")
        require(isinstance(o.get("text"), str) and isinstance(o.get("status"), str) and
                o["status"] in STATUSES, "invalid output")
        for k in ("latency_ms", "generated_tokens", "peak_vram_bytes"):
            if o.get(k) is not None:
                require(_finite(o[k]) and o[k] >= 0, "invalid resource measurement")
        by_id[o["id"]] = o
    severe_labels = {} if severe_labels is None else severe_labels
    require(type(severe_labels) is dict and set(severe_labels) <= set(refs), "invalid adjudication ids")
    require(all(isinstance(x, str) and x in SEVERE for x in severe_labels.values()), "invalid severity")
    rules = {} if domain_rules is None else domain_rules
    require(type(rules) is dict and all(isinstance(k, str) and callable(v) for k,v in rules.items()),
            "invalid domain rules")
    result, details = {}, []
    for direction in sorted({r["direction"] for r in rows}):
        group = [r for r in rows if r["direction"] == direction]
        raw, strict, targets, statuses, flags = [], [], [], Counter(), Counter()
        severe, adjudicated, complete = 0, 0, 0
        latency, tokens, peaks = [], [], []
        for r in group:
            o = by_id.get(r["id"], {"id": r["id"], "text": "", "status": "MISSING"})
            valid = o["status"] in COMPLETE and bool(o["text"].strip())
            complete += int(valid)
            status = o["status"] if valid or o["status"] not in COMPLETE else "EMPTY"
            statuses[status] += 1
            label = severe_labels.get(r["id"], "UNKNOWN")
            adjudicated += int(label != "UNKNOWN")
            severe += int(label == "SEVERE")
            row_flags = {}
            for name, rule in rules.items():
                flag = rule(r, o)
                require(type(flag) is bool, "domain rules must return boolean flags")
                row_flags[name] = flag
                flags[name] += int(flag)
            for k, target in (("latency_ms", latency), ("generated_tokens", tokens),
                              ("peak_vram_bytes", peaks)):
                if o.get(k) is not None:
                    target.append(o[k])
            raw.append(o["text"]); strict.append(o["text"] if valid else ""); targets.append(r["target"])
            details.append({"id":r["id"], "group":r["group"], "direction":direction,
                            "status":status, "text":o["text"], "severity":label, "flags":row_flags})
        metric = CHRF(char_order=6, word_order=2, beta=2, lowercase=False)
        raw_score = metric.corpus_score(raw,[targets]).score
        strict_score = metric.corpus_score(strict,[targets]).score
        char = CHRF(char_order=6, word_order=0, beta=2, lowercase=False)
        result[direction] = {"n":len(group), "groups":len({r["group"] for r in group}),
            "raw_chrfpp":raw_score, "strict_chrfpp":strict_score,
            "strict_chrf":char.corpus_score(strict,[targets]).score,
            "complete":complete, "completion_rate":complete/len(group),
            "status_counts":dict(statuses), "severe_count":severe,
            "adjudicated":adjudicated, "severe_rate":severe/len(group) if adjudicated == len(group) else None,
            "domain_flags":dict(flags), "signature":str(metric.get_signature()),
            "resources":{"latency_ms_total":sum(latency) if latency else None,"latency_n":len(latency),
                         "generated_tokens":sum(tokens) if tokens else None,"tokens_n":len(tokens),
                         "peak_vram_bytes":max(peaks) if peaks else None,"peak_n":len(peaks)}}
    report = {"schema":1,"namespace":manifest.namespace,"role":manifest.role,
              "protocol_digest":protocol.protocol_digest,"model_digest":model_digest,
              "manifest_digest":manifest.manifest_digest,"route_digest":route_digest,
              "controls_digest":digest(controls),"directions":result,"rows":details,
              "data_admission":"UNKNOWN","authenticity":"DECLARED_NOT_AUTHENTICATED"}
    return Scored(EvaluationReport(manifest.namespace, manifest.role, protocol.protocol_digest,
                                  model_digest, manifest.manifest_digest, digest(report)),
                  canonical(report).decode())


def _comparable(*scores):
    require(all(isinstance(s, Scored) for s in scores), "score records required")
    first = scores[0].report
    keys = ("namespace","role","protocol_digest","manifest_digest","controls_digest")
    require(all(all(s.report[k] == first[k] for k in keys) for s in scores), "evaluation identity/control mismatch")
    require(all(set(s.report["directions"]) == set(first["directions"]) for s in scores),
            "direction mismatch")
    for s in scores[1:]:
        require({(r["id"],r["group"],r["direction"]) for r in s.report["rows"]} ==
                {(r["id"],r["group"],r["direction"]) for r in first["rows"]}, "evaluation denominator mismatch")


def teacher_qualification(teacher, baseline, selection, *, min_margin, completion_floor, severe_ceiling):
    """Evidence-bound policy; every direction must meet declared floors.

    Service authenticates the selection and adjudication outside this pure function.
    """
    _comparable(teacher, baseline)
    require(isinstance(selection, SelectionReceipt), "selection receipt required")
    t, b = teacher.receipt, baseline.receipt
    require(t.role == "DEV_SELECTION" and selection.namespace == t.namespace and
            selection.teacher_digest == t.model_digest and selection.student_digest == b.model_digest and
            selection.dev_manifest_digest == t.manifest_digest and selection.protocol_digest == t.protocol_digest,
            "selection identity mismatch")
    route = digest({"teacher":teacher.report["route_digest"],"student":baseline.report["route_digest"]})
    require(selection.route_digest == route, "selection route mismatch")
    require(_finite(min_margin) and 0 < min_margin <= 100 and _finite(completion_floor) and
            0 <= completion_floor <= 1 and _finite(severe_ceiling) and 0 <= severe_ceiling <= 1,
            "invalid declared policy")
    reasons = []
    for direction, td in teacher.report["directions"].items():
        bd = baseline.report["directions"][direction]
        if td["strict_chrfpp"] - bd["strict_chrfpp"] < min_margin:
            reasons.append([direction,"MARGIN"])
        if td["completion_rate"] < completion_floor:
            reasons.append([direction,"COMPLETION"])
        if td["severe_rate"] is None or bd["severe_rate"] is None:
            reasons.append([direction,"ADJUDICATION_UNKNOWN"])
        elif td["severe_rate"] > severe_ceiling or td["severe_rate"] > bd["severe_rate"]:
            reasons.append([direction,"SEVERE_ERROR"])
    report = {"teacher":record_identity(t),"baseline":record_identity(b),
              "selection":record_identity(selection),"policy":{"min_margin":min_margin,
              "completion_floor":completion_floor,"severe_ceiling":severe_ceiling},
              "reasons":reasons,"qualified":not reasons,"authenticity":"DECLARED_NOT_AUTHENTICATED"}
    return TeacherQualificationReceipt(selection,digest(report),not reasons), report


def compare(base, teacher, reference, candidate, reference_training, candidate_training,
            budget, controls, *, reference_actual_controls, candidate_actual_controls):
    _comparable(base, teacher, reference, candidate)
    require(isinstance(budget, MatchedBudgetPlan) and isinstance(reference_training, TrainingReceipt)
            and isinstance(candidate_training, TrainingReceipt), "typed budget and training receipts required")
    require(type(controls) is dict and digest(controls) == budget.parameters_digest,
            "budget controls mismatch")
    for k in ("seed","max_steps","token_tolerance","update_tolerance"):
        require(type(controls.get(k)) is int, "missing integer control")
    require(controls["max_steps"] > 0 and controls["token_tolerance"] >= 0 and
            controls["update_tolerance"] >= 0, "invalid budget tolerances")
    r,c = reference_training,candidate_training
    ns = base.receipt.namespace
    reasons = []
    def check(condition, reason):
        if not condition: reasons.append(reason)
    check(budget.namespace == r.namespace == c.namespace == ns, "NAMESPACE")
    check(r.budget_digest == c.budget_digest == record_identity(budget), "BUDGET_IDENTITY")
    check(r.base_digest == c.base_digest == budget.base_digest == base.receipt.model_digest, "BASE_IDENTITY")
    check(r.manifest_digest == budget.reference_manifest_digest and
          c.manifest_digest == budget.teacher_manifest_digest and r.manifest_digest != c.manifest_digest, "ARM_MANIFEST")
    check(r.artifact_digest == reference.receipt.model_digest and
          c.artifact_digest == candidate.receipt.model_digest and r.artifact_digest != c.artifact_digest, "ARM_SCORE_LINEAGE")
    check(r.seed == c.seed == controls["seed"], "SEED")
    check(type(reference_actual_controls) is dict and type(candidate_actual_controls) is dict and
          reference_actual_controls == candidate_actual_controls == controls, "ACTUAL_CONTROLS")
    check(r.actual_updates > 0 and c.actual_updates > 0 and
          abs(r.actual_updates-controls["max_steps"]) <= controls["update_tolerance"] and
          abs(c.actual_updates-controls["max_steps"]) <= controls["update_tolerance"] and
          abs(r.actual_updates-c.actual_updates) <= controls["update_tolerance"], "UPDATES")
    check(r.actual_tokens > 0 and c.actual_tokens > 0 and
          abs(r.actual_tokens-c.actual_tokens) <= controls["token_tolerance"], "TOKENS")
    metrics = {}
    if not reasons:
        for direction, cd in candidate.report["directions"].items():
            rd = reference.report["directions"][direction]
            metrics[direction] = {"n":cd["n"],"candidate_minus_reference_chrfpp":
                cd["strict_chrfpp"]-rd["strict_chrfpp"],"candidate_minus_reference_completion":
                cd["completion_rate"]-rd["completion_rate"],"candidate_severe_rate":cd["severe_rate"],
                "reference_severe_rate":rd["severe_rate"]}
    report = {"comparable":not reasons,"reasons":reasons,"metrics":metrics,
              "budget":record_identity(budget),"reference_training":record_identity(r),
              "candidate_training":record_identity(c),"scores":[record_identity(s.receipt) for s in (base,teacher,reference,candidate)],
              "actual_controls":[reference_actual_controls,candidate_actual_controls],
              "authenticity":"DECLARED_NOT_AUTHENTICATED","scientific_adoption":"NOT_DETERMINED"}
    return ComparisonReport(ns,record_identity(budget),digest(report),not reasons),report
