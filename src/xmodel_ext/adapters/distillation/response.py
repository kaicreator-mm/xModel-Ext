"""ST01.2 response/sequence KD via the existing generation and SFT adapters.

The caller authenticates service-issued model, generation and qualification receipts.
This module verifies their consistency, constructs candidate data, and never grants
semantic qualification or runtime admission.
"""
from ...contracts import (GeneratedDataset, ModelRef, SelectionReceipt,
                          TeacherQualificationReceipt, digest, record_identity,
                          model_subject_digest, require)
from ...data.inventory import fit_prompts, DataView
from ...data.registry import DatasetRegistry
from ..training.full_sft import FullSFTSpec, supervision_from_registry

METHODS = ("response_kd", "sequence_kd")
EXPLANATION_HOLD = "INDEPENDENT_EXPLANATION_VERIFIER_NOT_AVAILABLE"


def prepare_response_sft(registry, project, fit, generated, raw, selection, qualification,
                         student, *, method="response_kd", name="teacher-supervision",
                         learning_rate=0.0001, max_steps=100, max_length=128, seed=42):
    """Publish an exact FIT candidate and build a native SFT spec, not a run.

    Response KD and sequence KD both use the teacher's complete generated answer
    as hard supervision in this route; token/logits and explanation KD differ.
    Preserve scenario families when generation fails. Never expose reference targets.
    """
    require(method in (*METHODS, "explanation_kd"), "unsupported distillation method")
    if method == "explanation_kd":
        return {"state": "HOLD", "reason": EXPLANATION_HOLD,
                "verified_explanations": False, "training_authorized": False, "spec": None}
    require(isinstance(registry, DatasetRegistry), "dataset registry required")
    require(isinstance(fit, DataView) and fit.manifest.view == "FIT_SOURCE_MANIFEST"
            and fit.manifest.role == "FIT", "FIT source view required")
    require(isinstance(selection, SelectionReceipt) and isinstance(qualification, TeacherQualificationReceipt),
            "teacher selection and qualification required")
    qualification.require_for(selection)
    require(isinstance(student, ModelRef) and student.role == "student"
            and model_subject_digest(student) == selection.student_digest, "student selection mismatch")
    prompts = fit_prompts(fit)
    require(isinstance(generated, GeneratedDataset)
            and generated.namespace == selection.namespace == prompts.manifest.namespace
            and generated.fit_prompt_digest == prompts.manifest.manifest_digest
            and generated.teacher_digest == selection.teacher_digest
            and generated.qualification_digest == record_identity(qualification),
            "generation identity mismatch")
    require(type(raw) is list and digest(raw) == generated.artifact_digest, "generation artifact changed")
    source = prompts.rows
    ids = {r["id"] for r in source}
    require(len(ids) == len(source) and bool(ids), "unique nonempty FIT ids required")
    by_id = {}
    for r in raw:
        require(type(r) is dict and r.get("id") in ids and r["id"] not in by_id,
                "unexpected or duplicate generation id")
        require(r.get("status") in {"COMPLETE", "FAILED", "CANCELLED", "BLOCKED", "UNKNOWN"}
                and isinstance(r.get("text"), str), "invalid generation row")
        require(r.get("finish_reason") in {"COMPLETE", "LENGTH", "FAILED", "CANCELLED", "BLOCKED", "UNKNOWN"},
                "invalid generation finish")
        require((r["status"] == "COMPLETE") == (r["finish_reason"] == "COMPLETE"),
                "inconsistent completion status")
        by_id[r["id"]] = r
    bad = {}
    groups = set()
    for r in source:
        g = by_id.get(r["id"])
        reason = ("MISSING_GENERATION" if g is None else
                  g["finish_reason"] if g["status"] != "COMPLETE" else
                  "EMPTY_OR_OVERSIZE_RESPONSE" if not g["text"].strip() or len(g["text"]) > 4096 else None)
        if reason:
            bad[r["id"]] = reason
            groups.add(r["group"])
    receipt = record_identity(generated)
    rows = [{"id": r["id"], "group": r["group"], "role": "FIT", "direction": r["direction"],
             "source": r["source"], "target": by_id[r["id"]]["text"],
             "origin": "selected_teacher", "generation_plan": receipt}
            for r in source if r["group"] not in groups]
    exclusions = [{"id": r["id"], "group": r["group"],
                   "reason": bad.get(r["id"], "SCENARIO_FAMILY_EXCLUDED")}
                  for r in source if r["group"] in groups]
    lineage = {"kind": "GENERATION_PLAN", "method": method, "generated_receipt": receipt,
               "generation_artifact_digest": generated.artifact_digest,
               "fit_source_digest": fit.manifest.manifest_digest,
               "fit_prompt_digest": prompts.manifest.manifest_digest,
               "teacher_digest": selection.teacher_digest, "student_digest": selection.student_digest,
               "qualification_digest": record_identity(qualification), "selection_digest": record_identity(selection),
               "original_rows": len(source), "retained_rows": len(rows), "exclusions": exclusions}
    report = {"scope": "HARD_RESPONSE_SUPERVISION_CANDIDATE", "lineage_digest": digest(lineage),
              "original_rows": len(source), "retained_rows": len(rows), "exclusions": exclusions,
              "verified_explanations": False, "training_authorized": False, "data_admission": "UNKNOWN"}
    if not rows:
        return {**report, "state": "HOLD", "reason": "NO_COMPLETE_SCENARIO_FAMILY", "spec": None}
    # The registry preserves both the generation lineage and immutable supervision content.
    record = registry.register(project, rows, name=name, schema="translation", source=lineage)
    data = supervision_from_registry(registry, project, record["version_id"])
    spec = FullSFTSpec(student, data, learning_rate, max_steps, max_length, seed)
    return {**report, "state": "CANDIDATE", "dataset_version": record["version_id"],
            "spec_digest": spec.identity, "spec": spec}
