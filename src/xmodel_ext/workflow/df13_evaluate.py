"""Compare verified supervisor exports without replaying training after recovery."""
from .df13_arms import (ARM_VIEWS, RENDERER, VERSION, protocol_for, score,
                        redact_score, compare_data_arms, student_ref)
from ..contracts import digest, require
from ..adapters.training import _files
from .service import _atomic_write_json, _restore_stage, _verify_stage_entry


def evaluate_exports(root, plan, ctx, stages, check):
    import torch
    from . import df13_cuda
    built = ctx["built"]
    controls = built["controls"]
    model_dir = built["plan"]["student_dir"]
    require(student_ref(model_dir) == built["student"], "base identity drift")
    decode = dict(max_new_tokens=ctx["max_new_tokens"], decoding="greedy", seed=controls["seed"])
    protocol = dict(renderer=RENDERER, decoding="greedy", max_new_tokens=ctx["max_new_tokens"],
                    dtype=ctx["dtype"])
    route = digest(dict(version=VERSION, route=ctx["route"], **protocol))
    receipts, scores = {}, {}
    entries = {s["stage_id"]: s["receipt"] for s in stages}
    for arm in ("M0", *ARM_VIEWS):
        check()
        identity = built["student"].content_digest
        if arm != "M0":
            sid = arm + "_sft"
            entry = entries[sid]
            require(_verify_stage_entry(root, plan.identity, sid, entry), "stage changed")
            receipts[arm] = _restore_stage(root, plan, sid, entry).result.outputs["receipt"]
            export = entry["evidence"]["export"]
            identity = receipts[arm].record.artifact_digest
            require(digest(_files(export)) == identity, "adapter identity drift")
        model = df13_cuda.load_base_cuda(model_dir, ctx["dtype"])
        if arm != "M0":
            model = df13_cuda.attach_adapter(model, export)
        scores[arm] = {}
        for role in ("DEV_SELECTION", "RETENTION"):
            view = built["pilot"]["views"][role]
            check()
            outputs = df13_cuda.generate_outputs(model, built["tokenizer"], view.rows,
                                                  max_new_tokens=ctx["max_new_tokens"])
            scores[arm][role] = score(view.manifest, view.rows, view.source_digest,
                protocol_for(role, protocol), identity, outputs, route_digest=route, controls=decode)
        del model
        torch.cuda.empty_cache()
    comparison = compare_data_arms(built["budget"], receipts["reference"].record,
        receipts["teacher"].record, scores["reference"]["DEV_SELECTION"],
        scores["teacher"]["DEV_SELECTION"], scores["reference"]["RETENTION"],
        scores["teacher"]["RETENTION"], controls=controls,
        baseline_actual_controls=receipts["reference"].payload,
        candidate_actual_controls=receipts["teacher"].payload)
    check()
    _atomic_write_json(root/"ledger.json", dict(scope="DF13_MATCHED_ARMS_RUN",
        plan_id=built["plan_id"], comparison=comparison, protocol=protocol,
        scores={arm: {k: redact_score(v) for k,v in pair.items()} for arm,pair in scores.items()},
        scientific_adoption="NOT_DETERMINED", semantic="UNVERIFIED"))
