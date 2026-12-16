"""ST06 evidence-aware advisory layer, no execution grants."""
from .studio import plan_goal
from .legacy import digest,require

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
            route="x86_dynamic_int8" if arch=="qwen3" and backend.get("cpu_engine")=="x86" else None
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
