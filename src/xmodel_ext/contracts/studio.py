"""Pure goal-to-method planning. No execution, downloads or qualification claims."""
from .legacy import require,digest

VERSION="studio-goal-v1"
GOALS=("domain_quality","parameter_reduction","deployment_size")
METHODS={
 "response_kd":{"family":"distillation","owner":"ST01","data":[{"role":"FIT","purpose":"teacher_supervision","schema":"instruction_or_translation"}]},
 "lora_sft":{"family":"fine_tuning","owner":"ST02","data":[{"role":"FIT","purpose":"domain_supervision","schema":"instruction_or_translation"}]},
 "structured_prune":{"family":"pruning","owner":"ST03","data":[{"role":"FIT","purpose":"pruning_calibration","schema":"representative_inputs"}]},
 "ptq":{"family":"quantization","owner":"ST04","data":[{"role":"FIT","purpose":"quantization_calibration","schema":"representative_inputs"}]},
 "evaluate":{"family":"evaluation","owner":"EV01","data":[{"role":"DEV_SELECTION","purpose":"development_comparison","schema":"task_reference"},{"role":"RETENTION","purpose":"retention","schema":"task_reference"}]}
}

def _int(value,name):
    require(value is None or type(value) is int and value>0,"invalid "+name)
    return value

def plan_goal(domain,goals,*,teacher="deepseek-flash",base_parameters=None,target_parameters=None,
              target_bytes=None,available_bytes=None):
    require(isinstance(domain,str) and 0<len(domain.strip())<=120,"domain required")
    require(type(goals) is list and 1<=len(goals)<=3 and all(isinstance(g,str) and g in GOALS for g in goals)
            and len(set(goals))==len(goals),"invalid goals")
    require(teacher in {"deepseek-flash","local","none"},"unsupported teacher choice")
    base_parameters=_int(base_parameters,"base parameters")
    target_parameters=_int(target_parameters,"target parameters")
    target_bytes=_int(target_bytes,"target bytes")
    available_bytes=_int(available_bytes,"available bytes")
    goals=[g for g in GOALS if g in goals]
    blockers=[]
    if "parameter_reduction" in goals:
        if base_parameters is None or target_parameters is None: blockers.append("PARAMETER_TARGET_UNVERIFIED")
        elif target_parameters>=base_parameters: blockers.append("TARGET_NOT_SMALLER_THAN_BASE")
    if "deployment_size" in goals and target_bytes is None: blockers.append("DEPLOYMENT_TARGET_UNSPECIFIED")
    if available_bytes is None:blockers.append("RESOURCE_BUDGET_UNKNOWN")
    steps=["evaluate"]
    if "parameter_reduction" in goals:steps.append("structured_prune")
    if "domain_quality" in goals or "parameter_reduction" in goals:
        if teacher!="none":steps.append("response_kd")
        steps.append("lora_sft")
    if "deployment_size" in goals:steps.append("ptq")
    steps.append("evaluate")
    rows=[];requirements=[]
    for i,key in enumerate(steps):
        method=METHODS[key]
        rows.append({"index":i,"method":key,"family":method["family"],"owner":method["owner"],
                     "state":"UNVERIFIED","runnable":False,"reason":"Native route and selected assets must be qualified"})
        for d in method["data"]:
            if d not in requirements:requirements.append(dict(d))
    spec={"version":VERSION,"domain":domain.strip(),"goals":goals,"teacher":teacher,
          "base_parameters":base_parameters,"target_parameters":target_parameters,"target_bytes":target_bytes,
          "available_bytes":available_bytes,"steps":rows,"data_requirements":requirements,
          "blockers":blockers,"state":"PROPOSAL_ONLY","runnable":False,"training_authorized":False}
    return dict(spec,proposal_id=digest(spec))
