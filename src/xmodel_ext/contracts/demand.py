"""Recipe-derived data requirements and editable domain templates.

Data plans are not training authority. Only synthetic FIT supervision is sent
to the existing builder; calibration and reference requirements are separate.
"""
from .legacy import require, digest, loads
from .recipe import RecipeDefinition
from .studio import plan_goal

VERSION="studio-demand-v1"
PRESETS={
    "translation":{"schema":"translation","domain":"中缅翻译","brief":"Produce accurate, natural domain translations; preserve names, numbers, polarity and terminology.",
                   "strata":[("everyday","常见日常场景",24),("domain_terms","领域术语与专业表达",12),("hard","否定、歧义、数字与困难句式",8)]},
    "instruction":{"schema":"instruction","domain":"领域问答","brief":"Produce grounded, self-contained synthetic task examples. Include concise correct responses and explicit uncertainty where appropriate.",
                   "strata":[("common","高频任务与常见问题",32),("domain","专业知识与领域操作",16),("hard","复杂条件、歧义及错误前提",8)]}
}
def requirement_catalog():
    """Describe supported planning roles without promising an execution route."""
    return [
        {"purpose":"supervision","role":"FIT","schema":["translation","instruction"],"generation":"CANDIDATE_ONLY"},
        {"purpose":"preference","role":"FIT","schema":["prompt_chosen_rejected"],"generation":"NOT_IMPLEMENTED_DF03"},
        {"purpose":"calibration","role":"FIT","schema":["representative_inputs"],"generation":"EXISTING_INPUTS_ONLY"},
        {"purpose":"evaluation_reference","role":"DEV_SELECTION","schema":["task_reference"],"generation":"NOT_ALLOWED_BY_FACTORY"},
        {"purpose":"retention","role":"RETENTION","schema":["task_reference"],"generation":"NOT_ALLOWED_BY_FACTORY"},
        {"purpose":"independent_reference","role":"INDEPENDENT_EVAL","schema":["task_reference"],"generation":"NOT_ALLOWED_BY_FACTORY"},
    ]

def templates():
    return [{"id":k,"schema":v["schema"],"domain":v["domain"],"brief":v["brief"],"strata":[{"id":s,"description":d,"target_groups":n} for s,d,n in v["strata"]]} for k,v in PRESETS.items()]

def _bounded_text(x,n):
    require(isinstance(x,str) and 0<len(x.strip())<=n,"invalid demand text")
    return x.strip()

def _count(x):
    require(type(x) is int and 1<=x<=100000,"invalid target groups")
    return x

def _strata(preset,directions,scale):
    require(preset in PRESETS,"unknown demand preset")
    p=PRESETS[preset]
    require(type(directions) is list,"directions must be a list")
    if p["schema"]=="translation":
        require(1<=len(directions)<=2 and all(x in ("zh-my","my-zh") for x in directions) and len(set(directions))==len(directions),"invalid translation directions")
    else:require(directions==[None],"instruction direction must be null")
    require(type(scale) is int and 1<=scale<=100,"invalid coverage multiplier")
    return [{"id":s+("-"+direction if direction else ""),"description":d,"direction":direction,"target_groups":_count(n*scale)}
            for direction in directions for s,d,n in p["strata"]]

def derive_requirements(recipe,*,domain,preset,directions,scale=1,brief=None):
    """Validated RecipeDefinition is the source for actual declared input ports."""
    require(isinstance(recipe,RecipeDefinition),"validated RecipeDefinition required")
    raw=loads(recipe.canonical_json)
    needs=[]
    teacher=any(s["capability"]=="generation.teacher_response" for s in raw["stages"])
    for key,port in sorted(raw["inputs"].items()):
        if port["type"]!="DatasetManifest":continue
        role=port["role"]
        needs.append({"input":key,"role":role,"view":port["view"],
                      "purpose":"teacher_and_reference_supervision" if role=="FIT" and teacher else "supervision" if role=="FIT" else "evaluation_reference",
                      "schema":PRESETS[preset]["schema"] if preset in PRESETS else None,
                      "source_policy":"EXISTING_OR_SYNTHETIC_CANDIDATE" if role=="FIT" else "EXISTING_REFERENCE_ONLY"})
    return _assemble(domain,preset,directions,scale,brief,needs,recipe.identity,raw["recipe_id"]+"@"+raw["revision"],"VALIDATED_RECIPE")

def derive_proposal(proposal,*,domain,preset,directions,scale=1,brief=None):
    """Recompute the proposal, rejecting edited steps or altered requirements."""
    require(type(proposal) is dict,"proposal required")
    constraints={k:proposal.get(k) for k in ("base_parameters","target_parameters","target_bytes","available_bytes")}
    actual=plan_goal(proposal.get("domain"),proposal.get("goals"),teacher=proposal.get("teacher"),**constraints)
    require(actual==proposal,"proposal identity or contents changed")
    require(domain.strip()==actual["domain"] if isinstance(domain,str) else False,"proposal domain mismatch")
    needs=[]
    for d in actual["data_requirements"]:
        purpose=d["purpose"]; role=d["role"]
        synthesis=role=="FIT" and purpose in {"teacher_supervision","domain_supervision"}
        needs.append({"role":role,"purpose":purpose,"schema":d["schema"],
                      "source_policy":"EXISTING_OR_SYNTHETIC_CANDIDATE" if synthesis else "REPRESENTATIVE_FIT_INPUTS_ONLY" if role=="FIT" else "EXISTING_REFERENCE_ONLY"})
    return _assemble(domain,preset,directions,scale,brief,needs,actual["proposal_id"],"studio:"+actual["proposal_id"],"ADVISORY_PROPOSAL")

def _assemble(domain,preset,directions,scale,brief,needs,source_id,recipe_ref,kind):
    domain=_bounded_text(domain,120);strata=_strata(preset,directions,scale)
    p=PRESETS[preset]
    brief=_bounded_text(brief if brief is not None else p["brief"],3000)
    generation=None
    # Reuse one shared supervision set for multiple compatible consumers.
    if any(n["source_policy"]=="EXISTING_OR_SYNTHETIC_CANDIDATE" for n in needs):
        generation={"domain":domain,"brief":brief,"schema_type":p["schema"],"recipe_ref":recipe_ref,
                    "strata":strata,"budget":min(80,sum(x["target_groups"] for x in strata)),"batch_size":4,"max_tokens":2048}
    spec={"version":VERSION,"source_kind":kind,"source_identity":source_id,"domain":domain,"preset":preset,
          "requirements":needs,"generation":generation,"state":"DEMAND_ONLY","training_authorized":False,"data_admission":"UNKNOWN"}
    return dict(spec,demand_id=digest(spec))
