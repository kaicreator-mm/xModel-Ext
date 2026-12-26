"""Advisory specialization methods; existing RecipeDefinition is the only execution contract."""
from dataclasses import dataclass,asdict
from math import isfinite
from types import MappingProxyType
from .legacy import require,digest,canonical,loads
from .recipe import CAPABILITIES,FieldError

VERSION="specialization-method-pool-v1"
DATA=MappingProxyType({
 "none":("none","NONE"),
 "supervision":("FIT","SUPERVISION_CANDIDATE"),
 "corpus_text":("FIT","CORPUS_TEXT_ADAPTER_REQUIRED"),
 "preference":("FIT","PREFERENCE_ADAPTER_REQUIRED"),
 "reward_tasks":("FIT","REWARD_TASK_ADAPTER_REQUIRED"),
 "calibration":("FIT","REPRESENTATIVE_INPUTS_ONLY"),
})
TEACHER_OUTPUTS=("responses","verified_explanations","logits","hidden_states")
# UI/Recipe proposals only; concrete backend mappings and actual valid ranges
# are established in the corresponding native adapter task.
PARAMETERS=MappingProxyType({
 "rank":("integer",1,64,8),"learning_rate":("number",1e-8,1.0,2e-4),
 "max_steps":("integer",1,1000000,100),"temperature":("number",.1,20.0,2.0),
 "kd_weight":("number",0.0,1.0,.5),"prune_fraction":("number",.01,.9,.2),
 "calibration_samples":("integer",1,100000,128),"weight_bits":("integer",2,16,4),
})
PRESETS=MappingProxyType({
 "response_kd":("learning_rate","max_steps"),"sequence_kd":("learning_rate","max_steps"),
 "logits_kd":("temperature","kd_weight","learning_rate","max_steps"),
 "full_sft":("learning_rate","max_steps"),"lora_sft":("rank","learning_rate","max_steps"),
 "qlora":("rank","learning_rate","max_steps"),"selective_training":("learning_rate","max_steps"),
 "dapt":("learning_rate","max_steps"),"tapt":("learning_rate","max_steps"),
 "importance":("calibration_samples",),"layer_prune":("prune_fraction",),
 "ffn_prune":("prune_fraction","calibration_samples"),"head_prune":("prune_fraction","calibration_samples"),
 "expert_prune":("prune_fraction","calibration_samples"),"iterative_prune":("prune_fraction","calibration_samples"),
 "rtn":("weight_bits",),"gptq":("weight_bits","calibration_samples"),"awq":("weight_bits","calibration_samples"),
 "importance_matrix":("calibration_samples",),"mixed_precision":("calibration_samples",),
})
def parameter_spec(method_id):
    return {k:{"type":PARAMETERS[k][0],"minimum":PARAMETERS[k][1],"maximum":PARAMETERS[k][2],"default":PARAMETERS[k][3]} for k in PRESETS.get(method_id,())}

# Native training-spec bounds (adapters/training/full_sft.py FullSFTSpec and
# recipe.native_parameter), kept separate from advisory method_pool ranges above.
NATIVE_TRAINING_LIMITS=MappingProxyType({
 "rank":MappingProxyType({"type":"integer","minimum":1,"maximum":64}),
 "learning_rate":MappingProxyType({"type":"number","exclusiveMinimum":0,"maximum":1.0}),
 "max_steps":MappingProxyType({"type":"integer","minimum":1,"maximum":1000000}),
})

# LoRA runtime settings consumed natively or derived by adapters but not wired as
# training.lora_sft Recipe v1 parameters. Sources name the actual code owners.
_LORA_UNWIRED_FACTS=(
 {"name":"alpha","field":"alpha","native_parameter":"lora_alpha","type":"integer","default":None,
  "value_rule":"2 * rank","reason":"derived_from_rank_in_native_LoraConfig_not_in_recipe_schema",
  "source":"LoraConfig(lora_alpha=2*rank) in workflow/df13_cuda.py, workflow/df13_arms.py and adapters/training/efficient.py"},
 {"name":"dropout","field":"dropout","native_parameter":"lora_dropout","type":"number","default":0.0,
  "range":{"type":"number","minimum":0.0,"maximum":1.0},
  "reason":"fixed_by_native_LoraConfig_not_overridable_via_recipe_v1",
  "source":"LoraConfig(lora_dropout=0.0) in workflow/df13_cuda.py, workflow/df13_arms.py and adapters/training/efficient.py"},
 {"name":"target_modules","field":"target_modules","native_parameter":"target_modules","type":"list[string]",
  "default":["down_proj","gate_proj","k_proj","o_proj","q_proj","up_proj","v_proj"],
  "reason":"candidate_suffixes_intersected_with_student_linear_modules_at_plan_time_not_recipe_parameter",
  "source":"workflow/df13_arms.py LORA_SUFFIXES and meta_layout linear-module intersection"},
 {"name":"dtype","field":"dtype","native_parameter":"dtype","type":"string","default":None,
  "options":["float32","float16","bfloat16"],
  "reason":"route_and_hardware_preflight_dependent_not_recipe_parameter_and_no_bf16_assumed",
  "source":"workflow/df13_arms.py ROUTE_SUFFIX/train_route and workflow/df13_cuda.py cuda_preflight"},
 {"name":"max_length","field":"max_length","native_parameter":"max_length","type":"integer","default":128,
  "range":{"type":"integer","minimum":8,"maximum":4096},
  "reason":"native_TrainingSpec_and_FullSFTSpec_field_absent_from_training_lora_sft_capability_params",
  "source":"adapters/training/full_sft.py FullSFTSpec.max_length and workflow/df13_arms.py TrainingSpec"},
)

def native_training_ranges():
    """Return fresh native training range specs (distinct from advisory ranges)."""
    return {k:{rk:rv for rk,rv in item.items()} for k,item in NATIVE_TRAINING_LIMITS.items()}

def lora_unwired_parameters():
    """Fresh descriptions of LoRA parameters not wired through Recipe v1 inputs."""
    items={}
    for raw in _LORA_UNWIRED_FACTS:
        item=loads(canonical(dict(raw)).decode())
        item.update({"read_only":True,"editable":False,"native_wired":False,"recipe_wired":False,
                     "in_recipe_schema":False,"native_consumed":True,
                     "value":item["default"],"default_source":item["source"],
                     "sources":{"default":item["source"],"range":item["source"]}})
        if item.get("range"):
            for bound in ("minimum","maximum","exclusiveMinimum"):
                if bound in item["range"]:
                    item[bound]=item["range"][bound]
        items[item["field"]]=item
    return items

def _method_range(item):
    return {k:item[k] for k in ("type","minimum","maximum")}

def resolve_parameters(method_id,parameters):
    require(method_id in METHODS,"unknown method")
    if parameters is None:
        parameters={}
    elif type(parameters) is not dict:
        raise FieldError("parameters","invalid method parameters",None,code="INVALID_METHOD_PARAMETERS")
    spec=parameter_spec(method_id)
    errors=[]
    for key in sorted((k for k in parameters if k not in spec),key=lambda k:str(k)):
        errors.append(FieldError(key,"unsupported advisory parameter (unknown field)",None,
                                 code="UNKNOWN_PARAMETER",allowed=sorted(spec)))
    result={}
    for key,item in spec.items():
        v=parameters.get(key,item["default"])
        rng=_method_range(item)
        type_ok=(type(v) is int) if item["type"]=="integer" else (type(v) in (int,float) and isfinite(v))
        if not type_ok:
            errors.append(FieldError(key,"invalid parameter type",rng,code="INVALID_PARAMETER_TYPE"))
        elif not item["minimum"]<=v<=item["maximum"]:
            errors.append(FieldError(key,"parameter out of proposal range",rng,code="PARAMETER_OUT_OF_RANGE"))
        else:
            result[key]=v
    if errors:
        raise FieldError.from_errors(errors)
    return result


@dataclass(frozen=True,slots=True)
class MethodDefinition:
    method_id:str
    owner:str
    priority:str
    teacher_output:str
    data_purpose:str
    backend_candidate:str
    existing_capabilities:tuple[str,...]=()
    def __post_init__(self):
        require(isinstance(self.method_id,str) and self.method_id.isidentifier(),"invalid method id")
        require(isinstance(self.owner,str) and self.owner[:4] in {"ST01","ST02","ST03","ST04"} and self.owner[4:] in {".1",".2",".3",".4"},"invalid owner")
        require(self.priority in {"P0","P1","P2"},"invalid priority")
        require(self.teacher_output in ("none",*TEACHER_OUTPUTS),"invalid teacher output")
        require(self.data_purpose in DATA,"invalid data purpose")
        require(isinstance(self.backend_candidate,str) and bool(self.backend_candidate.strip()),"missing backend candidate")
        require(type(self.existing_capabilities) is tuple and all(x in CAPABILITIES for x in self.existing_capabilities),"unknown existing capability")
    @property
    def family(self):
        return {"ST01":"distillation","ST02":"fine_tuning","ST03":"pruning","ST04":"quantization"}[self.owner[:4]]
    def public(self):
        role,view=DATA[self.data_purpose]
        return {**asdict(self),"existing_capabilities":list(self.existing_capabilities),"family":self.family,"data_role":role,"data_view":view,
                "parameter_schema":parameter_spec(self.method_id),"parameter_scope":"ADVISORY_NOT_NATIVE_MAPPING",
                "output_kind":{"distillation":"TRAINING_CANDIDATE_OR_MODEL","fine_tuning":"MODEL_OR_ADAPTER","pruning":"STRUCTURE_PLAN_OR_MODEL","quantization":"CALIBRATION_OR_DEPLOYMENT_ARTIFACT"}[self.family],
                "evaluation_metrics":{"distillation":["domain_quality","retention","teacher_student_comparison"],"fine_tuning":["domain_quality","retention","trainable_parameters"],"pruning":["physical_parameters","domain_quality","retention","reload"],"quantization":["artifact_bytes","domain_quality","reload","runtime"]}[self.family],
                "state":"CANDIDATE_ONLY","runnable":False,"native_verified":False}

def build_catalog(definitions):
    registry={}
    for m in definitions:
        require(isinstance(m,MethodDefinition) and m.method_id not in registry,"duplicate/invalid method")
        registry[m.method_id]=m
    return MappingProxyType(registry)

METHODS=build_catalog((
    MethodDefinition("response_kd","ST01.2","P0","responses","supervision","DeepSeek Flash / G01 + T01",("generation.teacher_response","training.lora_sft",)),
    MethodDefinition("sequence_kd","ST01.2","P0","responses","supervision","G01 + TRL/PEFT",("generation.teacher_response","training.lora_sft",)),
    MethodDefinition("explanation_kd","ST01.2","P0","verified_explanations","supervision","DeepSeek Flash / local teacher; verifier",()),
    MethodDefinition("logits_kd","ST01.3","P0","logits","supervision","TRL DistillationTrainer / compatible native trainer",()),
    MethodDefinition("gkd","ST01.4","P1","logits","supervision","TRL / DistillKit candidate",()),
    MethodDefinition("feature_kd","ST01.4","P1","hidden_states","supervision","ModelOpt / native trainer candidate",()),
    MethodDefinition("progressive_kd","ST01.4","P1","responses","supervision","Recipe composition",()),
    MethodDefinition("multi_teacher_kd","ST01.4","P1","responses","supervision","G01 composition candidate",()),
    MethodDefinition("self_kd","ST01.4","P2","responses","supervision","native trainer candidate",()),
    MethodDefinition("full_sft","ST02.1","P0","none","supervision","Transformers / TRL",()),
    MethodDefinition("lora_sft","ST02.2","P0","none","supervision","TRL / PEFT",("training.lora_sft",)),
    MethodDefinition("qlora","ST02.2","P0","none","supervision","PEFT / bitsandbytes",()),
    MethodDefinition("selective_training","ST02.2","P0","none","supervision","Transformers / PEFT",()),
    MethodDefinition("dapt","ST02.3","P0","none","corpus_text","Transformers causal LM",()),
    MethodDefinition("tapt","ST02.3","P0","none","corpus_text","Transformers causal LM",()),
    MethodDefinition("dpo","ST02.4","P1","none","preference","TRL candidate",()),
    MethodDefinition("orpo","ST02.4","P1","none","preference","TRL candidate",()),
    MethodDefinition("dora","ST02.4","P1","none","supervision","PEFT candidate",()),
    MethodDefinition("adalora","ST02.4","P1","none","supervision","PEFT candidate",()),
    MethodDefinition("trainable_tokens","ST02.4","P1","none","supervision","PEFT candidate",()),
    MethodDefinition("adapter_composition","ST02.4","P1","none","supervision","PEFT candidate",()),
    MethodDefinition("grpo","ST02.4","P2","none","reward_tasks","TRL candidate",()),
    MethodDefinition("importance","ST03.1","P0","none","calibration","native tensor statistics / ModelOpt",()),
    MethodDefinition("layer_prune","ST03.2","P0","none","calibration","ModelOpt / architecture adapter",()),
    MethodDefinition("ffn_prune","ST03.2","P0","none","calibration","ModelOpt / architecture adapter",()),
    MethodDefinition("head_prune","ST03.2","P0","none","calibration","ModelOpt / architecture adapter",()),
    MethodDefinition("expert_prune","ST03.3","P0","none","calibration","ModelOpt / native MoE adapter",()),
    MethodDefinition("iterative_prune","ST03.4","P0","none","calibration","Recipe composition",()),
    MethodDefinition("prune_recovery","ST03.4","P0","responses","supervision","Recipe composition",()),
    MethodDefinition("joint_depth_width","ST03.4","P1","none","calibration","ModelOpt candidate",()),
    MethodDefinition("sparsity","ST03.4","P2","none","calibration","native backend candidate",()),
    MethodDefinition("architecture_search","ST03.4","P2","none","calibration","research candidate",()),
    MethodDefinition("rtn","ST04.2","P0","none","none","native quantizer / llama.cpp",()),
    MethodDefinition("int8_ptq","ST04.2","P0","none","calibration","native PTQ / LLM Compressor",()),
    MethodDefinition("int4_ptq","ST04.2","P0","none","calibration","native PTQ / LLM Compressor",()),
    MethodDefinition("gptq","ST04.2","P0","none","calibration","LLM Compressor candidate",()),
    MethodDefinition("awq","ST04.2","P0","none","calibration","LLM Compressor candidate",()),
    MethodDefinition("gguf_q8","ST04.2","P0","none","none","llama.cpp candidate",()),
    MethodDefinition("gguf_q4","ST04.2","P0","none","none","llama.cpp candidate",()),
    MethodDefinition("importance_matrix","ST04.3","P0","none","calibration","llama.cpp candidate",()),
    MethodDefinition("mixed_precision","ST04.3","P0","none","calibration","LLM Compressor / ModelOpt candidate",()),
    MethodDefinition("autoround","ST04.4","P1","none","calibration","AutoRound / LLM Compressor candidate",()),
    MethodDefinition("smoothquant","ST04.4","P1","none","calibration","LLM Compressor / ModelOpt candidate",()),
    MethodDefinition("qat","ST04.4","P1","none","supervision","native QAT / ModelOpt candidate",()),
    MethodDefinition("kv_quant","ST04.4","P1","none","calibration","runtime-specific candidate",()),
    MethodDefinition("lowbit_2_3","ST04.4","P2","none","calibration","llama.cpp / native candidate",()),
))

def catalog():
    methods=[m.public() for m in METHODS.values()]
    body={"version":VERSION,"scope":"METHOD_CATALOG_ONLY","methods":methods,"execution_contract":"RecipeDefinition","runnable":False,"training_authorized":False}
    return {**body,"catalog_digest":digest(body)}

def preflight(method_id,*,teacher="none",teacher_outputs=(),architecture="unknown",data_purposes=(),device="unknown",parameters=None):
    require(method_id in METHODS,"unknown method")
    require(teacher in {"none","deepseek-flash","local","other_hosted"},"unknown teacher")
    require(type(teacher_outputs) in (list,tuple) and all(x in TEACHER_OUTPUTS for x in teacher_outputs),"invalid teacher outputs")
    require(type(data_purposes) in (list,tuple) and all(x in DATA and x!="none" for x in data_purposes),"invalid data purposes")
    require(architecture in {"dense","moe","unknown"} and device in {"cpu","v100","other_gpu","unknown"},"invalid metadata")
    m=METHODS[method_id];reasons=[]
    resolved=resolve_parameters(method_id,parameters)
    if m.teacher_output!="none":
        if teacher=="none":reasons.append("TEACHER_REQUIRED")
        elif teacher=="deepseek-flash" and m.teacher_output in {"logits","hidden_states"}:reasons.append("HOSTED_ROUTE_DOES_NOT_EXPOSE_REQUIRED_OUTPUT")
        elif m.teacher_output not in teacher_outputs:reasons.append("REQUIRED_TEACHER_OUTPUT_NOT_WITNESSED")
    if m.data_purpose!="none" and m.data_purpose not in data_purposes:reasons.append("REQUIRED_DATA_VIEW_NOT_DECLARED")
    if method_id=="expert_prune" and architecture!="moe":reasons.append("MOE_STRUCTURE_REQUIRED")
    if architecture=="unknown":reasons.append("MODEL_STRUCTURE_UNKNOWN")
    if device=="unknown":reasons.append("DEVICE_UNKNOWN")
    if method_id in {"qlora","gptq","awq","kv_quant","mixed_precision"}:reasons.append("BACKEND_HARDWARE_SUPPORT_UNVERIFIED")
    body={"version":VERSION,"scope":"METHOD_PREFLIGHT_ONLY","method":m.public(),"teacher":teacher,"teacher_outputs":sorted(set(teacher_outputs)),
          "architecture":architecture,"data_purposes":sorted(set(data_purposes)),"device":device,"parameters":resolved,"state":"BLOCKED_METADATA" if reasons else "CANDIDATE_METADATA_ONLY",
          "reasons":reasons+["NATIVE_ROUTE_AND_RECIPE_NOT_AUTHENTICATED"],"runnable":False,"training_authorized":False}
    return {**body,"preflight_digest":digest(body)}

# R6 04A MethodRevision + Preset -> ranged, conflict-aware, non-executing schema.
# Lazy imports keep this advisory catalog import cycle-free; catalog() above is unchanged.
def method_schema(method_revision,preset=None,**options):
    from .methods import method_schema as _build
    return _build(method_revision,preset,**options)

def method_draft_from_source(source,**options):
    from .methods import draft_method_from_source as _draft
    return _draft(source,**options)

def method_revision_from_draft(draft,**options):
    from .methods import method_revision_from_draft as _from_draft
    return _from_draft(draft,**options)
