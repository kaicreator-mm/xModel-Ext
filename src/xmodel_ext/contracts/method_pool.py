"""Advisory specialization methods; existing RecipeDefinition is the only execution contract."""
from dataclasses import dataclass,asdict
from types import MappingProxyType
from .legacy import require,digest
from .recipe import CAPABILITIES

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

def preflight(method_id,*,teacher="none",teacher_outputs=(),architecture="unknown",data_purposes=(),device="unknown"):
    require(method_id in METHODS,"unknown method")
    require(teacher in {"none","deepseek-flash","local","other_hosted"},"unknown teacher")
    require(type(teacher_outputs) in (list,tuple) and all(x in TEACHER_OUTPUTS for x in teacher_outputs),"invalid teacher outputs")
    require(type(data_purposes) in (list,tuple) and all(x in DATA and x!="none" for x in data_purposes),"invalid data purposes")
    require(architecture in {"dense","moe","unknown"} and device in {"cpu","v100","other_gpu","unknown"},"invalid metadata")
    m=METHODS[method_id];reasons=[]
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
          "architecture":architecture,"data_purposes":sorted(set(data_purposes)),"device":device,"state":"BLOCKED_METADATA" if reasons else "CANDIDATE_METADATA_ONLY",
          "reasons":reasons+["NATIVE_ROUTE_AND_RECIPE_NOT_AUTHENTICATED"],"runnable":False,"training_authorized":False}
    return {**body,"preflight_digest":digest(body)}
