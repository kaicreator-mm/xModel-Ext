"""ST02.4 advanced training contracts and one native DoRA route."""
from pathlib import Path
from ...contracts import digest,require
from ...contracts.method_pool import METHODS
from .efficient import EfficientSFTSpec
from .full_sft import _train_prepared_sft_cpu

EXTENSIONS={"dpo":"FIT_PREFERENCE_PAIRS","orpo":"FIT_PREFERENCE_PAIRS",
            "dora":"FIT_SUPERVISION","adalora":"FIT_SUPERVISION",
            "trainable_tokens":"FIT_SUPERVISION_AND_TOKEN_IDS",
            "adapter_composition":"EXACT_BASE_AND_ADAPTER_IDENTITIES",
            "grpo":"FIT_REWARD_TASKS_AND_VERIFIER"}

def extension_catalog():
    return [{"method":METHODS[k].public(),"required_input":v,
             "implementation":"NATIVE_PROBE" if k=="dora" else "CANDIDATE_ONLY",
             "runnable":False} for k,v in EXTENSIONS.items()]

def validate_advanced_rows(purpose,rows):
    """Separate candidate data contracts, not preference or reward qualification."""
    schema={"FIT_PREFERENCE_PAIRS":{"id","group","role","prompt","chosen","rejected"},
            "FIT_REWARD_TASKS_AND_VERIFIER":{"id","group","role","prompt","verifier_digest"}}
    require(purpose in schema and type(rows) is list and 0<len(rows)<=10000,"invalid advanced data")
    ids=set()
    for r in rows:
        require(type(r) is dict and set(r)==schema[purpose] and r["role"]=="FIT","invalid FIT advanced schema")
        require(all(isinstance(v,str) and bool(v.strip()) and len(v)<=65536 for v in r.values()),"invalid value")
        require(r["id"] not in ids,"duplicate id");ids.add(r["id"])
        if purpose=="FIT_PREFERENCE_PAIRS":
            require(r["chosen"].strip()!=r["rejected"].strip(),"identical preference responses")
        else:
            v=r["verifier_digest"]
            require(len(v)==64 and all(c in "0123456789abcdef" for c in v),"invalid verifier identity")
    return {"purpose":purpose,"rows":len(rows),"digest":digest(rows),"training_authorized":False}

def train_dora_cpu(spec,model,tokenizer,output_root,*,available_bytes):
    import torch
    from peft import LoraConfig,get_peft_model
    require(isinstance(spec,EfficientSFTSpec) and spec.method=="lora_sft","explicit LoRA target/rank required")
    p=list(model.parameters())
    require(p and all(x.requires_grad and x.device.type=="cpu" and x.dtype==torch.float32 for x in p)
            and not hasattr(model,"peft_config") and not getattr(model.config,"is_encoder_decoder",False),"fresh CPU causal base required")
    require(type(available_bytes) is int and available_bytes>=24*sum(x.numel() for x in p)+512*1024**2,"memory screening blocked")
    require(not Path(output_root).exists(),"existing output")
    modules=dict(model.named_modules())
    require(all(k in modules and isinstance(modules[k],torch.nn.Linear) for k in spec.targets)
            and not any(n.endswith("."+k) for n in modules for k in spec.targets),"exact linear paths required")
    wrapped=get_peft_model(model,LoraConfig(r=spec.rank,lora_alpha=2*spec.rank,lora_dropout=0.,
                  target_modules=list(spec.targets),task_type="CAUSAL_LM",bias="none",use_dora=True))
    actual={n for n,m in wrapped.base_model.model.named_modules() if hasattr(m,"lora_A")}
    require(actual==set(spec.targets),"DoRA targets changed")
    require(any("lora_magnitude_vector" in n and p.requires_grad for n,p in wrapped.named_parameters()),"no magnitude parameter")
    result=_train_prepared_sft_cpu(spec.supervision,wrapped,tokenizer,output_root,
                 route="trl-peft-dora-cpu-v1",identity=digest({"base_spec":spec.identity,"method":"dora"}),artifact_kind="PEFT_ADAPTER")
    return result
