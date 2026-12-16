"""ST03.2/3 native Qwen3 physical structure reconstruction.

Explicit selected indices only; no automatic selection or quality authorization.
Fresh native model with exact remapped tensors; input model is not modified.
"""
from copy import deepcopy
from pathlib import Path
import re
from ...contracts import digest, require
from ..training import _files, _parameter_digest

LAYER=re.compile(r"^model\.layers\.(\d+)\.(.+)$")

def _check(model,kind,keep,limit):
    import torch
    require(model.config.model_type==kind,"architecture unsupported")
    require(type(keep) is tuple and 0<len(keep)<limit and all(type(i) is int and 0<=i<limit for i in keep)
            and tuple(sorted(set(keep)))==keep,"ordered unique proper subset required")
    require(all(p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters()),"CPU FP32 required")
    require(not getattr(model,"peft_config",None) and not getattr(model.config,"quantization_config",None),"plain base required")
    cfg=model.config
    require(cfg.num_attention_heads>=cfg.num_key_value_heads>0 and cfg.num_attention_heads%cfg.num_key_value_heads==0,"GQA mismatch")
    if kind=="qwen3":
        require(all(x=="full_attention" for x in cfg.layer_types),"nonuniform attention unsupported")
    else:
        require(not getattr(cfg,"use_sliding_window",False),"sliding-window MoE unsupported")
    return deepcopy(cfg)

def _reconstruct(model,cfg,map_tensor):
    import torch
    before=(_parameter_digest(model,True),_parameter_digest(model,False))
    with torch.random.fork_rng(devices=[]):
        new=type(model)(cfg).cpu().eval()
    old=model.state_dict(); target=new.state_dict(); mapped={}
    for name,value in target.items():
        source=map_tensor(name,old)
        require(source.shape==value.shape and source.dtype==value.dtype,"tensor shape/dtype mismatch: "+name)
        mapped[name]=source
    new.load_state_dict(mapped,strict=True)
    require(before==(_parameter_digest(model,True),_parameter_digest(model,False)),"base changed")
    a=sum(p.numel() for p in model.parameters());b=sum(p.numel() for p in new.parameters())
    require(0<b<a,"no physical parameter reduction")
    tied=model.get_input_embeddings().weight.data_ptr()==model.get_output_embeddings().weight.data_ptr()
    require(tied==(new.get_input_embeddings().weight.data_ptr()==new.get_output_embeddings().weight.data_ptr()),"embedding tie changed")
    return new,{"before_parameters":a,"after_parameters":b,"removed_parameters":a-b,"tied_embeddings":tied,
                "physical_reduction":True,"base_unchanged":True}

def prune_dense_depth(model,keep_layers):
    cfg=_check(model,"qwen3",keep_layers,model.config.num_hidden_layers)
    cfg.num_hidden_layers=len(keep_layers)
    cfg.layer_types=[cfg.layer_types[i] for i in keep_layers]
    def mapping(name,old):
        m=LAYER.match(name)
        return old[f"model.layers.{keep_layers[int(m.group(1))]}.{m.group(2)}"] if m else old[name]
    new,report=_reconstruct(model,cfg,mapping)
    return new,{**report,"method":"dense_depth","kept_layers":list(keep_layers),"quality_qualified":False}

def prune_moe_experts(model,keep_experts):
    import torch
    cfg=_check(model,"qwen3_moe",keep_experts,model.config.num_experts)
    require(len(keep_experts)>=cfg.num_experts_per_tok>0,"cannot retain fewer experts than top-k")
    require(not cfg.mlp_only_layers and cfg.decoder_sparse_step==1 and not getattr(cfg,"shared_expert_intermediate_size",0),
            "mixed/shared expert architecture unsupported")
    old_count=cfg.num_experts
    cfg.num_experts=len(keep_experts)
    ids=torch.tensor(keep_experts,dtype=torch.long)
    suffixes=(".mlp.experts.gate_up_proj",".mlp.experts.down_proj",".mlp.gate.weight")
    for i in range(cfg.num_hidden_layers):
        for suffix in suffixes:
            name=f"model.layers.{i}"+suffix
            require(name in model.state_dict() and model.state_dict()[name].shape[0]==old_count,"expert axis mismatch")
    def mapping(name,old):
        return old[name].index_select(0,ids) if name.endswith(suffixes) else old[name]
    new,report=_reconstruct(model,cfg,mapping)
    return new,{**report,"method":"moe_expert","kept_experts":list(keep_experts),
                "old_to_new":{str(old):new for new,old in enumerate(keep_experts)},
                "top_k":cfg.num_experts_per_tok,"quality_qualified":False}

def export_pruned_cpu(model,tokenizer,path,prompt,report):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    path=Path(path);require(not path.exists(),"existing export")
    require(report["physical_reduction"] and report["after_parameters"]==sum(p.numel() for p in model.parameters()),"report mismatch")
    model.save_pretrained(path,safe_serialization=True)
    tokenizer.save_pretrained(path)
    art=digest(_files(path))
    loaded=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True).cpu().eval()
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    inputs=tok(prompt,return_tensors="pt")
    with torch.inference_mode():
        a=model.eval()(**inputs).logits;b=loaded(**inputs).logits
    require(torch.isfinite(b).all().item() and torch.allclose(a,b,atol=1e-6,rtol=1e-5),"reloaded output mismatch")
    require(sum(p.numel() for p in loaded.parameters())==report["after_parameters"],"reloaded count mismatch")
    if loaded.config.model_type=="qwen3_moe":
        with torch.inference_mode():
            routes=loaded(**inputs,output_router_logits=True).router_logits
        require(all(x.shape[-1]==loaded.config.num_experts for x in routes),"reloaded router width mismatch")
    return {**report,"artifact_digest":art,"file_bytes":sum(x["bytes"] for x in _files(path)),
            "finite_reload":True,"logits_shape":list(b.shape),"selected_model_qualified":False}
