"""Header-only model structure report; stored elements are not unique parameters."""
from collections import defaultdict
from math import prod
from pathlib import Path
import re,struct
from ..contracts import require,read_json,digest,loads
from .registry import register_local,MAX_HEADER

VERSION="studio-inspector-v1"
DTYPE_BYTES={"F64":8,"F32":4,"F16":2,"BF16":2,"I64":8,"I32":4,"I16":2,"I8":1,"U8":1,"BOOL":1,"U16":2,"U32":4,"U64":8}
LAYER=re.compile(r"(?:^|\.)(?:layers|h|blocks|block)\.(\d+)(?:\.|$)")
EXPERT=re.compile(r"(?:^|\.)experts\.(\d+)(?:\.|$)")
LORA={"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj","c_attn","c_proj","query","key","value","out_proj","fc1","fc2"}

def _category(name):
    n=name.lower();parts=n.split(".")
    if "experts" in parts or "shared_experts" in parts or "shared_expert" in parts:return "experts"
    if any(x in parts for x in ("self_attn","attention","attn","cross_attn","encoder_attn")):return "attention"
    if any(x in parts for x in ("mlp","ffn","feed_forward","feedforward")) or any(x in parts for x in ("fc1","fc2","gate_proj","up_proj","down_proj")):return "ffn"
    if any(x in parts for x in ("embed_tokens","embeddings","wte","word_embeddings","embed_positions","wpe")):return "embedding"
    if any(x in parts for x in ("lm_head","output_projection")):return "output"
    if any("norm" in x for x in parts):return "normalization"
    return "other"

def _header(path):
    with path.open("rb") as stream:
        raw=stream.read(8);require(len(raw)==8,"truncated tensor header")
        size=struct.unpack("<Q",raw)[0]
        require(0<size<=MAX_HEADER and size<=path.stat().st_size-8,"invalid tensor header size")
        data=stream.read(size);require(len(data)==size,"truncated tensor header")
    h=loads(data.decode("utf-8"));require(type(h) is dict,"invalid header object")
    payload=path.stat().st_size-8-size
    intervals=[]
    for name,v in h.items():
        if name=="__metadata__":continue
        require(type(v) is dict and type(v.get("shape")) is list and len(v["shape"])<=32 and all(type(x) is int and 0<=x<=2**40 for x in v["shape"]),"invalid tensor shape")
        offsets=v.get("data_offsets");dt=v.get("dtype")
        require(type(offsets) is list and len(offsets)==2 and all(type(x) is int for x in offsets) and 0<=offsets[0]<=offsets[1]<=payload,"invalid tensor offsets")
        count=prod(v["shape"]);width=DTYPE_BYTES.get(dt) if isinstance(dt,str) else None
        require(isinstance(dt,str) and (width is None or offsets[1]-offsets[0]==count*width),"tensor size mismatch")
        intervals.append(tuple(offsets))
        yield name,count,offsets[1]-offsets[0],dt,v["shape"]
    end=0
    for a,b in sorted(intervals):
        require(a==end,"overlap or hole in tensor payload");end=b
    require(end==payload,"unmapped tensor payload")

def inspect_structure(path,*,available_bytes=None):
    require(available_bytes is None or type(available_bytes) is int and available_bytes>0,"invalid available bytes")
    root=Path(path).resolve(strict=True);meta=register_local(root)
    config=read_json(root/"config.json") if (root/"config.json").is_file() else {}
    cfg=config.get("text_config") if isinstance(config.get("text_config"),dict) else config
    def first(*names):
        return next((cfg[k] for k in names if type(cfg.get(k)) is int and cfg[k]>0),None)
    structure={"model_type":cfg.get("model_type",config.get("model_type")),"architectures":meta["architectures"],
               "layers":first("num_hidden_layers","n_layer","num_layers"),"hidden_size":first("hidden_size","n_embd","d_model"),
               "attention_heads":first("num_attention_heads","n_head"),"kv_heads":first("num_key_value_heads"),
               "intermediate_size":first("intermediate_size","ffn_dim","n_inner"),
               "experts":first("num_local_experts","num_experts","n_routed_experts"),
               "experts_per_token":first("num_experts_per_tok","num_experts_per_token","moe_top_k"),
               "context":first("max_position_embeddings","n_positions","max_sequence_length"),
               "tie_word_embeddings":cfg.get("tie_word_embeddings") if type(cfg.get("tie_word_embeddings")) is bool else None}
    groups=defaultdict(lambda:{"tensor_count":0,"stored_elements":0,"payload_bytes":0})
    layer_groups=defaultdict(int);expert_ids=set();lora=set();names=set();issues=[]
    quant=bool(cfg.get("quantization_config") or config.get("quantization_config"))
    if meta["inspection_issues"]:issues.append("REGISTRY_HEADER_ISSUES")
    if meta["missing_shards"]:issues.append("MISSING_SHARDS")
    if not meta["weights"]:issues.append("NO_WEIGHTS")
    if not config:issues.append("CONFIG_MISSING")
    if config.get("auto_map"):issues.append("REMOTE_CODE_DECLARED")
    complete=bool(meta["weights"]) and set(meta["formats"])=={"safetensors"} and not meta["inspection_issues"] and not meta["missing_shards"]
    if complete:
        try:
            for w in meta["weights"]:
                for name,count,nbytes,dt,shape in _header(root/w["name"]):
                    require(name not in names,"duplicate tensor name across shards");names.add(name)
                    cat=_category(name);g=groups[cat];g["tensor_count"]+=1;g["stored_elements"]+=count;g["payload_bytes"]+=nbytes
                    match=LAYER.search(name)
                    if match:layer_groups[name[:match.end()]]+=count
                    ex=EXPERT.search(name)
                    if ex:expert_ids.add(int(ex.group(1)))
                    parts=name.split(".")
                    if len(parts)>=2 and parts[-1]=="weight" and len(shape)==2 and parts[-2] in LORA:lora.add(parts[-2])
                    if dt not in {"F64","F32","F16","BF16"} or any(x in parts for x in ("qweight","qzeros","scales","weight_scale")):quant=True
            index=root/"model.safetensors.index.json"
            if index.is_file():
                mapping=read_json(index)["weight_map"]
                require(set(mapping)==names,"shard index tensor set mismatch")
                # Verify index assignment, not only the union.
                for w in meta["weights"]:
                    require(all(mapping.get(name)==w["name"] for name,*_ in _header(root/w["name"])),"shard index assignment mismatch")
            require(bool(names),"no tensors")
        except (ValueError,TypeError,KeyError,OSError,UnicodeError,struct.error) as exc:
            complete=False;issues.append("TENSOR_METADATA_INVALID:"+str(exc)[:200])
    else:issues.append("TENSOR_DISTRIBUTION_UNAVAILABLE")
    total=sum(v["stored_elements"] for v in groups.values()) if complete else None
    payload=sum(v["payload_bytes"] for v in groups.values()) if complete else None
    distribution=[{"module":k,**v} for k,v in sorted(groups.items())] if complete else []
    observed_moe=bool(expert_ids) or (complete and "experts" in groups)
    structure["family"]="MOE" if structure["experts"] or observed_moe else "DENSE_OR_UNSPECIFIED"
    structure["observed_expert_indices"]=sorted(expert_ids) if complete else []
    estimates={p:total*w for p,w in (("fp32",4),("fp16",2),("bf16",2))} if total is not None and not quant else {}
    options=[]
    for method in ("response_kd","lora_sft","structured_prune","ptq"):
        reasons=[]
        if not complete:reasons.append("COMPLETE_FLOATING_TENSOR_METADATA_REQUIRED")
        if quant:reasons.append("QUANTIZED_OR_NON_FLOAT_STORAGE_REQUIRES_BACKEND_CHECK")
        if config.get("auto_map"):reasons.append("REMOTE_CODE_UNVERIFIED")
        if not config:reasons.append("ARCHITECTURE_CONFIG_UNKNOWN")
        if method=="lora_sft" and not lora:reasons.append("LORA_TARGETS_NOT_OBSERVED")
        if method=="structured_prune" and not layer_groups:reasons.append("LAYER_STRUCTURE_NOT_OBSERVED")
        if available_bytes is not None and estimates.get("fp16",0)>available_bytes:reasons.append("FP16_WEIGHT_ESTIMATE_EXCEEDS_BUDGET")
        options.append({"method":method,"state":"UNKNOWN" if reasons else "CANDIDATE_METADATA_ONLY","reasons":reasons+["NATIVE_ROUTE_NOT_RUN"],"runnable":False})
    report={"version":VERSION,"registry_digest":meta["registry_digest"],"model_id":meta["model_id"],
            "scope":"HEADER_METADATA_ONLY","state":"COMPLETE_METADATA" if complete else "PARTIAL_METADATA",
            "structure":structure,"formats":meta["formats"],"disk_bytes":sum(w["bytes"] for w in meta["weights"]),
            "stored_elements":total,"tensor_payload_bytes":payload,"unique_parameters":None,"active_parameters":None,
            "quantized_or_non_float":quant if complete or config.get("quantization_config") else None,
            "distribution":distribution,"layer_distribution":[{"layer":k,"stored_elements":v} for k,v in sorted(layer_groups.items())] if complete else [],
            "lora_target_candidates":sorted(lora) if complete else [],"prune_candidates":["layer"]+(["expert"] if observed_moe else []) if complete and layer_groups else [],
            "estimated_weight_bytes":estimates,"available_bytes":available_bytes,"measured_peak_bytes":None,
            "methods":options,"issues":issues,"native_load":"NOT_RUN","runnable":False,"training_authorized":False}
    return dict(report,inspection_digest=digest(report))
