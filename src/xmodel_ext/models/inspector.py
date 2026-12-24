"""Header-only model structure report; stored elements are not unique parameters."""
from collections import defaultdict
from math import prod
from pathlib import Path
import hashlib,re,struct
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


# ---------------------------------------------------------------------------
# T02B model/layout, LoRA module and tokenizer preflight helpers.
# Metadata-only and local-only: never downloads, executes remote code, loads
# weight values into memory, or allocates a device.
# ---------------------------------------------------------------------------

PREFLIGHT_LORA_SUFFIXES=("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")
TOKENIZER_FILE_NAMES={"special_tokens_map.json","added_tokens.json","vocab.json",
                      "merges.txt","chat_template.jinja"}
UNSAFE_MODEL_SUFFIXES=(".py",".bin",".pt",".pth",".pkl",".so")


def _sha256_file(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def _file_manifest(root):
    # Identical entry format/order to adapters.training._files (used by student_ref).
    entries=[]
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(),"model asset symlink unsupported")
        if path.is_dir():continue
        require(path.is_file(),"invalid model asset entry")
        entries.append({"path":path.relative_to(root).as_posix(),
                        "bytes":path.stat().st_size,"sha256":_sha256_file(path)})
    require(bool(entries),"empty model directory")
    return entries


def model_file_snapshot(path):
    """Exact local file-byte fingerprint plus config/tokenizer/weight file facts.

    content_digest matches df13_arms.student_ref(...).content_digest, so a df13
    plan's budget base_digest/tokenizer_digest can be compared directly.
    """
    out={"ok":False,"path":str(path),"exists":False,"content_digest":None,
         "tokenizer_digest":None,"layout_digest":None,"files":[],"file_count":0,
         "total_bytes":0,"weight_files":[],"has_config":False,"has_tokenizer_json":False,
         "has_tokenizer_config":False,"has_safetensors":False,"unsafe_files":[],
         "config":{},"config_error":None,"issues":[]}
    try:
        root=Path(path).expanduser().resolve(strict=True)
    except (OSError,ValueError) as exc:
        out["error"]="model directory not found: "+str(exc)[:160]
        return out
    out["path"]=str(root)
    if not root.is_dir():
        out["error"]="model path is not a directory"
        return out
    out["exists"]=True
    try:
        files=_file_manifest(root)
    except (OSError,ValueError) as exc:
        out["error"]="model file manifest failed: "+str(exc)[:200]
        return out
    out["files"]=files;out["file_count"]=len(files)
    out["total_bytes"]=sum(f["bytes"] for f in files)
    out["content_digest"]=digest(files)
    names={f["path"] for f in files}
    tok=[f for f in files if f["path"].startswith("tokenizer") or f["path"] in TOKENIZER_FILE_NAMES]
    out["tokenizer_digest"]=digest(tok) if tok else None
    out["has_config"]="config.json" in names
    out["has_tokenizer_json"]="tokenizer.json" in names
    out["has_tokenizer_config"]="tokenizer_config.json" in names
    weights=sorted(n for n in names if n.endswith(".safetensors"))
    out["weight_files"]=weights
    out["has_safetensors"]=bool(weights)
    out["unsafe_files"]=sorted(n for n in names if n.endswith(UNSAFE_MODEL_SUFFIXES))
    if out["has_config"]:
        try:
            cfg=read_json(root/"config.json")
            require(isinstance(cfg,dict),"config.json must be an object")
            out["config"]=cfg
        except (ValueError,TypeError,OSError,UnicodeError) as exc:
            out["config_error"]=str(exc)[:200]
    if not out["has_config"]:out["issues"].append("CONFIG_MISSING")
    if out["config_error"]:out["issues"].append("CONFIG_INVALID_JSON")
    if not weights:out["issues"].append("SAFETENSORS_WEIGHTS_MISSING")
    if not out["has_tokenizer_json"]:out["issues"].append("TOKENIZER_JSON_MISSING")
    if out["unsafe_files"]:out["issues"].append("UNSUPPORTED_MODEL_FILES")
    if out["config"].get("auto_map"):out["issues"].append("REMOTE_CODE_DECLARED")
    if out["config"].get("quantization_config"):out["issues"].append("QUANTIZED_CONFIG_DECLARED")
    # Structural tensor layout digest from headers when every shard header parses.
    tensors,header_error=_read_all_headers(root,weights)
    out["header_error"]=header_error
    if tensors is not None:
        out["layout_digest"]=digest(sorted((n,v["shape"],v["dtype"]) for n,v in tensors.items()))
        out["header_stored_elements"]=sum(v["elements"] for v in tensors.values())
        out["header_tensor_count"]=len(tensors)
        out["header_dtypes"]=sorted({v["dtype"] for v in tensors.values()})
        out["header_module_names"]=sorted(n[:-7] for n in tensors
                                         if n.endswith(".weight") and len(tensors[n]["shape"])==2)
    else:
        out["header_stored_elements"]=None;out["header_tensor_count"]=0
        out["header_dtypes"]=[];out["header_module_names"]=[]
        out["issues"].append("SAFETENSORS_HEADER_UNREADABLE")
    out["ok"]=not any(i in out["issues"] for i in
                      ("CONFIG_MISSING","CONFIG_INVALID_JSON","SAFETENSORS_WEIGHTS_MISSING",
                       "UNSUPPORTED_MODEL_FILES","REMOTE_CODE_DECLARED"))
    return out


def _read_all_headers(root,weight_files):
    tensors={}
    try:
        for name in weight_files:
            for tname,count,nbytes,dt,shape in _header(root/name):
                require(tname not in tensors,"duplicate tensor name across shards")
                tensors[tname]={"shape":[int(x) for x in shape],"dtype":dt,
                                "elements":int(count),"bytes":int(nbytes)}
    except (OSError,ValueError,TypeError,KeyError,struct.error,UnicodeError) as exc:
        return None,str(exc)[:200]
    return tensors,None


def _valid_target_modules(target_modules):
    if not isinstance(target_modules,(list,tuple)) or not target_modules or len(target_modules)>64:
        return "target_modules must be a non-empty list of at most 64 module names"
    for t in target_modules:
        if not isinstance(t,str) or not t or not all(p.isidentifier() for p in t.split(".")):
            return "target_modules entries must be identifier or dotted module names"
    return None


def _match_module(module_name,target):
    # PEFT non-regex list matching: exact module key or dotted suffix.
    return module_name==target or module_name.endswith("."+target)


def inspect_lora_layout(path,*,rank,target_modules=None,default_targets=None,default_target_source=None,snapshot=None):
    """Full matched LoRA module names and trainable parameter counts.

    Uses a meta-device causal LM plus real PEFT LoraConfig when native packages
    are present (no weight values loaded); falls back to safetensors 2D weight
    headers analytically so module discovery still works without native deps.
    """
    out={"ok":False,"error":None,"meta_error":None,"module_source":None,
         "is_encoder_decoder":None,"model_type":None,"base_parameters":None,
         "hidden_size":None,"num_hidden_layers":None,
         "requested_target_modules":list(target_modules) if isinstance(target_modules,(list,tuple)) else target_modules,
         "target_modules":[],"target_modules_explicit":target_modules is not None,
         "target_modules_source":None,"matched_modules":[],"matched_module_count":0,
         "matched_by_target":{},"unmatched_targets":[],
         "available_linear_suffixes":[],"trainable_parameters":None,
         "trainable_parameter_names":[],"trainable_parameters_digest":None,
         "layout_basis":None,"missing_in_checkpoint":None,"layout_reasons":[]}
    if type(rank) is not int or isinstance(rank,bool) or not 1<=rank<=64:
        out["error"]="rank must be an integer in 1..64"
        return out
    if target_modules is not None:
        terr=_valid_target_modules(target_modules)
        if terr:
            out["error"]=terr
            out["target_error"]=terr
            return out
        effective=sorted(set(target_modules))
        out["target_modules_source"]="explicit"
    elif default_targets is not None:
        terr=_valid_target_modules(default_targets)
        if terr:
            out["error"]="invalid plan target_modules: "+terr
            return out
        effective=sorted(set(default_targets))
        out["target_modules_source"]=default_target_source or "plan"
    else:
        effective=None
    out["target_modules"]=effective or []

    root=Path(path)
    if snapshot is None:
        snapshot=model_file_snapshot(root) if root.is_dir() else {"weight_files":[],"header_module_names":[],"config":{}}
    linear_shapes={};model=None;cfg_obj=None
    if out["is_encoder_decoder"] is None and isinstance(snapshot.get("config"),dict):
        cfg_dict=snapshot["config"]
        # An empty/architecture-less config cannot prove causal-LM compatibility.
        if cfg_dict and ("is_encoder_decoder" in cfg_dict or cfg_dict.get("model_type")):
            out["is_encoder_decoder"]=bool(cfg_dict.get("is_encoder_decoder",False))
        out["model_type"]=cfg_dict.get("model_type")
    try:
        import torch
        from accelerate import init_empty_weights
        from transformers import AutoConfig,AutoModelForCausalLM
        cfg_obj=AutoConfig.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
        out["is_encoder_decoder"]=bool(getattr(cfg_obj,"is_encoder_decoder",False))
        out["model_type"]=getattr(cfg_obj,"model_type",None)
        out["hidden_size"]=getattr(cfg_obj,"hidden_size",None)
        out["num_hidden_layers"]=getattr(cfg_obj,"num_hidden_layers",None)
        with init_empty_weights():
            model=AutoModelForCausalLM.from_config(cfg_obj,trust_remote_code=False)
        out["base_parameters"]=int(sum(p.numel() for p in model.parameters()))
        for n,m in model.named_modules():
            w=getattr(m,"weight",None)
            if isinstance(m,torch.nn.Linear) and w is not None and len(w.shape)==2:
                linear_shapes[n]=[int(w.shape[0]),int(w.shape[1])]
        out["module_source"]="META_NN_LINEAR"
    except Exception as exc:
        out["meta_error"]=type(exc).__name__+": "+str(exc)[:200]
        model=None

    module_shapes=linear_shapes
    if not module_shapes and snapshot.get("header_module_names"):
        # Fallback without torch/transformers: 2D safetensors weight shapes.
        tensors,_=_read_all_headers(root,snapshot["weight_files"])
        if tensors is not None:
            module_shapes={n:tensors[n+".weight"]["shape"] for n in snapshot["header_module_names"]
                           if n+".weight" in tensors}
            out["module_source"]="SAFETENSORS_2D_WEIGHT"
    out["available_linear_suffixes"]=sorted({n.rsplit(".",1)[-1] for n in module_shapes})

    if effective is None:
        effective=sorted({n.rsplit(".",1)[-1] for n in module_shapes
                          if n.rsplit(".",1)[-1] in PREFLIGHT_LORA_SUFFIXES})
        out["target_modules"]=effective
        out["target_modules_source"]="default_suffix_intersection"
        out["target_modules_explicit"]=False
    if out["target_modules_source"]=="plan":
        out["target_modules_explicit"]=False

    matched_by={t:sorted(n for n in module_shapes if _match_module(n,t)) for t in effective}
    matched=sorted({n for names in matched_by.values() for n in names})
    out["matched_by_target"]=matched_by
    out["matched_modules"]=matched
    out["matched_module_count"]=len(matched)
    out["unmatched_targets"]=sorted(t for t,names in matched_by.items() if not names)
    out["trainable_parameters"]=0

    if model is not None and linear_shapes and matched and out["is_encoder_decoder"] is False:
        try:
            from peft import LoraConfig,get_peft_model
            from ..adapters.training import trainable_layout_digest
            wrapped=get_peft_model(model,LoraConfig(r=rank,lora_alpha=2*rank,lora_dropout=0.0,
                bias="none",target_modules=list(effective),task_type="CAUSAL_LM"))
            out["trainable_parameters"]=int(sum(p.numel() for p in wrapped.parameters() if p.requires_grad))
            out["trainable_parameter_names"]=sorted(n for n,p in wrapped.named_parameters() if p.requires_grad)
            out["trainable_parameters_digest"]=trainable_layout_digest(wrapped)
            out["layout_basis"]="PEFT_META_LAYOUT"
        except Exception as exc:
            out["meta_error"]=(out["meta_error"]+"; " if out["meta_error"] else "")+"peft: "+type(exc).__name__+": "+str(exc)[:160]

    if out["layout_basis"] is None and matched:
        total=0
        for n in matched:
            a,b=module_shapes[n]
            total+=rank*(a+b)
        out["trainable_parameters"]=int(total)
        out["layout_basis"]="ANALYTIC_LINEAR_WEIGHT_SHAPES"

    if (out.get("layout_basis") and snapshot.get("header_module_names") and linear_shapes):
        present=set(snapshot["header_module_names"])
        out["missing_in_checkpoint"]=sorted(m for m in matched if m not in present)
    # Fail closed: unknown architecture kind or missing layout basis is never causal-verified.
    layout_reasons=[]
    if out["is_encoder_decoder"] is None:layout_reasons.append("ENCODER_DECODER_UNKNOWN")
    elif out["is_encoder_decoder"] is True:layout_reasons.append("CAUSAL_LM_REQUIRED")
    if out["layout_basis"] is None:layout_reasons.append("LORA_LAYOUT_BASIS_UNAVAILABLE")
    out["layout_reasons"]=layout_reasons
    out["ok"]=(bool(module_shapes) and out["is_encoder_decoder"] is False
               and out["layout_basis"] is not None)
    if not out["ok"] and out["error"] is None and layout_reasons:
        out["error"]="LoRA layout fails closed: "+", ".join(layout_reasons)
    return out


def _classify_label_error(message):
    m=message.lower()
    if "missing eos" in m:return "EOS_MISSING"
    if "embedded eos" in m:return "EMBEDDED_EOS"
    if "prompt token prefix mismatch" in m:return "PROMPT_TOKEN_PREFIX_MISMATCH"
    if "empty or overlength completion" in m:return "SEQUENCE_LENGTH_OR_COMPLETION_INVALID"
    if "invalid eos boundary" in m:return "EOS_BOUNDARY_INVALID"
    if "empty training text" in m:return "EMPTY_TRAINING_TEXT"
    return "LABEL_MASK_CONTRACT_FAILED"


def _row_prompt_completion(row,renderer):
    if not isinstance(row,dict):return None,None
    if renderer=="plain-supervision-v1" and "source" in row and "target" in row and "direction" in row:
        direction=row["direction"]
        if not isinstance(direction,str) or not direction:return None,None
        return "["+direction+"] "+str(row["source"])+"\n",str(row["target"])
    if "prompt" in row and "completion" in row:
        return row["prompt"],row["completion"]
    if "source" in row and "target" in row:
        return str(row["source"])+"\n",str(row["target"])
    return None,None


def inspect_tokenizer_contract(path,*,max_length=128,renderer="plain-supervision-v1",
                               sample_rows=None,tokenizer=None,check_headers=True):
    """Local tokenizer load, chat template/renderer, EOS and label-mask checks."""
    from ..adapters.training import prompt_completion_ids
    renderer_map={"plain-supervision-v1":"plain-supervision-v1","plain":"plain-supervision-v1",
                  "chat-template":"chat-template","chat_template":"chat-template","chat":"chat-template"}
    canonical_renderer=renderer_map.get(renderer)
    out={"ok":False,"loaded":False,"load_error":None,"renderer":renderer,
         "canonical_renderer":canonical_renderer,"renderer_supported":canonical_renderer is not None,
         "chat_template_present":False,"chat_template_render_ok":None,"chat_template_error":None,
         "chat_template_used_by_renderer":canonical_renderer=="chat-template",
         "eos_token":None,"eos_token_id":None,"pad_token_id":None,
         "eos_valid":False,"label_mask_valid":False,"sample_source":None,
         "rows_total":0,"rows_checked":0,"rows_passed":0,"row_errors":[],
         "supervised_tokens_total":0,"min_sequence_length":None,"max_sequence_length":None,
         "max_supervised_ratio":None,"reasons":[],"chat_template_reasons":[],
         "eos_reasons":[],"label_mask_reasons":[]}
    tok=tokenizer
    if tok is None:
        try:
            from transformers import AutoTokenizer
            tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
        except Exception as exc:
            out["load_error"]=type(exc).__name__+": "+str(exc)[:200]
            out["reasons"].append("TOKENIZER_LOAD_FAILED")
            out["eos_reasons"].append("TOKENIZER_LOAD_FAILED")
            out["label_mask_reasons"].append("TOKENIZER_LOAD_FAILED")
            out["chat_template_reasons"].append("TOKENIZER_LOAD_FAILED")
            return out
    out["loaded"]=True
    eos=getattr(tok,"eos_token",None);eos_id=getattr(tok,"eos_token_id",None)
    out["eos_token"]=eos if isinstance(eos,str) else None
    out["eos_token_id"]=eos_id if type(eos_id) is int and not isinstance(eos_id,bool) else None
    pad_id=getattr(tok,"pad_token_id",None)
    out["pad_token_id"]=pad_id if type(pad_id) is int and not isinstance(pad_id,bool) else None
    out["eos_valid"]=isinstance(eos,str) and bool(eos) and out["eos_token_id"] is not None
    if not out["eos_valid"]:out["eos_reasons"].append("EOS_MISSING")

    ct=getattr(tok,"chat_template",None)
    ct_present=bool(ct)
    out["chat_template_present"]=ct_present
    if ct_present:
        try:
            rendered=tokenizer_apply(tok,[{"role":"user","content":"x"}],True)
            out["chat_template_render_ok"]=isinstance(rendered,str) and bool(rendered.strip())
            if not out["chat_template_render_ok"]:
                out["chat_template_error"]="chat template rendered empty prompt"
        except Exception as exc:
            out["chat_template_render_ok"]=False
            out["chat_template_error"]=type(exc).__name__+": "+str(exc)[:200]

    if canonical_renderer is None:
        out["chat_template_reasons"].append("RENDERER_UNSUPPORTED")
    elif canonical_renderer=="chat-template":
        if not ct_present:out["chat_template_reasons"].append("CHAT_TEMPLATE_MISSING")
        elif not out["chat_template_render_ok"]:out["chat_template_reasons"].append("CHAT_TEMPLATE_RENDER_FAILED")

    rows=list(sample_rows) if sample_rows else []
    if rows:
        out["sample_source"]="PROVIDED_ROWS"
    else:
        out["sample_source"]="SYNTHETIC_PROBE"
        rows=[{"prompt":"probe prompt\n","completion":"probe target"}]
    out["rows_total"]=len(rows)
    reasons_label=[];reasons_eos=list(out["eos_reasons"])
    lengths=[];sup_total=0
    for idx,row in enumerate(rows[:512]):
        out["rows_checked"]+=1
        prompt,completion=_row_prompt_completion(row,canonical_renderer or "plain-supervision-v1")
        if canonical_renderer=="chat-template" and ct_present and out["chat_template_render_ok"]:
            try:
                source_text=row.get("source",row.get("prompt","")) if isinstance(row,dict) else ""
                prompt=tokenizer_apply(tok,[{"role":"user","content":str(source_text)}],True)
                completion=str(row.get("target",row.get("completion",""))) if isinstance(row,dict) else ""
            except Exception as exc:
                reasons_label.append("CHAT_TEMPLATE_RENDER_FAILED")
                out["row_errors"].append({"row":idx,"code":"CHAT_TEMPLATE_RENDER_FAILED",
                                          "error":str(exc)[:160]})
                continue
        if not isinstance(prompt,str) or not isinstance(completion,str):
            code="TRAINING_TEXT_INVALID"
            reasons_label.append(code)
            out["row_errors"].append({"row":idx,"code":code,"error":"prompt/completion must be strings"})
            continue
        if out["eos_valid"] and ((eos in prompt) or (eos in completion)):
            if "EMBEDDED_EOS" not in reasons_eos:reasons_eos.append("EMBEDDED_EOS")
            out["row_errors"].append({"row":idx,"code":"EMBEDDED_EOS","error":"EOS string inside prompt/completion"})
            continue
        try:
            ids,labels=prompt_completion_ids(tok,prompt,completion,max_length)
        except Exception as exc:
            code=_classify_label_error(str(exc))
            if code=="EOS_MISSING" and code not in reasons_eos:reasons_eos.append(code)
            elif code in ("EMBEDDED_EOS","EOS_BOUNDARY_INVALID"):
                if code not in reasons_eos:reasons_eos.append(code)
            reasons_label.append(code)
            out["row_errors"].append({"row":idx,"code":code,"error":str(exc)[:200]})
            continue
        p_len=len(tok(prompt,add_special_tokens=False)["input_ids"])
        ok=(len(ids)==len(labels) and ids[-1]==out["eos_token_id"] and labels[-1]==out["eos_token_id"]
            and all(l==-100 or l==t for t,l in zip(ids,labels))
            and all(l==-100 for l in labels[:p_len])
            and all(l!=-100 for l in labels[p_len:])
            and sum(1 for l in labels if l!=-100)>0)
        # Simulated padding must mask every added position with -100.
        pad_to=min(max_length,len(ids)+3)
        pad_value=out["pad_token_id"] if out["pad_token_id"] is not None else out["eos_token_id"]
        padded_labels=list(labels)+[-100]*(pad_to-len(labels))
        padded_ids=list(ids)+[pad_value]*(pad_to-len(ids))
        ok=ok and len(padded_labels)==len(padded_ids) and all(l==-100 for l in padded_labels[len(ids):])
        if not ok:
            reasons_label.append("LABEL_MASK_INVARIANT_FAILED")
            out["row_errors"].append({"row":idx,"code":"LABEL_MASK_INVARIANT_FAILED",
                                      "error":"prompt/completion/padding label invariant violated"})
            continue
        out["rows_passed"]+=1
        lengths.append(len(ids))
        sup_total+=sum(1 for l in labels if l!=-100)
    out["supervised_tokens_total"]=sup_total
    if lengths:
        out["min_sequence_length"]=min(lengths);out["max_sequence_length"]=max(lengths)
    out["eos_reasons"]=list(dict.fromkeys(reasons_eos))
    out["label_mask_reasons"]=list(dict.fromkeys(reasons_label))
    out["chat_template_reasons"]=list(dict.fromkeys(out["chat_template_reasons"]))
    out["label_mask_valid"]=out["rows_checked"]>0 and out["rows_passed"]==out["rows_checked"] and not out["label_mask_reasons"]
    out["ok"]=out["loaded"] and out["eos_valid"] and not out["eos_reasons"] and out["label_mask_valid"] and not out["chat_template_reasons"]
    out["reasons"]=list(dict.fromkeys(out["eos_reasons"]+out["label_mask_reasons"]+out["chat_template_reasons"]))
    out["tokenizer_object"]=tok
    return out


def tokenizer_apply(tok,messages,add_generation_prompt):
    return tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=add_generation_prompt)
