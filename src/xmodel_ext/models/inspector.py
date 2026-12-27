"""Header-only model structure report; stored elements are not unique parameters."""
from collections import defaultdict
from math import prod
from pathlib import Path
import hashlib,os,re,struct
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


def _git_blob_sha1(path):
    # Git blob object id of the file content: sha1(b"blob <size>\0" + bytes).
    size=path.stat().st_size
    h=hashlib.sha1(b"blob "+str(size).encode("ascii")+b"\0")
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


# ---------------------------------------------------------------------------
# R6 02A model import file/staging inspection.
# Metadata and file-byte digests only; never downloads or loads weights into a
# runtime. Missing weights, missing shards, broken links and interrupted or
# truncated transfers fail closed (usable=False).
# ---------------------------------------------------------------------------

IMPORT_INSPECT_VERSION="model-import-inspect-v1"
MAX_IMPORT_FILES=8192
IMPORT_WEIGHT_EXTS=(".safetensors",".gguf",".bin")
SHARD_NAME_RE=re.compile(r"^(?P<prefix>.+)-(?P<idx>\d+)-of-(?P<total>\d+)\.(?P<ext>safetensors|gguf|bin)$")
_SKIP_DIRS=frozenset({".git",".cache",".no_exist","__pycache__"})


def _import_file_role(rel):
    base=rel.rsplit("/",1)[-1];low=base.lower()
    if low.endswith(".index.json"):return "index"
    if low.endswith(IMPORT_WEIGHT_EXTS):return "weights"
    if low in ("config.json","generation_config.json","adapter_config.json","preprocessor_config.json",
               "processor_config.json","video_preprocessor_config.json","quantization.json") or low.endswith("_config.json"):
        return "config"
    if low.startswith("tokenizer") or low in (set(TOKENIZER_FILE_NAMES)|{"vocab.txt","tokenizer.model","spiece.model",
                                                                        "sentencepiece.bpe.model","merges.txt"}):
        return "tokenizer"
    if low.startswith("license") or low.startswith("copying"):return "license"
    if low.startswith("readme"):return "docs"
    if low.endswith(".py"):return "code"
    return "other"


def _safe_rel_posix(name):
    require(isinstance(name,str) and bool(name) and "\\" not in name and not name.startswith("/"),
            "unsafe relative file path")
    parts=name.split("/")
    require(all(p not in ("",".","..") for p in parts),"unsafe relative file path")
    return name


def _is_sharded_weight(name):
    return SHARD_NAME_RE.fullmatch(name.rsplit("/",1)[-1]) is not None


def _normalize_license(value):
    if isinstance(value,str):
        v=value.strip().strip("\"'").strip()
        return v or None
    if isinstance(value,list):
        items=sorted({x.strip() for x in value if isinstance(x,str) and x.strip()})
        if not items:return None
        return items[0] if len(items)==1 else " OR ".join(items)
    return None


def _readme_license(root,all_files):
    for f in all_files:
        if "/" not in f["path"] and f["path"].lower()=="readme.md" and f["bytes"]<=1024*1024:
            try:
                text=(root/f["path"]).read_text(encoding="utf-8",errors="replace")[:65536]
            except OSError:
                return None
            lines=text.splitlines()
            if not lines or lines[0].strip()!="---":return None
            in_list=False;vals=[]
            for line in lines[1:]:
                s=line.strip()
                if s=="---":break
                if in_list and s.startswith("-"):
                    vals.append(s[1:].strip())
                    continue
                in_list=False
                if s.lower().startswith("license:"):
                    rest=s.split(":",1)[1].strip()
                    if rest:
                        vals.append(rest)
                    else:
                        in_list=True
            return _normalize_license(vals)
    return None


def _license_from_files(root,all_files):
    for f in all_files:
        if f["role"]=="license" and "/" not in f["path"] and f["bytes"]<=4*1024*1024:
            try:
                head=(root/f["path"]).read_text(encoding="utf-8",errors="replace")[:8192]
            except OSError:
                continue
            low=head.lower()
            if "apache license" in low and ("version 2.0" in low or "version 2," in low):return "apache-2.0"
            if "mit license" in low or "permission is hereby granted, free of charge" in low:return "mit"
            if "gnu general public license" in low:return "gpl"
            if "bsd 3-clause" in low or "neither the name" in low and "redistribution and use" in low:return "bsd-3-clause"
    return None


def _check_safetensors_import_file(path):
    """Header and byte-range bounds check. Catches truncated shard payloads."""
    size=path.stat().st_size
    with path.open("rb") as stream:
        raw=stream.read(8)
        require(len(raw)==8,"short safetensors header length")
        n=struct.unpack("<Q",raw)[0]
        require(n>0 and n<=MAX_HEADER and n<=size-8,"truncated or invalid safetensors header length")
        body=stream.read(n)
        require(len(body)==n,"truncated safetensors header")
    header=loads(body.decode("utf-8"))
    require(type(header) is dict,"safetensors header must be object")
    tensors={k:v for k,v in header.items() if k!="__metadata__"}
    payload=size-8-n
    count=0;elements=0;dtypes=set();max_end=0
    for name,v in tensors.items():
        require(isinstance(name,str) and type(v) is dict,"invalid tensor entry")
        shape=v.get("shape");dt=v.get("dtype");off=v.get("data_offsets")
        require(type(shape) is list and len(shape)<=32 and all(type(x) is int and 0<=x<=2**40 for x in shape),
                "invalid tensor shape")
        require(isinstance(dt,str) and type(off) is list and len(off)==2
                and all(type(x) is int for x in off) and 0<=off[0]<=off[1]<=payload,"tensor offsets exceed payload")
        width=DTYPE_BYTES.get(dt)
        if width is not None:
            require(off[1]-off[0]==prod(shape)*width,"tensor byte range mismatch")
        max_end=max(max_end,off[1]);count+=1;elements+=prod(shape);dtypes.add(dt)
    require(max_end<=payload,"truncated tensor payload")
    return {"tensor_count":count,"stored_elements":elements,"dtypes":sorted(dtypes),"header_bytes":n}


def _check_gguf_import_file(path):
    size=path.stat().st_size
    with path.open("rb") as stream:
        raw=stream.read(24)
    require(size>=24 and len(raw)==24,"truncated GGUF header")
    magic,version,tensors,kv=struct.unpack("<4sIQQ",raw)
    require(magic==b"GGUF" and version in (2,3),"unsupported or corrupt GGUF header")
    require(tensors<=10_000_000 and kv<=1_000_000,"invalid GGUF counts")
    return {"tensor_count":int(tensors),"stored_elements":None,"dtypes":[],"header_bytes":24}


def inspect_model_import(path,*,allowed_root=None,license_name=None,license_source=None,
                         selection=None,expected_remote_files=None,artifact_kind=None,
                         remote_subdir=None,extra_link_roots=()):
    """Inspect local/staged/cached model files for SourceSpec -> Preview.

    Returns deterministic logical file references (path, bytes, sha256, role),
    shard completeness, locked license, structural header summary and usability.
    No timestamps or absolute root paths enter manifest_digest.
    ``remote_subdir`` re-bases ``expected_remote_files`` (repository-relative) onto the
    scanned sub-directory so a narrowed source is verified against the same manifest.
    ``extra_link_roots`` are additional directories (e.g. the Hub cache's shared
    ``blobs/`` store) that cache symlinks may legitimately point into.
    """
    root=Path(path).expanduser().resolve(strict=True)
    require(root.is_dir(),"import source must be an existing directory")
    bound=Path(allowed_root).expanduser().resolve(strict=True) if allowed_root is not None else root
    require(root.is_relative_to(bound),"directory outside allowed root")
    link_roots=(bound,)+tuple(Path(r).expanduser().resolve() for r in extra_link_roots if r is not None)
    def _link_ok(target):
        return any(target.is_relative_to(r) for r in link_roots)

    normalized_selection={}
    if selection is not None:
        require(type(selection) is dict and set(selection)<={"files"},"unsupported selection fields")
        if "files" in selection:
            raw_files=selection["files"]
            require(type(raw_files) is list and all(isinstance(x,str) for x in raw_files),
                    "selection.files must be a list of strings")
            normalized_selection["files"]=sorted({_safe_rel_posix(x) for x in raw_files})
    else:
        normalized_selection={}

    all_files=[];missing_files=[];unsafe_paths=[]
    errors=set();warnings=set();incomplete_files=[]
    count_seen=0
    for dirpath,dirs,files in os.walk(str(root),topdown=True,followlinks=False):
        # Prune hidden metadata/staging dirs and symlinked directories; never recurse loops.
        kept=[]
        for d in sorted(dirs):
            full=os.path.join(dirpath,d)
            if d in _SKIP_DIRS or d.startswith(".staging-") or d.startswith("."):
                continue
            if Path(full).is_symlink():
                warnings.add("SYMLINK_DIRECTORY_IGNORED")
                continue
            kept.append(d)
        dirs[:]=kept
        for name in sorted(files):
            count_seen+=1
            require(count_seen<=MAX_IMPORT_FILES,"model import file count limit exceeded")
            p=Path(dirpath)/name
            rel=p.relative_to(root).as_posix()
            low=name.lower()
            if low.endswith((".incomplete",".partial")):
                incomplete_files.append(rel)
            if p.is_symlink():
                try:
                    target=p.resolve(strict=True)
                except OSError:
                    missing_files.append(rel)
                    errors.update(("BROKEN_SYMLINK","INCOMPLETE_TRANSFER"))
                    continue
                if not _link_ok(target) or not target.is_file():
                    unsafe_paths.append(rel)
                    errors.add("ASSET_ESCAPES_ROOT")
                    continue
            else:
                try:
                    target=p.resolve(strict=True)
                except OSError:
                    missing_files.append(rel)
                    errors.add("FILE_UNREADABLE")
                    continue
                if not _link_ok(target) or not target.is_file():
                    unsafe_paths.append(rel)
                    errors.add("ASSET_ESCAPES_ROOT")
                    continue
            try:
                size=target.stat().st_size
                sha=_sha256_file(target)
            except OSError:
                errors.add("FILE_UNREADABLE")
                continue
            all_files.append({"path":rel,"bytes":size,"sha256":sha,"role":_import_file_role(rel)})
    all_files.sort(key=lambda x:x["path"])

    # Shard index inspection across full directory so partial selection cannot hide shards.
    required_shards=set();index_status="NOT_PRESENT";index_files=[f for f in all_files if f["role"]=="index"]
    for idx_file in index_files:
        idx_path=root/idx_file["path"]
        try:
            require(idx_file["bytes"]<=MAX_HEADER,"shard index too large")
            m=read_json(idx_path,limit=MAX_HEADER)
            mapping=m.get("weight_map") if type(m) is dict else None
            require(type(mapping) is dict and bool(mapping),"invalid weight_map in shard index")
            names=set()
            for shard_name in mapping.values():
                _safe_rel_posix(shard_name)
                names.add(shard_name)
            required_shards|=names
        except (ValueError,TypeError,OSError,UnicodeError,KeyError) as exc:
            errors.add("INVALID_SHARD_INDEX")
            index_status="INVALID"
    if index_files and index_status!="INVALID":
        index_status="NAMES_PRESENT"

    present_all_nonzero={f["path"] for f in all_files if f["role"]=="weights" and f["bytes"]>0}
    pattern_expected=set();pattern_totals={}
    for f in all_files:
        if f["role"]!="weights":continue
        m=SHARD_NAME_RE.fullmatch(f["path"])
        if m:
            key=(m.group("prefix"),m.group("ext"))
            total=int(m.group("total"))
            width=len(m.group("idx"))
            if key in pattern_totals and pattern_totals[key][0]!=total:
                errors.add("SHARD_TOTAL_MISMATCH")
            else:
                pattern_totals[key]=(total,width)
    for (prefix,ext),(total,width) in sorted(pattern_totals.items()):
        for i in range(1,total+1):
            pattern_expected.add(f"{prefix}-{i:0{width}d}-of-{total:0{width}d}.{ext}")
    # Only apply filename pattern expectation to groups that are incomplete or sharded naming.
    # (Any -XXXXX-of-YYYYY file explicitly declares a multi-shard set of total length.)
    required_shards|=pattern_expected

    # Remote metadata cross-check (expected bytes, LFS sha256 digests and git blob ids).
    if expected_remote_files is not None:
        prefix = (remote_subdir.strip("/") + "/") if isinstance(remote_subdir, str) and remote_subdir.strip("/") else ""
        local_by_path={f["path"]:f for f in all_files}
        for rf in expected_remote_files:
            rpath=_safe_rel_posix(rf["path"])
            if prefix:
                if not rpath.startswith(prefix):
                    continue
                rpath=rpath[len(prefix):]
            lf=local_by_path.get(rpath)
            if lf is None:
                if _is_sharded_weight(rpath):
                    required_shards.add(rpath)
                continue
            rbytes=rf.get("bytes")
            if type(rbytes) is int and rbytes>=0 and lf["bytes"]!=rbytes:
                errors.add("REMOTE_SIZE_MISMATCH")
            rsha=rf.get("sha256")
            has_sha=isinstance(rsha,str) and len(rsha)==64
            if has_sha and lf["sha256"]!=rsha:
                errors.add("REMOTE_DIGEST_MISMATCH")
            rblob=rf.get("blob_sha1")
            if not has_sha and isinstance(rblob,str) and len(rblob)==40:
                # Non-LFS files have no sha256 upstream; their git blob id is what proves a
                # small file (config, tokenizer, merges) arrived intact.
                try:
                    if _git_blob_sha1(root / rpath)!=rblob.lower():
                        errors.add("REMOTE_DIGEST_MISMATCH")
                except OSError:
                    errors.add("FILE_UNREADABLE")

    # Apply explicit selection of logical files.
    selected_missing=[]
    if "files" in normalized_selection:
        wanted=set(normalized_selection["files"])
        present_paths={f["path"] for f in all_files}
        selected_missing=sorted(wanted-present_paths)
        files=[f for f in all_files if f["path"] in wanted]
    else:
        files=list(all_files)
    if selected_missing:
        errors.add("SELECTED_FILE_MISSING")

    weight_entries=[f for f in files if f["role"]=="weights"]
    weight_names=[f["path"] for f in weight_entries]
    present_selected_nonzero={f["path"] for f in weight_entries if f["bytes"]>0}
    for f in weight_entries:
        if f["bytes"]==0:errors.add("ZERO_BYTE_WEIGHT")
    missing_shards=set(req for req in required_shards if req not in present_selected_nonzero)
    for rel in missing_files:
        if _import_file_role(rel)=="weights":missing_shards.add(rel)
    # If selection excluded an index-referenced shard or pattern shard, missing_shards catches it.
    missing_shards=sorted(missing_shards)
    missing_files=sorted(set(missing_files)|set(selected_missing))
    incomplete_files=sorted(set(incomplete_files))

    if not weight_entries:errors.add("NO_WEIGHTS")
    if missing_shards:errors.add("MISSING_SHARDS")
    if missing_files or unsafe_paths:errors.add("MISSING_OR_UNSAFE_FILES")
    if incomplete_files:
        errors.add("INCOMPLETE_TRANSFER")

    # Header/truncation verification on selected weight files.
    total_tensors=0;total_elements=0;all_dtypes=set();header_ok=True
    formats=sorted({f["path"].rsplit(".",1)[-1].lower() for f in weight_entries})
    for f in weight_entries:
        p=root/f["path"]
        ext=f["path"].rsplit(".",1)[-1].lower()
        try:
            if ext=="safetensors":
                h=_check_safetensors_import_file(p)
                total_tensors+=h["tensor_count"];total_elements+=h["stored_elements"]
                all_dtypes.update(h["dtypes"])
            elif ext=="gguf":
                h=_check_gguf_import_file(p)
                total_tensors+=h["tensor_count"]
            else:
                warnings.add("PICKLE_WEIGHT_FORMAT")
        except (OSError,ValueError,TypeError,KeyError,struct.error,UnicodeError):
            header_ok=False
            errors.add("TRUNCATED_OR_CORRUPT_WEIGHT")

    config={};config_digest=None;has_config=False
    root_cfg=[f for f in files if f["path"]=="config.json"]
    if not root_cfg:root_cfg=[f for f in all_files if f["path"]=="config.json"]
    if root_cfg:
        try:
            cfg=read_json(root / root_cfg[0]["path"],limit=MAX_HEADER)
            require(isinstance(cfg,dict),"config.json must be an object")
            config=cfg;has_config=True;config_digest=digest(config)
        except (ValueError,TypeError,OSError,UnicodeError):
            errors.add("CONFIG_INVALID_JSON")
    else:
        if not any(x.endswith(".gguf") for x in weight_names):warnings.add("CONFIG_MISSING")

    if config.get("auto_map"):
        warnings.add("REMOTE_CODE_DECLARED")
        errors.add("REMOTE_CODE_DECLARED")
    if any(f["path"].endswith(".py") for f in files):
        warnings.add("CODE_FILE_PRESENT")
        errors.add("CODE_FILE_PRESENT")
    if any(n.endswith((".pt",".pth",".pkl")) for n in os.listdir(root)):
        warnings.add("UNSUPPORTED_PICKLE_ARTIFACT_IGNORED")

    # License lock: explicit override > README frontmatter > LICENSE text sniff.
    lic=_normalize_license(license_name)
    lic_src=(license_source or "CALLER_DECLARED") if lic is not None else None
    if lic is None:
        lic=_readme_license(root,all_files)
        lic_src="README_FRONTMATTER" if lic is not None else None
    if lic is None:
        lic=_license_from_files(root,all_files)
        lic_src="LICENSE_FILE" if lic is not None else None
    if lic is None:warnings.add("LICENSE_UNDECLARED")
    lic_files=[{"path":f["path"],"sha256":f["sha256"]} for f in all_files if f["role"]=="license"]
    license_info={"value":lic,"source":lic_src,"files":lic_files}

    # Artifact classification (base weights / adapter / quantized / explicit).
    names_all={f["path"] for f in files}
    if artifact_kind is not None:
        require(artifact_kind in {"BASE_WEIGHTS","ADAPTER","MERGED","QUANTIZED","PRUNED","CHECKPOINT"},
                "unsupported artifact_kind")
        akind=artifact_kind
    elif "adapter_config.json" in names_all and any(n.endswith("adapter_model.safetensors") for n in weight_names):
        akind="ADAPTER"
    elif config.get("quantization_config"):akind="QUANTIZED"
    else:akind="BASE_WEIGHTS"

    errors_sorted=sorted(errors);warnings_sorted=sorted(warnings)
    usable=bool(weight_entries) and not errors_sorted
    shard_count=len(weight_names)
    expected_count=len(required_shards) if required_shards else shard_count
    header_summary={"ok":header_ok,"tensor_count":total_tensors if header_ok else None,
                   "stored_elements":total_elements if header_ok else None,
                   "dtypes":sorted(all_dtypes) if header_ok else []}
    manifest_body={"files":files,"weight_files":weight_names,"missing_shards":missing_shards,
                   "missing_files":missing_files,"incomplete_files":incomplete_files,
                   "config_digest":config_digest,"license_info":license_info,
                   "index_status":index_status,"expected_shard_count":expected_count,
                   "artifact_kind":akind,"errors":errors_sorted,"warnings":warnings_sorted,
                   "usable":usable}
    return {"version":IMPORT_INSPECT_VERSION,"path":str(root),"files":files,"file_count":len(files),
            "total_bytes":sum(f["bytes"] for f in files),
            "weight_files":weight_names,"weight_bytes":sum(f["bytes"] for f in weight_entries),
            "formats":formats,"shards":weight_names,"shard_count":shard_count,
            "expected_shard_count":expected_count,"missing_shards":missing_shards,
            "missing_files":missing_files,"incomplete_files":incomplete_files,
            "index_status":index_status,"has_config":has_config,"config_digest":config_digest,
            "model_type":config.get("model_type") if isinstance(config.get("model_type"),str) else None,
            "architectures":config.get("architectures") if isinstance(config.get("architectures"),list) else [],
            "artifact_kind":akind,"license":lic,"license_source":lic_src,"license_info":license_info,
            "header_summary":header_summary,"errors":errors_sorted,"warnings":warnings_sorted,
            "selection":normalized_selection,
            "usable":usable,"manifest_digest":digest(manifest_body),
            "acquisition_policy":"NEVER","download_authorized":False,"runnable":False,
            "training_authorized":False}
