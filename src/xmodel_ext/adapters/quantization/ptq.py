"""ST04.2 CPU dynamic INT8 PTQ, native packed Linear execution.

Format is XModel-specific safetensors int8 payload plus explicit scales,
not a generic Transformers/GGUF quantized checkpoint. No pickle or custom
kernel. Supports plain Qwen3 dense FP32 on native x86 or oneDNN CPU backends.
"""
from pathlib import Path
from ...contracts import canonical,digest,loads,require
from ..training import _files,_parameter_digest
from .engine import is_x86_quant_engine,require_x86_quant_engine

FORMAT="xmodel-qwen3-dynamic-int8-v1"
def _linear_paths(model):
    import torch
    return {n for n,m in model.named_modules() if n.startswith("model.layers.") and isinstance(m,torch.nn.Linear)}

def export_int8_cpu(model,tokenizer,path,*,quantized_modules=None):
    import torch
    from torch.ao.quantization import quantize_dynamic
    from safetensors.torch import save_file
    path=Path(path)
    require(not path.exists(),"existing export")
    require(model.config.model_type=="qwen3" and not getattr(model.config,"quantization_config",None)
            and not getattr(model,"peft_config",None),"unsupported model")
    engine=require_x86_quant_engine(torch)
    require(all(p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters()),"CPU FP32 required")
    require(all(torch.isfinite(p).all().item() for p in model.parameters()),"nonfinite base")
    available=_linear_paths(model)
    require(quantized_modules is None or type(quantized_modules) is tuple and len(set(quantized_modules))==len(quantized_modules),"invalid quantization module list")
    targets=available if quantized_modules is None else set(quantized_modules)
    require(bool(targets) and targets<=available,"unsupported quantization targets")
    before=(_parameter_digest(model,True),_parameter_digest(model,False))
    mode=model.training
    try:
        q=quantize_dynamic(model.eval(),targets,dtype=torch.qint8,inplace=False).eval()
    finally:model.train(mode)
    require(before==(_parameter_digest(model,True),_parameter_digest(model,False)),"base changed")
    modules=dict(q.named_modules()); tensors={};entries=[]
    actual={n for n,m in modules.items() if isinstance(m,torch.ao.nn.quantized.dynamic.Linear)}
    require(actual==targets,"native target mismatch")
    old=model.state_dict(); skip=set()
    for n in sorted(targets):
        m=modules[n];w=m.weight();b=m.bias()
        require(w.qscheme()==torch.per_tensor_affine and w.dtype==torch.qint8,"unsupported native quant scheme")
        tensors[n+".int8"]=w.int_repr().contiguous().clone()
        skip.add(n+".weight")
        if b is not None:
            tensors[n+".bias"]=b.detach().contiguous().clone();skip.add(n+".bias")
        entries.append({"module":n,"shape":list(w.shape),"scale":w.q_scale(),"zero_point":w.q_zero_point(),"bias":b is not None})
    for n,t in old.items():
        if n not in skip:tensors[n]=t.detach().contiguous().clone()
    path.mkdir(parents=True,exist_ok=False)
    model.config.save_pretrained(path)
    tokenizer.save_pretrained(path)
    save_file(tensors,str(path/"packed.safetensors"))
    meta={"format":FORMAT,"engine":engine,"engine_family":"x86","method":"dynamic_int8_ptq",
          "modules":entries,"float_tensor_names":sorted(set(old)-skip),
          "model_type":"qwen3","bit_width":8}
    (path/"quantization.json").write_bytes(canonical(meta))
    files=_files(path);art=digest(files)
    return {"scope":"NATIVE_MODEL_PTQ_EXPORT","format":FORMAT,"artifact_digest":art,"engine":engine,
            "file_bytes":sum(x["bytes"] for x in files),"quantized_modules":len(targets),
            "int8_payload_bytes":sum(tensors[n+".int8"].numel() for n in targets),
            "base_unchanged":True,"selected_model_qualified":False}

def reload_int8_cpu(path,expected_digest):
    import torch
    from math import isfinite
    from safetensors.torch import load_file
    from transformers import Qwen3Config,Qwen3ForCausalLM,AutoTokenizer
    from torch.ao.quantization import quantize_dynamic
    path=Path(path)
    require(digest(_files(path))==expected_digest,"quantized artifact changed")
    meta=loads((path/"quantization.json").read_text())
    require(meta["format"]==FORMAT and is_x86_quant_engine(meta.get("engine"))
            and require_x86_quant_engine(torch) and meta["bit_width"]==8,"backend or format mismatch")
    cfg=Qwen3Config.from_pretrained(path,local_files_only=True)
    require(cfg.model_type=="qwen3" and not getattr(cfg,"quantization_config",None),"unsupported config")
    with torch.random.fork_rng(devices=[]):base=Qwen3ForCausalLM(cfg).cpu().eval()
    available=_linear_paths(base); rows=meta["modules"]
    targets={r["module"] for r in rows}
    require(bool(targets) and len(rows)==len(targets) and targets<=available,"quant target drift")
    state=base.state_dict();tensors=load_file(str(path/"packed.safetensors"),device="cpu")
    expected=set();skip=set()
    modules=dict(base.named_modules())
    for row in rows:
        n=row["module"];m=modules[n]
        require(row["shape"]==list(m.weight.shape) and row["bias"]==(m.bias is not None),"native shape mismatch")
        w=tensors[n+".int8"]
        require(w.dtype==torch.int8 and list(w.shape)==row["shape"],"invalid packed tensor")
        require(type(row["scale"]) in (int,float) and isfinite(row["scale"]) and row["scale"]>0
                and type(row["zero_point"]) is int and -128<=row["zero_point"]<=127,"invalid quant parameters")
        expected.add(n+".int8");skip.add(n+".weight")
        if row["bias"]:expected.add(n+".bias");skip.add(n+".bias")
    floats=set(state)-skip
    require(floats==set(meta["float_tensor_names"]) and set(tensors)==floats|expected,"payload tensor set mismatch")
    for n in floats:
        require(tensors[n].shape==state[n].shape and tensors[n].dtype==state[n].dtype and torch.isfinite(tensors[n]).all().item(),"float payload mismatch")
        state[n]=tensors[n]
    base.load_state_dict(state,strict=True)
    q=quantize_dynamic(base,targets,dtype=torch.qint8,inplace=False).eval()
    mods=dict(q.named_modules())
    for row in rows:
        n=row["module"];raw=tensors[n+".int8"]
        w=torch._make_per_tensor_quantized_tensor(raw,float(row["scale"]),row["zero_point"])
        bias=tensors[n+".bias"] if row["bias"] else None
        mods[n].set_weight_bias(w,bias)
        require(torch.equal(mods[n].weight().int_repr(),raw),"packed weight reload mismatch")
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    return q,tokenizer
