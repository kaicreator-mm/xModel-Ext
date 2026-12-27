"""FIT-only sensitivity and mixed FP32/INT8 candidate selection."""
from ...contracts import digest,require
from ...data.inventory import DataView,fit_prompts
from ..training import _parameter_digest
from .engine import require_x86_quant_engine
from .ptq import _linear_paths,export_int8_cpu

def calibrate_mixed_cpu(model,tokenizer,fit,*,keep_fp32,max_rows=32,max_length=128):
    import torch
    from torch.ao.quantization import quantize_dynamic
    from copy import deepcopy
    require(isinstance(fit,DataView) and fit.manifest.role=="FIT"
            and fit.manifest.view=="FIT_SOURCE_MANIFEST","FIT source required")
    require(model.config.model_type=="qwen3" and require_x86_quant_engine(torch)
            and all(p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters()),"native CPU Qwen3 required")
    targets=_linear_paths(model)
    require(type(keep_fp32) is int and 0<keep_fp32<len(targets),"invalid mixed budget")
    require(type(max_rows) is int and 1<=max_rows<=256 and type(max_length) is int and 1<=max_length<=4096,"invalid calibration bound")
    prompts=fit_prompts(fit)
    require(0<len(prompts.rows)<=max_rows,"calibration denominator exceeded")
    before=(_parameter_digest(model,True),_parameter_digest(model,False))
    modules=dict(model.named_modules())
    q={n:quantize_dynamic(torch.nn.Sequential(deepcopy(modules[n]).eval()),{torch.nn.Linear},dtype=torch.qint8)[0] for n in targets}
    counts={n:0 for n in targets};err={n:0. for n in targets};energy={n:0. for n in targets};hooks=[]
    def hook(n):
        def observe(mod,args,out):
            expected=out.float()
            actual=q[n](args[0]).float()
            require(torch.isfinite(actual).all().item(),"nonfinite quantized activation")
            err[n]+=float((expected-actual).square().sum());energy[n]+=float(expected.square().sum());counts[n]+=expected.numel()
        return observe
    mode=model.training;model.eval()
    try:
        for n in sorted(targets):hooks.append(modules[n].register_forward_hook(hook(n)))
        with torch.inference_mode():
            for row in prompts.rows:
                x=tokenizer(row["source"],return_tensors="pt",add_special_tokens=False)
                require(0<x["input_ids"].shape[-1]<=max_length,"invalid calibration length")
                require(torch.isfinite(model(**x).logits).all().item(),"nonfinite calibration")
    finally:
        for h in hooks:h.remove()
        model.train(mode)
    require(all(counts.values()) and before==(_parameter_digest(model,True),_parameter_digest(model,False)),"missing observation or model changed")
    rows=sorted([{"module":n,"relative_squared_error":err[n]/max(energy[n],1e-30),
                  "observations":counts[n]} for n in targets],key=lambda r:(-r["relative_squared_error"],r["module"]))
    fp32=[r["module"] for r in rows[:keep_fp32]]
    body={"scope":"FIT_MIXED_PRECISION_CANDIDATE","fit_prompt_digest":prompts.manifest.manifest_digest,
          "sensitivity":rows,"fp32_modules":fp32,"int8_modules":sorted(targets-set(fp32)),
          "model_parameter_digest":digest(before),"selected_model_qualified":False}
    return {**body,"plan_digest":digest(body)}

def export_mixed_cpu(model,tokenizer,path,plan):
    require(plan.get("scope")=="FIT_MIXED_PRECISION_CANDIDATE" and plan.get("plan_digest")==digest({k:v for k,v in plan.items() if k!="plan_digest"}),"invalid calibration plan")
    require(plan["model_parameter_digest"]==digest((_parameter_digest(model,True),_parameter_digest(model,False))),"calibration model changed")
    require(set(plan["int8_modules"])|set(plan["fp32_modules"])==_linear_paths(model)
            and not set(plan["int8_modules"])&set(plan["fp32_modules"]),"invalid precision partition")
    return export_int8_cpu(model,tokenizer,path,quantized_modules=tuple(plan["int8_modules"]))
