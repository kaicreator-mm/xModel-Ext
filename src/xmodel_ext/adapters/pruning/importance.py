"""ST03.1 nonmutating dense/MoE importance and structural candidate plans.

Native Qwen-style exact mapping, not a universal architecture or physical pruner.
"""
from ...contracts import digest,require
from ...data.inventory import DataView,fit_prompts
from ..training import _parameter_digest

def analyze_importance(model,tokenizer,fit,*,max_length=128,max_rows=32):
    import torch
    require(isinstance(fit,DataView) and fit.manifest.role=="FIT" and fit.manifest.view=="FIT_SOURCE_MANIFEST","FIT source required")
    require(type(max_rows) is int and 1<=max_rows<=256 and type(max_length) is int and 4<=max_length<=4096,"invalid calibration bounds")
    prompts=fit_prompts(fit)
    require(0<len(prompts.rows)<=max_rows,"bounded calibration rows required")
    cfg=model.config
    require(cfg.model_type in {"qwen3","qwen3_moe"},"architecture mapping unavailable")
    require(all(p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters()),"CPU FP32 probe required")
    h=cfg.num_attention_heads; kv=cfg.num_key_value_heads
    require(h>=kv>0 and h%kv==0,"invalid GQA")
    modules=dict(model.named_modules())
    params=dict(model.named_parameters())
    scores={}; hooks=[]; counts={}
    def observe(name):
        def hook(mod,args,out):
            x=args[0].detach().float().reshape(-1,args[0].shape[-1])
            scores[name]=scores.get(name,0)+float(x.square().sum())
            counts[name]=counts.get(name,0)+x.numel()
        return hook
    for name,mod in modules.items():
        if isinstance(mod,torch.nn.Linear) and ".layers." in name:
            hooks.append(mod.register_forward_hook(observe(name)))
    before=(_parameter_digest(model,True),_parameter_digest(model,False))
    mode=model.training; model.eval()
    routes={}; token_count=0
    try:
        with torch.inference_mode():
            for row in prompts.rows:
                x=tokenizer(row["source"],return_tensors="pt",add_special_tokens=False)
                require(0<x["input_ids"].shape[-1]<=max_length,"calibration length exceeded")
                require(int(x["input_ids"].max())<cfg.vocab_size,"token outside vocabulary")
                token_count+=int(x["input_ids"].numel())
                result=model(**x,output_router_logits=True) if cfg.model_type=="qwen3_moe" else model(**x)
                require(torch.isfinite(result.logits).all().item(),"nonfinite calibration")
                if cfg.model_type=="qwen3_moe":
                    for i,logits in enumerate(result.router_logits):
                        indices=logits.reshape(-1,cfg.num_experts).topk(cfg.num_experts_per_tok,dim=-1).indices
                        c=torch.bincount(indices.flatten(),minlength=cfg.num_experts).tolist()
                        routes[i]=[a+b for a,b in zip(routes.get(i,[0]*cfg.num_experts),c)]
    finally:
        for hook in hooks:hook.remove()
        model.train(mode)
    require(before==(_parameter_digest(model,True),_parameter_digest(model,False)),"model changed")
    linear=[]
    for name in sorted(scores):
        w=modules[name].weight.detach().float()
        linear.append({"module":name,"weight_mean_square":float(w.square().mean()),
                       "input_mean_square":scores[name]/counts[name],"observations":counts[name]})
    layers=[]; experts=[]
    for i in range(cfg.num_hidden_layers):
        prefix=f"model.layers.{i}."
        p=[x for n,x in params.items() if n.startswith(prefix)]
        require(bool(p),"layer mapping missing")
        layers.append({"layer":i,"parameters":sum(x.numel() for x in p),
                       "weight_mean_square":sum(float(x.detach().square().sum()) for x in p)/sum(x.numel() for x in p)})
        if cfg.model_type=="qwen3_moe":
            gu=params[prefix+"mlp.experts.gate_up_proj"];down=params[prefix+"mlp.experts.down_proj"];gate=params[prefix+"mlp.gate.weight"]
            require(gu.shape[0]==down.shape[0]==gate.shape[0]==cfg.num_experts,"expert axis mismatch")
            require(i in routes and sum(routes[i])==token_count*cfg.num_experts_per_tok,"routing denominator mismatch")
            for j in range(cfg.num_experts):
                experts.append({"layer":i,"expert":j,"route_count":routes[i][j],
                  "weight_mean_square":float((gu[j].detach().square().sum()+down[j].detach().square().sum())/(gu[j].numel()+down[j].numel()))})
    tied=model.get_input_embeddings().weight.data_ptr()==model.get_output_embeddings().weight.data_ptr()
    body={"scope":"IMPORTANCE_PLAN_ONLY","architecture":cfg.model_type,"fit_prompt_digest":prompts.manifest.manifest_digest,
          "calibration_tokens":token_count,"linear":linear,"layer_candidates":sorted(layers,key=lambda x:x["weight_mean_square"]),
          "expert_candidates":sorted(experts,key=lambda x:(x["route_count"],x["weight_mean_square"])),
          "constraints":{"gqa_heads":h,"kv_heads":kv,"query_heads_per_kv":h//kv,"tied_embeddings":tied,
            "attention":"Q/K/V/O and GQA groups must stay consistent",
            "ffn":"paired gate/up/down channels","router":"expert tensors and router rows must stay aligned; keep >= top_k",
            "experts_per_token":getattr(cfg,"num_experts_per_tok",None)},
          "physical_prune_authorized":False,"runnable":False}
    return {**body,"plan_digest":digest(body)}
