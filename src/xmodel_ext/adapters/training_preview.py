"""Pure engineering previews. No model, backend import, admission or launch."""
from ..contracts import RunSpec, digest, effective_registry, require, teacher_assisted_lora

CAPABILITY = "training.lora_sft"
PRESETS = {
    "轻量试配": {"rank": 8, "learning_rate": 0.0001, "max_steps": 2},
    "双向试配": {"rank": 16, "learning_rate": 0.00005, "max_steps": 2},
}
# Exact examples, not a Cartesian product or installed-runtime claims.
EXAMPLES = {
    "hf18": ("Native HF", "Hy-MT3 1.8B", "V100", "fp16", "none", "1.8b"),
    "hf7": ("Native HF", "Hy-MT3 7B", "V100", "fp16", "nf4-double", "7b"),
    "trl": ("TRL", "Causal LM fixture", "CPU", "fp32", "none", None),
}
VERSIONS = {"transformers": "5.24.1", "peft": "0.21.2", "trl": "1.18.0"}


def catalog():
    support = effective_registry()["capabilities"][CAPABILITY]
    rows = {}
    for key, (backend, model, device, dtype, quant, profile) in EXAMPLES.items():
        rows[key] = dict(backend=backend, model=model, device=device, dtype=dtype,
                         base_quantization=quant, profile=profile, objective="SFT",
                         peft="LoRA", support=support["support"], runnable=False,
                         reason="待核对 #97 合并版本" if profile else "待核对本机依赖与模型")
    return {"examples": rows, "presets": {k: v.copy() for k, v in PRESETS.items()}}


def preview(request):
    fields = {"example", "device", "data", "preset", "overrides"}
    require(type(request) is dict, "request 需要对象")
    require(set(request) == fields, f"request 请检查字段 {sorted(set(request) ^ fields)}")
    key, preset = request["example"], request["preset"]
    require(isinstance(key, str) and key in EXAMPLES, "example 请选择已列出的组合")
    require(isinstance(preset, str) and preset in PRESETS, "preset 请选择已列出的预设")
    route = catalog()["examples"][key]
    require(request["device"] == route["device"], "device 请切换至 " + route["device"])
    require(request["data"] == "FIT", "data 仅允许 FIT 工程样例")
    edits = request["overrides"]
    require(type(edits) is dict, "overrides 需要对象")
    defaults = PRESETS[preset]
    require(not edits.keys() - defaults.keys(),
            f"overrides 未支持参数 {sorted(edits.keys() - defaults.keys())}")
    recipe = teacher_assisted_lora()
    # The parent graph requires generation controls. These never enter training.
    values = recipe.resolve_parameters({**defaults, **edits, "max_new_tokens": 256})
    params = {k: values[k] for k in defaults}
    rank, lr, steps = (params[k] for k in ("rank", "learning_rate", "max_steps"))
    require(0 < lr <= 0.01, "learning_rate 需在 (0, 0.01] 内")
    require(steps <= 10, "max_steps 工程预览上限为 10")
    if route["profile"]:
        config = dict(profile=route["profile"], rank=rank, alpha=2 * rank, lr=lr, steps=steps)
        paths = {"rank": ["rank", "alpha"], "learning_rate": ["lr"], "max_steps": ["steps"]}
    else:
        config = {"SFTConfig": dict(use_cpu=True, fp16=False, bf16=False,
                                    learning_rate=lr, max_steps=steps),
                  "LoraConfig": dict(r=rank, lora_alpha=2 * rank)}
        paths = {"rank": ["LoraConfig.r", "LoraConfig.lora_alpha"],
                 "learning_rate": ["SFTConfig.learning_rate"], "max_steps": ["SFTConfig.max_steps"]}
    trace = {k: dict(source="override" if k in edits else "preset", value=v,
                     targets=paths[k]) for k, v in params.items()}
    inputs = {"model": digest({"fixture": route["model"]}), "data": digest({"fixture": "FIT"})}
    spec = RunSpec.create("r51-preview", "engineering_fixture", recipe.identity,
                          inputs, {CAPABILITY: key + "-preview-v1", **VERSIONS},
                          {"route": route, "parameters": params, "config": config})
    return dict(identity=spec.identity, namespace=spec.namespace, route=route,
                mapped_parameters=trace, config=config, dependency_targets=VERSIONS.copy(),
                estimate=None, runnable=False)
