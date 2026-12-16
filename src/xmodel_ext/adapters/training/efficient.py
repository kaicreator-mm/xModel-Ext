"""ST02.2 native PEFT LoRA and exact selective parameter training.

Reuse ST02.1 native SFT lifecycle, FIT registry and artifact validation. This
module owns parameter selection, resource checks, not service admission.
"""
from dataclasses import dataclass
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from ...contracts import digest, require
from . import _files, trainable_layout_digest
from .full_sft import FullSFTSpec, _train_prepared_sft_cpu

ROUTE = "trl-peft-selective-sft-cpu-v1"


@dataclass(frozen=True, slots=True)
class EfficientSFTSpec:
    supervision: FullSFTSpec
    method: str
    targets: tuple[str, ...]
    rank: int | None = None

    def __post_init__(self):
        require(isinstance(self.supervision, FullSFTSpec), "SFT spec required")
        require(self.method in {"lora_sft", "selective_training"}, "unsupported training method")
        require(type(self.targets) is tuple and self.targets and len(set(self.targets)) == len(self.targets)
                and all(isinstance(x, str) and x and all(y.isidentifier() or y.isdigit() for y in x.split("."))
                        for x in self.targets), "exact target paths required")
        require((type(self.rank) is int and 1 <= self.rank <= 64) if self.method == "lora_sft"
                else self.rank is None, "invalid rank")

    @property
    def identity(self):
        return digest({"sft": self.supervision.identity, "method": self.method,
                       "targets": self.targets, "rank": self.rank, "route": ROUTE})


def qlora_preflight(*, compute_capability=None, available_vram_bytes=None):
    """Dependency/hardware observation only; never assert QLoRA runnable."""
    try:
        bnb = version("bitsandbytes")
    except PackageNotFoundError:
        bnb = None
    require(compute_capability is None or
            (type(compute_capability) is tuple and len(compute_capability) == 2
             and all(type(x) is int and x >= 0 for x in compute_capability)), "invalid compute capability")
    require(available_vram_bytes is None or type(available_vram_bytes) is int
            and available_vram_bytes >= 0, "invalid VRAM observation")
    reasons = []
    if bnb is None:
        reasons.append("BITSANDBYTES_NOT_INSTALLED")
    if compute_capability is None:
        reasons.append("GPU_CAPABILITY_UNKNOWN")
    elif compute_capability < (6, 0):
        reasons.append("NF4_HARDWARE_BASELINE_NOT_MET")
    if available_vram_bytes is None or available_vram_bytes == 0:
        reasons.append("VRAM_UNAVAILABLE_OR_UNKNOWN")
    reasons.append("NATIVE_4BIT_KERNEL_AND_BACKWARD_UNVERIFIED")
    return {"scope": "QLORA_BACKEND_PREFLIGHT", "state": "HOLD", "reasons": reasons,
            "bitsandbytes_version": bnb, "compute_capability": compute_capability,
            "available_vram_bytes": available_vram_bytes, "runnable": False,
            "native_verified": False}


def prepare_efficient_model(spec, model):
    """Exact module paths for LoRA; exact parameter names for selective SFT."""
    import torch
    from peft import LoraConfig, get_peft_model
    require(isinstance(spec, EfficientSFTSpec), "efficient SFT spec required")
    params = dict(model.named_parameters())
    require(params and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in params.values()),
            "CPU FP32 model required")
    require(all(p.requires_grad for p in params.values()) and not hasattr(model, "peft_config"),
            "fresh base required")
    require(not getattr(model.config, "is_encoder_decoder", False), "causal LM required")
    if spec.method == "selective_training":
        require(set(spec.targets) <= set(params), "unknown or aliased parameter path")
        require(len(spec.targets) < len(params), "selective route requires frozen parameters")
        for name, p in params.items():
            p.requires_grad_(name in spec.targets)
        require({n for n,p in model.named_parameters() if p.requires_grad} == set(spec.targets),
                "selection layout drift")
        return model
    modules = dict(model.named_modules())
    require(all(name in modules and isinstance(modules[name], torch.nn.Linear) for name in spec.targets),
            "LoRA requires exact supported linear module paths")
    require(not any(name.endswith("." + target) for name in modules for target in spec.targets),
            "ambiguous PEFT suffix match")
    wrapped = get_peft_model(model, LoraConfig(r=spec.rank, lora_alpha=2*spec.rank,
                    lora_dropout=0.0, bias="none", target_modules=list(spec.targets), task_type="CAUSAL_LM"))
    actual = {name for name, _ in wrapped.base_model.model.named_modules()
              if hasattr(_, "lora_A")}
    require(actual == set(spec.targets), "native LoRA target mismatch")
    require(all("lora_" in name for name,p in wrapped.named_parameters() if p.requires_grad),
            "unexpected trainable base parameter")
    return wrapped


def train_efficient_cpu(spec, model, tokenizer, output_root, *, available_bytes):
    require(isinstance(spec, EfficientSFTSpec), "efficient SFT spec required")
    require(type(available_bytes) is int and available_bytes > 0, "known memory required")
    require(not Path(output_root).exists(), "existing output")
    # Conservative screening before mutating the caller's fresh model.
    count = sum(p.numel() for p in model.parameters())
    require(available_bytes >= 24*count + 512*1024**2, "memory screening blocked")
    model = prepare_efficient_model(spec, model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    require(0 < trainable < total, "efficient trainable count invalid")
    require(available_bytes >= 4*total + 20*trainable + 512*1024**2, "prepared memory screening blocked")
    artifact_kind = "PEFT_ADAPTER" if spec.method == "lora_sft" else "MODEL"
    result = _train_prepared_sft_cpu(spec.supervision, model, tokenizer, output_root,
                  route=ROUTE, identity=spec.identity, artifact_kind=artifact_kind)
    body = {k:v for k,v in result.items() if k != "receipt_digest"}
    body.update(scope="EFFICIENT_SFT_NATIVE_RESULT", method=spec.method, targets=list(spec.targets),
                rank=spec.rank, trainable_fraction=trainable/total,
                estimated_minimum_bytes=4*total+20*trainable+512*1024**2,
                estimate_not_peak_bound=True, resume_supported=False)
    return {**body, "receipt_digest": digest(body)}


def reload_lora_cpu(base, tokenizer, export, expected_digest, prompt):
    import torch
    from peft import PeftModel
    require(digest(_files(Path(export))) == expected_digest, "adapter artifact changed")
    require(all(p.device.type == "cpu" and p.dtype == torch.float32 for p in base.parameters()),
            "CPU FP32 base required")
    model = PeftModel.from_pretrained(base, str(export), is_trainable=False, local_files_only=True).eval()
    with torch.inference_mode():
        logits = model(**tokenizer(prompt, return_tensors="pt")).logits
    require(torch.isfinite(logits).all().item(), "nonfinite adapter reload")
    return {"finite": True, "artifact_digest": expected_digest, "logits_shape": list(logits.shape),
            "selected_model_qualified": False}
