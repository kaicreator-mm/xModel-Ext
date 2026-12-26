"""R6 04B backend configuration compiler: recipe + device -> EffectiveConfig + trace.

Pure CPU Python: never imports torch / transformers / trl / peft, never probes GPUs,
never accesses network, GitHub, files or subprocesses, and never launches training.

Inputs accepted as ``recipe``:
- ``MethodRevision`` (or its dict / method_id string): 04A defaults + method explicit
  layer + Preset (object / id / parameters dict) + user ``overrides`` layered via
  ``methods.method_schema`` for range/option/pin/inapplicability validation.
- ``RecipeDefinition`` (or raw Recipe v1 dict): parameters resolved by
  ``RecipeDefinition.resolve_parameters`` (unknown/missing/range rules preserved).
  Training-stage parameters bind to the selected backend; parameters bound only to
  non-training stages (e.g. ``max_new_tokens``) are preserved explicitly in
  ``non_training_parameters`` with exact stage targets, never silently dropped and
  never stuffed into SFTConfig. Unwired recipe parameters are rejected.
- ``ResolvedTemplate`` (from ``studio.resolve_template``).
- Plain parameter dict (explicit base layer over backend defaults).

Layers shown per parameter in ``trace``: default, method, preset, override and actual
(plus ``value`` alias, ``source``, native ``targets`` and ``target_values``).
``seed=0`` is preserved end-to-end. Unknown parameters and explicitly set parameters
not consumed by the selected backend are rejected (FieldError/ContractError) rather
than silently ignored or rewritten. BF16 requires CUDA compute capability >= 8.0:
SM70 / CC<8.0 raises BF16_UNSUPPORTED_ON_SM70 and unknown CC raises
BF16_HARDWARE_UNVERIFIED -- never a silent FP16 downgrade.

``EffectiveConfig`` is a compiled configuration, never execution authority
(``runnable=False``, ``training_authorized=False``, ``consumption_verified=False``).
Runtime consumption is proven separately via
``workflow.extension_sdk.verify_backend_consumption``.
"""
from dataclasses import replace
from math import isfinite
import re

from ...contracts import canonical, digest, loads, require
from ...contracts.legacy import ContractError
from ...contracts.recipe import FieldError, RecipeDefinition, numeric
from ...contracts.methods import (
    FIELD_SPECS,
    MethodRevision,
    Preset,
    builtin_presets,
    method_revision_from_draft,
    method_schema,
    new_method_revision,
    new_preset,
    preset_from_draft,
)
from ...contracts.studio import EffectiveConfig, ResolvedTemplate
from ...workflow.environments import CapabilitySnapshot, evaluate_capability_snapshot

VERSION = "training-config-compiler-v1"
CATALOG_SCHEMA = "xmodel.r6.training-backend-catalog.v1"

# Parameter aliases accepted at the API boundary (normalized before layering).
PARAMETER_ALIASES = {
    "lr": "learning_rate",
    "steps": "max_steps",
    "accumulation": "gradient_accumulation_steps",
}

# Fields validated/mapped by 04B per-backend rather than by 04A read-only/default rules.
BACKEND_HANDLED_PARAMS = frozenset({"alpha", "dropout", "target_modules"})
# Extra backend-specific inputs not in 04A FIELD_SPECS.
BACKEND_EXTRA_PARAMS = frozenset({"profile", "targets"})

# Scoped strictly to hymt_hf: never widen accepted parameters or aliases of other backends.
HYMT_PARAMETER_ALIASES = {
    "peak_lr": "learning_rate",
    "clip": "max_grad_norm",
    "decay": "lr_scheduler_type",
}
HYMT_EXTRA_PARAMS = frozenset({
    "weight_decay", "end_lr", "loss_weights", "loss_weighting",
    "per_direction_per_step", "micro_batch_size", "max_supervised_tokens_per_microbatch",
})

FORBIDDEN_AUTHORITY_KEYS = frozenset({
    "execute", "autostart", "training_authorized", "runnable", "run_id", "command", "shell",
    "training_authorized", "execution_authorized", "auto_execute",
})

ROUTE_CONTROL_FIELDS = (
    "backend", "device", "compute_capability", "training_objective", "teacher_output",
    "teacher_source", "adaptation_method",
)

LORA_TARGET_GROUPS = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}
LORA_SUFFIXES = list(LORA_TARGET_GROUPS["all"])
# Grounded in workflow/df13_cuda.py CAPABILITY: fp32/fp16 need SM70, bf16 needs SM80.
BF16_MIN_CAPABILITY = (8, 0)
NF4_MIN_CAPABILITY = (6, 0)

# PR97 workflow/hymt.py PROFILES and DEFAULTS (static native facts, not runtime claims).
HYMT_PROFILES = {
    "1.8b": {"route": "fp16-lora", "minimum_free_gib": 8, "dtype": "float16", "load_quantization": "none"},
    "7b": {"route": "nf4-double-fp16-qlora", "minimum_free_gib": 12, "dtype": "float16", "load_quantization": "nf4"},
}

DEFAULT_TARGET_MODULES = list(LORA_SUFFIXES)

BACKEND_ALIASES = {
    "trl": "transformers_trl",
    "trl_sft": "transformers_trl",
    "trl_sfttrainer": "transformers_trl",
    "transformers_trl": "transformers_trl",
    "native_trl": "native_trl_peft",
    "native_trl_peft": "native_trl_peft",
    "hf": "native_hf",
    "native_hf": "native_hf",
    "hf_trainer": "native_hf",
    "transformers": "native_hf",
    "transformers_trainer": "native_hf",
    "native_transformers": "native_transformers",
    "peft_bitsandbytes": "peft_bitsandbytes",
    "bitsandbytes": "peft_bitsandbytes",
    "qlora_bnb": "peft_bitsandbytes",
    "trl_distillation": "trl_distillation",
    "gkd_trl": "trl_distillation",
    "hymt_hf": "hymt_hf",
    "hymt": "hymt_hf",
    "native_hf_hymt": "hymt_hf",
    "llama_factory": "llama_factory",
    "llama-factory": "llama_factory",
    "lf": "llama_factory",
}

_SCHEMA_DEFAULTS = {k: spec["default"] for k, spec in FIELD_SPECS.items()}


def _int_range(lo, hi):
    return {"type": "integer", "minimum": lo, "maximum": hi}


def _num_range(lo=None, hi=None, *, exclusive_lo=False, exclusive_hi=False):
    out = {"type": "number"}
    if lo is not None:
        out["exclusiveMinimum" if exclusive_lo else "minimum"] = lo
    if hi is not None:
        out["exclusiveMaximum" if exclusive_hi else "maximum"] = hi
    # check_value in recipe.py only knows minimum/maximum/exclusiveMinimum; handle exclusiveMaximum locally.
    return out


COMMON_RANGES = {
    "rank": _int_range(1, 64),
    "alpha": _int_range(1, 512),
    "learning_rate": _num_range(0, 1.0, exclusive_lo=True),
    "max_steps": _int_range(1, 1000000),
    "max_length": _int_range(8, 4096),
    "seed": _int_range(0, 2 ** 32 - 1),
    "gradient_accumulation_steps": _int_range(1, 1024),
    "max_grad_norm": _num_range(0.0, 1000.0),
    "dropout": _num_range(0.0, 1.0),
    "warmup_ratio": _num_range(0.0, 1.0),
    "warmup_steps": _int_range(0, 1000000),
    "temperature": _num_range(0.1, 20.0),
    "kd_weight": _num_range(0.0, 1.0),
    "top_p": _num_range(0.01, 1.0),
    "top_k": _int_range(0, 1000),
}


# ---------------------------------------------------------------------------
# Static backend metadata (pure data; JSON-serializable; runnable always False)
# ---------------------------------------------------------------------------

TRAINING_BACKENDS = {
    "transformers_trl": {
        "label": "TRL SFTTrainer 通用路由 (SFTConfig + LoraConfig)",
        "engine": "trl.SFTTrainer",
        "device_options": ["cpu", "cuda"],
        "adaptation_options": ["lora", "full"],
        "quantization_options": ["none"],
        "supported_optimizers": ["adamw_torch", "adamw_8bit"],
        "packages": ["transformers", "trl", "peft"],
        "source": "adapters/training/native.py; adapters/training/full_sft.py; workflow/df13_cuda.py (SFTConfig/LoraConfig)",
        "note": "通用 TRL SFTConfig/LoraConfig 映射；参数消费仍需运行期核对。",
    },
    "native_trl_peft": {
        "label": "原生有界 TRL/PEFT CPU 路由（LoRA SFT / 全参 SFT）",
        "engine": "adapters.training.native.run_bounded_native / train_full_cpu",
        "device_options": ["cpu"],
        "adaptation_options": ["lora", "full"],
        "quantization_options": ["none"],
        "supported_optimizers": ["adamw_torch"],
        "packages": ["transformers", "trl", "peft"],
        "source": "adapters/training/native.py run_bounded_native; adapters/training/efficient.py",
        "note": "固定 lr_scheduler=linear、warmup=0、lora_dropout=0、optim=adamw_torch；仅固定值可被显式指定。",
    },
    "native_hf": {
        "label": "纯 Hugging Face Trainer / TrainingArguments 全参路由（无 LoRA）",
        "engine": "transformers.Trainer",
        "device_options": ["cpu", "cuda"],
        "adaptation_options": ["full"],
        "quantization_options": ["none"],
        "supported_optimizers": ["adamw_torch", "adamw_8bit"],
        "packages": ["transformers"],
        "source": "adapters/distillation/token_kd.py TrainingArguments; adapters/training/corpus.py TrainingArguments",
        "note": "使用 TrainingArguments 而非 TRL SFTConfig，无 LoraConfig；rank 覆盖在此后端拒绝而非静默丢参。",
    },
    "native_transformers": {
        "label": "原生 Transformers Trainer CPU 语料/Token KD 路由",
        "engine": "transformers.Trainer + TokenKDSpec",
        "device_options": ["cpu"],
        "adaptation_options": ["full"],
        "quantization_options": ["none"],
        "supported_optimizers": ["adamw_torch"],
        "packages": ["transformers"],
        "source": "adapters/distillation/token_kd.py; adapters/training/corpus.py",
        "note": "固定 gradient_accumulation_steps=1、FP32 CPU、optim=adamw_torch；不消费 top_p/top_k。",
    },
    "peft_bitsandbytes": {
        "label": "PEFT + bitsandbytes NF4 QLoRA 候选路由",
        "engine": "trl.SFTTrainer + BitsAndBytesConfig(NF4)",
        "device_options": ["cuda"],
        "adaptation_options": ["lora", "qlora"],
        "quantization_options": ["nf4"],
        "supported_optimizers": ["adamw_torch", "adamw_8bit"],
        "packages": ["peft", "bitsandbytes", "transformers", "trl"],
        "source": "adapters/training/efficient.py qlora_preflight; PR97 hymt.py base_model",
        "note": "NF4 硬件/内核/反向未实测验证，始终保留 HOLD blockers；SM70 拒绝 BF16。",
    },
    "trl_distillation": {
        "label": "TRL DistillationTrainer (GKD) 后端",
        "engine": "trl.DistillationTrainer",
        "device_options": ["cpu", "cuda"],
        "adaptation_options": ["none", "full"],
        "quantization_options": ["none"],
        "supported_optimizers": ["adamw_torch"],
        "packages": ["trl", "transformers"],
        "source": "adapters/distillation/advanced.py train_gkd_cpu DistillationConfig",
        "note": "固定 kd_weight=1.0、top_p=1.0、top_k=0（on-policy 原生探针约束）。",
    },
    "hymt_hf": {
        "label": "Native HF 自定义 Hy-MT 双语循环（#97 hymt 参数契约）",
        "engine": "custom torch loop (AdamW + GradScaler FP16 autocast)",
        "device_options": ["cuda"],
        "adaptation_options": ["lora", "qlora"],
        "quantization_options": ["none", "nf4"],
        "supported_optimizers": ["adamw_torch"],
        "packages": ["torch", "transformers", "peft"],
        "source": "PR97 workflow/hymt.py DEFAULTS/options/base_model/fit_adapter (62a2f60) + R6 06C native_hf",
        "note": "字段为 lr/steps/accumulation/alpha/rank；alpha 可独立指定；accumulation 须偶数（双向等分）；"
                "R6 06C 原生循环支持 seed=0（R41 固定 seed=0）与按句归一/方向权重/预热余弦显式参数。",
    },
    "llama_factory": {
        "label": "LLaMA-Factory 隔离 CLI/YAML 候选后端",
        "engine": "llamafactory-cli (isolated YAML/argv consumer)",
        "device_options": ["cpu", "cuda"],
        "adaptation_options": ["lora", "full"],
        "quantization_options": ["none"],
        "supported_optimizers": ["adamw_torch", "adamw_8bit"],
        "packages": [],
        "source": "R5.5 / R6 06F EffectiveConfig->argv+YAML contract",
        "note": "输出 YAML 可序列化字典；model_name_or_path/dataset/output_dir 由 06F 运行时绑定，不在纯配置伪造；"
                "未验证组合禁用，不影响 HF/TRL。",
    },
}

# Overridable parameter sets and fixed native values per backend.
_FIXED_COMMON_NATIVE = {
    "optimizer": "adamw_torch",
    "lr_scheduler_type": "linear",
    "warmup_ratio": 0.0,
    "warmup_steps": 0,
    "load_quantization": "none",
}

_BACKEND_POLICY = {
    "transformers_trl": {
        "fixed": {"load_quantization": "none"},
        "overridable": ["rank", "learning_rate", "max_steps", "max_length", "seed",
                        "gradient_accumulation_steps", "max_grad_norm", "optimizer",
                        "lr_scheduler_type", "warmup_ratio", "warmup_steps", "dtype",
                        "dropout", "target_modules"],
        "ranges": {"max_grad_norm": _num_range(0.0, 1000.0)},
        "alpha_mode": "derived",
    },
    "native_trl_peft": {
        "fixed": {**_FIXED_COMMON_NATIVE, "dropout": 0.0, "target_modules": DEFAULT_TARGET_MODULES},
        "overridable": ["rank", "learning_rate", "max_steps", "max_length", "seed",
                        "gradient_accumulation_steps", "max_grad_norm", "dtype"],
        "ranges": {"gradient_accumulation_steps": _int_range(1, 64),
                   "max_grad_norm": _num_range(0, 1000.0, exclusive_lo=True)},
        "alpha_mode": "derived",
    },
    "native_hf": {
        "fixed": {"load_quantization": "none"},
        "overridable": ["learning_rate", "max_steps", "max_length", "seed",
                        "gradient_accumulation_steps", "max_grad_norm", "optimizer",
                        "lr_scheduler_type", "warmup_ratio", "warmup_steps", "dtype"],
        "ranges": {},
        "alpha_mode": "none",
    },
    "native_transformers": {
        "fixed": {**_FIXED_COMMON_NATIVE, "gradient_accumulation_steps": 1, "max_grad_norm": 1.0},
        "overridable": ["learning_rate", "max_steps", "max_length", "seed", "dtype",
                        "temperature", "kd_weight"],
        "ranges": {"learning_rate": _num_range(1e-8, 1.0)},
        "alpha_mode": "none",
    },
    "peft_bitsandbytes": {
        "fixed": {"load_quantization": "nf4", "weight_bits": 4},
        "overridable": ["rank", "learning_rate", "max_steps", "max_length", "seed",
                        "gradient_accumulation_steps", "max_grad_norm", "optimizer",
                        "lr_scheduler_type", "warmup_ratio", "warmup_steps", "dtype",
                        "dropout", "target_modules"],
        "ranges": {"max_grad_norm": _num_range(0.0, 1000.0)},
        "alpha_mode": "derived",
        "defaults": {"adaptation_method": "qlora", "load_quantization": "nf4", "dtype": "float16"},
    },
    "trl_distillation": {
        "fixed": {**_FIXED_COMMON_NATIVE, "gradient_accumulation_steps": 1, "max_grad_norm": 1.0,
                  "top_p": 1.0, "top_k": 0, "kd_weight": 1.0},
        "overridable": ["learning_rate", "max_steps", "max_length", "seed", "dtype", "temperature"],
        "ranges": {},
        "alpha_mode": "none",
        "defaults": {"adaptation_method": "full", "kd_weight": 1.0},
    },
    "hymt_hf": {
        "fixed": {},
        "overridable": ["rank", "learning_rate", "max_steps", "gradient_accumulation_steps",
                        "max_length", "seed", "targets", "dtype", "load_quantization",
                        "alpha", "dropout", "target_modules", "max_grad_norm",
                        "lr_scheduler_type", "warmup_steps", "weight_decay", "end_lr",
                        "loss_weights", "loss_weighting", "per_direction_per_step",
                        "micro_batch_size", "max_supervised_tokens_per_microbatch"],
        "ranges": {
            "rank": _int_range(1, 128),
            "learning_rate": _num_range(0, 0.01, exclusive_lo=True),
            "gradient_accumulation_steps": _int_range(2, 256),
            "seed": _int_range(0, 2 ** 31 - 1),
            "load_quantization": {"type": "string", "options": ["none", "nf4"]},
            "targets": {"type": "string", "options": ["attention", "mlp", "all"]},
            "dtype": {"type": "string", "options": ["float32", "float16", "bfloat16"]},
            "max_grad_norm": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1000.0},
            "dropout": {"type": "number", "minimum": 0.0, "maximum": 0.9},
            "lr_scheduler_type": {"type": "string", "options": ["cosine", "linear", "constant"]},
            "warmup_steps": _int_range(0, 1000000),
            "weight_decay": {"type": "number", "minimum": 0.0, "maximum": 10.0},
            "end_lr": _num_range(0, 0.01, exclusive_lo=True),
            "loss_weights": {"type": "object"},
            "loss_weighting": {"type": "string", "options": ["mean_of_sentence_means"]},
            "per_direction_per_step": _int_range(1, 128),
            "micro_batch_size": _int_range(1, 256),
            "max_supervised_tokens_per_microbatch": _int_range(1, 1000000),
        },
        "alpha_mode": "independent",
        "defaults": {
            "rank": 16, "learning_rate": 5e-5, "max_steps": 2, "gradient_accumulation_steps": 4,
            "max_length": 512, "seed": 42, "dtype": "float16", "load_quantization": "none",
            "targets": "attention", "adaptation_method": "lora",
        },
    },
    "llama_factory": {
        "fixed": {},
        "overridable": ["rank", "alpha", "dropout", "learning_rate", "max_steps", "max_length",
                        "seed", "gradient_accumulation_steps", "max_grad_norm", "optimizer",
                        "lr_scheduler_type", "warmup_ratio", "warmup_steps", "dtype"],
        "ranges": {"max_grad_norm": _num_range(0.0, 1000.0)},
        "alpha_mode": "derived",
    },
}

_RUNTIME_BINDINGS = {
    "llama_factory": ["model_name_or_path", "dataset", "output_dir"],
    "transformers_trl": ["output_dir"],
    "native_trl_peft": ["output_dir"],
    "native_hf": ["output_dir"],
    "native_transformers": ["output_dir"],
    "peft_bitsandbytes": ["output_dir"],
    "trl_distillation": ["output_dir"],
    "hymt_hf": [],
}


def backend_catalog():
    """Deterministic static catalog of 04B training backend contracts (never runtime claim)."""
    backends = {}
    for key, meta in TRAINING_BACKENDS.items():
        policy = _BACKEND_POLICY[key]
        backends[key] = {
            **{k: (list(v) if isinstance(v, list) else v) for k, v in meta.items()},
            "parameters": sorted(set(policy["overridable"]) | set(policy["fixed"])
                                 | ({"alpha"} if policy["alpha_mode"] != "none" else set())),
            "overridable_parameters": sorted(policy["overridable"]),
            "fixed_values": {k: (list(v) if isinstance(v, list) else v)
                             for k, v in policy["fixed"].items()},
            "alpha_mode": policy["alpha_mode"],
            "runtime_bindings_required": list(_RUNTIME_BINDINGS[key]),
            "runnable": False, "native_verified": False, "training_authorized": False,
        }
    body = {
        "schema": CATALOG_SCHEMA, "version": VERSION, "scope": "STATIC_BACKEND_CONTRACT_ONLY",
        "backends": backends, "aliases": dict(BACKEND_ALIASES),
        "lora_target_groups": {k: list(v) for k, v in LORA_TARGET_GROUPS.items()},
        "bf16_minimum_capability": list(BF16_MIN_CAPABILITY),
        "hymt_profiles": {k: dict(v) for k, v in HYMT_PROFILES.items()},
        "runnable": False, "training_authorized": False,
    }
    return {**body, "catalog_digest": digest(body)}


list_backends = backend_catalog


# ---------------------------------------------------------------------------
# Errors and small pure helpers
# ---------------------------------------------------------------------------


class EffectiveConfigError(FieldError):
    """FieldError raised for 04B compile rejection; carries unconsumed mapping."""

    unconsumed = None


def _json_copy(value, label="value"):
    try:
        raw = canonical(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(label + ": value must be finite canonical JSON") from exc
    if len(raw) > 4 * 1024 * 1024:
        raise ContractError(label + ": payload too large")
    return loads(raw.decode("utf-8"))


def _assert_no_authority(value, label):
    if isinstance(value, dict):
        bad = sorted(set(value) & FORBIDDEN_AUTHORITY_KEYS)
        if bad:
            raise FieldError(label + "." + bad[0], "参数覆盖不得包含执行权限字段", None,
                             code="FORBIDDEN_AUTHORITY_KEY")
        for child in value.values():
            _assert_no_authority(child, label)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _assert_no_authority(child, label)


def _num_eq(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return isfinite(a) and isfinite(b) and float(a) == float(b)
    return canonical(a) == canonical(b)


def _parse_cc(value, *, field_name="compute_capability"):
    if value is None or value == "":
        return None
    if isinstance(value, str):
        m = re.fullmatch(r"(\d+)\.(\d+)", value.strip())
        if not m:
            raise FieldError(field_name, "compute_capability must look like '7.0'", None,
                             code="INVALID_PARAMETER_VALUE")
        return (int(m.group(1)), int(m.group(2)))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        a, b = value
        if type(a) is int and type(b) is int and a >= 0 and b >= 0:
            return (a, b)
    raise FieldError(field_name, "invalid compute_capability", None, code="INVALID_PARAMETER_VALUE")


def _set_path(root, dotted, value):
    parts = dotted.split(".")
    cur = root
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = _json_copy(value, "config target value")


def _get_path(root, dotted):
    if dotted in root:
        return True, root[dotted]
    cur = root
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def _check_range_value(name, value, rng):
    rtype = rng.get("type", "number")
    if rtype == "integer":
        if type(value) is not int:
            return FieldError(name, "integer required", rng, code="INVALID_PARAMETER_TYPE")
    elif rtype == "number":
        if not numeric(value, "number"):
            return FieldError(name, "finite number required", rng, code="INVALID_PARAMETER_TYPE")
    elif rtype == "string":
        if not isinstance(value, str):
            return FieldError(name, "string required", rng, code="INVALID_PARAMETER_TYPE")
        if rng.get("options") is not None and value not in rng["options"]:
            return FieldError(name, "value not in allowed options", rng,
                              code="INVALID_PARAMETER_VALUE", allowed=list(rng["options"]))
        return None
    elif rtype == "list[string]":
        if type(value) is not list or not value or not all(
                isinstance(x, str) and x for x in value):
            return FieldError(name, "non-empty list of strings required", rng,
                              code="INVALID_PARAMETER_TYPE")
        return None

    if type(value) not in (int, float) or isinstance(value, bool):
        return None
    if "minimum" in rng and value < rng["minimum"]:
        return FieldError(name, "parameter out of range", rng, code="PARAMETER_OUT_OF_RANGE")
    if "maximum" in rng and value > rng["maximum"]:
        return FieldError(name, "parameter out of range", rng, code="PARAMETER_OUT_OF_RANGE")
    if "exclusiveMinimum" in rng and value <= rng["exclusiveMinimum"]:
        return FieldError(name, "parameter below exclusive minimum", rng, code="PARAMETER_OUT_OF_RANGE")
    if "exclusiveMaximum" in rng and value >= rng["exclusiveMaximum"]:
        return FieldError(name, "parameter above exclusive maximum", rng, code="PARAMETER_OUT_OF_RANGE")
    if rtype == "string" and rng.get("options") is not None and value not in rng["options"]:
        return FieldError(name, "value not in allowed options", rng,
                          code="INVALID_PARAMETER_VALUE", allowed=list(rng["options"]))
    return None


def _range_for(name, backend_ranges):
    base = _json_copy(FIELD_SPECS[name]["range"]) if name in FIELD_SPECS else {"type": "number"}
    override = (backend_ranges or {}).get(name)
    if override:
        base = {**base, **_json_copy(override)}
    return base


def _matches_rule(rule, values):
    if rule is None:
        return True
    if "all" in rule:
        return all(_matches_rule(r, values) for r in rule["all"])
    if "any" in rule:
        return any(_matches_rule(r, values) for r in rule["any"])
    v = values.get(rule.get("field"))
    if "eq" in rule:
        return v == rule["eq"]
    if "ne" in rule:
        return v != rule["ne"]
    if "in" in rule:
        return v in rule["in"]
    return False


# ---------------------------------------------------------------------------
# Device + 07A CapabilitySnapshot normalization (pure data; never probes)
# ---------------------------------------------------------------------------


def _is_snapshot_like(value):
    return isinstance(value, CapabilitySnapshot) or (
        isinstance(value, dict) and value.get("scope") == "ENVIRONMENT_CAPABILITY_SNAPSHOT"
    )


def _normalize_device_and_env(device, environment, *, now=None, project_id=None):
    if isinstance(device, CapabilitySnapshot) or (
            isinstance(device, dict) and device.get("scope") == "ENVIRONMENT_CAPABILITY_SNAPSHOT"):
        if environment is not None:
            raise ContractError("pass environment snapshot either as device or environment, not both")
        environment = device
        snap_tmp = CapabilitySnapshot.from_dict(environment)
        device = "cuda" if snap_tmp.cuda_available else "cpu"

    snap = None
    evaluated = None
    if environment is not None:
        snap = CapabilitySnapshot.from_dict(environment)
        if project_id is not None and snap.project_id is not None and snap.project_id != project_id:
            raise ContractError("cross-project environment snapshot")
        evaluated = evaluate_capability_snapshot(snap, now=now)
        if (project_id is not None and evaluated.project_id is not None
                and evaluated.project_id != project_id):
            raise ContractError("cross-project environment snapshot")

    env_info = {
        "present": snap is not None,
        "fresh": False,
        "stale": True,
        "state": None,
        "status": None,
        "cuda_available": None,
        "capability_digest": None,
        "ref": None,
        "project_id": None,
        "environment_id": None,
        "devices": [],
        "ram_available_bytes": None,
        "packages": {},
    }
    if evaluated is not None:
        fresh = (not evaluated.stale) and evaluated.sampled_at is not None
        env_info.update({
            "fresh": fresh, "stale": bool(evaluated.stale or not fresh),
            "state": evaluated.state, "status": evaluated.status,
            "cuda_available": evaluated.cuda_available,
            "capability_digest": evaluated.capability_digest if fresh else None,
            "ref": evaluated.ref, "project_id": evaluated.project_id,
            "environment_id": evaluated.environment_id,
            # Only non-stale sections from evaluate_capability_snapshot; stale sections are wiped UNKNOWN.
            "devices": list(evaluated.gpu.get("devices") or []) if fresh else [],
            "ram_available_bytes": evaluated.cpu.get("ram_available_bytes") if fresh else None,
            "packages": dict(evaluated.framework.get("packages") or {}) if fresh else {},
        })

    name_label = None
    device_uuid = None
    total_mem = None
    free_mem = None
    ram_avail = env_info["ram_available_bytes"]
    raw_cc = None
    index = None

    if isinstance(device, str):
        s = device.strip()
        low = s.lower()
        if low == "cpu":
            dev_type = "cpu"
        elif low == "cuda":
            dev_type = "cuda"
            index = 0
        elif re.fullmatch(r"cuda:\d+", low):
            dev_type = "cuda"
            index = int(low.split(":", 1)[1])
        elif s.upper() == "V100":
            # Tesla V100 is SM70 (compute capability 7.0) -- grounded hardware fact.
            dev_type = "cuda"
            index = 0
            raw_cc = [7, 0]
            name_label = s.upper()
        else:
            raise FieldError("device", "device must be cpu, cuda, cuda:N, V100 or device dict",
                             None, code="INVALID_DEVICE")
    elif isinstance(device, dict):
        allowed = {"device_type", "type", "device", "index", "device_index", "compute_capability",
                   "total_memory_bytes", "free_memory_bytes", "uuid", "name", "ram_available_bytes",
                   "memory_bytes"}
        extra = sorted(set(device) - allowed)
        if extra:
            raise FieldError("device", "unknown device fields: " + ", ".join(extra), None,
                             code="INVALID_DEVICE")
        dt_raw = device.get("device_type") or device.get("type")
        dstr = device.get("device")
        if dt_raw is None and isinstance(dstr, str):
            dt_raw = dstr.split(":", 1)[0]
        if not isinstance(dt_raw, str):
            raise FieldError("device", "device dict requires device_type ('cpu' or 'cuda')", None,
                             code="INVALID_DEVICE")
        low = dt_raw.strip().lower()
        if low == "cpu":
            dev_type = "cpu"
        elif low == "cuda":
            dev_type = "cuda"
        else:
            raise FieldError("device", "unsupported device_type " + dt_raw, None, code="INVALID_DEVICE")
        raw_index = device.get("index", device.get("device_index"))
        if raw_index is None and isinstance(dstr, str) and ":" in dstr:
            tail = dstr.split(":", 1)[1]
            if tail.isdigit():
                raw_index = int(tail)
        if dev_type == "cuda":
            index = 0 if raw_index is None else raw_index
            if type(index) is not int or index < 0:
                raise FieldError("device", "CUDA device index must be integer >= 0", None,
                                 code="INVALID_DEVICE")
        else:
            index = None
        raw_cc = device.get("compute_capability")
        for k_src, k_dst in (("total_memory_bytes", "total"), ("free_memory_bytes", "free"),
                             ("memory_bytes", "total")):
            v = device.get(k_src)
            if v is not None:
                if type(v) is not int or v <= 0:
                    raise FieldError("device", k_src + " must be positive integer", None,
                                     code="INVALID_DEVICE")
                if k_dst == "total" and total_mem is None:
                    total_mem = v
                elif k_dst == "free":
                    free_mem = v
        if isinstance(device.get("ram_available_bytes"), int) and device["ram_available_bytes"] > 0:
            ram_avail = device["ram_available_bytes"]
        device_uuid = device.get("uuid") if isinstance(device.get("uuid"), str) else None
        name_label = device.get("name") if isinstance(device.get("name"), str) else None
    else:
        raise FieldError("device", "device must be a string, mapping or CapabilitySnapshot", None,
                         code="INVALID_DEVICE")

    selected_gpu = None
    if dev_type == "cuda":
        if evaluated is not None and env_info["fresh"] and env_info["cuda_available"] is False:
            raise FieldError("device", "environment snapshot reports CUDA unavailable; refusing CPU fallback",
                             None, code="CUDA_DEVICE_UNAVAILABLE")
        devices = env_info["devices"]
        if devices:
            matches = [d for d in devices if d.get("index") == index]
            if not matches and index is not None and all("index" in d for d in devices):
                raise FieldError("device", f"CUDA device index {index} not present in environment snapshot",
                                 None, code="CUDA_DEVICE_UNAVAILABLE")
            selected_gpu = matches[0] if matches else devices[0]
        if selected_gpu is not None and env_info["fresh"]:
            if raw_cc is None:
                raw_cc = selected_gpu.get("capability") or selected_gpu.get("compute_capability")
            if total_mem is None:
                total_mem = selected_gpu.get("total_memory_bytes")
            if free_mem is None:
                free_mem = selected_gpu.get("free_memory_bytes")
            if device_uuid is None and isinstance(selected_gpu.get("uuid"), str):
                device_uuid = selected_gpu.get("uuid")

    cc_tuple = _parse_cc(raw_cc)
    dev_norm = {
        "device_type": dev_type,
        "type": dev_type,
        "index": index if dev_type == "cuda" else None,
        "device": ("cuda:" + str(index)) if dev_type == "cuda" else "cpu",
        "compute_capability": list(cc_tuple) if cc_tuple is not None else None,
    }
    if total_mem is not None:
        dev_norm["total_memory_bytes"] = int(total_mem)
    if free_mem is not None:
        dev_norm["free_memory_bytes"] = int(free_mem)
    if ram_avail is not None and type(ram_avail) is int and ram_avail > 0:
        dev_norm["ram_available_bytes"] = int(ram_avail)
    if device_uuid is not None:
        dev_norm["uuid"] = device_uuid
    if name_label is not None:
        dev_norm["name"] = name_label
    return dev_norm, env_info, cc_tuple


# ---------------------------------------------------------------------------
# Input coercion and layering
# ---------------------------------------------------------------------------


def _normalize_aliases(mapping, label, *, extra_aliases=None):
    if mapping is None:
        return {}
    if not isinstance(mapping, dict):
        raise FieldError(label, label + " must be a dict", None, code="INVALID_OVERRIDES")
    _assert_no_authority(mapping, label)
    out = {}
    table = ({**PARAMETER_ALIASES, **extra_aliases} if extra_aliases else PARAMETER_ALIASES)
    for k, v in mapping.items():
        if not isinstance(k, str):
            raise FieldError(label, "parameter names must be strings", None, code="INVALID_OVERRIDES")
        canon_k = table.get(k, k)
        if canon_k in out and not _num_eq(out[canon_k], v):
            raise FieldError(canon_k, f"conflicting values for {canon_k} and alias {k}", None,
                             code="AMBIGUOUS_PARAMETER")
        out[canon_k] = _json_copy(v, label + "." + canon_k)
    return out


def _extra_params_for_backend(backend_key):
    """Backend-specific extra parameter space (hymt extras never leak to other backends)."""
    if backend_key == "hymt_hf":
        return BACKEND_EXTRA_PARAMS | HYMT_EXTRA_PARAMS
    return BACKEND_EXTRA_PARAMS


def _apply_backend_aliases(selected_backend, overrides_in, preset_map, method_map):
    """Apply hymt-only aliases after selected_backend is known; other backends untouched."""
    if selected_backend != "hymt_hf":
        return overrides_in, preset_map, method_map
    return (
        _normalize_aliases(overrides_in, "overrides", extra_aliases=HYMT_PARAMETER_ALIASES),
        _normalize_aliases(preset_map, "preset", extra_aliases=HYMT_PARAMETER_ALIASES),
        _normalize_aliases(method_map, "recipe", extra_aliases=HYMT_PARAMETER_ALIASES),
    )


def _coerce_method_revision(recipe, project_id):
    if isinstance(recipe, MethodRevision):
        mr = recipe
    elif isinstance(recipe, str):
        mr = new_method_revision(project_id or "default", recipe, 1)
    elif type(recipe) is dict:
        if "proposal" in recipe or "draft" in recipe:
            mr = method_revision_from_draft(recipe, project_id=project_id)
        elif "dimensions" in recipe and ("method_id" in recipe or "id" in recipe):
            mr = MethodRevision.from_dict(recipe)
        elif "project_id" not in recipe and project_id is not None:
            mr = method_revision_from_draft(recipe, project_id=project_id)
        else:
            raise FieldError("recipe", "dict is not a MethodRevision or RecipeDefinition", None,
                             code="INVALID_RECIPE")
    else:
        raise FieldError("recipe", "unsupported MethodRevision input", None, code="INVALID_RECIPE")
    if project_id is not None and mr.project_id != project_id:
        raise ContractError("cross-project method access")
    return mr


def _coerce_preset_obj(preset, project_id, method_id):
    if preset is None:
        return None
    if isinstance(preset, Preset):
        obj = preset
    elif isinstance(preset, str):
        choices = {p.preset_id: p for p in builtin_presets(project_id or "default")}
        if preset not in choices:
            raise FieldError("preset", "unknown builtin preset id", None,
                             code="UNKNOWN_PRESET", allowed=sorted(choices))
        obj = choices[preset]
    elif type(preset) is dict:
        if "proposal" in preset or "draft" in preset:
            obj = preset_from_draft(preset, project_id=project_id or "default")
        elif any(k in preset for k in ("preset_id", "id", "method_id", "method_digest",
                                      "method_revision", "parameters")) and (
                any(k in preset for k in ("method_digest", "method_revision", "preset_id", "id"))
                and "parameters" in preset):
            obj = Preset.from_dict(preset)
        else:
            params = preset.get("parameters") if isinstance(preset.get("parameters"), dict) else preset
            obj = new_preset(project_id or "default",
                             str(preset.get("preset_id") or preset.get("id") or "inline-preset")
                             if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z",
                                             str(preset.get("preset_id") or preset.get("id") or ""))
                             else "inline-preset",
                             str(preset.get("method_id") or method_id),
                             1, parameters=params)
    else:
        raise FieldError("preset", "unsupported preset input", None, code="INVALID_PRESET")
    return obj


def _normalize_backend_key(value, default_key):
    if value is None:
        return default_key
    if not isinstance(value, str) or not value.strip():
        raise FieldError("backend", "backend must be a non-empty string", None,
                         code="UNSUPPORTED_TRAINING_BACKEND")
    key = BACKEND_ALIASES.get(value.strip(), value.strip())
    if key not in TRAINING_BACKENDS:
        raise FieldError("backend", "unknown training backend " + value, None,
                         code="UNSUPPORTED_TRAINING_BACKEND",
                         allowed=sorted(TRAINING_BACKENDS))
    return key


def _preset_param_mapping(preset):
    if preset is None:
        return {}
    if isinstance(preset, Preset):
        return _normalize_aliases(preset.parameters, "preset.parameters")
    if isinstance(preset, dict):
        raw = preset.get("parameters") if isinstance(preset.get("parameters"), dict) else preset
        # Exclude Preset identity metadata fields when given a Preset.to_dict() dict.
        meta = {"preset_id", "id", "method_id", "revision", "title", "method_revision",
                "method_digest", "sources", "origin", "imported_from", "digest", "ref",
                "schema_version", "kind", "project_id", "runnable", "training_authorized"}
        return _normalize_aliases({k: v for k, v in raw.items() if k not in meta}, "preset.parameters")
    if isinstance(preset, str):
        return None  # resolved later against builtin presets
    raise FieldError("preset", "unsupported preset mapping", None, code="INVALID_PRESET")


# ---------------------------------------------------------------------------
# Projection builders: resolved values + device -> native config sections & targets
# ---------------------------------------------------------------------------


def _lora_sft_sections(v, dev_type, *, include_lora, lq_overrides=None):
    lq = v["load_quantization"]
    dtype = v["dtype"]
    is_cpu = dev_type == "cpu"
    is_fp16 = (dev_type == "cuda" and dtype == "float16")
    is_bf16 = (dev_type == "cuda" and dtype == "bfloat16")
    sft = {
        "learning_rate": v["learning_rate"],
        "max_steps": v["max_steps"],
        "max_length": v["max_length"],
        "seed": v["seed"],
        "data_seed": v["seed"],
        "use_cpu": is_cpu,
        "fp16": is_fp16,
        "bf16": is_bf16,
        "tf32": False,
        "packing": False,
        "gradient_accumulation_steps": v["gradient_accumulation_steps"],
        "max_grad_norm": v["max_grad_norm"],
        "optim": v["optimizer"],
        "lr_scheduler_type": v["lr_scheduler_type"],
        "warmup_ratio": v["warmup_ratio"],
        "warmup_steps": v["warmup_steps"],
    }
    loading = {"dtype": dtype, "quantization": lq}
    if lq == "nf4":
        loading["load_in_4bit"] = True
        loading["bnb_4bit_quant_type"] = "nf4"
    elif lq == "int8":
        loading["load_in_8bit"] = True

    tvals = {
        "learning_rate": {"SFTConfig.learning_rate": v["learning_rate"]},
        "max_steps": {"SFTConfig.max_steps": v["max_steps"]},
        "max_length": {"SFTConfig.max_length": v["max_length"]},
        "seed": {"SFTConfig.seed": v["seed"], "SFTConfig.data_seed": v["seed"]},
        "dtype": {"ModelLoading.dtype": dtype, "SFTConfig.fp16": is_fp16, "SFTConfig.bf16": is_bf16},
        "gradient_accumulation_steps": {"SFTConfig.gradient_accumulation_steps": v["gradient_accumulation_steps"]},
        "max_grad_norm": {"SFTConfig.max_grad_norm": v["max_grad_norm"]},
        "optimizer": {"SFTConfig.optim": v["optimizer"]},
        "lr_scheduler_type": {"SFTConfig.lr_scheduler_type": v["lr_scheduler_type"]},
        "warmup_ratio": {"SFTConfig.warmup_ratio": v["warmup_ratio"]},
        "warmup_steps": {"SFTConfig.warmup_steps": v["warmup_steps"]},
        "load_quantization": {"ModelLoading.quantization": lq},
    }
    params = ["learning_rate", "max_steps", "max_length", "seed", "dtype",
              "gradient_accumulation_steps", "max_grad_norm", "optimizer",
              "lr_scheduler_type", "warmup_ratio", "warmup_steps", "load_quantization"]
    config = {"SFTConfig": sft, "ModelLoading": loading}

    if include_lora:
        lora = {
            "r": v["rank"],
            "lora_alpha": v["alpha"],
            "lora_dropout": v["dropout"],
            "target_modules": list(v["target_modules"]),
        }
        config["LoraConfig"] = lora
        tvals.update({
            "rank": {"LoraConfig.r": v["rank"]},
            "alpha": {"LoraConfig.lora_alpha": v["alpha"]},
            "dropout": {"LoraConfig.lora_dropout": v["dropout"]},
            "target_modules": {"LoraConfig.target_modules": list(v["target_modules"])},
        })
        params.extend(["rank", "alpha", "dropout", "target_modules"])

    fixed_targets = {
        "SFTConfig.use_cpu": is_cpu, "SFTConfig.tf32": False, "SFTConfig.packing": False,
    }
    if lq == "nf4":
        fixed_targets["ModelLoading.load_in_4bit"] = True
        fixed_targets["ModelLoading.bnb_4bit_quant_type"] = "nf4"

    parameter_keys = {
        "rank": ["r", "lora_rank"], "alpha": ["lora_alpha"], "dropout": ["lora_dropout"],
        "learning_rate": ["learning_rate"], "max_steps": ["max_steps"],
        "max_length": ["max_length"], "seed": ["seed"], "dtype": ["dtype"],
        "load_quantization": ["load_quantization", "quantization"],
        "optimizer": ["optim", "optimizer"], "target_modules": ["target_modules"],
        "gradient_accumulation_steps": ["gradient_accumulation_steps"],
        "max_grad_norm": ["max_grad_norm"], "lr_scheduler_type": ["lr_scheduler_type"],
        "warmup_ratio": ["warmup_ratio"], "warmup_steps": ["warmup_steps"],
    }
    return {
        "config": config, "parameters": params, "target_values": tvals,
        "fixed_targets": fixed_targets, "parameter_keys": parameter_keys,
    }


def _project_backend(backend, v, dev_norm, route_extras):
    dev_type = dev_norm["device_type"]
    is_cpu = dev_type == "cpu"
    is_fp16 = (dev_type == "cuda" and v.get("dtype") == "float16")
    is_bf16 = (dev_type == "cuda" and v.get("dtype") == "bfloat16")

    if backend in ("transformers_trl", "native_trl_peft"):
        include_lora = route_extras["adaptation_method"] != "full"
        out = _lora_sft_sections(v, dev_type, include_lora=include_lora)
        lq = v["load_quantization"]
        if include_lora:
            if dev_type == "cpu":
                route = "trl-peft-cpu-v1"
            else:
                suffix = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}[v["dtype"]]
                route = f"trl-peft-cuda-{suffix}-v1"
        else:
            route = "trl-full-sft-cpu-fp32-v1" if dev_type == "cpu" else f"trl-full-sft-cuda-{v['dtype']}-v1"
        out["route"] = route
        return out

    if backend == "peft_bitsandbytes":
        out = _lora_sft_sections(v, dev_type, include_lora=True)
        wb = v.get("weight_bits", 4)
        out["config"]["ModelLoading"]["weight_bits"] = wb
        out["target_values"]["weight_bits"] = {"ModelLoading.weight_bits": wb}
        out["parameters"].append("weight_bits")
        out["parameter_keys"]["weight_bits"] = ["weight_bits"]
        out["route"] = "peft-bnb-qlora-sft-cuda-nf4-v1"
        return out

    if backend == "native_hf":
        ta = {
            "learning_rate": v["learning_rate"], "max_steps": v["max_steps"],
            "seed": v["seed"], "data_seed": v["seed"], "use_cpu": is_cpu,
            "fp16": is_fp16, "bf16": is_bf16, "tf32": False,
            "gradient_accumulation_steps": v["gradient_accumulation_steps"],
            "max_grad_norm": v["max_grad_norm"], "optim": v["optimizer"],
            "lr_scheduler_type": v["lr_scheduler_type"],
            "warmup_ratio": v["warmup_ratio"], "warmup_steps": v["warmup_steps"],
        }
        config = {
            "TrainingArguments": ta,
            "DataSpec": {"max_length": v["max_length"]},
            "ModelLoading": {"dtype": v["dtype"], "quantization": v["load_quantization"]},
        }
        tvals = {
            "learning_rate": {"TrainingArguments.learning_rate": v["learning_rate"]},
            "max_steps": {"TrainingArguments.max_steps": v["max_steps"]},
            "seed": {"TrainingArguments.seed": v["seed"], "TrainingArguments.data_seed": v["seed"]},
            "max_length": {"DataSpec.max_length": v["max_length"]},
            "dtype": {"ModelLoading.dtype": v["dtype"], "TrainingArguments.fp16": is_fp16,
                      "TrainingArguments.bf16": is_bf16},
            "gradient_accumulation_steps": {"TrainingArguments.gradient_accumulation_steps": v["gradient_accumulation_steps"]},
            "max_grad_norm": {"TrainingArguments.max_grad_norm": v["max_grad_norm"]},
            "optimizer": {"TrainingArguments.optim": v["optimizer"]},
            "lr_scheduler_type": {"TrainingArguments.lr_scheduler_type": v["lr_scheduler_type"]},
            "warmup_ratio": {"TrainingArguments.warmup_ratio": v["warmup_ratio"]},
            "warmup_steps": {"TrainingArguments.warmup_steps": v["warmup_steps"]},
            "load_quantization": {"ModelLoading.quantization": v["load_quantization"]},
        }
        params = list(tvals.keys())
        route = f"hf-trainer-full-{v['dtype']}-{'cpu' if is_cpu else 'cuda'}-v1"
        return {"config": config, "parameters": params, "target_values": tvals,
                "fixed_targets": {"TrainingArguments.use_cpu": is_cpu, "TrainingArguments.tf32": False},
                "parameter_keys": {"learning_rate": ["lr"], "optimizer": ["optim"]},
                "route": route}

    if backend == "native_transformers":
        ta = {
            "learning_rate": v["learning_rate"], "max_steps": v["max_steps"],
            "seed": v["seed"], "data_seed": v["seed"], "use_cpu": True,
            "fp16": False, "bf16": False, "tf32": False,
            "gradient_accumulation_steps": 1, "max_grad_norm": v["max_grad_norm"],
            "optim": "adamw_torch", "lr_scheduler_type": v["lr_scheduler_type"],
            "warmup_ratio": v["warmup_ratio"], "warmup_steps": v["warmup_steps"],
        }
        spec_cfg = {"max_length": v["max_length"], "temperature": v["temperature"],
                    "kd_weight": v["kd_weight"]}
        config = {"TrainingArguments": ta, "Spec": spec_cfg,
                  "ModelLoading": {"dtype": v["dtype"], "quantization": "none"}}
        tvals = {
            "learning_rate": {"TrainingArguments.learning_rate": v["learning_rate"]},
            "max_steps": {"TrainingArguments.max_steps": v["max_steps"]},
            "seed": {"TrainingArguments.seed": v["seed"], "TrainingArguments.data_seed": v["seed"]},
            "dtype": {"ModelLoading.dtype": v["dtype"], "TrainingArguments.fp16": False,
                      "TrainingArguments.bf16": False},
            "optimizer": {"TrainingArguments.optim": "adamw_torch"},
            "gradient_accumulation_steps": {"TrainingArguments.gradient_accumulation_steps": 1},
            "max_grad_norm": {"TrainingArguments.max_grad_norm": v["max_grad_norm"]},
            "lr_scheduler_type": {"TrainingArguments.lr_scheduler_type": v["lr_scheduler_type"]},
            "warmup_ratio": {"TrainingArguments.warmup_ratio": v["warmup_ratio"]},
            "warmup_steps": {"TrainingArguments.warmup_steps": v["warmup_steps"]},
            "load_quantization": {"ModelLoading.quantization": "none"},
            "max_length": {"Spec.max_length": v["max_length"]},
            "temperature": {"Spec.temperature": v["temperature"]},
            "kd_weight": {"Spec.kd_weight": v["kd_weight"]},
        }
        return {"config": config, "parameters": sorted(tvals), "target_values": tvals,
                "fixed_targets": {"TrainingArguments.use_cpu": True, "TrainingArguments.tf32": False},
                "parameter_keys": {"learning_rate": ["lr"], "optimizer": ["optim"]},
                "route": "native-transformers-tokenkd-cpu-fp32-v1"}

    if backend == "trl_distillation":
        dc = {
            "learning_rate": v["learning_rate"], "max_steps": v["max_steps"],
            "seed": v["seed"], "data_seed": v["seed"],
            "temperature": v["temperature"], "top_p": v["top_p"], "top_k": v["top_k"],
            "use_cpu": is_cpu, "fp16": is_fp16, "bf16": is_bf16, "tf32": False,
            "gradient_accumulation_steps": 1, "max_grad_norm": v["max_grad_norm"],
            "optim": "adamw_torch", "lr_scheduler_type": v["lr_scheduler_type"],
            "warmup_ratio": v["warmup_ratio"], "warmup_steps": v["warmup_steps"],
        }
        config = {"DistillationConfig": dc, "Spec": {"max_length": v["max_length"], "kd_weight": v["kd_weight"]},
                  "ModelLoading": {"dtype": v["dtype"], "quantization": "none"}}
        tvals = {
            "learning_rate": {"DistillationConfig.learning_rate": v["learning_rate"]},
            "max_steps": {"DistillationConfig.max_steps": v["max_steps"]},
            "seed": {"DistillationConfig.seed": v["seed"], "DistillationConfig.data_seed": v["seed"]},
            "temperature": {"DistillationConfig.temperature": v["temperature"]},
            "top_p": {"DistillationConfig.top_p": v["top_p"]},
            "top_k": {"DistillationConfig.top_k": v["top_k"]},
            "dtype": {"ModelLoading.dtype": v["dtype"], "DistillationConfig.fp16": is_fp16,
                      "DistillationConfig.bf16": is_bf16},
            "gradient_accumulation_steps": {"DistillationConfig.gradient_accumulation_steps": 1},
            "max_grad_norm": {"DistillationConfig.max_grad_norm": v["max_grad_norm"]},
            "optimizer": {"DistillationConfig.optim": "adamw_torch"},
            "lr_scheduler_type": {"DistillationConfig.lr_scheduler_type": v["lr_scheduler_type"]},
            "warmup_ratio": {"DistillationConfig.warmup_ratio": v["warmup_ratio"]},
            "warmup_steps": {"DistillationConfig.warmup_steps": v["warmup_steps"]},
            "load_quantization": {"ModelLoading.quantization": "none"},
            "max_length": {"Spec.max_length": v["max_length"]},
            "kd_weight": {"Spec.kd_weight": v["kd_weight"]},
        }
        return {"config": config, "parameters": sorted(tvals), "target_values": tvals,
                "fixed_targets": {"DistillationConfig.use_cpu": is_cpu, "DistillationConfig.tf32": False},
                "parameter_keys": {"learning_rate": ["lr"], "optimizer": ["optim"]},
                "route": "trl-distillation-gkd-" + ("cpu-fp32" if is_cpu else f"cuda-{v['dtype']}") + "-v1"}

    if backend == "hymt_hf":
        profile = route_extras["profile"] if route_extras.get("profile") in HYMT_PROFILES else "1.8b"
        route = HYMT_PROFILES[profile]["route"]
        config = {
            "profile": profile, "route": route,
            "rank": v["rank"], "alpha": v["alpha"], "lr": v["learning_rate"],
            "seed": v["seed"], "steps": v["max_steps"], "accumulation": v["gradient_accumulation_steps"],
            "max_length": v["max_length"], "targets": v["targets"],
            "model_loading": {"dtype": v["dtype"], "load_quantization": v["load_quantization"]},
        }
        tvals = {
            "rank": {"rank": v["rank"]}, "alpha": {"alpha": v["alpha"]},
            "learning_rate": {"lr": v["learning_rate"]}, "seed": {"seed": v["seed"]},
            "max_steps": {"steps": v["max_steps"]},
            "gradient_accumulation_steps": {"accumulation": v["gradient_accumulation_steps"]},
            "max_length": {"max_length": v["max_length"]}, "targets": {"targets": v["targets"]},
            "dtype": {"model_loading.dtype": v["dtype"]},
            "load_quantization": {"model_loading.load_quantization": v["load_quantization"]},
        }
        pkeys = {
            "learning_rate": ["lr"], "max_steps": ["steps"],
            "gradient_accumulation_steps": ["accumulation"],
        }
        # Extended R6 06C loop parameters are projected only when explicitly supplied,
        # keeping the legacy default parameter set unchanged while never dropping
        # an explicit override into non_applied_defaults.
        explicit = set(route_extras.get("explicit_params") or ())
        optional_hymt = (
            ("max_grad_norm", "max_grad_norm", ["max_grad_norm", "clip"]),
            ("dropout", "dropout", ["dropout"]),
            ("weight_decay", "weight_decay", ["weight_decay"]),
            ("warmup_steps", "warmup_steps", ["warmup_steps"]),
            ("lr_scheduler_type", "lr_scheduler_type", ["lr_scheduler_type", "decay"]),
            ("end_lr", "end_lr", ["end_lr"]),
            ("loss_weights", "loss_weights", ["loss_weights"]),
            ("loss_weighting", "loss_weighting", ["loss_weighting"]),
            ("per_direction_per_step", "per_direction_per_step", ["per_direction_per_step"]),
            ("micro_batch_size", "micro_batch_size", ["micro_batch_size"]),
            ("max_supervised_tokens_per_microbatch", "max_supervised_tokens_per_microbatch",
             ["max_supervised_tokens_per_microbatch"]),
        )
        for pname, ckey, aliases in optional_hymt:
            if pname in explicit and pname in v:
                config[ckey] = v[pname]
                tvals[pname] = {ckey: v[pname]}
                pkeys[pname] = aliases
        if route_extras.get("target_modules_explicit"):
            tm_sorted = sorted(v["target_modules"]) if isinstance(v["target_modules"], (list, tuple)) \
                else v["target_modules"]
            config.pop("targets", None)
            tvals.pop("targets", None)
            config["target_modules"] = tm_sorted
            tvals["target_modules"] = {"target_modules": tm_sorted}
            pkeys["target_modules"] = ["target_modules"]
        return {"config": config, "parameters": sorted(tvals), "target_values": tvals,
                "fixed_targets": {}, "parameter_keys": pkeys, "route": route}

    if backend == "llama_factory":
        include_lora = route_extras["adaptation_method"] != "full"
        yaml_cfg = {
            "stage": "sft", "do_train": True,
            "finetuning_type": "lora" if include_lora else "full",
            "learning_rate": v["learning_rate"], "max_steps": v["max_steps"],
            "cutoff_len": v["max_length"], "seed": v["seed"],
            "gradient_accumulation_steps": v["gradient_accumulation_steps"],
            "max_grad_norm": v["max_grad_norm"], "optim": v["optimizer"],
            "lr_scheduler_type": v["lr_scheduler_type"],
            "warmup_ratio": v["warmup_ratio"], "warmup_steps": v["warmup_steps"],
            "bf16": is_bf16, "fp16": is_fp16, "use_cpu": is_cpu,
        }
        tvals = {
            "learning_rate": {"learning_rate": v["learning_rate"]},
            "max_steps": {"max_steps": v["max_steps"]},
            "max_length": {"cutoff_len": v["max_length"]},
            "seed": {"seed": v["seed"]},
            "gradient_accumulation_steps": {"gradient_accumulation_steps": v["gradient_accumulation_steps"]},
            "max_grad_norm": {"max_grad_norm": v["max_grad_norm"]},
            "optimizer": {"optim": v["optimizer"]},
            "lr_scheduler_type": {"lr_scheduler_type": v["lr_scheduler_type"]},
            "warmup_ratio": {"warmup_ratio": v["warmup_ratio"]},
            "warmup_steps": {"warmup_steps": v["warmup_steps"]},
            "dtype": {"bf16": is_bf16, "fp16": is_fp16},
        }
        if include_lora:
            yaml_cfg.update({
                "lora_rank": v["rank"], "lora_alpha": v["alpha"], "lora_dropout": v["dropout"],
            })
            tvals.update({
                "rank": {"lora_rank": v["rank"]}, "alpha": {"lora_alpha": v["alpha"]},
                "dropout": {"lora_dropout": v["dropout"]},
            })
        fixed_targets = {"use_cpu": is_cpu, "do_train": True, "stage": "sft"}
        pkeys = {
            "rank": ["lora_rank"], "alpha": ["lora_alpha"], "dropout": ["lora_dropout"],
            "max_length": ["cutoff_len"], "optimizer": ["optim"],
        }
        route = f"llama-factory-sft-{'lora' if include_lora else 'full'}-{'cpu' if is_cpu else 'cuda'}-v1"
        return {"config": yaml_cfg, "parameters": sorted(tvals), "target_values": tvals,
                "fixed_targets": fixed_targets, "parameter_keys": pkeys, "route": route}

    raise FieldError("backend", "no projector for backend " + backend, None,
                     code="UNSUPPORTED_TRAINING_BACKEND")


# ---------------------------------------------------------------------------
# Resource estimation (explicit assumptions, never peak bound, never time guess)
# ---------------------------------------------------------------------------


def _expand_target_suffixes(target_modules):
    if isinstance(target_modules, str):
        if target_modules in LORA_TARGET_GROUPS:
            return list(LORA_TARGET_GROUPS[target_modules])
        return [target_modules]
    if isinstance(target_modules, (list, tuple)):
        return list(target_modules)
    return list(DEFAULT_TARGET_MODULES)


def estimate_training_resources(parameters, device, *, model=None, throughput=None,
                                adaptation_method=None, load_quantization=None):
    """Estimate weight/trainable/checkpoint memory and token/step budget.

    Uses repo-grounded memory screening structure (full_sft 24*P + reserve; LoRA
    weight bytes + 20*trainable + reserve) with explicit heuristic activation reserve
    and ``estimate_not_peak_bound=True``. Time is ``None`` unless caller supplies
    measured historical throughput bounds.
    """
    parameters = dict(parameters or {})
    device = dict(device or {})
    model = dict(model or {})

    p_count = model.get("parameter_count", model.get("num_parameters"))
    if p_count is not None and (type(p_count) is not int or p_count <= 0):
        raise FieldError("model.parameter_count", "parameter_count must be positive integer",
                         None, code="INVALID_PARAMETER_VALUE")
    p_basis = "model_metadata"
    if p_count is None:
        prof = model.get("profile") or parameters.get("profile")
        if prof in ("1.8b", "7b"):
            p_count = 1_800_000_000 if prof == "1.8b" else 7_000_000_000
            p_basis = "nominal_profile_not_measured"
        else:
            p_basis = "unknown"

    dtype = parameters.get("dtype", "float32")
    lq = load_quantization or parameters.get("load_quantization", "none")
    adapt = adaptation_method or parameters.get("adaptation_method")
    if adapt is None:
        adapt = "lora" if "rank" in parameters else "full"
    is_lora = adapt in ("lora", "qlora", "dora", "adalora") and "rank" in parameters

    rank = parameters.get("rank")
    dtype_bytes = {"float32": 4, "float16": 2, "bfloat16": 2}.get(dtype, 2)
    assumptions = [
        "base weights loaded at declared dtype and load_quantization",
        "activation reserve is a heuristic range, not an observed peak",
        "estimate_not_peak_bound=True; runtime preflight and live admission still required",
    ]

    weights_bytes = None
    weights_high = None
    if p_count is not None:
        if lq == "nf4":
            weights_bytes = int(p_count * 0.5)
            weights_high = int(p_count * 0.625)
            assumptions.append("NF4 uses 0.5 B/param weights plus up to 0.125 B/param quant metadata allowance")
        elif lq == "int8":
            weights_bytes = p_count
            weights_high = int(p_count * 1.05)
        else:
            weights_bytes = p_count * dtype_bytes
            weights_high = weights_bytes

    trainable = None
    t_basis = "unknown"
    t_low = t_high = None
    hidden = model.get("hidden_size")
    layers = model.get("num_hidden_layers")
    inter = model.get("intermediate_size")
    if isinstance(model.get("trainable_parameters"), int) and model["trainable_parameters"] > 0:
        trainable = model["trainable_parameters"]
        t_low = t_high = trainable
        t_basis = "declared_trainable_count"
    elif is_lora and isinstance(rank, int) and rank > 0:
        if isinstance(hidden, int) and hidden > 0 and isinstance(layers, int) and layers > 0:
            inter_eff = inter if isinstance(inter, int) and inter > 0 else 4 * hidden
            if inter_eff != inter:
                assumptions.append("intermediate_size default assumed 4*hidden_size for LoRA estimate")
            suffixes = _expand_target_suffixes(parameters.get("target_modules"))
            per_layer = 0
            for suf in suffixes:
                if suf == "q_proj":
                    per_layer += rank * (hidden + hidden)
                elif suf in ("k_proj", "v_proj"):
                    per_layer += rank * (hidden + hidden)
                elif suf == "o_proj":
                    per_layer += rank * (hidden + hidden)
                elif suf in ("gate_proj", "up_proj"):
                    per_layer += rank * (hidden + inter_eff)
                elif suf == "down_proj":
                    per_layer += rank * (inter_eff + hidden)
                else:
                    per_layer += rank * (2 * hidden)
            est = per_layer * layers
            if p_count is not None:
                est = min(est, p_count)
            trainable = t_low = t_high = max(1, est)
            t_basis = "shape_estimate"
        elif p_count is not None:
            ratio = min(0.25, max(0.0002, 0.008 * (rank / 8.0)))
            t_low = max(1, int(p_count * ratio * 0.5))
            t_high = min(p_count, max(t_low, int(p_count * ratio * 1.5)))
            trainable = t_low
            t_basis = "heuristic_fraction_range_not_measured"
            assumptions.append("trainable LoRA count uses heuristic fraction range without module shape")
    elif not is_lora and p_count is not None:
        trainable = t_low = t_high = p_count
        t_basis = "full_parameter_count"

    max_steps = parameters.get("max_steps")
    g = parameters.get("gradient_accumulation_steps", 1)
    max_len = parameters.get("max_length", 128)
    planned_steps = max_steps if type(max_steps) is int else None
    micro_batches = (planned_steps * g) if (planned_steps is not None and type(g) is int) else None
    token_slots = (micro_batches * max_len) if (micro_batches is not None and type(max_len) is int) else None

    mem_low = mem_high = None
    reserve_low = 512 * (1024 ** 2)
    reserve_high = 2 * (1024 ** 3)
    if isinstance(hidden, int) and hidden > 0 and isinstance(layers, int) and layers > 0 and isinstance(max_len, int):
        reserve_high = max(reserve_high, int(max_len * hidden * layers * 4))

    if p_count is not None and weights_bytes is not None:
        if is_lora and t_low is not None:
            opt_mult = 2 if parameters.get("optimizer") == "adamw_8bit" else 8
            master_grad = 8 * t_high  # FP32 master/grad conservative allowance
            mem_low = weights_bytes + (16 * t_low) + reserve_low
            mem_high = (weights_high or weights_bytes) + master_grad + (opt_mult + 4) * t_high + reserve_high
        else:
            mem_low = 24 * p_count + reserve_low  # full_sft.py native screening formula
            mem_high = 32 * p_count + reserve_high

    available = None
    avail_basis = "unknown"
    if device.get("device_type", "cuda") == "cuda":
        if type(device.get("free_memory_bytes")) is int and device["free_memory_bytes"] > 0:
            available = device["free_memory_bytes"]
            avail_basis = "free_memory_observation_transient"
        elif type(device.get("total_memory_bytes")) is int and device["total_memory_bytes"] > 0:
            available = device["total_memory_bytes"]
            avail_basis = "total_memory_capacity"
    else:
        if type(device.get("ram_available_bytes")) is int and device["ram_available_bytes"] > 0:
            available = device["ram_available_bytes"]
            avail_basis = "ram_available_observation"

    fits = None
    if mem_low is not None and available is not None:
        if mem_low > available:
            fits = False
        elif mem_high <= available:
            fits = True
        else:
            fits = None  # range straddles budget -> unknown

    ckpt_low = ckpt_high = None
    if p_count is not None:
        if is_lora and t_low is not None:
            ckpt_low = max(1, int(t_low * 2))
            ckpt_high = max(ckpt_low, int((t_high or t_low) * (4 + 8)))  # adapter + Adam states
        else:
            ckpt_low = weights_bytes or p_count * dtype_bytes
            ckpt_high = ckpt_low + p_count * 12

    time_range = None
    time_basis = "UNKNOWN_WITHOUT_MEASURED_THROUGHPUT"
    if throughput is not None:
        require(isinstance(throughput, dict), "throughput must be a dict")
        t_lo = throughput.get("tokens_per_second_low")
        t_hi = throughput.get("tokens_per_second_high", throughput.get("tokens_per_second"))
        t_lo = t_hi if t_lo is None else t_lo
        require(type(t_lo) in (int, float) and not isinstance(t_lo, bool) and isfinite(t_lo) and t_lo > 0,
                "throughput tokens_per_second bounds must be finite > 0")
        require(type(t_hi) in (int, float) and not isinstance(t_hi, bool) and isfinite(t_hi) and t_hi > 0
                and t_lo <= t_hi, "invalid throughput range")
        require(token_slots is not None, "token slot budget required to apply throughput")
        time_range = [round(token_slots / t_hi, 6), round(token_slots / t_lo, 6)]
        time_basis = throughput.get("source") if isinstance(throughput.get("source"), str) else "caller_supplied_measured_throughput"

    est = {
        "parameter_count": p_count, "parameter_count_basis": p_basis,
        "trainable_parameters": trainable, "trainable_range": [t_low, t_high] if t_low is not None else None,
        "trainable_parameters_basis": t_basis,
        "adaptation_method": adapt, "load_quantization": lq, "dtype": dtype,
        "weights_bytes": weights_bytes,
        "memory_range_bytes": [mem_low, mem_high] if mem_low is not None else None,
        "memory_min_bytes": mem_low, "memory_max_bytes": mem_high,
        "activation_reserve_range_bytes": [reserve_low, reserve_high],
        "available_memory_bytes": available, "available_memory_basis": avail_basis,
        "fits_memory": fits, "headroom_bytes": (available - mem_low) if (available is not None and mem_low is not None) else None,
        "checkpoint_bytes": [ckpt_low, ckpt_high] if ckpt_low is not None else None,
        "planned_optimizer_steps": planned_steps, "planned_micro_batches": micro_batches,
        "max_sequence_token_slots": token_slots,
        "time_seconds": (round((time_range[0] + time_range[1]) / 2, 6) if time_range else None),
        "time_range_seconds": time_range, "time_basis": time_basis,
        "components": {"weights_bytes": weights_bytes, "base_memory_low": mem_low,
                       "memory_high": mem_high},
        "basis": "analytical_native_screening_formulas_plus_declared_heuristics_not_measured_peak",
        "assumptions": assumptions, "estimate_not_peak_bound": True,
        "runnable": False, "training_authorized": False,
    }
    return est


# ---------------------------------------------------------------------------
# Main compiler
# ---------------------------------------------------------------------------


def _default_dict_for_backend(backend, dev_type, adaptation_override=None):
    policy = _BACKEND_POLICY[backend]
    defaults = {k: _json_copy(v) for k, v in _SCHEMA_DEFAULTS.items()}
    defaults["target_modules"] = list(DEFAULT_TARGET_MODULES)
    defaults.update(_json_copy(policy.get("defaults") or {}))
    if "dtype" not in (policy.get("defaults") or {}):
        defaults["dtype"] = "float32" if dev_type == "cpu" else "float16"
    if adaptation_override is not None:
        defaults["adaptation_method"] = adaptation_override
    return defaults


def _method_schema_field_errors_to_exc(filtered_errors):
    out = []
    for e in filtered_errors:
        out.append(FieldError(e.get("field") or "parameter", e.get("reason", "invalid parameter"),
                              e.get("range"), code=e.get("code", "INVALID_FIELD"),
                              allowed=e.get("allowed")))
    return out


def _compute_layer_meta(name, default_val, default_source, method_map, preset_map, override_map,
                        *, preset_label, method_label):
    has_m = name in method_map
    has_p = name in preset_map
    has_o = name in override_map
    m_val = _json_copy(method_map[name]) if has_m else None
    p_val = _json_copy(preset_map[name]) if has_p else None
    o_val = _json_copy(override_map[name]) if has_o else None
    if has_o:
        src, label = "override", "override"
    elif has_p:
        src, label = "preset", preset_label
    elif has_m:
        src, label = "method", method_label
    else:
        src, label = "default", default_source
    return {
        "default": _json_copy(default_val), "default_source": default_source,
        "method": m_val, "has_method": has_m,
        "preset": p_val, "has_preset": has_p,
        "override": o_val, "has_override": has_o,
        "source": src, "source_label": label, "origin": src,
    }


def compile_effective_config(recipe, device, *, preset=None, overrides=None, backend=None,
                             environment=None, model=None, project_id=None, data_role=None,
                             context=None, backend_options=None, now=None, throughput=None):
    """Compile recipe + device into a validated EffectiveConfig + trace.

    Raises FieldError (a ContractError/ValueError) on unknown/unconsumed/out-of-range
    parameters, conflicts, SM70/unknown-CC BF16, device/backend mismatches, or digest
    and cross-project violations. Never silently downgrades dtype, device, backend,
    seed or algorithm, and never sets runnable/training_authorized True.
    """
    overrides_in = _normalize_aliases(overrides, "overrides")
    context = {} if context is None else _json_copy(context, "context")
    if not isinstance(context, dict):
        raise ContractError("context must be a dict")
    backend_options = {} if backend_options is None else _json_copy(backend_options, "backend_options")
    require(isinstance(backend_options, dict), "backend_options must be a dict")

    data_role_eff = data_role if data_role is not None else "FIT"
    if data_role_eff != "FIT":
        raise FieldError("data_role", "training config requires FIT data role, got " + str(data_role),
                         None, code="DATA_ROLE_NOT_TRAINABLE")

    dev_norm, env_info, dev_cc = _normalize_device_and_env(
        device, environment, now=now, project_id=project_id)

    # Expand envelope dict inputs: {recipe/method_revision/method, preset, overrides, backend}
    if isinstance(recipe, dict) and ("recipe" in recipe or "method_revision" in recipe or "method" in recipe):
        allowed_env = {"recipe", "method_revision", "method", "preset", "overrides", "backend", "project_id"}
        extra_env = sorted(set(recipe) - allowed_env)
        if extra_env:
            raise FieldError("recipe", "unknown recipe envelope fields: " + ", ".join(extra_env),
                             None, code="UNKNOWN_PARAMETER")
        inner = recipe.get("recipe", recipe.get("method_revision", recipe.get("method")))
        env_ov = _normalize_aliases(recipe.get("overrides") or {}, "recipe.overrides")
        for k, v in env_ov.items():
            if k in overrides_in and not _num_eq(overrides_in[k], v):
                raise FieldError(k, "conflicting envelope and keyword overrides", None,
                                 code="AMBIGUOUS_PARAMETER")
            overrides_in[k] = v
        if recipe.get("backend") is not None:
            if backend is not None and _normalize_backend_key(backend, backend) != _normalize_backend_key(recipe["backend"], recipe["backend"]):
                raise FieldError("backend", "conflicting envelope and keyword backend", None,
                                 code="AMBIGUOUS_PARAMETER")
            backend = recipe["backend"]
        if recipe.get("preset") is not None:
            if preset is not None and preset != recipe["preset"]:
                raise FieldError("preset", "conflicting envelope and keyword preset", None,
                                 code="AMBIGUOUS_PARAMETER")
            preset = recipe["preset"]
        if recipe.get("project_id") is not None:
            if project_id is not None and project_id != recipe["project_id"]:
                raise ContractError("conflicting recipe project_id")
            project_id = recipe["project_id"]
        return compile_effective_config(
            inner, device, preset=preset, overrides=overrides_in, backend=backend,
            environment=environment, model=model, project_id=project_id, data_role=data_role,
            context=context, backend_options=backend_options, now=now, throughput=throughput)

    # Explicit backend/device keyword and override must agree (never silently ignore explicit input).
    if backend is not None and "backend" in overrides_in:
        if (_normalize_backend_key(backend, backend)
                != _normalize_backend_key(overrides_in["backend"], overrides_in["backend"])):
            raise FieldError("backend", "conflicting backend argument and backend override", None,
                             code="AMBIGUOUS_PARAMETER")
    if "device" in overrides_in:
        ov_dev = overrides_in["device"]
        if isinstance(ov_dev, str):
            low = ov_dev.strip().lower()
            ov_dtype = "cpu" if low == "cpu" else ("cuda" if (low == "cuda" or low.startswith("cuda:")
                                                                or low == "v100") else None)
        elif isinstance(ov_dev, dict):
            ov_dtype = ov_dev.get("device_type") or ov_dev.get("type")
            ov_dtype = ov_dtype.lower() if isinstance(ov_dtype, str) else None
        else:
            ov_dtype = None
        if ov_dtype is None or ov_dtype != dev_norm["device_type"]:
            raise FieldError("device", "conflicting explicit device override and positional device", None,
                             code="DEVICE_MISMATCH")

    # Classify recipe input kind and build initial layers.
    kind = None
    mr = None
    schema = None
    recipe_def = None
    resolved_template = None

    if isinstance(recipe, ResolvedTemplate):
        kind = "template"
        resolved_template = recipe
        recipe_def = recipe.recipe
    elif isinstance(recipe, RecipeDefinition):
        kind = "recipe"
        recipe_def = recipe
    elif type(recipe) is dict and "schema_version" in recipe and "stages" in recipe and "parameters" in recipe:
        kind = "recipe"
        recipe_def = RecipeDefinition.from_json(canonical(recipe).decode("utf-8"))
    elif isinstance(recipe, MethodRevision) or (
            isinstance(recipe, dict) and "dimensions" in recipe and ("method_id" in recipe or "id" in recipe)) or (
            isinstance(recipe, dict) and recipe.get("proposal_type") == "method" and "method_id" in recipe) or (
            isinstance(recipe, dict) and ("proposal" in recipe or "draft" in recipe)) or (
            isinstance(recipe, str) and not recipe.lstrip().startswith("{")):
        kind = "method"
        mr = _coerce_method_revision(recipe, project_id)
        if project_id is None:
            project_id = mr.project_id
    elif type(recipe) is dict:
        kind = "dict"
    else:
        raise FieldError("recipe", "unsupported recipe input type " + type(recipe).__name__, None,
                         code="INVALID_RECIPE")

    # Preset normalization shared by non-method paths.
    preset_map = {}
    preset_label = "preset"
    preset_ref = None
    preset_obj_for_ref = None
    if kind in ("method",):
        preset_obj_for_ref = _coerce_preset_obj(preset, project_id or mr.project_id, mr.method_id)
        if preset_obj_for_ref is not None:
            preset_map = _normalize_aliases(preset_obj_for_ref.parameters, "preset.parameters")
            preset_label = f"preset:{preset_obj_for_ref.preset_id}@{preset_obj_for_ref.revision}"
            preset_ref = preset_obj_for_ref.ref
    else:
        if isinstance(preset, Preset):
            preset_map = _normalize_aliases(preset.parameters, "preset.parameters")
            preset_label = f"preset:{preset.preset_id}@{preset.revision}"
            preset_ref = preset.ref
        elif isinstance(preset, str):
            # Try builtin preset id or treat non-id string as invalid preset reference.
            choices = {p.preset_id: p for p in builtin_presets(project_id or (mr.project_id if mr else "default"))}
            if preset not in choices:
                raise FieldError("preset", "unknown builtin preset id", None,
                                 code="UNKNOWN_PRESET", allowed=sorted(choices))
            p = choices[preset]
            preset_map = _normalize_aliases(p.parameters, "preset.parameters")
            preset_label = f"preset:{p.preset_id}@{p.revision}"
            preset_ref = p.ref
        elif preset is not None:
            preset_map = _preset_param_mapping(preset)
            if isinstance(preset, dict) and preset.get("preset_id"):
                preset_label = f"preset:{preset['preset_id']}"

    method_label = "method"
    method_map = {}
    method_defaults_override = {}
    base_defaults = {}

    backend_from_layers = None

    if kind == "method":
        # Method layer from MethodRevision explicit parameters.
        method_map = _normalize_aliases(
            {k: mr.parameters[k] for k in mr.explicit_parameters if k in mr.parameters}, "method.parameters")
        method_label = f"method_revision:{mr.method_id}@r{mr.revision}"
        if preset_map is None:
            preset_map = {}
        # Resolve backend selection early (kwarg > user overrides > preset > method explicit > schema default).
        default_backend_method = new_method_revision(mr.project_id, mr.method_id, 1).parameters.get("backend", "native_trl_peft")
        requested_backend_raw = backend
        if requested_backend_raw is None and "backend" in overrides_in:
            requested_backend_raw = overrides_in["backend"]
        if requested_backend_raw is None and "backend" in preset_map:
            requested_backend_raw = preset_map["backend"]
        if requested_backend_raw is None and "backend" in method_map:
            requested_backend_raw = method_map["backend"]
        if requested_backend_raw is None:
            requested_backend_raw = default_backend_method
        selected_backend = _normalize_backend_key(requested_backend_raw, "native_trl_peft")
        extra_param_keys = _extra_params_for_backend(selected_backend)
        overrides_in, preset_map, method_map = _apply_backend_aliases(
            selected_backend, overrides_in, preset_map, method_map)

        # Remove handled/extra/alias keys from schema overrides/preset so 04B validates them per backend.
        strip_keys = set(BACKEND_HANDLED_PARAMS) | extra_param_keys | {"backend", "device"}
        schema_overrides = {k: v for k, v in overrides_in.items() if k not in strip_keys}
        # Aliases already normalized into canonical names in overrides_in; handled keys removed here.
        schema_overrides["device"] = dev_norm["device_type"]
        clean_preset_params = {k: v for k, v in preset_map.items() if k not in strip_keys}
        preset_for_schema = preset_obj_for_ref
        if preset_obj_for_ref is not None and clean_preset_params != preset_obj_for_ref.parameters:
            preset_for_schema = replace(preset_obj_for_ref, parameters=clean_preset_params)

        # Check explicit compute_capability conflict with probed/device CC before schema context.
        cc_candidates = []
        for layer in (overrides_in, preset_map, method_map):
            if "compute_capability" in layer and layer["compute_capability"] not in (None, ""):
                cc_candidates.append(_parse_cc(layer["compute_capability"]))
        cc_from_context = None
        if "compute_capability" in context and context["compute_capability"] not in (None, ""):
            cc_candidates.append(_parse_cc(context["compute_capability"]))
            cc_from_context = cc_candidates[-1]
        eff_cc = dev_cc
        for cand in cc_candidates:
            if eff_cc is not None and cand is not None and cand != eff_cc:
                raise FieldError("compute_capability",
                                 f"declared compute_capability {cand} conflicts with device capability {eff_cc}",
                                 None, code="COMPUTE_CAPABILITY_MISMATCH")
            if eff_cc is None and cand is not None:
                eff_cc = cand
        if eff_cc is not None:
            schema_overrides.setdefault("compute_capability", f"{eff_cc[0]}.{eff_cc[1]}")
        dev_norm["compute_capability"] = list(eff_cc) if eff_cc is not None else None

        method_ctx = {"architecture": context.get("architecture", "unknown")}
        if eff_cc is not None:
            method_ctx["compute_capability"] = [eff_cc[0], eff_cc[1]]
        for k in ("teacher_outputs", "data_purposes"):
            if k in context and context[k] is not None:
                method_ctx[k] = context[k]

        schema = method_schema(mr, preset_for_schema, overrides=schema_overrides,
                               project_id=project_id, context=method_ctx)
        base_defaults = dict(schema["method_defaults"])
        base_defaults["target_modules"] = list(DEFAULT_TARGET_MODULES)
        policy_defaults = _BACKEND_POLICY[selected_backend].get("defaults") or {}
        if selected_backend in ("hymt_hf",):
            for k, v in policy_defaults.items():
                base_defaults.setdefault(k, v)
        if "profile" in backend_options and "profile" not in base_defaults:
            base_defaults["profile"] = _json_copy(backend_options["profile"])

        values_all = schema["all_values"]
        # Non-handled scalar validated values from method_schema (method/preset/overrides applied).
        layer_values = {}
        for k in FIELD_SPECS:
            if k in BACKEND_HANDLED_PARAMS:
                continue
            layer_values[k] = _json_copy(values_all[k])
        # Inject explicit values for handled/extra fields from layers (falling back to defaults).
        for k in sorted(set(BACKEND_HANDLED_PARAMS) | extra_param_keys):
            layer_values[k] = _json_copy(base_defaults.get(k))
            if k in method_map:
                layer_values[k] = _json_copy(method_map[k])
            if k in preset_map:
                layer_values[k] = _json_copy(preset_map[k])
            if k in overrides_in:
                layer_values[k] = _json_copy(overrides_in[k])
            if k == "target_modules" and isinstance(layer_values.get(k), str) and layer_values[k] in LORA_TARGET_GROUPS:
                layer_values[k] = list(LORA_TARGET_GROUPS[layer_values[k]])
        values_all.update(layer_values)
        for k in sorted(set(BACKEND_HANDLED_PARAMS) | extra_param_keys):
            if k not in values_all and k in base_defaults:
                values_all[k] = _json_copy(base_defaults[k])
        # Apply native backend defaults for values not explicitly set in any method/preset/override layer.
        # This keeps backend-native defaults (e.g. hymt accumulation=4 vs generic schema 1) consistent.
        for k, v in policy_defaults.items():
            if k in ("adaptation_method", "profile"):
                continue
            pol_now = _BACKEND_POLICY[selected_backend]
            allowed_names = set(pol_now["overridable"]) | set(pol_now["fixed"])
            if (k not in method_map and k not in preset_map and k not in overrides_in
                    and k in allowed_names):
                values_all[k] = _json_copy(v)
                base_defaults[k] = _json_copy(v)

        spec_meta = {f["name"]: f for d in schema["dimensions"] for f in d["fields"]}
        visible_names = {k for k, f in spec_meta.items() if f.get("visible")}
        candidate_names = sorted(visible_names | (set(layer_values) & (set(BACKEND_HANDLED_PARAMS) | extra_param_keys)))

        # Filter method_schema field_errors that 04B authoritatively re-evaluates for selected backend.
        allowed_field_errors = []
        for e in schema["field_errors"]:
            fname = e.get("field")
            code = e.get("code")
            if fname in BACKEND_HANDLED_PARAMS:
                continue
            if fname in extra_param_keys:
                continue  # 04B rejects/handles extra params per backend below
            if fname == "backend" and code == "INVALID_PARAMETER_VALUE":
                continue  # selected_backend already validated as a 04B training backend
            if code in ("BACKEND_DEVICE_MISMATCH", "NF4_BACKEND_MISMATCH", "OPTIMIZER_BACKEND_MISMATCH",
                        "NF4_WEIGHT_BITS_MISMATCH"):
                continue
            allowed_field_errors.append(e)

        recipe_identity = mr.digest
        method_ref = mr.ref
        recipe_ref = mr.ref
        support_info = {
            "method_support_level": schema["support"]["method_support_level"],
            "support_level": schema["support_level"],
            "default_backend": schema["support"]["default_backend"],
            "selected_backend": selected_backend,
            "backend_bound_to_native": selected_backend == schema["support"]["default_backend"],
        }
        adaptation_reqs = _json_copy(schema["adaptation_requirements"])
        method_warning_conflicts = _json_copy(schema["warnings"])
        method_arch = context.get("architecture", "unknown")
        method_teacher_outs = context.get("teacher_outputs")
        method_data_purposes = context.get("data_purposes")
        method_allowed_backends = [f["options"] for d in schema["dimensions"] for f in d["fields"]
                                   if f["name"] == "backend"][0]
        preset_overrides_for_output = dict(preset_map)
        backend_explicitly_selected = backend is not None or "backend" in overrides_in or "backend" in preset_map

    elif kind in ("recipe", "template"):
        r_raw = loads(recipe_def.canonical_json)
        r_param_specs = r_raw["parameters"]
        recipe_identity = recipe_def.identity
        method_label = f"recipe:{r_raw['recipe_id']}@{r_raw['revision']}"
        if kind == "template":
            method_map = {}
            method_label = f"resolved_template:{resolved_template.snapshot.get('template_id', 'template')}"
            preset_map = {**preset_map, **{k: _json_copy(v) for k, v in resolved_template.base_overrides.items()}}
            # Template resolved parameters become base template values unless overridden in template overrides.
            for k, v in resolved_template.parameters.items():
                if k not in resolved_template.overrides:
                    preset_map.setdefault(k, _json_copy(v))
            override_map_combined = dict(resolved_template.overrides)
            override_map_combined.update(overrides_in)
            overrides_in = override_map_combined
        else:
            method_map = {}
        if "profile" in backend_options and "profile" not in overrides_in and "profile" not in preset_map:
            base_defaults_profile = _json_copy(backend_options["profile"])
        else:
            base_defaults_profile = None

        requested_backend_raw = backend
        if requested_backend_raw is None and "backend" in overrides_in:
            requested_backend_raw = overrides_in["backend"]
        if requested_backend_raw is None and "backend" in preset_map:
            requested_backend_raw = preset_map["backend"]
        selected_backend = _normalize_backend_key(requested_backend_raw or "transformers_trl", "transformers_trl")
        extra_param_keys = _extra_params_for_backend(selected_backend)
        overrides_in, preset_map, method_map = _apply_backend_aliases(
            selected_backend, overrides_in, preset_map, method_map)
        base_defaults = _default_dict_for_backend(selected_backend, dev_norm["device_type"])
        if base_defaults_profile is not None and "profile" not in base_defaults:
            base_defaults["profile"] = base_defaults_profile

        # Unknown non-recipe keys in layers must be known FIELD_SPECS or extra_param_keys.
        all_layer_keys = set(method_map) | set(preset_map) | set(overrides_in)
        unknown_keys = sorted(k for k in all_layer_keys
                              if k not in r_param_specs and k not in FIELD_SPECS
                              and k not in extra_param_keys and k != "backend")

        recipe_input = {}
        for k in r_param_specs:
            if k in overrides_in:
                recipe_input[k] = overrides_in[k]
            elif k in preset_map:
                recipe_input[k] = preset_map[k]
            elif k in method_map:
                recipe_input[k] = method_map[k]
        try:
            resolved_recipe_params = recipe_def.resolve_parameters(recipe_input)
        except FieldError as exc:
            raise EffectiveConfigError.from_errors([
                FieldError(e["field"], e["reason"], e.get("range"), code=e.get("code", "INVALID_FIELD"),
                           allowed=e.get("allowed")) for e in exc.field_errors]) from exc

        values_all = {}
        for k in set(FIELD_SPECS) | extra_param_keys:
            values_all[k] = _json_copy(base_defaults.get(k))
        for k in set(method_map) | set(preset_map) | set(overrides_in):
            if k in FIELD_SPECS or k in extra_param_keys:
                src_map = overrides_in if k in overrides_in else (preset_map if k in preset_map else method_map)
                values_all[k] = _json_copy(src_map[k])
        for pname, val in resolved_recipe_params.items():
            # Recipe parameter name or its native stage parameter name feeds backend value.
            values_all[pname] = _json_copy(val)

        stage_bindings = {k: [] for k in r_param_specs}
        nontraining_targets = {k: [] for k in r_param_specs}
        training_param_names_from_recipe = set()
        recipe_param_for_backend_key = {}
        for stage in r_raw["stages"]:
            for native_p, ref in (stage.get("parameters") or {}).items():
                pname = ref[6:]
                if pname in stage_bindings:
                    stage_bindings[pname].append((stage["id"], stage["capability"], native_p))
                    if stage["capability"].startswith("training."):
                        training_param_names_from_recipe.add(native_p)
                        recipe_param_for_backend_key[native_p] = pname
                    else:
                        nontraining_targets[pname].append(f"stage.{stage['id']}.parameters.{native_p}")

        candidate_names = sorted(
            (set(values_all) & set(FIELD_SPECS)) | extra_param_keys | set(overrides_in)
        )
        # Candidate names restricted below; recipe non-training names handled via stage bindings.
        candidate_names = sorted((set(values_all) & (set(FIELD_SPECS) | extra_param_keys))
                                 | {k for k in all_layer_keys if k in FIELD_SPECS or k in extra_param_keys})

        method_ref = None
        recipe_ref = None
        support_info = {"method_support_level": None, "support_level": None,
                        "default_backend": selected_backend, "selected_backend": selected_backend,
                        "backend_bound_to_native": True}
        adaptation_reqs = []
        method_warning_conflicts = []
        method_arch = context.get("architecture", "unknown")
        method_teacher_outs = context.get("teacher_outputs")
        method_data_purposes = context.get("data_purposes")
        method_allowed_backends = None
        preset_overrides_for_output = dict(preset_map)
        backend_explicitly_selected = backend is not None
        eff_cc = dev_cc
        for layer in (overrides_in, preset_map, method_map):
            if "compute_capability" in layer and layer["compute_capability"] not in (None, ""):
                cand = _parse_cc(layer["compute_capability"])
                if eff_cc is not None and cand is not None and cand != eff_cc:
                    raise FieldError("compute_capability", "compute_capability override conflicts with device CC",
                                     None, code="COMPUTE_CAPABILITY_MISMATCH")
                if eff_cc is None and cand is not None:
                    eff_cc = cand
        dev_norm["compute_capability"] = list(eff_cc) if eff_cc is not None else None

    else:  # plain parameter dict recipe
        method_map = _normalize_aliases(recipe, "recipe")
        method_label = "recipe_dict"
        requested_backend_raw = backend
        if requested_backend_raw is None and "backend" in overrides_in:
            requested_backend_raw = overrides_in["backend"]
        if requested_backend_raw is None and "backend" in preset_map:
            requested_backend_raw = preset_map["backend"]
        if requested_backend_raw is None and "backend" in method_map:
            requested_backend_raw = method_map["backend"]
        selected_backend = _normalize_backend_key(requested_backend_raw or "transformers_trl", "transformers_trl")
        extra_param_keys = _extra_params_for_backend(selected_backend)
        overrides_in, preset_map, method_map = _apply_backend_aliases(
            selected_backend, overrides_in, preset_map, method_map)
        base_defaults = _default_dict_for_backend(selected_backend, dev_norm["device_type"])
        values_all = {k: _json_copy(base_defaults.get(k)) for k in set(FIELD_SPECS) | extra_param_keys}
        for src_map in (method_map, preset_map, overrides_in):
            for k, v in src_map.items():
                if k in FIELD_SPECS or k in extra_param_keys:
                    values_all[k] = _json_copy(v)
        values_all["dtype"] = values_all.get("dtype")
        # Apply backend dynamic dtype default unless dtype explicitly supplied in any layer.
        policy_defaults = _BACKEND_POLICY[selected_backend].get("defaults") or {}
        if "dtype" not in method_map and "dtype" not in preset_map and "dtype" not in overrides_in:
            values_all["dtype"] = policy_defaults.get("dtype", "float32" if dev_norm["device_type"] == "cpu" else "float16")

        all_layer_keys = set(method_map) | set(preset_map) | set(overrides_in)
        unknown_keys = sorted(k for k in all_layer_keys
                              if k not in FIELD_SPECS and k not in extra_param_keys and k != "backend")
        candidate_names = sorted(set(values_all.keys()))
        r_param_specs = {}
        resolved_recipe_params = {}
        stage_bindings = {}
        nontraining_targets = {}
        training_param_names_from_recipe = set()
        recipe_param_for_backend_key = {}
        recipe_identity = digest({"kind": "parameter-dict", "parameters": values_all})
        method_ref = recipe_ref = None
        support_info = {"method_support_level": None, "support_level": None,
                        "default_backend": selected_backend, "selected_backend": selected_backend,
                        "backend_bound_to_native": True}
        adaptation_reqs = []
        method_warning_conflicts = []
        method_arch = context.get("architecture", "unknown")
        method_teacher_outs = context.get("teacher_outputs")
        method_data_purposes = context.get("data_purposes")
        method_allowed_backends = None
        preset_overrides_for_output = dict(preset_map)
        backend_explicitly_selected = backend is not None
        eff_cc = dev_cc
        for layer in (overrides_in, preset_map, method_map):
            if "compute_capability" in layer and layer["compute_capability"] not in (None, ""):
                cand = _parse_cc(layer["compute_capability"])
                if eff_cc is not None and cand is not None and cand != eff_cc:
                    raise FieldError("compute_capability", "compute_capability override conflicts with device CC",
                                     None, code="COMPUTE_CAPABILITY_MISMATCH")
                if eff_cc is None and cand is not None:
                    eff_cc = cand
        dev_norm["compute_capability"] = list(eff_cc) if eff_cc is not None else None

    # Recipe path also maps recipe params whose native stage name differs from recipe key.
    if kind in ("recipe", "template"):
        for backend_pname, r_pname in recipe_param_for_backend_key.items():
            values_all[backend_pname] = _json_copy(resolved_recipe_params[r_pname])

    policy = _BACKEND_POLICY[selected_backend]
    bmeta = TRAINING_BACKENDS[selected_backend]
    fixed_values_base = dict(policy["fixed"])
    overridable_base = set(policy["overridable"])
    alpha_mode = policy["alpha_mode"]
    backend_ranges = dict(policy.get("ranges") or {})

    errors = []
    unconsumed = {}

    # Pre-collected unknown keys from non-method paths (method path schema reports UNKNOWN_PARAMETER).
    if kind != "method":
        for k in unknown_keys:
            if k in ("backend", "device"):
                continue
            val = next(m[k] for m in (overrides_in, preset_map, method_map) if k in m)
            errors.append(FieldError(k, "unknown parameter not in 04B parameter space", None,
                                     code="UNKNOWN_PARAMETER",
                                     allowed=sorted(set(FIELD_SPECS) | extra_param_keys)))
            unconsumed[k] = {"value": _json_copy(val), "code": "UNKNOWN_PARAMETER"}

    if kind == "method":
        filtered_unconsumed = {
            k: v for k, v in schema["unconsumed_parameters"].items()
            if k not in BACKEND_HANDLED_PARAMS and k not in extra_param_keys
        }
        for k, v in filtered_unconsumed.items():
            unconsumed[k] = _json_copy(v)
        errors.extend(_method_schema_field_errors_to_exc(allowed_field_errors))

    # Explicit layer helper: explicit means in method_map (mr explicit / plain dict) or preset_map or overrides_in.
    # For 04A handled fields, mr defaults like alpha=2*rank in FIELD_SPECS are NOT explicit (mr_explicit only).
    def is_explicit(name):
        return name in method_map or name in preset_map or name in overrides_in

    # Route control values resolved through layers.
    route_vals = {}
    for rc in ROUTE_CONTROL_FIELDS:
        dflt = base_defaults.get(rc)
        if rc == "backend":
            route_vals[rc] = selected_backend
        elif rc == "device":
            route_vals[rc] = dev_norm["device_type"]
        elif rc == "compute_capability":
            route_vals[rc] = (f"{dev_norm['compute_capability'][0]}.{dev_norm['compute_capability'][1]}"
                              if dev_norm.get("compute_capability") is not None else "")
        else:
            route_vals[rc] = values_all.get(rc, dflt)

    # Handle `targets` string group for non-hymt backends -> target_modules list; on hymt keep targets group.
    if "targets" in values_all and selected_backend != "hymt_hf" and is_explicit("targets"):
        tval = values_all["targets"]
        if "target_modules" in overridable_base or "target_modules" in fixed_values_base:
            values_all["target_modules"] = (list(LORA_TARGET_GROUPS[tval]) if tval in LORA_TARGET_GROUPS
                                            else ([tval] if isinstance(tval, str) else tval))

    # Determine full vs lora for LoRA-capable dual backends.
    adapt_val = route_vals.get("adaptation_method")
    if selected_backend == "native_hf" and not is_explicit("adaptation_method"):
        adapt_val = "full"
    if selected_backend in ("native_hf", "native_transformers") and adapt_val is None:
        adapt_val = "full"

    # R6 06C hymt_hf explicit-parameter projection preparation (before route_extras / projection).
    explicit_params = sorted(set(method_map) | set(preset_map) | set(overrides_in))
    if selected_backend == "hymt_hf":
        hymt_prof = values_all.get("profile") or backend_options.get("profile")
        if "profile" in overrides_in and overrides_in["profile"] is not None:
            hymt_prof = overrides_in["profile"]
        if hymt_prof == "7b":
            # NF4 QLoRA is the native 7b profile default when not explicitly overridden;
            # an explicit load_quantization="none" is kept and rejected by the profile mismatch gate.
            if not is_explicit("load_quantization"):
                values_all["load_quantization"] = "nf4"
            if not is_explicit("adaptation_method"):
                adapt_val = "qlora"
                values_all["adaptation_method"] = "qlora"
        if is_explicit("target_modules") and "target_modules" in values_all:
            tm_in = values_all["target_modules"]
            if isinstance(tm_in, str) and tm_in in LORA_TARGET_GROUPS:
                tm_in = list(LORA_TARGET_GROUPS[tm_in])
            if isinstance(tm_in, list):
                values_all["target_modules"] = sorted(set(tm_in))
        if is_explicit("per_direction_per_step") and not is_explicit("gradient_accumulation_steps"):
            pdir = values_all.get("per_direction_per_step")
            if type(pdir) is int:
                values_all["gradient_accumulation_steps"] = 2 * pdir

    # Compute alpha resolved candidate (derived 2*rank unless independent backend alpha).
    rank_candidate = values_all.get("rank")
    alpha_explicit = is_explicit("alpha") and selected_backend not in ("native_hf", "native_transformers", "trl_distillation")
    if alpha_mode == "independent" and alpha_explicit:
        alpha_cand = values_all.get("alpha")
    else:
        alpha_cand = (2 * rank_candidate) if type(rank_candidate) is int else values_all.get("alpha")

    proj_values = dict(values_all)
    proj_values["alpha"] = alpha_cand
    proj_values["adaptation_method"] = adapt_val
    if "target_modules" in proj_values and isinstance(proj_values["target_modules"], str):
        tm = proj_values["target_modules"]
        proj_values["target_modules"] = list(LORA_TARGET_GROUPS[tm]) if tm in LORA_TARGET_GROUPS else [tm]

    route_extras = {"adaptation_method": adapt_val,
                    "profile": values_all.get("profile") or backend_options.get("profile"),
                    "explicit_params": explicit_params,
                    "target_modules_explicit": selected_backend == "hymt_hf" and is_explicit("target_modules")}
    if selected_backend == "hymt_hf" and "profile" not in preset_map and "profile" in overrides_in:
        route_extras["profile"] = overrides_in["profile"]
    proj = _project_backend(selected_backend, proj_values, dev_norm, route_extras)

    mapped_param_names = list(proj["parameters"])
    fixed_values = dict(fixed_values_base)
    overridable = set(overridable_base)
    # Filter policy sets to parameters that exist in this projection branch (e.g. full mode omits LoRA params).
    fixed_values = {k: v for k, v in fixed_values.items() if k in mapped_param_names}
    overridable = {k for k in overridable if k in mapped_param_names and k not in fixed_values}
    if selected_backend == "native_trl_peft" and adapt_val == "full":
        # train_full_cpu hardcodes gradient_accumulation_steps=1 and default max_grad_norm=1.0.
        fixed_values["gradient_accumulation_steps"] = 1
        fixed_values["max_grad_norm"] = 1.0
        overridable.discard("gradient_accumulation_steps")
        overridable.discard("max_grad_norm")

    resolved_parameters = {}
    for name in mapped_param_names:
        val = proj_values.get(name)
        if name in fixed_values:
            fval = fixed_values[name]
            if is_explicit(name) and not _num_eq(val, fval):
                code = "UNCONSUMED_PARAMETER"
                errors.append(FieldError(
                    name, f"后端 {selected_backend} 不消费参数 {name} 的指定值（原生固定为 {fval!r}）",
                    None, code=code))
                unconsumed[name] = {"value": _json_copy(val), "code": code, "fixed_native_value": _json_copy(fval)}
                resolved_parameters[name] = fval  # placeholder only; compile will raise below
            else:
                resolved_parameters[name] = _json_copy(fval)
        else:
            resolved_parameters[name] = _json_copy(val)
            # Range/type/options validation on overridable parameters.
            rng = _range_for(name, backend_ranges)
            if name == "target_modules" and isinstance(val, str) and val in LORA_TARGET_GROUPS:
                resolved_parameters[name] = list(LORA_TARGET_GROUPS[val])
            err = _check_range_value(name, resolved_parameters[name], rng)
            if err is not None:
                errors.append(err)

    # Explicit alpha policy: derived 2*rank on TRL LoRA routes, independent range on hymt.
    if "alpha" in resolved_parameters:
        if alpha_mode == "derived":
            actual_alpha = 2 * rank_candidate if type(rank_candidate) is int else alpha_cand
            if alpha_explicit and not _num_eq(values_all.get("alpha"), actual_alpha):
                errors.append(FieldError("alpha", "alpha 由原生 2*rank 派生，不能独立覆盖为不同值",
                                         {"type": "integer"}, code="READ_ONLY_PARAMETER"))
                unconsumed["alpha"] = {"value": _json_copy(values_all.get("alpha")),
                                       "code": "READ_ONLY_PARAMETER"}
            resolved_parameters["alpha"] = actual_alpha
        elif alpha_mode == "independent":
            err = _check_range_value("alpha", resolved_parameters["alpha"],
                                     _range_for("alpha", backend_ranges))
            if err is not None:
                errors.append(err)

    # Unmapped / non-training / unapplied defaults accounting over candidate universe.
    non_training_parameters = {}
    non_applied_defaults = {}
    nontraining_trace_info = {}

    # Candidate trace names:
    trace_candidate_names = set(mapped_param_names) | set(ROUTE_CONTROL_FIELDS)
    if kind == "method":
        trace_candidate_names |= {k for k in candidate_names if k in FIELD_SPECS or k in extra_param_keys}
    elif kind in ("recipe", "template"):
        trace_candidate_names |= {k for k in values_all if k in FIELD_SPECS or k in extra_param_keys}
        trace_candidate_names |= set(resolved_recipe_params.keys())
    else:
        trace_candidate_names |= {k for k in (set(method_map) | set(preset_map) | set(overrides_in))
                                  if k in FIELD_SPECS or k in extra_param_keys}

    # Profile is a route control except on hymt where it also appears in config (trace target "profile").
    if selected_backend != "hymt_hf" and is_explicit("profile"):
        errors.append(FieldError("profile", "profile 仅由 hymt_hf 等特定后端消费", None,
                                 code="UNCONSUMED_PARAMETER"))
        unconsumed["profile"] = {"value": _json_copy(values_all.get("profile")), "code": "UNCONSUMED_PARAMETER"}

    # Recipe-specific parameter routing (training vs non-training vs unwired).
    if kind in ("recipe", "template"):
        for pname, val in resolved_recipe_params.items():
            binds = stage_bindings.get(pname, [])
            if not binds:
                # Unwired recipe parameter has zero consuming stages -> refuse silent drop.
                errors.append(FieldError(pname, "Recipe parameter is not bound to any stage (unwired)",
                                         None, code="UNCONSUMED_PARAMETER"))
                unconsumed[pname] = {"value": _json_copy(val), "code": "UNCONSUMED_PARAMETER",
                                     "reason": "unwired_recipe_parameter"}
                continue
            train_binds = [b for b in binds if b[1].startswith("training.")]
            other_binds = [b for b in binds if not b[1].startswith("training.")]
            stage_targets_all = [f"stage.{b[0]}.parameters.{b[2]}" for b in binds]
            if train_binds:
                target_param = binds[0][2]
                if target_param in mapped_param_names:
                    resolved_parameters[target_param] = _json_copy(val)
                    if target_param not in fixed_values:
                        err = _check_range_value(target_param, resolved_parameters[target_param],
                                                 _range_for(target_param, backend_ranges))
                        if err is not None:
                            errors.append(err)
                    nontraining_trace_info[("stage_targets", target_param)] = stage_targets_all
                else:
                    errors.append(FieldError(
                        pname, f"Recipe 训练参数 {pname}（{target_param}）未被后端 {selected_backend} 消费",
                        None, code="UNCONSUMED_PARAMETER"))
                    unconsumed[pname] = {"value": _json_copy(val), "code": "UNCONSUMED_PARAMETER"}
            if other_binds and not train_binds:
                non_training_parameters[pname] = _json_copy(val)
                nontraining_trace_info[("disposition", pname)] = "recipe_stage"
                nontraining_trace_info[("stage_targets", pname)] = stage_targets_all

    # Non-training decode parameter max_new_tokens when explicitly present on non-recipe paths or in overrides.
    if "max_new_tokens" not in non_training_parameters and "max_new_tokens" in values_all:
        include_mnt = kind not in ("recipe", "template") and is_explicit("max_new_tokens")
        if include_mnt:
            mnt_val = values_all["max_new_tokens"]
            err = _check_range_value("max_new_tokens", mnt_val, _range_for("max_new_tokens", {}))
            if err is not None:
                errors.append(err)
            non_training_parameters["max_new_tokens"] = _json_copy(mnt_val)
            nontraining_trace_info[("disposition", "max_new_tokens")] = "generation_decode"
            nontraining_trace_info[("stage_targets", "max_new_tokens")] = []

    # Handle extra/unmapped candidate fields: explicit -> UNCONSUMED_PARAMETER, default -> unapplied_defaults.
    handled_extras_ok = set(mapped_param_names) | set(ROUTE_CONTROL_FIELDS) | set(non_training_parameters)
    if kind in ("recipe", "template"):
        handled_extras_ok |= set(resolved_recipe_params.keys())

    for k in sorted(trace_candidate_names):
        if k in handled_extras_ok or k == "profile":
            continue
        if k in mapped_param_names or k in non_training_parameters:
            continue
        # Unmapped field (e.g. rank on native_hf, top_p on native_transformers, targets on native_hf).
        val = values_all.get(k)
        if is_explicit(k) or (kind in ("recipe", "template") and k in resolved_recipe_params):
            if kind in ("recipe", "template") and k in resolved_recipe_params:
                mapped_ok = any(recipe_param_for_backend_key.get(bk) == k and bk in mapped_param_names
                                for bk in training_param_names_from_recipe)
                if mapped_ok or k in non_training_parameters:
                    continue
            code = "UNCONSUMED_PARAMETER"
            errors.append(FieldError(k, f"参数 {k} 未被后端 {selected_backend} 消费，拒绝静默丢弃",
                                     None, code=code, allowed=sorted(mapped_param_names)))
            unconsumed[k] = {"value": _json_copy(val), "code": code}
        elif k in values_all and val is not None and kind in ("method", "dict"):
            # Defaults not consumed by backend stay visible (never silently dropped, never run).
            non_applied_defaults[k] = _json_copy(val)

    # Semantic conflicts and hardware/dtype/backend checks (all input kinds).
    dtype_val = resolved_parameters.get("dtype", values_all.get("dtype"))
    lq_val = resolved_parameters.get("load_quantization", route_vals.get("load_quantization") or values_all.get("load_quantization"))
    if lq_val is None:
        lq_val = "none"
        route_vals["load_quantization"] = "none"
    else:
        route_vals["load_quantization"] = lq_val

    # Backend device options.
    if dev_norm["device_type"] not in bmeta["device_options"]:
        errors.append(FieldError("device", f"后端 {selected_backend} 不支持设备 {dev_norm['device_type']}",
                                 None, code="BACKEND_DEVICE_MISMATCH",
                                 allowed=list(bmeta["device_options"])))

    # Adaptation compatibility with backend.
    if adapt_val not in bmeta["adaptation_options"]:
        errors.append(FieldError("adaptation_method",
                                 f"后端 {selected_backend} 不支持参数更新方式 {adapt_val}（不静默改变算法）",
                                 None, code="ADAPTATION_BACKEND_UNSUPPORTED",
                                 allowed=list(bmeta["adaptation_options"])))

    # dtype / BF16 / CC checks.
    if dtype_val not in ("float32", "float16", "bfloat16"):
        errors.append(FieldError("dtype", "unsupported dtype", None, code="INVALID_PARAMETER_VALUE",
                                 allowed=["float32", "float16", "bfloat16"]))
    elif dev_norm["device_type"] == "cpu" and dtype_val in ("float16", "bfloat16"):
        errors.append(FieldError("dtype", "CPU 设备不消费 float16/bfloat16 计算精度（原生 CPU 路由为 FP32）",
                                 None, code="DTYPE_DEVICE_MISMATCH"))
    elif dev_norm["device_type"] == "cuda" and dtype_val == "bfloat16":
        cc_now = _parse_cc(dev_norm.get("compute_capability"))
        if cc_now is None:
            errors.append(FieldError("dtype", "请求 BF16 但 GPU compute_capability 未知，拒绝假设硬件支持",
                                     None, code="BF16_HARDWARE_UNVERIFIED"))
        elif cc_now < BF16_MIN_CAPABILITY:
            errors.append(FieldError("dtype",
                                     f"计算能力 {cc_now[0]}.{cc_now[1]} (SM{cc_now[0]}{cc_now[1]}) 不支持 BF16（需 >= 8.0）",
                                     None, code="BF16_UNSUPPORTED_ON_SM70"))

    # Quantization checks.
    if lq_val not in bmeta["quantization_options"] and selected_backend != "hymt_hf":
        code = "NF4_BACKEND_MISMATCH" if lq_val == "nf4" else "LOAD_QUANT_BACKEND_UNSUPPORTED"
        errors.append(FieldError("load_quantization", f"后端 {selected_backend} 不支持基座量化加载 {lq_val}",
                                 None, code=code, allowed=list(bmeta["quantization_options"])))
    if lq_val in ("nf4", "int8") and dev_norm["device_type"] != "cuda":
        errors.append(FieldError("load_quantization", "NF4/INT8 量化加载要求 CUDA 设备", None,
                                 code="LOAD_QUANT_DEVICE_MISMATCH"))
    if lq_val in ("nf4", "int8") and adapt_val == "full":
        errors.append(FieldError("load_quantization", "全参数更新不能直接使用量化基座加载训练", None,
                                 code="FULL_UPDATE_WITH_QUANTIZED_LOAD"))
    if adapt_val == "qlora" and lq_val != "nf4":
        errors.append(FieldError("load_quantization", "QLoRA 参数更新要求 NF4 量化基座加载", None,
                                 code="QLORA_LOAD_MODE_CONFLICT"))
    if lq_val == "nf4":
        wb = values_all.get("weight_bits")
        if is_explicit("weight_bits") and wb is not None and wb != 4:
            errors.append(FieldError("weight_bits", "NF4 加载对应 4-bit 权重", None,
                                     code="NF4_WEIGHT_BITS_MISMATCH"))
        cc_now = _parse_cc(dev_norm.get("compute_capability"))
        if cc_now is not None and cc_now < NF4_MIN_CAPABILITY:
            errors.append(FieldError("load_quantization", "GPU 计算能力低于 6.0，不满足 NF4 硬件基线",
                                     None, code="NF4_HARDWARE_BASELINE_NOT_MET"))

    # Optimizer device restriction.
    if resolved_parameters.get("optimizer") == "adamw_8bit" and dev_norm["device_type"] != "cuda":
        errors.append(FieldError("optimizer", "adamw_8bit 需要 CUDA/bitsandbytes 设备", None,
                                 code="OPTIMIZER_BACKEND_MISMATCH"))

    # Warmup conflict on numeric values (when consumed/resolved).
    wr = resolved_parameters.get("warmup_ratio", values_all.get("warmup_ratio"))
    ws = resolved_parameters.get("warmup_steps", values_all.get("warmup_steps"))
    if numeric(wr, "number") and numeric(ws, "number") and wr > 0 and ws > 0:
        errors.append(FieldError("warmup_ratio", "warmup_ratio 与 warmup_steps 同时大于 0，预热方式二义",
                                 None, code="WARMUP_RATIO_STEPS_CONFLICT"))

    # Hymt native-specific checks (profile / accumulation parity / route dtype & load_q).
    if selected_backend == "hymt_hf":
        prof = route_extras.get("profile")
        if prof is None or prof == "":
            errors.append(FieldError("profile", "hymt_hf 需要显式指定 profile（'1.8b' 或 '7b'）", None,
                                     code="MISSING_REQUIRED_PARAMETER", allowed=["1.8b", "7b"]))
            prof_safe = "1.8b"
        elif prof not in HYMT_PROFILES:
            errors.append(FieldError("profile", "unsupported hymt_hf profile", None,
                                     code="INVALID_PARAMETER_VALUE", allowed=["1.8b", "7b"]))
            prof_safe = "1.8b"
        else:
            prof_safe = prof
        route_extras["profile"] = prof_safe
        pmeta = HYMT_PROFILES[prof_safe]
        if dtype_val != pmeta["dtype"] or lq_val != pmeta["load_quantization"]:
            errors.append(FieldError(
                "dtype", f"hymt profile {prof_safe} 固定 dtype={pmeta['dtype']}、load_quantization={pmeta['load_quantization']}",
                None, code="ROUTE_DTYPE_MISMATCH"))
        g_val = resolved_parameters.get("gradient_accumulation_steps")
        if type(g_val) is int and (g_val % 2 != 0):
            errors.append(FieldError("gradient_accumulation_steps",
                                     "hymt.options 要求双向等分 accumulation 为偶数", None,
                                     code="PARAMETER_OUT_OF_RANGE"))
        tm_val = resolved_parameters.get("target_modules")
        if "target_modules" in mapped_param_names:
            if not isinstance(tm_val, list) or not tm_val or len(set(tm_val)) != len(tm_val) or \
                    any(x not in LORA_SUFFIXES for x in tm_val):
                errors.append(FieldError(
                    "target_modules", "hymt_hf target_modules must be unique known projection suffixes",
                    None, code="INVALID_PARAMETER_VALUE", allowed=list(LORA_SUFFIXES)))
            elif is_explicit("targets") and isinstance(values_all.get("targets"), str) and \
                    values_all["targets"] in LORA_TARGET_GROUPS and \
                    sorted(tm_val) != sorted(LORA_TARGET_GROUPS[values_all["targets"]]):
                errors.append(FieldError("target_modules", "target_modules 与显式 targets 分组不一致",
                                         None, code="AMBIGUOUS_PARAMETER"))
        ws_h = resolved_parameters.get("warmup_steps")
        ms_h = resolved_parameters.get("max_steps")
        if type(ws_h) is int and type(ms_h) is int and ws_h >= ms_h:
            errors.append(FieldError("warmup_steps", "warmup_steps 必须小于 max_steps",
                                     None, code="PARAMETER_OUT_OF_RANGE"))
        end_h = resolved_parameters.get("end_lr")
        lr_h = resolved_parameters.get("learning_rate")
        sched_h = resolved_parameters.get("lr_scheduler_type")
        if numeric(end_h, "number") and numeric(lr_h, "number") and end_h > lr_h:
            errors.append(FieldError("end_lr", "余弦衰减 end_lr 不能高于峰值 learning_rate",
                                     None, code="PARAMETER_OUT_OF_RANGE"))
        if numeric(end_h, "number") and sched_h == "constant":
            errors.append(FieldError("end_lr", "constant 调度不消费 end_lr（拒绝静默丢弃）",
                                     None, code="UNCONSUMED_PARAMETER"))
        lw_h = resolved_parameters.get("loss_weights")
        if lw_h is not None:
            lw_ok = (isinstance(lw_h, dict) and set(lw_h) == {"zh-my", "my-zh"}
                     and all(numeric(v, "number") and v >= 0 for v in lw_h.values()))
            if not lw_ok or sum(lw_h.values()) <= 0:
                errors.append(FieldError(
                    "loss_weights", "loss_weights 须含且仅含 zh-my/my-zh 非负有限权重且总和大于 0",
                    None, code="INVALID_PARAMETER_VALUE"))
        pdir_h = resolved_parameters.get("per_direction_per_step")
        if type(pdir_h) is int and type(g_val) is int and 2 * pdir_h != g_val:
            errors.append(FieldError("per_direction_per_step",
                                     "per_direction_per_step 须满足 2*per_direction = accumulation",
                                     None, code="AMBIGUOUS_PARAMETER"))

    # Recompute final projection from final resolved parameters so config exactly reflects parameters.
    final_proj_values = dict(resolved_parameters)
    for k in ("load_quantization", "dtype", "rank", "learning_rate", "max_steps", "max_length", "seed",
              "gradient_accumulation_steps", "max_grad_norm", "optimizer", "lr_scheduler_type",
              "warmup_ratio", "warmup_steps", "dropout", "target_modules", "temperature", "kd_weight",
              "top_p", "top_k", "alpha", "targets", "weight_bits"):
        if k not in final_proj_values:
            final_proj_values[k] = values_all.get(k) if values_all.get(k) is not None else proj_values.get(k)
    if "alpha" not in resolved_parameters:
        final_proj_values["alpha"] = alpha_cand
    final_proj_values["adaptation_method"] = adapt_val
    if "alpha" in mapped_param_names and alpha_mode == "derived" and type(final_proj_values.get("rank")) is int:
        resolved_parameters["alpha"] = 2 * final_proj_values["rank"]
        final_proj_values["alpha"] = resolved_parameters["alpha"]

    final_proj = _project_backend(selected_backend, final_proj_values, dev_norm, route_extras)
    config = _json_copy(final_proj["config"], "config")
    final_mapped_names = list(final_proj["parameters"])
    # Remove any resolved_parameters entries not in this branch (should not happen, but explicit).
    resolved_parameters = {k: _json_copy(resolved_parameters[k]) for k in final_mapped_names
                           if k in resolved_parameters}
    for k in final_mapped_names:
        if k not in resolved_parameters:
            resolved_parameters[k] = _json_copy(final_proj_values[k])
    # Ensure trace target_values come directly from final config paths (single source of truth).
    final_tvals = {}
    for name in final_mapped_names:
        tvals = {}
        for path in final_proj["target_values"][name]:
            found, obs = _get_path(config, path)
            require(found, f"internal projector missing declared target {path} for {name}")
            tvals[path] = _json_copy(obs)
        final_tvals[name] = tvals

    # Deduplicate errors by (field, code) preserving deterministic insertion order.
    dedup_errors = []
    seen_err = set()
    for e in errors:
        key = (e.field, e.code)
        if key in seen_err:
            continue
        seen_err.add(key)
        dedup_errors.append(e)

    if dedup_errors:
        exc = EffectiveConfigError.from_errors(dedup_errors)
        exc.unconsumed = _json_copy(unconsumed)
        raise exc

    # Build trace rows.
    preset_label_eff = preset_label if preset_map else "none"
    trace = {}

    def build_row(name, actual, *, disposition, target_kind, targets, target_values, default_override=None,
                  derived=False, derived_from=None, stage_targets=None, route_targets=None, reason=""):
        dflt = default_override if default_override is not None else base_defaults.get(name)
        dflt_src = (f"recipe.parameters.{name}.default"
                    if kind in ("recipe", "template") and name in r_param_specs and "default" in r_param_specs[name]
                    else f"methods.FIELD_SPECS.{name}.default" if name in FIELD_SPECS else f"backend.defaults.{name}")
        meta = _compute_layer_meta(
            name, dflt, dflt_src, method_map, preset_map, overrides_in,
            preset_label=preset_label_eff, method_label=method_label)
        meta.update({
            "field": name, "actual": _json_copy(actual), "value": _json_copy(actual),
            "dimension": (FIELD_SPECS[name]["dimension"] if name in FIELD_SPECS else "backend"),
            "disposition": disposition, "target_kind": target_kind,
            "targets": list(targets), "target_values": _json_copy(target_values),
            "stage_targets": list(stage_targets or []),
            "route_targets": list(route_targets or []),
            "derived": bool(derived), "derived_from": derived_from,
            "mapping_verified": True, "runtime_consumed": False,
            "backend_consumed": disposition == "backend_config",
            "reason": reason,
        })
        if kind in ("recipe", "template") and name in r_param_specs:
            meta["recipe_parameter"] = name
        return meta

    for name in sorted(resolved_parameters):
        # Layer metadata must reflect explicit values even when fixed value accepted.
        stage_t = nontraining_trace_info.get(("stage_targets", name), [])
        dflt_val = base_defaults.get(name)
        if name == "alpha":
            dflt_val = 2 * base_defaults["rank"] if type(base_defaults.get("rank")) is int else dflt_val
        row = build_row(
            name, resolved_parameters[name], disposition="backend_config",
            target_kind="native_config", targets=list(final_tvals[name].keys()),
            target_values=final_tvals[name], default_override=dflt_val,
            derived=(name == "alpha" and alpha_mode == "derived") or (name == "alpha" and not is_explicit("alpha")),
            derived_from=("rank" if name == "alpha" else None),
            stage_targets=stage_t,
        )
        if name == "alpha" and not is_explicit("alpha"):
            # Derived alpha follows rank source when not independently explicit.
            rank_src = trace.get("rank", {}).get("source")
            if rank_src is None:
                # compute rank source inline
                rank_src = ("override" if "rank" in overrides_in else
                            "preset" if "rank" in preset_map else
                            "method" if "rank" in method_map else "default")
            row["source"] = row["origin"] = rank_src
        trace[name] = row

    route_targets_map = {
        "backend": ["route_details.backend"], "device": ["device.device_type"],
        "compute_capability": ["device.compute_capability"],
        "training_objective": ["route_details.training_objective"],
        "teacher_output": ["route_details.teacher_output"],
        "teacher_source": ["route_details.teacher_source"],
        "adaptation_method": ["route_details.adaptation_method"],
    }
    for rc in ROUTE_CONTROL_FIELDS:
        val = route_vals.get(rc)
        if rc == "compute_capability":
            val = (f"{dev_norm['compute_capability'][0]}.{dev_norm['compute_capability'][1]}"
                   if dev_norm.get("compute_capability") is not None else "")
            dflt = val if dev_cc is not None else ""
        else:
            dflt = base_defaults.get(rc)
        targets = []
        tvals = {}
        if rc == "device":
            use_cpu_path = None
            for section in ("SFTConfig", "TrainingArguments", "DistillationConfig"):
                if isinstance(config.get(section), dict) and "use_cpu" in config[section]:
                    use_cpu_path = f"{section}.use_cpu"
                    break
            if selected_backend == "llama_factory":
                use_cpu_path = "use_cpu"
            if use_cpu_path is not None:
                found, obs = _get_path(config, use_cpu_path)
                if found:
                    targets = [use_cpu_path]
                    tvals = {use_cpu_path: obs}
        trace[rc] = build_row(
            rc, val, disposition="route_control", target_kind="route_control",
            targets=targets, target_values=tvals, default_override=dflt,
            route_targets=route_targets_map[rc],
            reason="路由/设备/计划控制参数，由执行路由与环境绑定消费，非 Trainer 超参",
        )

    if selected_backend == "hymt_hf" and route_extras.get("profile") is not None:
        prof = route_extras["profile"]
        trace["profile"] = build_row(
            "profile", prof, disposition="route_control", target_kind="route_control",
            targets=["profile"], target_values={"profile": prof}, default_override=None,
            route_targets=["route_details.profile"], reason="hymt 原生 profile 选择",
        )
        # Mark override/source accurate when profile came from overrides.
        if "profile" in overrides_in:
            trace["profile"]["override"] = overrides_in["profile"]
            trace["profile"]["has_override"] = True
            trace["profile"]["source"] = trace["profile"]["origin"] = "override"

    for name, val in sorted(non_training_parameters.items()):
        disp = nontraining_trace_info.get(("disposition", name), "generation_decode")
        stage_t = nontraining_trace_info.get(("stage_targets", name), [])
        dflt_val = r_param_specs.get(name, {}).get("default") if kind in ("recipe", "template") else _SCHEMA_DEFAULTS.get(name)
        trace[name] = build_row(
            name, val, disposition=disp,
            target_kind="recipe_stage" if disp == "recipe_stage" else "generation_decode",
            targets=[], target_values={}, default_override=dflt_val,
            stage_targets=stage_t,
            route_targets=([] if stage_t else ["non_training_parameters." + name]),
            reason=("参数由 Recipe 非训练阶段消费（如采样/解码 max_new_tokens），不进入训练 Trainer 配置，"
                    "也不被丢弃" if disp == "recipe_stage" else "解码/生成控制参数，绑定于非训练预算与摘要"),
        )

    for name, val in sorted(non_applied_defaults.items()):
        if name in trace:
            continue
        trace[name] = build_row(
            name, val, disposition="unapplied_default", target_kind="none",
            targets=[], target_values={}, default_override=base_defaults.get(name, val),
            reason=f"后端 {selected_backend} 不消费该字段的默认提案值；仅作可见性记录（未显式覆盖、未进入原生配置）",
        )

    # Internal self-audit: no backend parameter dropped, every target resolves in config, overrides accounted.
    for name, val in resolved_parameters.items():
        row = trace[name]
        require(row["targets"], "compiled backend parameter without target " + name)
        for path in row["targets"]:
            found, obs = _get_path(config, path)
            if not found or not _num_eq(obs, row["target_values"][path]):
                raise EffectiveConfigError("parameters." + name, f"target {path} dropped in compiled config",
                                           None, code="PARAMETER_DROPPED")
    for ov_key in overrides_in:
        if ov_key not in trace:
            raise EffectiveConfigError(ov_key, "explicit override was not accounted for",
                                       None, code="PARAMETER_DROPPED")
    require(_get_path(config, trace["device"]["targets"][0])[1] == (dev_norm["device_type"] == "cpu")
            if trace["device"]["targets"] else True, "device use_cpu target mismatch")

    # Resource estimation.
    est_parameters = dict(resolved_parameters)
    est_parameters["load_quantization"] = lq_val
    if dtype_val is not None:
        est_parameters["dtype"] = dtype_val
    est_device = dict(dev_norm)
    if env_info.get("ram_available_bytes") and "ram_available_bytes" not in est_device:
        est_device["ram_available_bytes"] = env_info["ram_available_bytes"]
    est_model = dict(model or {}) if isinstance(model or {}, dict) else {}
    if route_extras.get("profile") and "profile" not in est_model:
        est_model["profile"] = route_extras["profile"]
    resource_estimate = estimate_training_resources(
        est_parameters, est_device, model=est_model, throughput=throughput,
        adaptation_method=adapt_val, load_quantization=lq_val)

    # Blockers (execution/qualification holds) and support metadata.
    blockers = []
    warnings = [w.get("code") for w in method_warning_conflicts if isinstance(w, dict) and w.get("code")]
    blockers.append("PREFLIGHT_DATA_MODEL_AND_EXPLICIT_RUN_ADMISSION_REQUIRED")

    if kind == "method":
        if support_info["support_level"] != "NATIVE_RECIPE_MAPPED" or adaptation_reqs:
            # Keep non-empty support hold codes for non-native routes.
            for req in adaptation_reqs:
                if req.get("blocking") and req.get("code") not in blockers:
                    blockers.append(req["code"])
        default_b = support_info.get("default_backend")
        if selected_backend != default_b:
            blockers.append("SELECTED_BACKEND_NOT_BOUND_TO_METHOD_DEFAULT")
            if method_allowed_backends is not None and selected_backend not in (method_allowed_backends or []):
                blockers.append("BACKEND_OUTSIDE_METHOD_DECLARED_CANDIDATES")
    if selected_backend == "peft_bitsandbytes" or lq_val == "nf4":
        for code in ("BITSANDBYTES_NF4_BACKEND_UNVERIFIED", "NATIVE_4BIT_KERNEL_AND_BACKWARD_UNVERIFIED"):
            if code not in blockers:
                blockers.append(code)
        if env_info.get("fresh") and env_info.get("packages"):
            bnb_pkg = env_info["packages"].get("bitsandbytes")
            if not bnb_pkg or not bnb_pkg.get("installed"):
                if "BITSANDBYTES_NOT_INSTALLED" not in blockers:
                    blockers.append("BITSANDBYTES_NOT_INSTALLED")
    if selected_backend == "llama_factory":
        blockers.extend(["LLAMA_FACTORY_ADAPTER_UNVERIFIED", "LLAMA_FACTORY_ISOLATED_COMBINATION_DISABLED"])
    if selected_backend == "hymt_hf":
        blockers.append("HYMT_NATIVE_ROUTE_REQUIRES_ADMITTED_FIT_AND_WORKER_BINDING")
    if env_info.get("present"):
        if not env_info.get("fresh"):
            blockers.append("SNAPSHOT_STALE" if env_info.get("stale") else "ENVIRONMENT_CAPABILITY_UNKNOWN")
        elif env_info.get("state") != "READY" and dev_norm["device_type"] == "cuda":
            blockers.append("ENVIRONMENT_CAPABILITY_HOLD")
    else:
        blockers.append("ENVIRONMENT_NOT_PROBED")
    if resource_estimate.get("fits_memory") is False:
        code = ("ESTIMATED_MEMORY_EXCEEDS_AVAILABLE_VRAM"
                if dev_norm["device_type"] == "cuda" else "ESTIMATED_MEMORY_EXCEEDS_AVAILABLE_RAM")
        if code not in blockers:
            blockers.append(code)
    if dtype_val == "bfloat16" and dev_norm.get("compute_capability") is None:
        # Never reached because BF16 unknown CC raised above, defensive.
        blockers.append("BF16_HARDWARE_UNVERIFIED")

    blockers = list(dict.fromkeys(blockers))

    env_public = None
    if env_info.get("present"):
        env_public = {
            "project_id": env_info.get("project_id"), "environment_id": env_info.get("environment_id"),
            "ref": _json_copy(env_info.get("ref")) if env_info.get("ref") else None,
            "state": env_info.get("state"), "status": env_info.get("status"),
            "stale": bool(env_info.get("stale")), "fresh": bool(env_info.get("fresh")),
            "cuda_available": env_info.get("cuda_available"),
            "capability_digest": env_info.get("capability_digest"),
            "observation_never_authorizes_execution": True,
        }

    model_public = None
    if isinstance(model, dict):
        model_public = {
            k: _json_copy(v) for k, v in model.items()
            if k in ("parameter_count", "num_parameters", "hidden_size", "num_hidden_layers",
                     "intermediate_size", "trainable_parameters", "content_digest", "digest",
                     "revision_digest", "ref", "profile")
        }
    elif model is not None:
        raise FieldError("model", "model metadata must be a dict", None, code="INVALID_PARAMETER_VALUE")

    consumption_contract = {
        "required_parameters": sorted(resolved_parameters.keys()),
        "parameter_keys": {name: sorted(set([name] + list(final_proj["parameter_keys"].get(name, []))))
                           for name in sorted(resolved_parameters)},
        "fixed_targets": _json_copy(final_proj["fixed_targets"]),
        "sections": list(config.keys()),
        "runtime_bindings_required": list(_RUNTIME_BINDINGS[selected_backend]),
        "runtime_consumption_required": True,
        "consumed_overrides_policy": "ONLY_AFTER_VERIFY_BACKEND_CONSUMPTION",
        "verify_with": "xmodel_ext.workflow.extension_sdk.verify_backend_consumption",
    }
    # For parameter_keys, canonical param name must come first in candidates (verifier prepends name anyway).

    route_details = {
        "backend": selected_backend, "route": final_proj["route"],
        "adaptation_method": adapt_val, "training_objective": route_vals.get("training_objective"),
        "teacher_output": route_vals.get("teacher_output"), "teacher_source": route_vals.get("teacher_source"),
        "load_quantization": lq_val,
    }
    if selected_backend == "hymt_hf":
        route_details["profile"] = route_extras.get("profile")
        route_details["target_groups"] = {k: list(v) for k, v in LORA_TARGET_GROUPS.items()}

    eff = EffectiveConfig(
        backend=selected_backend, route=final_proj["route"], device=dev_norm,
        config=config, parameters=resolved_parameters, trace=trace,
        defaults={name: _json_copy(row["default"]) for name, row in trace.items() if "default" in row},
        preset_values=_json_copy(preset_overrides_for_output),
        method_values=_json_copy(method_map), overrides=_json_copy(overrides_in),
        non_training_parameters=non_training_parameters,
        recipe_parameters=_json_copy(resolved_recipe_params) if kind in ("recipe", "template") else {},
        non_applied_defaults=non_applied_defaults,
        resource_estimate=resource_estimate,
        recipe_identity=recipe_identity, project_id=project_id, data_role=data_role_eff,
        method_ref=method_ref, preset_ref=preset_ref, recipe_ref=recipe_ref,
        environment=env_public, model=model_public, route_details=route_details,
        consumption_contract=consumption_contract, support=support_info,
        blockers=blockers, warnings=warnings, adaptation_requirements=adaptation_reqs,
        config_valid=True,
    )
    return eff


compile_training_config = compile_effective_config
compile_backend_config = compile_effective_config


def validate_effective_config(recipe, device, **kwargs):
    """Non-raising EffectiveConfig validation result (runnable/authorized always False)."""
    try:
        eff = compile_effective_config(recipe, device, **kwargs)
    except FieldError as exc:
        unconsumed = getattr(exc, "unconsumed", None)
        if unconsumed is None:
            unconsumed = {}
            if hasattr(exc, "consumption_report"):
                unconsumed = exc.consumption_report.get("unconsumed", {})
        return {
            "scope": "EFFECTIVE_CONFIG_VALIDATION", "config_valid": False, "valid": False,
            "effective_config": None, "config": None, "trace": None, "parameters": None,
            "field_errors": exc.field_errors, "error": exc.to_dict(), "code": exc.code,
            "unconsumed_parameters": unconsumed,
            "runnable": False, "training_authorized": False,
        }
    except ContractError as exc:
        return {
            "scope": "EFFECTIVE_CONFIG_VALIDATION", "config_valid": False, "valid": False,
            "effective_config": None, "config": None, "trace": None, "parameters": None,
            "field_errors": [{"field": None, "reason": str(exc), "range": None,
                              "code": "CONTRACT_REJECTED"}],
            "error": {"code": "CONTRACT_REJECTED", "reason": str(exc)},
            "code": "CONTRACT_REJECTED", "unconsumed_parameters": {},
            "runnable": False, "training_authorized": False,
        }
    d = eff.to_dict()
    return {
        "scope": "EFFECTIVE_CONFIG_VALIDATION", "config_valid": True, "valid": True,
        "effective_config": d, "config": eff.config, "trace": eff.trace,
        "parameters": eff.parameters, "field_errors": [], "error": None, "code": None,
        "unconsumed_parameters": {}, "identity": eff.identity,
        "blockers": list(eff.blockers), "resource_estimate": eff.resource_estimate,
        "runnable": False, "training_authorized": False,
    }
