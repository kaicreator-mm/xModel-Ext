"""R6 06D preference TRL adapter (D2): chosen-only SFT vs CPO, separate SimPO/DPO, sequence KD.

Design facts verified against the locked runtime (torch 2.10.0+cpu, transformers
5.24.1, trl 1.18.0, peft 0.21.2):
- TRL 1.18.0 has NO top-level ``CPOTrainer``/``CPOConfig`` export; they live in the
  experimental namespace ``trl.experimental.cpo`` (API explicitly marked unstable).
  CPO there is reference-free: ``loss_type='sigmoid'`` computes
  ``-log sigmoid(beta*(sum_logp_c - sum_logp_r)) + cpo_alpha*NLL_chosen`` (we pin
  ``label_smoothing=0``), and ``loss_type='simpo'`` averages log probs per
  non-masked token and subtracts ``simpo_gamma`` (we enforce ``cpo_alpha=0`` and
  ``label_smoothing=0`` for pure SimPO). Both use no reference model.
- TRL 1.18.0 ``DPOTrainer`` uses ``loss_type=['sigmoid']`` log-ratio vs reference and
  requires a reference policy; ``label_smoothing`` is not consumed by ``sigmoid``
  in 1.18.0 so non-zero values are refused as unconsumed parameters. When given a
  ``PeftModel`` policy and an explicit plain ``ref_model``, DPOTrainer runs that
  frozen plain model directly (never adapter-disable reference tricks).

Scope / truthfulness:
- Execution in this module is CPU FP32 only (``device='cpu'`` enforced; GPU/CUDA is
  never run or claimed here and remains ``NOT_RUN``). Training loss is always the
  native TRL ``Trainer.compute_loss`` (never replaced by a custom loss function);
  our subclass only verifies masks, sequential sample draws, pair identity and
  finiteness around the native call.
- Start weights and base bindings reuse 06C ``inspect_start_adapter``,
  ``_verify_adapter_base_for_warm``, ``verify_start_ref_pins`` read-only; exported
  PEFT adapters carry a 06C-compatible ``adapter-binding.json`` and are verified by
  06C ``Adapter.verify()`` plus fresh-base reload logits checks.
- Nothing here authorizes training/GPU/adoption or reads DEV/holdout/Test bodies.
  Module import never loads model weights or initializes CUDA.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, fields as dc_fields
from importlib.metadata import version, PackageNotFoundError
import importlib.util
import math
from pathlib import Path
import hashlib
import shutil
import time

from ...contracts import canonical, digest, loads
from ...data.processing.preference import (
    PreferenceView,
    SequenceKDProjection,
)
from . import native_hf as nh

PREFERENCE_SPEC_SCHEMA = "xmodel-ext-preference-train-spec-v1"
PREFERENCE_RECEIPT_SCHEMA = "xmodel-ext-preference-train-receipt-v1"
PREFERENCE_D2_REPORT_SCHEMA = "xmodel-ext-preference-d2-comparison-v1"
ROUTE = "trl-preference-cpu-fp32-v1"

METHODS = ("chosen_only_sft", "cpo", "simpo", "dpo")
PRIMARY_D2_METHODS = ("chosen_only_sft", "cpo")
SEPARATE_STATUS_METHODS = ("simpo", "dpo")

_HEX_OK = set("0123456789abcdef")

_SPEC_FIELD_NAMES = (
    "method", "beta", "cpo_alpha", "simpo_gamma", "label_smoothing",
    "max_steps", "effective_batch_size", "per_device_train_batch_size",
    "gradient_accumulation_steps", "learning_rate", "warmup_steps",
    "lr_scheduler_type", "max_grad_norm", "weight_decay",
    "rank", "lora_alpha", "target_modules", "lora_dropout",
    "max_length", "seed", "allow_sample_repeat", "loss_type", "device", "project_id",
)
_SPEC_FIELDS_SET = frozenset(_SPEC_FIELD_NAMES)

_CPO_SHARED_EXCLUDED_FROM_SFT = frozenset({"beta", "cpo_alpha", "simpo_gamma", "label_smoothing", "loss_type"})
_COMMON_SIMPO_DPO_FROM_SFT = (
    "max_steps", "effective_batch_size", "per_device_train_batch_size",
    "gradient_accumulation_steps", "learning_rate", "warmup_steps", "lr_scheduler_type",
    "max_grad_norm", "weight_decay", "rank", "lora_alpha", "target_modules",
    "lora_dropout", "max_length", "seed", "allow_sample_repeat", "project_id",
)
_MATCHED_FIELDS = (
    "max_steps", "effective_batch_size", "per_device_train_batch_size",
    "gradient_accumulation_steps", "learning_rate", "warmup_steps", "lr_scheduler_type",
    "max_grad_norm", "weight_decay", "rank", "lora_alpha", "target_modules",
    "lora_dropout", "max_length", "seed", "allow_sample_repeat", "device",
)


class PreferenceTrainError(ValueError):
    """Fail-closed preference training contract error with machine code."""

    def __init__(self, code, message=None, details=None):
        super().__init__(message or code)
        self.code = code
        self.details = dict(details or {})


def _fail(code, message=None, **details):
    raise PreferenceTrainError(code, message, details or None)


def _is_hex64(v):
    return isinstance(v, str) and len(v) == 64 and set(v) <= _HEX_OK


def _req_hex64(v, label):
    if not _is_hex64(v):
        _fail("INVALID_DIGEST", f"{label} must be hex64 sha256", field=label)


def _opt_hex64(v, label):
    if v is not None:
        _req_hex64(v, label)


def _jcopy(value, label="value"):
    try:
        return loads(canonical(value).decode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise PreferenceTrainError("NON_CANONICAL_JSON", f"{label} must be finite canonical JSON") from exc


def _finite_num(v, label, *, lo=None, hi=None, lo_open=False):
    if type(v) not in (int, float) or not math.isfinite(v):
        _fail("INVALID_PARAMETER", f"{label} must be finite number", field=label)
    v = float(v)
    if lo is not None and (v <= lo if lo_open else v < lo):
        _fail("INVALID_PARAMETER", f"{label} below allowed bound", field=label)
    if hi is not None and v > hi:
        _fail("INVALID_PARAMETER", f"{label} above allowed bound", field=label)
    return v


def _int_in(v, label, lo, hi):
    if type(v) is not int or not (lo <= v <= hi):
        _fail("INVALID_PARAMETER", f"{label} must be int in [{lo}, {hi}]", field=label)
    return v


# ---------------------------------------------------------------------------
# Immutable PreferenceTrainSpec with no-unconsumed-parameter rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PreferenceTrainSpec:
    method: str
    beta: float | None = None
    cpo_alpha: float | None = None
    simpo_gamma: float | None = None
    label_smoothing: float = 0.0
    max_steps: int = 64
    effective_batch_size: int = 8
    per_device_train_batch_size: int | None = None
    gradient_accumulation_steps: int | None = None
    learning_rate: float = 5e-6
    warmup_steps: int = 4
    lr_scheduler_type: str = "linear"
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    rank: int = 32
    lora_alpha: int | None = None
    target_modules: tuple | str = "all"
    lora_dropout: float = 0.0
    max_length: int = 256
    seed: int = 0
    allow_sample_repeat: bool = False
    loss_type: str | None = None
    device: str = "cpu"
    project_id: str | None = None

    def __post_init__(self):
        if self.method not in METHODS:
            _fail("UNKNOWN_METHOD", f"unsupported preference method {self.method!r}")
        if self.device != "cpu":
            _fail("CUDA_NOT_ADMITTED",
                  "06D preference TRL adapter is validated on CPU FP32 only; CUDA/GPU is NOT_RUN and refused",
                  device=self.device)
        if self.project_id is not None and (not isinstance(self.project_id, str) or not self.project_id.strip()):
            _fail("INVALID_PROJECT", "project_id must be non-empty string or None")

        expected_loss = {"chosen_only_sft": "nll", "cpo": "sigmoid", "simpo": "simpo", "dpo": "sigmoid"}[self.method]
        if self.loss_type is not None and self.loss_type != expected_loss:
            _fail("UNSUPPORTED_LOSS_TYPE", f"method {self.method} pins loss_type={expected_loss!r}")
        object.__setattr__(self, "loss_type", expected_loss)

        ls = _finite_num(self.label_smoothing, "label_smoothing", lo=0.0, hi=0.5)
        if self.method == "chosen_only_sft":
            if self.beta is not None or self.cpo_alpha is not None or self.simpo_gamma is not None:
                _fail("UNCONSUMED_PARAMETER", "chosen_only_sft consumes no beta/cpo_alpha/simpo_gamma")
            if ls != 0.0:
                _fail("UNCONSUMED_PARAMETER", "SFT nll objective in TRL 1.18 consumes no label_smoothing")
        elif self.method == "cpo":
            if ls != 0.0:
                _fail("UNSUPPORTED_LOSS_VARIANT", "pure CPO pins label_smoothing=0 (non-zero smoothing not part of D2 CPO)")
            b = _finite_num(0.1 if self.beta is None else self.beta, "beta", lo=0.0, lo_open=True)
            ca = _finite_num(1.0 if self.cpo_alpha is None else self.cpo_alpha, "cpo_alpha", lo=0.0)
            object.__setattr__(self, "beta", b)
            object.__setattr__(self, "cpo_alpha", ca)
            if self.simpo_gamma is not None:
                _fail("UNCONSUMED_PARAMETER", "cpo loss_type='sigmoid' consumes no simpo_gamma")
        elif self.method == "simpo":
            b = _finite_num(2.0 if self.beta is None else self.beta, "beta", lo=0.0, lo_open=True)
            g = _finite_num(0.5 if self.simpo_gamma is None else self.simpo_gamma, "simpo_gamma", lo=0.0)
            ca_in = 0.0 if self.cpo_alpha is None else self.cpo_alpha
            if type(ca_in) not in (int, float) or not math.isfinite(ca_in) or float(ca_in) != 0.0:
                _fail("SIMPO_NLL_WEIGHT_NONZERO",
                      "pure SimPO requires cpo_alpha=0 (no NLL term); non-zero NLL mixture is not SimPO")
            if ls != 0.0:
                _fail("UNCONSUMED_PARAMETER", "pure SimPO sets label_smoothing=0")
            object.__setattr__(self, "beta", b)
            object.__setattr__(self, "simpo_gamma", g)
            object.__setattr__(self, "cpo_alpha", 0.0)
        else:  # dpo
            b = _finite_num(0.1 if self.beta is None else self.beta, "beta", lo=0.0, lo_open=True)
            if self.cpo_alpha is not None or self.simpo_gamma is not None:
                _fail("UNCONSUMED_PARAMETER", "dpo consumes neither cpo_alpha nor simpo_gamma")
            if ls != 0.0:
                _fail("UNCONSUMED_PARAMETER",
                      "TRL 1.18 DPO loss_type=['sigmoid'] branch ignores label_smoothing; refusing unconsumed parameter")
            object.__setattr__(self, "beta", b)
            object.__setattr__(self, "cpo_alpha", None)
            object.__setattr__(self, "simpo_gamma", None)
        object.__setattr__(self, "label_smoothing", ls)

        _int_in(self.max_steps, "max_steps", 1, 100000)
        _int_in(self.effective_batch_size, "effective_batch_size", 1, 100000)
        eff = self.effective_batch_size
        pd_b, ga = self.per_device_train_batch_size, self.gradient_accumulation_steps
        if pd_b is None and ga is None:
            pd_b, ga = eff, 1
        elif pd_b is not None and ga is None:
            _int_in(pd_b, "per_device_train_batch_size", 1, eff)
            if eff % pd_b != 0:
                _fail("EFFECTIVE_BATCH_NOT_DIVISIBLE", "effective_batch_size not divisible by per_device_train_batch_size")
            ga = eff // pd_b
        elif pd_b is None and ga is not None:
            _int_in(ga, "gradient_accumulation_steps", 1, eff)
            if eff % ga != 0:
                _fail("EFFECTIVE_BATCH_NOT_DIVISIBLE", "effective_batch_size not divisible by gradient_accumulation_steps")
            pd_b = eff // ga
        else:
            _int_in(pd_b, "per_device_train_batch_size", 1, eff)
            _int_in(ga, "gradient_accumulation_steps", 1, eff)
            if pd_b * ga != eff:
                _fail("EFFECTIVE_BATCH_MISMATCH", "per_device_train_batch_size * gradient_accumulation_steps != effective_batch_size")
        object.__setattr__(self, "per_device_train_batch_size", pd_b)
        object.__setattr__(self, "gradient_accumulation_steps", ga)

        object.__setattr__(self, "learning_rate", _finite_num(self.learning_rate, "learning_rate", lo=0.0, hi=10.0, lo_open=True))
        _int_in(self.warmup_steps, "warmup_steps", 0, self.max_steps - 1)
        if self.lr_scheduler_type not in ("linear", "cosine"):
            _fail("INVALID_PARAMETER", "lr_scheduler_type must be linear or cosine")
        object.__setattr__(self, "max_grad_norm", _finite_num(self.max_grad_norm, "max_grad_norm", lo=0.0, lo_open=True))
        object.__setattr__(self, "weight_decay", _finite_num(self.weight_decay, "weight_decay", lo=0.0))

        _int_in(self.rank, "rank", 1, 256)
        la = (2 * self.rank) if self.lora_alpha is None else self.lora_alpha
        _int_in(la, "lora_alpha", 1, 4096)
        object.__setattr__(self, "lora_alpha", la)

        tm = self.target_modules
        if isinstance(tm, str):
            if tm not in nh.TARGET_GROUPS:
                _fail("INVALID_TARGETS", f"target_modules group {tm!r} unknown")
            tm_t = tuple(nh.TARGET_GROUPS[tm])
        elif isinstance(tm, (list, tuple)):
            tm_t = tuple(tm)
        else:
            _fail("INVALID_TARGETS", "target_modules must be group name or sequence of module suffixes")
        if not tm_t or len(set(tm_t)) != len(tm_t) or any(not isinstance(x, str) or not x.isidentifier() for x in tm_t):
            _fail("INVALID_TARGETS", "target_modules must be unique module identifier strings")
        object.__setattr__(self, "target_modules", tm_t)

        ld = _finite_num(self.lora_dropout, "lora_dropout", lo=0.0, hi=0.5)
        if self.method != "chosen_only_sft" and ld != 0.0:
            _fail("UNCONSUMED_PARAMETER",
                  f"{self.method} pins disable_dropout=True (TRL zeroes dropout modules at trainer init); "
                  "refusing lora_dropout>0 that would not be consumed",
                  method=self.method, lora_dropout=ld)
        object.__setattr__(self, "lora_dropout", ld)
        _int_in(self.max_length, "max_length", 8, 8192)
        _int_in(self.seed, "seed", 0, 2**32 - 1)
        if type(self.allow_sample_repeat) is not bool:
            _fail("INVALID_PARAMETER", "allow_sample_repeat must be bool")

    def body(self):
        out = {}
        for k in _SPEC_FIELD_NAMES:
            v = getattr(self, k)
            out[k] = list(v) if isinstance(v, tuple) else v
        out["schema"] = PREFERENCE_SPEC_SCHEMA
        return out

    @property
    def digest(self):
        return digest(self.body())

    @property
    def identity(self):
        return self.digest

    def to_dict(self):
        return {**self.body(), "digest": self.digest}

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, PreferenceTrainSpec):
            return value
        if type(value) is not dict:
            _fail("SPEC_DICT_REQUIRED", "PreferenceTrainSpec dict required")
        allowed = _SPEC_FIELDS_SET | {"schema", "digest"}
        if set(value) - allowed:
            _fail("UNKNOWN_PARAMETER", "unknown PreferenceTrainSpec fields", unknown=sorted(set(value) - allowed))
        if value.get("schema") not in (None, PREFERENCE_SPEC_SCHEMA):
            _fail("SPEC_SCHEMA_MISMATCH", "PreferenceTrainSpec schema mismatch")
        obj = cls(**{k: value[k] for k in _SPEC_FIELD_NAMES if k in value})
        if value.get("digest") is not None and value["digest"] != obj.digest:
            _fail("DIGEST_MISMATCH", "PreferenceTrainSpec digest mismatch")
        return obj

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)


def compile_preference_spec(method, params=None):
    """Strict builder rejecting unknown/unconsumed keys (04B semantics, no config.py edit)."""
    if not isinstance(method, str):
        _fail("UNKNOWN_METHOD", "method must be a string")
    p = dict(params or {})
    if "preference_steps" in p:
        steps = p.pop("preference_steps")
        if "max_steps" in p and p["max_steps"] != steps:
            _fail("AMBIGUOUS_PARAMETER", "preference_steps and max_steps disagree")
        p["max_steps"] = steps
    if "method" in p:
        m = p.pop("method")
        if m != method:
            _fail("AMBIGUOUS_PARAMETER", "params['method'] disagrees with method argument")
    unknown = sorted(set(p) - _SPEC_FIELDS_SET)
    if unknown:
        _fail("UNKNOWN_PARAMETER", "unknown preference parameters refused (never silently dropped)", unknown=unknown)
    return PreferenceTrainSpec(method=method, **p)


# R41 L2 primary D2 budget ceilings: 64 steps, effective batch 8 (512 draws/arm).
D2_R41_MAX_STEPS = 64
D2_R41_MAX_DRAWS = 512

# Explicit alias table from R41/template parameter names to PreferenceTrainSpec fields.
_D2_ALIAS_TO_FIELD = {
    "preference_steps": "max_steps",
    "d2_preference_steps": "max_steps",
    "d2_effective_batch_size": "effective_batch_size",
    "peak_lr": "learning_rate",
    "schedule": "lr_scheduler_type",
    "lr_schedule": "lr_scheduler_type",
    "decay": "lr_scheduler_type",
    "clip": "max_grad_norm",
    "alpha": "lora_alpha",
    "dropout": "lora_dropout",
    "targets": "target_modules",
}
# R41 C/J continuation settings that are deliberately NOT D2 preference parameters.
_D2_C_ONLY_SETTING_KEYS = frozenset({
    "steps", "snapshots", "end_lr", "loss_weights", "per_direction_per_step",
    "projections", "dtype", "adapter",
})
_R41_SETTINGS_KNOWN_KEYS = (
    _D2_C_ONLY_SETTING_KEYS | {
        "rank", "alpha", "peak_lr", "learning_rate", "warmup_steps", "decay",
        "lr_scheduler_type", "clip", "max_grad_norm", "dropout", "lora_dropout",
        "weight_decay", "seed", "max_length",
    }
)
_D2_CPO_ONLY_KEYS = frozenset({"beta", "cpo_alpha"})
# simpo_gamma / loss_type are never silently dropped into another objective.
_D2_REFUSED_PRIMARY_KEYS = frozenset({"simpo_gamma"})


def map_d2_parameters(params=None, *, r41_settings=None, sft_overrides=None, cpo_overrides=None):
    """Map R41/D2 parameters to canonical PreferenceTrainSpec fields (pure, strict).

    - Aliases (preference_steps, alpha, schedule, clip, dropout, targets, etc.) map
      explicitly; disagreeing aliases at the same layer raise AMBIGUOUS_PARAMETER.
    - ``r41_settings`` (R41 C/J settings) contributes D2-relevant hyperparameters only;
      its C/J ``steps=800`` is NEVER read as D2 preference steps.
    - ``beta``/``cpo_alpha`` are CPO-arm parameters (CPO consumes them; SFT consumes none).
    - Unknown, unconsumed or conflicting parameters are refused, never dropped.
    """
    if params is not None and type(params) is not dict:
        _fail("INVALID_PARAMETER", "params must be a dict")
    if sft_overrides is not None and type(sft_overrides) is not dict:
        _fail("INVALID_PARAMETER", "sft_overrides must be a dict")
    if cpo_overrides is not None and type(cpo_overrides) is not dict:
        _fail("INVALID_PARAMETER", "cpo_overrides must be a dict")
    p_in = dict(params or {})
    sft_ov_in = dict(sft_overrides or {})
    cpo_ov_in = dict(cpo_overrides or {})

    if r41_settings is not None:
        if type(r41_settings) is not dict:
            _fail("INVALID_PARAMETER", "r41_settings must be a dict")
        bad_s = sorted(set(r41_settings) - _R41_SETTINGS_KNOWN_KEYS)
        if bad_s:
            _fail("UNKNOWN_PARAMETER", "unknown keys in r41_settings", unknown=bad_s)

    refused = sorted(set(p_in) & _D2_REFUSED_PRIMARY_KEYS)
    if refused:
        _fail("UNCONSUMED_PARAMETER", "parameter belongs to separate SimPO probe, not primary D2 pair",
              parameters=refused)
    allowed_direct = (_SPEC_FIELDS_SET - {"method", "simpo_gamma", "loss_type"}) | set(_D2_ALIAS_TO_FIELD)
    bad_direct = sorted(set(p_in) - allowed_direct)
    if bad_direct:
        _fail("UNKNOWN_PARAMETER", "unknown or non-D2 parameters refused (never silently dropped)",
              unknown=bad_direct)

    def _layer_to_canon(layer, label):
        out = {}
        for k, v in layer.items():
            if k in _D2_C_ONLY_SETTING_KEYS or k == "steps":
                # Only reachable for r41_settings layer (already filtered for direct params).
                continue
            target = _D2_ALIAS_TO_FIELD.get(k, k)
            if k == "method":
                continue
            if target in out and canonical(out[target]) != canonical(v):
                _fail("AMBIGUOUS_PARAMETER",
                      f"conflicting parameter aliases in {label} for {target}",
                      field=target)
            out[target] = v
        return out

    if r41_settings is not None:
        base_canon = _layer_to_canon(r41_settings, "r41_settings")
    else:
        base_canon = {}
    explicit_canon = _layer_to_canon(p_in, "params")
    merged = {**base_canon, **explicit_canon}

    # Pull CPO-only objective parameters out of shared pair params into cpo_overrides.
    cpo_from_shared = {}
    for k in sorted(_D2_CPO_ONLY_KEYS):
        if k in merged:
            cpo_from_shared[k] = merged.pop(k)
    for k, v in cpo_from_shared.items():
        if k in cpo_ov_in and canonical(cpo_ov_in[k]) != canonical(v):
            _fail("AMBIGUOUS_PARAMETER", "conflicting CPO parameter between params and cpo_overrides",
                  field=k)
        cpo_ov_in[k] = v

    # label_smoothing is pinned to 0 for primary D2 objectives; loss_type is pinned per arm.
    if "label_smoothing" in merged:
        ls = merged["label_smoothing"]
        if type(ls) not in (int, float) or not math.isfinite(ls):
            _fail("INVALID_PARAMETER", "label_smoothing must be finite number")
        if float(ls) != 0.0:
            _fail("UNSUPPORTED_LOSS_VARIANT", "primary R41 D2 pins label_smoothing=0")
    if "loss_type" in p_in and p_in["loss_type"] is not None:
        _fail("UNSUPPORTED_LOSS_TYPE", "loss_type is pinned per method in primary D2 pair")
    if "loss_type" in merged:
        merged.pop("loss_type")

    if "allow_sample_repeat" in merged:
        ar = merged["allow_sample_repeat"]
        if type(ar) is not bool:
            _fail("INVALID_PARAMETER", "allow_sample_repeat must be bool")
        if ar is True:
            _fail("D2_SAMPLE_REPEAT_REFUSED", "R41 D2 matched arms require zero sample repeat")

    shared = {k: v for k, v in merged.items() if k not in _CPO_SHARED_EXCLUDED_FROM_SFT}
    if "device" in shared and isinstance(shared["device"], dict):
        dv = shared["device"]
        dt = dv.get("device_type")
        if not isinstance(dt, str) or not dt:
            _fail("INVALID_PARAMETER", "device dict must carry device_type")
        shared["device"] = dt if dt != "cuda" or dv.get("index") is None else f"cuda:{dv['index']}"
    return {
        "params": shared,
        "sft_overrides": sft_ov_in,
        "cpo_overrides": cpo_ov_in,
        "c_only_settings": {k: _jcopy(v) for k, v in (r41_settings or {}).items()
                            if k in _D2_C_ONLY_SETTING_KEYS},
    }


def _compile_d2_pair_specs(params, sft_overrides=None, cpo_overrides=None):
    p = dict(params or {})
    sft_params = {k: v for k, v in p.items() if k not in _CPO_SHARED_EXCLUDED_FROM_SFT}
    sft_params.update(sft_overrides or {})
    cpo_params = {**p, **(cpo_overrides or {})}
    sft_spec = compile_preference_spec("chosen_only_sft", sft_params)
    cpo_spec = compile_preference_spec("cpo", cpo_params)
    mismatched = {k: (getattr(sft_spec, k), getattr(cpo_spec, k))
                  for k in _MATCHED_FIELDS if getattr(sft_spec, k) != getattr(cpo_spec, k)}
    if mismatched:
        _fail("MATCHED_BUDGET_MISMATCH",
              "chosen_only_sft and cpo must share budget/order/seed/lr/LoRA/max_length",
              mismatches=mismatched)
    # Defense in depth: the R41 D2 engineering ceiling is enforced on the compiled
    # specs themselves, so a direct caller (run_d2_comparison) that skips
    # compile_d2_specs still cannot obtain an over-budget pair.
    for spec in (sft_spec, cpo_spec):
        draws = spec.max_steps * spec.effective_batch_size
        if spec.max_steps > D2_R41_MAX_STEPS:
            _fail("LONG_TRAINING_BUDGET_REFUSED",
                  "D2 max_steps exceeds R41 D2 budget ceiling (800-step J/C budget cannot run in D2)",
                  max_steps=spec.max_steps, limit=D2_R41_MAX_STEPS)
        if draws > D2_R41_MAX_DRAWS:
            _fail("LONG_TRAINING_BUDGET_REFUSED",
                  "D2 max_steps * effective_batch_size exceeds R41 D2 draw budget",
                  draws=draws, limit=D2_R41_MAX_DRAWS)
    return sft_spec, cpo_spec


def compile_d2_specs(params=None, *, r41_settings=None, sft_overrides=None, cpo_overrides=None,
                     max_steps_limit=D2_R41_MAX_STEPS, max_draws_limit=D2_R41_MAX_DRAWS):
    """Pure D2 spec compiler with alias mapping, conflict and long-budget guards (no I/O)."""
    if type(max_steps_limit) is not int or not (1 <= max_steps_limit <= D2_R41_MAX_STEPS):
        _fail("INVALID_PARAMETER", f"max_steps_limit must be int in 1..{D2_R41_MAX_STEPS}")
    if type(max_draws_limit) is not int or not (1 <= max_draws_limit <= D2_R41_MAX_DRAWS):
        _fail("INVALID_PARAMETER", f"max_draws_limit must be int in 1..{D2_R41_MAX_DRAWS}")

    mapped = map_d2_parameters(
        params, r41_settings=r41_settings,
        sft_overrides=sft_overrides, cpo_overrides=cpo_overrides)

    step_vals = []
    if "max_steps" in mapped["params"]:
        step_vals.append(mapped["params"]["max_steps"])
    bs_vals = []
    if "effective_batch_size" in mapped["params"]:
        bs_vals.append(mapped["params"]["effective_batch_size"])
    for ov in (mapped["sft_overrides"], mapped["cpo_overrides"]):
        if "preference_steps" in ov and "max_steps" in ov and \
                canonical(ov["preference_steps"]) != canonical(ov["max_steps"]):
            _fail("AMBIGUOUS_PARAMETER", "preference_steps and max_steps disagree in overrides")
        if "max_steps" in ov:
            step_vals.append(ov["max_steps"])
        elif "preference_steps" in ov:
            step_vals.append(ov["preference_steps"])
        if "effective_batch_size" in ov:
            bs_vals.append(ov["effective_batch_size"])

    if not step_vals:
        step_vals = [PreferenceTrainSpec.__dataclass_fields__["max_steps"].default]
    if not bs_vals:
        bs_vals = [PreferenceTrainSpec.__dataclass_fields__["effective_batch_size"].default]
    for ms in step_vals:
        if type(ms) is not int:
            _fail("INVALID_PARAMETER", "max_steps must be integer", field="max_steps")
        if ms > max_steps_limit:
            _fail("LONG_TRAINING_BUDGET_REFUSED",
                  "D2 max_steps exceeds R41 D2 budget ceiling (800-step J/C budget cannot run in D2)",
                  max_steps=ms, limit=max_steps_limit)
    for bs in bs_vals:
        if type(bs) is not int or bs < 1:
            _fail("INVALID_PARAMETER", "effective_batch_size must be positive integer",
                  field="effective_batch_size")
    draws_upper = max(step_vals) * max(bs_vals)
    if draws_upper > max_draws_limit:
        _fail("LONG_TRAINING_BUDGET_REFUSED",
              "D2 max_steps * effective_batch_size exceeds R41 D2 draw budget",
              draws=draws_upper, limit=max_draws_limit)

    # The PreferenceTrainSpec warmup default (4) is invalid for small engineering
    # step budgets. Only the derived default is clamped to the resolved budget and
    # reported in `budget`; an explicit warmup_steps is validated unchanged.
    warmup_derived = not any("warmup_steps" in layer for layer in
                             (mapped["params"], mapped["sft_overrides"], mapped["cpo_overrides"]))
    if warmup_derived:
        mapped["params"]["warmup_steps"] = min(
            PreferenceTrainSpec.__dataclass_fields__["warmup_steps"].default, max(step_vals) // 10)

    sft_spec, cpo_spec = _compile_d2_pair_specs(
        mapped["params"], mapped["sft_overrides"], mapped["cpo_overrides"])
    return {
        "sft_spec": sft_spec, "cpo_spec": cpo_spec,
        "params": mapped["params"],
        "sft_overrides": mapped["sft_overrides"],
        "cpo_overrides": mapped["cpo_overrides"],
        "c_only_settings": mapped["c_only_settings"],
        "budget": {
            "max_steps": sft_spec.max_steps, "effective_batch_size": sft_spec.effective_batch_size,
            "draws_per_arm": sft_spec.max_steps * sft_spec.effective_batch_size,
            "max_steps_limit": max_steps_limit, "max_draws_limit": max_draws_limit,
            "warmup_steps": sft_spec.warmup_steps, "warmup_steps_derived": warmup_derived,
        },
    }


def build_preference_queue_binding(preference_spec_digest, *, project_id=None,
                                   start_ref_digest=None, model_dir=None, output_dir=None):
    """Canonical job binding for a preference CUDA queue-idle probe receipt."""
    from ...workflow import df13_cuda
    return df13_cuda.queue_idle_probe_binding(
        effective_config_digest=preference_spec_digest, project_id=project_id,
        start_ref_digest=start_ref_digest, model_dir=model_dir, output_dir=output_dir)


def check_preference_cuda_admission(
        device="cpu", *, approve_gpu=False, queue_idle_probe=None, queue_idle_receipt=None,
        queue_idle_binding=None, queue_probe_max_age_seconds=60.0, queue_id=None,
        live_admission_fn=None, gpu_admission=None, dtype="float16"):
    """Fail-closed device admission gate for preference execution.

    CPU requires ``approve_gpu=False`` and returns CPU admission metadata. CUDA never
    silently downgrades to CPU: it requires explicit ``approve_gpu=True``, exactly one
    verified read-only queue-idle probe/receipt, and explicit LIVE_OBSERVED live GPU
    admission. Even when all three pass, this adapter's TRL execution and receipt
    contracts are proven CPU-FP32-only, so CUDA training raises ``CUDA_NOT_ADMITTED``
    with ``state='BLOCKED'`` and ``gpu_status='NOT_RUN'`` (never fabricated).
    """
    if type(approve_gpu) is not bool:
        _fail("INVALID_FLAG_TYPE", "approve_gpu must be bool")
    raw_device = device
    if isinstance(device, dict):
        dt = device.get("device_type")
        if not isinstance(dt, str):
            _fail("INVALID_PARAMETER", "device dict must carry device_type")
        dev = dt if dt != "cuda" or device.get("index") is None else f"cuda:{device['index']}"
    elif isinstance(device, str) and device.strip():
        dev = device.strip()
    else:
        _fail("INVALID_PARAMETER", "device must be non-empty string or device dict")
    dev_type = dev.split(":", 1)[0]

    if dev_type == "cpu":
        if approve_gpu:
            _fail("GPU_APPROVAL_ON_CPU_ROUTE_REFUSED",
                  "approve_gpu=True is a GPU execution approval flag and cannot be accepted on CPU route",
                  device=dev)
        return {
            "device": "cpu", "device_type": "cpu", "admission_verified": False,
            "queue_idle_verified": False, "execution": "CPU_FP32",
            "gpu_status": "NOT_RUN", "training_authorized": False, "state": "ADMITTED_CPU",
        }
    if dev_type != "cuda":
        _fail("INVALID_PARAMETER", f"unsupported preference device {dev!r}", device=dev)

    if approve_gpu is not True:
        _fail("EXPLICIT_GPU_APPROVAL_REQUIRED",
              "CUDA preference request lacks explicit approve_gpu=True; never silently run on CPU",
              device=dev, state="BLOCKED", gpu_status="NOT_RUN")

    if queue_idle_probe is not None and queue_idle_receipt is not None:
        _fail("AMBIGUOUS_QUEUE_IDLE_EVIDENCE",
              "pass either queue_idle_probe or queue_idle_receipt, not both", state="BLOCKED")
    if queue_idle_probe is None and queue_idle_receipt is None:
        _fail("QUEUE_IDLE_PROBE_REQUIRED",
              "CUDA preference requires explicit read-only queue_idle_probe or verified queue_idle_receipt",
              device=dev, state="BLOCKED")

    from ...workflow import df13_cuda
    max_age = (df13_cuda.DEFAULT_QUEUE_PROBE_MAX_AGE_SECONDS
               if queue_probe_max_age_seconds is None else queue_probe_max_age_seconds)
    try:
        if queue_idle_probe is not None:
            if not callable(queue_idle_probe):
                _fail("QUEUE_IDLE_PROBE_REQUIRED", "queue_idle_probe must be a callable")
            receipt = df13_cuda.run_queue_idle_probe_once(
                queue_idle_probe, binding=queue_idle_binding or {}, queue_id=queue_id)
            df13_cuda.verify_queue_idle_receipt(
                receipt,
                expected_binding=(queue_idle_binding if queue_idle_binding is not None else receipt["binding"]),
                max_age_seconds=max_age, require_idle=True)
        else:
            df13_cuda.verify_queue_idle_receipt(
                queue_idle_receipt, expected_binding=queue_idle_binding,
                max_age_seconds=max_age, require_idle=True)
            receipt = queue_idle_receipt
    except PreferenceTrainError:
        raise
    except Exception as exc:
        msg = str(exc)
        head = msg.split(":", 1)[0].strip() if ":" in msg else ""
        known = {
            "GPU_QUEUE_NOT_IDLE", "QUEUE_PROBE_BINDING_MISMATCH", "QUEUE_PROBE_STALE",
            "QUEUE_PROBE_RECEIPT_INVALID", "QUEUE_PROBE_TTL_INVALID",
        }
        code = head if head in known else "QUEUE_IDLE_EVIDENCE_INVALID"
        _fail(code, msg or code, state="BLOCKED", gpu_status="NOT_RUN")

    adm = gpu_admission
    if adm is None and live_admission_fn is not None:
        if not callable(live_admission_fn):
            _fail("LIVE_GPU_ADMISSION_REQUIRED", "live_admission_fn must be callable", state="BLOCKED")
        try:
            adm = live_admission_fn(dtype)
        except Exception as exc:
            _fail("LIVE_GPU_ADMISSION_REQUIRED", f"live GPU admission probe refused: {exc}",
                  state="BLOCKED", gpu_status="NOT_RUN")
    if not isinstance(adm, dict) or adm.get("source") != "LIVE_OBSERVED" or \
            adm.get("run_confirmation_allowed") is not True:
        _fail("LIVE_GPU_ADMISSION_REQUIRED",
              "CUDA preference requires explicit LIVE_OBSERVED admission with run_confirmation_allowed=True",
              state="BLOCKED", gpu_status="NOT_RUN")

    # Admission evidence verified, but CUDA TRL training is not implemented/proven here.
    _fail("CUDA_NOT_ADMITTED",
          "GPU approval, queue-idle and live admission verified, but preference_trl CUDA execution "
          "is not implemented or proven (CPU FP32 receipt/loss contract only); keeping BLOCKED",
          device=dev, state="BLOCKED", admission_verified=True, queue_idle_verified=True,
          queue_idle_receipt_digest=receipt.get("receipt_digest"), gpu_status="NOT_RUN",
          backend_spec_code="CUDA_NOT_ADMITTED")



# ---------------------------------------------------------------------------
# Package / runtime status (torch-free probe)
# ---------------------------------------------------------------------------


def _pkg_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def preference_method_statuses():
    trl_ver = _pkg_version("trl")
    trl_spec = importlib.util.find_spec("trl")
    top_export = {}
    if trl_spec is not None and trl_spec.origin:
        init_text = Path(trl_spec.origin).read_text(encoding="utf-8", errors="replace")
        top_export = {
            "SFTTrainer": "SFTTrainer" in init_text,
            "DPOTrainer": "DPOTrainer" in init_text,
            "CPOTrainer": "CPOTrainer" in init_text,
        }
    exp_cpo_ok = importlib.util.find_spec("trl.experimental.cpo") is not None
    base = {
        "listed_separately": False, "gpu_status": "NOT_RUN", "runnable": False,
        "training_authorized": False, "quality_status": "NOT_EVALUATED", "trl_version": trl_ver,
    }
    return {
        "schema": "xmodel-ext-preference-method-status-v1",
        "trl_version": trl_ver,
        "primary_d2_pair": list(PRIMARY_D2_METHODS),
        "methods": {
            "chosen_only_sft": {
                **base, "method": "chosen_only_sft", "implementation": "trl.SFTTrainer",
                "in_primary_d2_pair": True, "top_level_trl_export": bool(top_export.get("SFTTrainer")),
                "backend_available": bool(top_export.get("SFTTrainer")),
                "reference_policy": "NONE_CHOSEN_ONLY_SFT", "loss_type": "nll",
                "cpu_execution_supported": True,
            },
            "cpo": {
                **base, "method": "cpo", "implementation": "trl.experimental.cpo.CPOTrainer",
                "in_primary_d2_pair": True, "top_level_trl_export": bool(top_export.get("CPOTrainer")),
                "backend_available": bool(exp_cpo_ok),
                "reference_policy": "NONE_REFERENCE_FREE", "loss_type": "sigmoid",
                "api_stability": "EXPERIMENTAL_NAMESPACE_UNSTABLE_API",
                "cpu_execution_supported": True,
            },
            "simpo": {
                **base, "method": "simpo",
                "implementation": "trl.experimental.cpo.CPOTrainer(loss_type='simpo', cpo_alpha=0.0)",
                "listed_separately": True, "in_primary_d2_pair": False,
                "top_level_trl_export": False, "backend_available": bool(exp_cpo_ok),
                "reference_policy": "NONE_REFERENCE_FREE", "loss_type": "simpo",
                "api_stability": "EXPERIMENTAL_NAMESPACE_UNSTABLE_API",
                "r41_trigger_condition": "CPO_GAIN_OR_LENGTH_BIAS_ON_DEV_E1",
                "r41_trigger_met": False, "cpu_execution_supported": True,
            },
            "dpo": {
                **base, "method": "dpo", "implementation": "trl.DPOTrainer",
                "listed_separately": True, "in_primary_d2_pair": False,
                "top_level_trl_export": bool(top_export.get("DPOTrainer")),
                "backend_available": bool(top_export.get("DPOTrainer")),
                "reference_policy": "FROZEN_PLAIN_REFERENCE_MODEL_REQUIRED", "loss_type": "sigmoid",
                "reference_policy_note": "TRL 1.18 DPOTrainer rejects PeftModel ref_model; explicit frozen plain model used",
                "warm_start_adapter_support": "REQUIRES_EXPLICIT_MERGED_REF_MODEL",
                "cpu_execution_supported": True,
            },
        },
    }


# ---------------------------------------------------------------------------
# Tokenization, pre-flight anti-truncation and mask verification
# ---------------------------------------------------------------------------


def _expected_side_ids(tokenizer, prompt, completion, max_length, *, label):
    eos_token = tokenizer.eos_token
    eos_id = tokenizer.eos_token_id
    if not isinstance(eos_token, str) or not eos_token or type(eos_id) is not int:
        _fail("EOS_REQUIRED", "tokenizer must provide eos_token and integer eos_token_id")
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(completion, str) or not completion.strip():
        _fail("EMPTY_TRAINING_TEXT", f"{label}: prompt/completion must be non-empty strings")
    if eos_token in prompt or eos_token in completion:
        _fail("EMBEDDED_EOS", f"{label}: embedded EOS in prompt or completion")
    p_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    full_ids = list(tokenizer(prompt + completion + eos_token, add_special_tokens=False)["input_ids"])
    if not p_ids:
        _fail("PROMPT_TOKENIZE_EMPTY", f"{label}: prompt tokenized to empty ids")
    if full_ids[:len(p_ids)] != p_ids:
        _fail("PROMPT_PREFIX_MISMATCH", f"{label}: prompt tokens not exact prefix of prompt+completion (boundary merge)")
    sup = full_ids[len(p_ids):]
    if len(sup) < 2 or sup[-1] != eos_id:
        _fail("EOS_BOUNDARY_INVALID", f"{label}: completion+EOS missing or empty")
    if eos_id in sup[:-1]:
        _fail("EARLY_EOS_IN_TARGET", f"{label}: early EOS inside completion")
    # Critical anti-truncation guard: TRL CPO silently slices overlength answers and can cut EOS.
    if len(full_ids) > max_length:
        _fail("SEQUENCE_EXCEEDS_MAX_LENGTH",
              f"{label}: untruncated sequence length {len(full_ids)} exceeds max_length {max_length}; "
              "refusing silent truncation / EOS loss",
              total_tokens=len(full_ids), max_length=max_length)
    return p_ids, sup


def _leading_mask_prefix_ok(labels):
    n_mask = 0
    for v in labels:
        if v == -100:
            n_mask += 1
        else:
            break
    if n_mask >= len(labels):
        return 0, False
    if any(v == -100 for v in labels[n_mask:]):
        return n_mask, False
    return n_mask, n_mask >= 1


def _verify_trainer_dataset_masks(trainer, method, ordered_pair_ids, expected_by_pid, max_length, eos_id):
    ds = trainer.train_dataset
    if len(ds) != len(ordered_pair_ids):
        _fail("DATASET_ROW_COUNT_MISMATCH",
              f"trainer dataset has {len(ds)} rows, expected {len(ordered_pair_ids)} (rows dropped/filtered)")
    for i in range(len(ds)):
        row = ds[i]
        pid = row.get("pair_id")
        if pid != ordered_pair_ids[i]:
            _fail("DATASET_ORDER_SHUFFLED", f"dataset row {i} pair_id differs from requested order")
        exp = expected_by_pid[pid]
        if method == "chosen_only_sft":
            labs = list(row["labels"])
            ids = list(row["input_ids"])
            n_mask, ok = _leading_mask_prefix_ok(labs)
            if len(ids) != len(labs) or len(labs) > max_length or not ok or labs[n_mask:] != exp["chosen_sup"] or ids[n_mask:] != exp["chosen_sup"]:
                _fail("MASK_MISMATCH", "SFT dataset labels/prompt mask/supervised ids mismatch", pair_id=pid)
            if labs[-1] != eos_id:
                _fail("MASK_EOS_MISMATCH", "SFT last supervised label is not EOS", pair_id=pid)
        elif method in ("cpo", "simpo"):
            for side, sup_key in (("chosen", "chosen_sup"), ("rejected", "rejected_sup")):
                labs = list(row[f"{side}_labels"])
                ids = list(row[f"{side}_input_ids"])
                n_mask, ok = _leading_mask_prefix_ok(labs)
                if len(ids) != len(labs) or len(labs) > max_length or not ok or labs[n_mask:] != exp[sup_key] or ids[n_mask:] != exp[sup_key]:
                    _fail("MASK_MISMATCH", f"{side} dataset labels/mask mismatch", pair_id=pid)
                if labs[-1] != eos_id:
                    _fail("MASK_EOS_MISMATCH", f"{side} last supervised label is not EOS (possible silent truncation)", pair_id=pid)
        else:  # dpo: tokenized columns prompt_ids/chosen_ids/rejected_ids (verified at batch level too)
            c_ids = list(row["chosen_ids"])
            r_ids = list(row["rejected_ids"])
            p_ids = list(row["prompt_ids"])
            if c_ids != exp["chosen_sup"] or r_ids != exp["rejected_sup"] or not p_ids or len(p_ids) >= max_length:
                _fail("MASK_MISMATCH", "DPO tokenized dataset ids mismatch", pair_id=pid)
    return {"checked_rows": len(ordered_pair_ids), "dataset_rows_matched": True}


def _check_label_tensor_row(labs, ids, att_row, exp_sup, eos_id, label, pid):
    if att_row is not None:
        n_valid = sum(1 for a in att_row if a == 1)
        if att_row[:n_valid] != [1] * n_valid or att_row[n_valid:] != [0] * (len(att_row) - n_valid):
            _fail("ATTENTION_MASK_MISMATCH", f"{label} attention_mask is not contiguous non-pad prefix", pair_id=pid)
    else:
        last_nm = max((i for i, v in enumerate(labs) if v != -100), default=-1)
        n_valid = last_nm + 1
    if any(v != -100 for v in labs[n_valid:]) or len(ids) != len(labs):
        _fail("MASK_MISMATCH", f"{label} labels supervised on padded positions", pair_id=pid)
    labs_v = labs[:n_valid]
    ids_v = ids[:n_valid]
    n_mask, ok = _leading_mask_prefix_ok(labs_v)
    if not ok or labs_v[n_mask:] != exp_sup or ids_v[n_mask:] != exp_sup:
        _fail("MASK_MISMATCH", f"{label} batch labels/input_ids supervision mismatch", pair_id=pid)
    if labs_v[-1] != eos_id:
        _fail("MASK_EOS_MISMATCH", f"{label} batch last supervised token not EOS", pair_id=pid)


def _inspect_collated_batch(batch, method, expected_by_pid, eos_id, pair_ids, *, record_tokens=False):
    if not isinstance(pair_ids, list) or not pair_ids or any(not isinstance(x, str) for x in pair_ids):
        _fail("PAIR_IDS_MISSING_IN_BATCH", "collated batch lost string pair_id list")
    if len(set(pair_ids)) != len(pair_ids):
        _fail("DUPLICATE_PAIR_IN_MICROBATCH", "same pair appeared twice within one micro-batch")

    chosen_tokens = 0
    rejected_tokens = 0
    sup_seqs = []

    if method == "chosen_only_sft":
        ids_t = batch["input_ids"]
        lab_t = batch["labels"]
        att_t = batch.get("attention_mask")
        for i, pid in enumerate(pair_ids):
            labs = lab_t[i].tolist()
            ids = ids_t[i].tolist()
            att = att_t[i].tolist() if att_t is not None else None
            exp = expected_by_pid[pid]
            _check_label_tensor_row(labs, ids, att, exp["chosen_sup"], eos_id, "sft", pid)
            chosen_tokens += sum(1 for v in labs[1:] if v != -100)
            if record_tokens:
                sup_seqs.append(list(exp["chosen_sup"]))
    elif method in ("cpo", "simpo"):
        c_lab_t, r_lab_t = batch["chosen_labels"], batch["rejected_labels"]
        c_ids_t, r_ids_t = batch["chosen_input_ids"], batch["rejected_input_ids"]
        c_att = batch.get("chosen_attention_mask")
        r_att = batch.get("rejected_attention_mask")
        for i, pid in enumerate(pair_ids):
            exp = expected_by_pid[pid]
            cl = c_lab_t[i].tolist()
            rl = r_lab_t[i].tolist()
            ci = c_ids_t[i].tolist()
            ri = r_ids_t[i].tolist()
            _check_label_tensor_row(cl, ci, c_att[i].tolist() if c_att is not None else None, exp["chosen_sup"], eos_id, "chosen", pid)
            _check_label_tensor_row(rl, ri, r_att[i].tolist() if r_att is not None else None, exp["rejected_sup"], eos_id, "rejected", pid)
            chosen_tokens += sum(1 for v in cl[1:] if v != -100)
            rejected_tokens += sum(1 for v in rl[1:] if v != -100)
            if record_tokens:
                sup_seqs.append(list(exp["chosen_sup"]))
    else:  # dpo: TRL 1.18 DPODataCollator produces input_ids, attention_mask, completion_mask with [chosen | rejected]
        ids_t = batch["input_ids"]
        cm_t = batch["completion_mask"]
        att_t = batch["attention_mask"]
        n_rows = int(ids_t.shape[0])
        if n_rows != 2 * len(pair_ids):
            _fail("DPO_BATCH_SHAPE_MISMATCH", "DPO collated batch rows != 2 * micro_batch")
        bsz = len(pair_ids)
        for i, pid in enumerate(pair_ids):
            exp = expected_by_pid[pid]
            row_c = i
            row_r = i + bsz
            for r_idx, sup_key, tag in ((row_c, "chosen_sup", "dpo_chosen"), (row_r, "rejected_sup", "dpo_rejected")):
                ids_r = ids_t[r_idx].tolist()
                cm = cm_t[r_idx].tolist()
                att = att_t[r_idx].tolist()
                if any(v not in (0, 1) for v in cm):
                    _fail("MASK_MISMATCH", "completion_mask contains non-binary values", pair_id=pid)
                pos = [k for k, v in enumerate(cm) if v == 1]
                if not pos or pos != list(range(pos[0], pos[0] + len(pos))):
                    _fail("MASK_MISMATCH", "completion_mask positions are not one contiguous block", pair_id=pid)
                sup_ids = [ids_r[k] for k in pos]
                if sup_ids != exp[sup_key] or sup_ids[-1] != eos_id:
                    _fail("MASK_MISMATCH", "DPO completion_mask supervised ids differ from expected or EOS missing", pair_id=pid)
                if any(att[k] != 1 for k in pos):
                    _fail("ATTENTION_MASK_MISMATCH", "DPO completion tokens sit on padding", pair_id=pid)
                if any(cm[k] != 0 for k in range(len(cm)) if att[k] == 0):
                    _fail("MASK_MISMATCH", "DPO padded positions have completion_mask=1", pair_id=pid)
                # Prompt prefix before completion block must be shared between chosen and rejected rows.
            ids_c = ids_t[row_c].tolist()
            ids_r = ids_t[row_r].tolist()
            cm_c = cm_t[row_c].tolist()
            cm_r = cm_t[row_r].tolist()
            s_c = cm_c.index(1)
            s_r = cm_r.index(1)
            if s_c != s_r or ids_c[:s_c] != ids_r[:s_r]:
                _fail("PROMPT_PAIR_CONTEXT_MISMATCH", "DPO chosen and rejected prompt context tokens differ", pair_id=pid)
            chosen_tokens += sum(int(v) for v in cm_c[1:])
            rejected_tokens += sum(int(v) for v in cm_r[1:])
            if record_tokens:
                sup_seqs.append(list(exp["chosen_sup"]))

    return {
        "chosen_tokens": chosen_tokens, "rejected_tokens": rejected_tokens,
        "chosen_sup_seqs": sup_seqs,
    }


class _PairCollator:
    def __init__(self, inner):
        self._inner = inner

    def __call__(self, features):
        pids = [f.get("pair_id") for f in features]
        clean = [{k: v for k, v in f.items() if k != "pair_id"} for f in features]
        batch = self._inner(clean)
        batch["pair_id"] = list(pids)
        return batch


# ---------------------------------------------------------------------------
# Loss-direction analysis (autograd partial derivatives + formula checks)
# ---------------------------------------------------------------------------


def _logp_and_nll_rows(model, ids, labels, att):
    import torch
    from torch.nn import functional as F

    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits.float()
    sl = logits[:, :-1, :]
    slab = labels[:, 1:]
    m = slab.ne(-100)
    lp_tok = F.log_softmax(sl, dim=-1).gather(-1, slab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    masked_lp = lp_tok * m
    sum_lp = masked_lp.sum(dim=1)
    cnt = m.sum(dim=1)
    nll_per_row = -sum_lp / cnt.clamp(min=1)
    return sum_lp, nll_per_row, masked_lp, m, cnt


def _pair_tensors_from_batch(batch):
    import torch

    if "chosen_labels" in batch:
        return (
            (batch["chosen_input_ids"], batch["chosen_labels"], batch.get("chosen_attention_mask")),
            (batch["rejected_input_ids"], batch["rejected_labels"], batch.get("rejected_attention_mask")),
        )
    if "completion_mask" in batch:
        ids = batch["input_ids"]
        att = batch["attention_mask"]
        cm = batch["completion_mask"]
        labels = ids.masked_fill(cm == 0, -100)
        bsz = ids.shape[0] // 2
        return ((ids[:bsz], labels[:bsz], att[:bsz]), (ids[bsz:], labels[bsz:], att[bsz:]))
    if "labels" in batch:
        return ((batch["input_ids"], batch["labels"], batch.get("attention_mask")), None)
    _fail("BATCH_FORMAT_UNKNOWN", "batch lacks recognized label keys")


def analyze_loss_direction(model, batch, spec, *, reference_model=None):
    """Verify objective gradient direction via autograd on real model log-probs.

    Differentiates w.r.t. per-pair sequence log-probs (``logp_c``, ``logp_r``):
    for a correctly oriented objective gradient descent must increase chosen
    log-prob and (for pair objectives) decrease rejected log-prob, i.e.
    ``dL/d(logp_c) < 0`` and ``dL/d(logp_r) > 0`` for every pair.
    """
    import torch
    from torch.nn import functional as F

    if not isinstance(spec, PreferenceTrainSpec):
        _fail("SPEC_REQUIRED", "analyze_loss_direction requires PreferenceTrainSpec")
    was_training = model.training
    model.eval()
    try:
        with torch.enable_grad():
            (c_ids, c_lab, c_att), r_tuple = _pair_tensors_from_batch(batch)
            lc_s, _, masked_lp_c, m_c, cnt_c = _logp_and_nll_rows(model, c_ids, c_lab, c_att)
            tw_nll_c = -lc_s.sum() / cnt_c.sum().clamp(min=1)
            n_rows = int(lc_s.shape[0])
            beta = float(spec.beta) if spec.beta is not None else 1.0

            if spec.method == "chosen_only_sft":
                loss = tw_nll_c
                (gc,) = torch.autograd.grad(loss, (lc_s,))
                gr_list = []
                swap_err = 0.0
                formula = "token-weighted mean NLL on chosen supervised tokens (labels -100 on prompt)"
                ref_kind = "NONE_CHOSEN_ONLY_SFT"
            else:
                lr_s, _, _, _, cnt_r = _logp_and_nll_rows(model, r_tuple[0], r_tuple[1], r_tuple[2])
                if spec.method == "cpo":
                    delta = beta * (lc_s - lr_s)
                    pair_loss = (-F.logsigmoid(delta)).mean()
                    loss = pair_loss + (spec.cpo_alpha or 0.0) * tw_nll_c
                    # Pure logistic part satisfies L(-d) - L(d) = beta*d exactly.
                    pure_a = -F.logsigmoid(beta * (lc_s - lr_s))
                    pure_swap = -F.logsigmoid(-beta * (lc_s - lr_s))
                    swap_err = float((pure_swap - pure_a - beta * (lc_s - lr_s)).abs().max().item())
                    formula = "mean(-log sigmoid(beta*(sum_logp_c - sum_logp_r))) + cpo_alpha * token_mean_NLL(chosen); no ref model"
                    ref_kind = "NONE_REFERENCE_FREE"
                elif spec.method == "simpo":
                    avg_c = lc_s / cnt_c.clamp(min=1)
                    avg_r = lr_s / cnt_r.clamp(min=1)
                    loss = (-F.logsigmoid(beta * (avg_c - avg_r) - spec.simpo_gamma)).mean()
                    pure_a = -F.logsigmoid(beta * (avg_c - avg_r))
                    pure_swap = -F.logsigmoid(-beta * (avg_c - avg_r))
                    swap_err = float((pure_swap - pure_a - beta * (avg_c - avg_r)).abs().max().item())
                    formula = "mean(-log sigmoid(beta*(mean_logp_c - mean_logp_r) - simpo_gamma)); cpo_alpha=0; no ref model"
                    ref_kind = "NONE_REFERENCE_FREE"
                else:  # dpo
                    if reference_model is not None:
                        with torch.no_grad():
                            rlc, _, _, _, _ = _logp_and_nll_rows(reference_model, c_ids, c_lab, c_att)
                            rlr, _, _, _, _ = _logp_and_nll_rows(reference_model, r_tuple[0], r_tuple[1], r_tuple[2])
                    else:
                        rlc, rlr = lc_s.detach(), lr_s.detach()
                    margin = (lc_s - rlc) - (lr_s - rlr)
                    loss = (-F.logsigmoid(beta * margin)).mean()
                    swap_err = 0.0
                    formula = "mean(-log sigmoid(beta*((logp_c-ref_c)-(logp_r-ref_r)))); TRL DPOTrainer native"
                    ref_kind = "FROZEN_EXTERNAL_MODEL" if reference_model is not None else "DETACHED_INITIAL_POLICY"

                gc, gr = torch.autograd.grad(loss, (lc_s, lr_s))
                gr_list = [float(x) for x in gr.detach().cpu().tolist()]

            gc_list = [float(x) for x in gc.detach().cpu().tolist()]
            dir_ok = all(g < 0.0 for g in gc_list) and (not gr_list or all(g > 0.0 for g in gr_list))
            return {
                "loss": float(loss.detach().item()),
                "dloss_d_logp_chosen": gc_list,
                "dloss_d_logp_rejected": gr_list,
                "dloss_d_logp_chosen_sign": "negative (descent increases chosen logp)",
                "dloss_d_logp_rejected_sign": ("positive (descent decreases rejected logp)" if gr_list else "not_applicable"),
                "direction_ok": bool(dir_ok),
                "autograd_direction_verified": True,
                "swap_identity_max_abs_err": swap_err,
                "objective_formula": formula,
                "reference_policy": ref_kind,
                "cpo_alpha": float(spec.cpo_alpha or 0.0),
                "pair_count": n_rows,
            }
    finally:
        model.train(was_training)


def _manual_loss_from_batch(model, batch, spec, ref_model):
    import torch
    from torch.nn import functional as F

    with torch.no_grad():
        (c_ids, c_lab, c_att), r_tuple = _pair_tensors_from_batch(batch)
        lc_s, _, masked_lp_c, m_c, cnt_c = _logp_and_nll_rows(model, c_ids, c_lab, c_att)
        tw_nll_c = -lc_s.sum() / cnt_c.sum().clamp(min=1)
        if spec.method == "chosen_only_sft":
            return tw_nll_c
        lr_s, _, _, _, cnt_r = _logp_and_nll_rows(model, r_tuple[0], r_tuple[1], r_tuple[2])
        beta = float(spec.beta)
        if spec.method == "cpo":
            pair = (-F.logsigmoid(beta * (lc_s - lr_s))).mean()
            return pair + (spec.cpo_alpha or 0.0) * tw_nll_c
        if spec.method == "simpo":
            return (-F.logsigmoid(beta * (lc_s / cnt_c.clamp(min=1) - lr_s / cnt_r.clamp(min=1)) - spec.simpo_gamma)).mean()
        with torch.no_grad():
            rlc, _, _, _, _ = _logp_and_nll_rows(ref_model, c_ids, c_lab, c_att)
            rlr, _, _, _, _ = _logp_and_nll_rows(ref_model, r_tuple[0], r_tuple[1], r_tuple[2])
        return (-F.logsigmoid(beta * ((lc_s - rlc) - (lr_s - rlr)))).mean()


def _probe_metrics(model, ref_model, probe_tensors, spec):
    import torch
    from torch.nn import functional as F

    was_training = model.training
    model.eval()
    if ref_model is not None:
        ref_model.eval()
    try:
        lp_c_list, lp_r_list, avg_c_list, avg_r_list = [], [], [], []
        tot_lp_c, tot_cnt_c = 0.0, 0.0
        nll_rows_c = []
        rlp_c_list, rlp_r_list = [], []
        with torch.no_grad():
            for t in probe_tensors:
                ids_c = t["ids_c"].unsqueeze(0)
                lab_c = t["labels_c"].unsqueeze(0)
                att_c = t["att_c"].unsqueeze(0)
                lc, _, mlp_c, mc, cc = _logp_and_nll_rows(model, ids_c, lab_c, att_c)
                ids_r = t["ids_r"].unsqueeze(0)
                lab_r = t["labels_r"].unsqueeze(0)
                att_r = t["att_r"].unsqueeze(0)
                lr, _, _, mr, cr = _logp_and_nll_rows(model, ids_r, lab_r, att_r)
                lc_f = float(lc[0].item())
                lr_f = float(lr[0].item())
                cc_f = float(cc[0].item())
                cr_f = float(cr[0].item())
                lp_c_list.append(lc_f)
                lp_r_list.append(lr_f)
                avg_c_list.append(lc_f / cc_f)
                avg_r_list.append(lr_f / cr_f)
                tot_lp_c += lc_f
                tot_cnt_c += cc_f
                nll_rows_c.append(float((-mlp_c.sum() / mc.sum().clamp(min=1)).item()))
                if ref_model is not None:
                    rlc, _, _, _, _ = _logp_and_nll_rows(ref_model, ids_c, lab_c, att_c)
                    rlr, _, _, _, _ = _logp_and_nll_rows(ref_model, ids_r, lab_r, att_r)
                    rlp_c_list.append(float(rlc[0].item()))
                    rlp_r_list.append(float(rlr[0].item()))

        n = len(probe_tensors)
        mean_sum_diff = sum(a - b for a, b in zip(lp_c_list, lp_r_list)) / n
        mean_avg_diff = sum(a - b for a, b in zip(avg_c_list, avg_r_list)) / n
        tw_nll = -tot_lp_c / tot_cnt_c
        mean_nll = sum(nll_rows_c) / n

        beta = float(spec.beta) if spec.beta is not None else 1.0
        if spec.method == "cpo":
            losses = [(math.log1p(math.exp(-beta * (a - b))) if beta * (a - b) >= -50 else -beta * (a - b))
                      for a, b in zip(lp_c_list, lp_r_list)]
            pair_loss = sum(losses) / n
            pref_loss = pair_loss + (spec.cpo_alpha or 0.0) * tw_nll
            score_margin = mean_sum_diff
            average_log_prob = False
        elif spec.method == "simpo":
            losses = []
            for a, b in zip(avg_c_list, avg_r_list):
                x = beta * (a - b) - spec.simpo_gamma
                # stable -log sigmoid(x) = softplus(-x)
                losses.append(math.log1p(math.exp(-x)) if x >= -50 else -x)
            pref_loss = sum(losses) / n
            pair_loss = pref_loss
            score_margin = mean_avg_diff
            average_log_prob = True
        elif spec.method == "dpo":
            margins = [(a - ra) - (b - rb) for a, b, ra, rb in zip(lp_c_list, lp_r_list, rlp_c_list, rlp_r_list)]
            losses = [math.log1p(math.exp(-beta * m)) for m in margins]
            pref_loss = sum(losses) / n
            pair_loss = pref_loss
            score_margin = sum(margins) / n
            average_log_prob = False
        else:
            pref_loss = tw_nll
            pair_loss = None
            score_margin = mean_sum_diff
            average_log_prob = None

        return {
            "chosen_nll": tw_nll,
            "mean_sentence_chosen_nll": mean_nll,
            "mean_chosen_sum_logp": sum(lp_c_list) / n,
            "mean_rejected_sum_logp": sum(lp_r_list) / n,
            "score_margin": score_margin,
            "preference_loss": pref_loss,
            "pair_term_loss": pair_loss,
            "probe_pairs": n,
            "rejected_probe_available": all(t.get("has_rejected", True) for t in probe_tensors),
            "average_log_prob": average_log_prob,
        }
    finally:
        model.train(was_training)


def _batch_from_probe_tensors(probe_tensors, torch):
    def stack_side(ids_key, lab_key, att_key):
        max_l = max(int(t[ids_key].shape[0]) for t in probe_tensors)
        pad_id = int(probe_tensors[0]["pad_id"])
        ids, labs, atts = [], [], []
        for t in probe_tensors:
            L = int(t[ids_key].shape[0])
            pad_n = max_l - L
            ids.append(torch.cat([t[ids_key], torch.full((pad_n,), pad_id, dtype=torch.long)]))
            labs.append(torch.cat([t[lab_key], torch.full((pad_n,), -100, dtype=torch.long)]))
            atts.append(torch.cat([t[att_key], torch.zeros((pad_n,), dtype=torch.long)]))
        return torch.stack(ids), torch.stack(labs), torch.stack(atts)

    ci, cl, ca = stack_side("ids_c", "labels_c", "att_c")
    ri, rl, ra = stack_side("ids_r", "labels_r", "att_r")
    return {
        "chosen_input_ids": ci, "chosen_labels": cl, "chosen_attention_mask": ca,
        "rejected_input_ids": ri, "rejected_labels": rl, "rejected_attention_mask": ra,
    }


# ---------------------------------------------------------------------------
# Receipt, result and D2 comparison value objects
# ---------------------------------------------------------------------------


_RECEIPT_FIELDS = (
    "schema", "state", "method", "project_id", "view_digest", "sequence_kd_projection_digest",
    "source_preference_view_digest", "spec_digest", "route", "trl_backend", "trl_module_path",
    "base_digest", "base_identity_kind", "tokenizer_digest", "start_mode", "start_weights_digest",
    "start_ref_digest", "parent_step", "global_step", "local_step", "initial_step",
    "max_steps", "effective_batch_size", "per_device_train_batch_size", "gradient_accumulation_steps",
    "actual_updates", "seed", "allow_sample_repeat", "zero_sample_repeat",
    "consumed_pair_ids", "consumed_pair_ids_digest", "sample_order_digest",
    "chosen_token_ids_digest", "supervised_token_ids_digest",
    "chosen_tokens", "rejected_tokens", "actual_tokens", "rejected_branch_present", "token_measure",
    "unique_pairs_drawn", "repeated_draws",
    "loss_history", "learning_rates", "all_losses_finite", "all_gradients_finite",
    "beta", "cpo_alpha", "simpo_gamma", "label_smoothing", "loss_type", "average_log_prob",
    "reference_policy", "reference_policy_digest", "reference_policy_frozen",
    "mask_verification", "loss_direction", "consumption", "reload",
    "base_unchanged", "frozen_digest", "adapter_moved", "pre_update_adapter_matches_start",
    "optimizer_reset", "optimizer", "trainable_parameters", "trainable_layout_digest", "adapter_tensor_count",
    "rank", "alpha", "target_modules", "lora_dropout", "max_length", "max_grad_norm", "warmup_steps",
    "lr_scheduler_type", "learning_rate", "lora_alpha",
    "artifact_digest", "adapter_digest", "adapter_path", "adapter",
    "admission_mode", "verified_admission", "evidence_scope", "execution_device", "dtype",
    "precision_evidence", "gpu_status", "model_quality_status", "package_versions", "wall_seconds",
    "non_consumed_native_defaults",
    "runnable", "training_authorized", "candidate_only", "holdout_read", "independent_eval_read", "adoption",
)


@dataclass(frozen=True, slots=True)
class PreferenceTrainReceipt:
    state: str
    method: str
    project_id: str | None
    view_digest: str
    sequence_kd_projection_digest: str | None
    source_preference_view_digest: str | None
    spec_digest: str
    route: str
    trl_backend: str
    trl_module_path: str
    base_digest: str
    base_identity_kind: str
    tokenizer_digest: str
    start_mode: str
    start_weights_digest: str | None
    start_ref_digest: str | None
    parent_step: int
    global_step: int
    local_step: int
    initial_step: int
    max_steps: int
    effective_batch_size: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    actual_updates: int
    seed: int
    allow_sample_repeat: bool
    zero_sample_repeat: bool
    consumed_pair_ids: tuple
    consumed_pair_ids_digest: str
    sample_order_digest: str
    chosen_token_ids_digest: str
    supervised_token_ids_digest: str
    chosen_tokens: int
    rejected_tokens: int
    actual_tokens: int
    rejected_branch_present: bool
    token_measure: str
    unique_pairs_drawn: int
    repeated_draws: int
    loss_history: tuple
    learning_rates: tuple
    all_losses_finite: bool
    all_gradients_finite: bool
    beta: float | None
    cpo_alpha: float | None
    simpo_gamma: float | None
    label_smoothing: float
    loss_type: str
    average_log_prob: bool | None
    reference_policy: str
    reference_policy_digest: str | None
    reference_policy_frozen: bool | None
    mask_verification: dict
    loss_direction: dict
    consumption: dict
    reload: dict
    base_unchanged: bool
    frozen_digest: str
    adapter_moved: bool
    pre_update_adapter_matches_start: bool | None
    optimizer_reset: bool
    optimizer: str
    trainable_parameters: int
    trainable_layout_digest: str
    adapter_tensor_count: int
    rank: int
    alpha: int
    target_modules: tuple
    lora_dropout: float
    max_length: int
    max_grad_norm: float
    warmup_steps: int
    lr_scheduler_type: str
    learning_rate: float
    lora_alpha: int
    artifact_digest: str
    adapter_digest: str
    adapter_path: str
    adapter: dict
    admission_mode: str
    verified_admission: bool
    evidence_scope: str
    execution_device: str
    dtype: str
    precision_evidence: str
    gpu_status: str
    model_quality_status: str
    package_versions: dict
    wall_seconds: float
    non_consumed_native_defaults: dict
    runnable: bool = False
    training_authorized: bool = False
    candidate_only: bool = True
    holdout_read: bool = False
    independent_eval_read: bool = False
    adoption: str = "NOT_DETERMINED"
    schema: str = PREFERENCE_RECEIPT_SCHEMA

    def __post_init__(self):
        if self.schema != PREFERENCE_RECEIPT_SCHEMA or self.state not in ("COMPLETE",):
            _fail("RECEIPT_INVALID", "receipt schema/state invalid")
        if self.runnable is not False or self.training_authorized is not False or \
                self.adoption != "NOT_DETERMINED" or self.holdout_read is not False or self.independent_eval_read is not False:
            _fail("RECEIPT_AUTHORITY_FORBIDDEN", "receipt cannot grant run/train authority or adoption or read holdout")
        if self.gpu_status != "NOT_RUN" or self.execution_device != "cpu":
            _fail("RECEIPT_DEVICE_INVALID", "receipt must truthfully report cpu execution and gpu_status NOT_RUN")
        for name in ("view_digest", "spec_digest", "base_digest", "tokenizer_digest",
                     "consumed_pair_ids_digest", "sample_order_digest", "chosen_token_ids_digest",
                     "supervised_token_ids_digest", "frozen_digest", "trainable_layout_digest",
                     "artifact_digest", "adapter_digest"):
            _req_hex64(getattr(self, name), name)
        for name in ("sequence_kd_projection_digest", "source_preference_view_digest",
                     "start_weights_digest", "start_ref_digest", "reference_policy_digest"):
            _opt_hex64(getattr(self, name), name)
        if self.global_step != self.parent_step + self.actual_updates or self.local_step != self.actual_updates:
            _fail("RECEIPT_STEP_INCONSISTENT", "global/local step inconsistent with updates and parent_step")
        draws = self.actual_updates * self.effective_batch_size
        if len(self.consumed_pair_ids) != draws:
            _fail("RECEIPT_DRAW_COUNT_MISMATCH", "consumed_pair_ids length != actual_updates * effective_batch_size")
        if self.unique_pairs_drawn != len(set(self.consumed_pair_ids)):
            _fail("RECEIPT_UNIQUE_COUNT_MISMATCH", "unique_pairs_drawn mismatch")
        if self.repeated_draws != draws - self.unique_pairs_drawn or self.zero_sample_repeat != (self.repeated_draws == 0):
            _fail("RECEIPT_REPEAT_COUNT_MISMATCH", "repeat accounting mismatch")
        if not self.allow_sample_repeat and self.repeated_draws != 0:
            _fail("RECEIPT_UNALLOWED_REPEAT", "repeats occurred despite allow_sample_repeat=False")
        object.__setattr__(self, "consumed_pair_ids", tuple(self.consumed_pair_ids))
        object.__setattr__(self, "loss_history", tuple(self.loss_history))
        object.__setattr__(self, "learning_rates", tuple(self.learning_rates))
        object.__setattr__(self, "target_modules", tuple(self.target_modules))
        if self.all_losses_finite is not True or self.all_gradients_finite is not True or self.base_unchanged is not True:
            _fail("RECEIPT_TRUTH_FLAGS", "receipt requires finite losses/grads and unchanged base")
        if self.consumption.get("consumption_verified") is not True:
            _fail("RECEIPT_CONSUMPTION_UNVERIFIED", "receipt consumption_verified must be True")
        _req_hex64(self.consumption.get("config_digest"), "consumption.config_digest")

    def body(self):
        d = {}
        for k in _RECEIPT_FIELDS:
            v = getattr(self, k)
            if isinstance(v, tuple):
                d[k] = list(v)
            else:
                d[k] = v
        return d

    @property
    def digest(self):
        return digest(self.body())

    @property
    def identity(self):
        return self.digest

    def to_dict(self):
        return {**self.body(), "digest": self.digest}

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, PreferenceTrainReceipt):
            return value
        if type(value) is not dict:
            _fail("RECEIPT_DICT_REQUIRED", "PreferenceTrainReceipt dict required")
        if set(value) - set(_RECEIPT_FIELDS) - {"digest"} or not set(_RECEIPT_FIELDS) <= set(value):
            _fail("RECEIPT_FIELDS_MISMATCH", "receipt keys mismatch")
        kwargs = {k: value[k] for k in _RECEIPT_FIELDS}
        for k in ("consumed_pair_ids", "loss_history", "learning_rates", "target_modules"):
            kwargs[k] = tuple(kwargs[k])
        obj = cls(**kwargs)
        if value.get("digest") != obj.digest:
            _fail("DIGEST_MISMATCH", "PreferenceTrainReceipt digest mismatch (tampered)")
        return obj

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)


@dataclass(frozen=True, slots=True)
class PreferenceTrainResult:
    receipt: PreferenceTrainReceipt
    adapter: object  # native_hf.Adapter (typed dynamically to keep module import simple)

    @property
    def train_receipt(self):
        return self.receipt

    @property
    def model(self):
        return self.adapter

    def to_dict(self):
        return {"receipt": self.receipt.to_dict(), "adapter": self.adapter.to_dict()}


@dataclass(frozen=True, slots=True)
class PreferenceD2Report:
    project_id: str
    view_digest: str
    preference_view: dict
    start: dict
    arms: dict
    matched_controls: dict
    separate_method_status: dict
    package_versions: dict
    evidence_scope: str = "CPU_FIXTURE"

    def body(self):
        return {
            "schema": PREFERENCE_D2_REPORT_SCHEMA,
            "report_type": "ComparisonReport", "comparison_kind": "D2_CHOSEN_SFT_VS_CPO_ENGINEERING",
            "project_id": self.project_id, "view_digest": self.view_digest,
            "preference_view": _jcopy(self.preference_view), "start": _jcopy(self.start),
            "arms": _jcopy(self.arms), "matched_controls": _jcopy(self.matched_controls),
            "separate_method_status": _jcopy(self.separate_method_status),
            "package_versions": _jcopy(self.package_versions),
            "evidence_scope": self.evidence_scope,
            "execution_device": "cpu", "precision_evidence": "CPU_FP32_ONLY_NOT_FP16_OR_NF4",
            "gpu_status": "NOT_RUN", "quality_conclusion": "NOT_EVALUATED_REQUIRES_E1_DEV",
            "winner_model": None, "selected_model": None, "adoption": "NOT_DETERMINED",
            "auto_promote": False, "auto_adopt": False, "auto_replace": False,
            "selection_boundary": (
                "D2 receipts prove engineering order/mask/loss/reload/budget only; E1 winner confirmation must "
                "evaluate candidates on independent DEV_SELECTION under the frozen protocol (workflow.selection / "
                "evaluation.directional.score), never on training loss or holdout/Test."),
            "training_authorized": False, "runnable": False, "candidate_only": True,
            "holdout_read": False, "independent_eval_read": False,
        }

    @property
    def digest(self):
        return digest(self.body())

    @property
    def identity(self):
        return self.digest

    def to_dict(self):
        return {**self.body(), "digest": self.digest}

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)


# ---------------------------------------------------------------------------
# Native config consumption verification (04B type-strict semantics)
# ---------------------------------------------------------------------------


def _enum_val(v):
    return getattr(v, "value", v)


def _strict_eq(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is bool and type(b) is bool and a == b
    if type(a) is int or type(b) is int:
        return type(a) is int and type(b) is int and a == b
    if type(a) is float or type(b) is float:
        return type(a) in (int, float) and type(b) in (int, float) and math.isfinite(float(a)) and float(a) == float(b)
    try:
        return canonical(a) == canonical(b)
    except Exception:
        return False


def _set_lora_dropout(policy, dropout):
    """Apply spec lora_dropout to both active peft_config and real LoRA dropout modules."""
    import torch
    p_drop = float(dropout)
    cfg = getattr(policy, "peft_config", None)
    entries = list(cfg.values()) if isinstance(cfg, dict) else ([cfg] if cfg is not None else [])
    for entry in entries:
        if entry is not None and hasattr(entry, "lora_dropout"):
            entry.lora_dropout = p_drop
    found = False
    for mod in policy.modules():
        ld = getattr(mod, "lora_dropout", None)
        if isinstance(ld, torch.nn.ModuleDict):
            for k in list(ld.keys()):
                ld[k] = torch.nn.Dropout(p=p_drop)
                found = True
    if not found:
        _fail("LORA_DROPOUT_CONSUMPTION_FAILED", "no LoRA dropout modules found to consume lora_dropout")


def _module_lora_dropouts(policy):
    import torch
    vals = set()
    for mod in policy.modules():
        ld = getattr(mod, "lora_dropout", None)
        if isinstance(ld, torch.nn.ModuleDict):
            for sub in ld.values():
                if hasattr(sub, "p"):
                    vals.add(float(sub.p))
    return sorted(vals)


def _build_consumption(trainer, spec, method):
    args = trainer.args
    peft_cfg = getattr(trainer.model, "peft_config", None)
    if isinstance(peft_cfg, dict):
        peft_cfg = next(iter(peft_cfg.values()))
    if peft_cfg is None:
        _fail("PEFT_CONFIG_MISSING", "trainer.model is missing peft_config; LoRA spec not consumed")

    native = {
        "max_steps": int(args.max_steps),
        "per_device_train_batch_size": int(args.per_device_train_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "effective_batch_size": int(args.per_device_train_batch_size) * int(args.gradient_accumulation_steps),
        "learning_rate": float(args.learning_rate),
        "lr_scheduler_type": str(_enum_val(args.lr_scheduler_type)),
        "warmup_steps": int(args.warmup_steps),
        "max_grad_norm": float(args.max_grad_norm),
        "weight_decay": float(args.weight_decay),
        "seed": int(args.seed),
        "data_seed": int(args.data_seed),
        "optim": str(_enum_val(args.optim)),
        "max_length": int(getattr(trainer, "max_length", args.max_length)),
        "use_cpu": bool(args.use_cpu),
        "fp16": bool(args.fp16),
        "bf16": bool(args.bf16),
        "tf32": bool(args.tf32),
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "remove_unused_columns": bool(args.remove_unused_columns),
        "save_strategy": str(_enum_val(args.save_strategy)),
        "eval_strategy": str(_enum_val(args.eval_strategy)),
        "lora_r": int(peft_cfg.r),
        "lora_alpha": int(peft_cfg.lora_alpha),
        "lora_dropout": float(peft_cfg.lora_dropout),
        "lora_dropout_modules": [round(float(x), 8) for x in _module_lora_dropouts(trainer.model)],
        "target_modules": sorted(str(x) for x in peft_cfg.target_modules),
    }
    if method == "chosen_only_sft":
        native.update({
            "loss_type": str(args.loss_type),
            "completion_only_loss": bool(args.completion_only_loss),
            "assistant_only_loss": bool(args.assistant_only_loss),
            "packing": bool(args.packing),
            "padding_free": bool(args.padding_free),
            "shuffle_dataset": bool(args.shuffle_dataset),
        })
    elif method in ("cpo", "simpo"):
        native.update({
            "beta": float(args.beta), "cpo_alpha": float(args.cpo_alpha),
            "loss_type": str(args.loss_type), "label_smoothing": float(args.label_smoothing),
            "disable_dropout": bool(args.disable_dropout),
            "alpha_po_alpha": float(args.alpha),
            "trainer_loss_type": str(getattr(trainer, "loss_type", args.loss_type)),
        })
        if method == "simpo":
            native["simpo_gamma"] = float(args.simpo_gamma)

    expected = {
        "max_steps": spec.max_steps,
        "per_device_train_batch_size": spec.per_device_train_batch_size,
        "gradient_accumulation_steps": spec.gradient_accumulation_steps,
        "effective_batch_size": spec.effective_batch_size,
        "learning_rate": spec.learning_rate,
        "lr_scheduler_type": spec.lr_scheduler_type,
        "warmup_steps": spec.warmup_steps,
        "max_grad_norm": spec.max_grad_norm,
        "weight_decay": spec.weight_decay,
        "seed": spec.seed,
        "data_seed": spec.seed,
        "optim": "adamw_torch",
        "max_length": spec.max_length,
        "use_cpu": True, "fp16": False, "bf16": False, "tf32": False,
        "gradient_checkpointing": False, "remove_unused_columns": False,
        "save_strategy": "no", "eval_strategy": "no",
        "lora_r": spec.rank, "lora_alpha": spec.lora_alpha, "lora_dropout": spec.lora_dropout,
        "lora_dropout_modules": [round(float(spec.lora_dropout), 8)],
        "target_modules": sorted(spec.target_modules),
    }
    if method == "chosen_only_sft":
        expected.update({
            "loss_type": "nll", "completion_only_loss": True, "assistant_only_loss": False,
            "packing": False, "padding_free": False, "shuffle_dataset": False,
        })
    elif method == "cpo":
        expected.update({
            "beta": spec.beta, "cpo_alpha": spec.cpo_alpha, "loss_type": "sigmoid",
            "label_smoothing": spec.label_smoothing, "disable_dropout": True,
            "alpha_po_alpha": 0.0, "trainer_loss_type": "sigmoid",
        })
    elif method == "simpo":
        expected.update({
            "beta": spec.beta, "cpo_alpha": 0.0, "simpo_gamma": spec.simpo_gamma,
            "loss_type": "simpo", "label_smoothing": 0.0, "disable_dropout": True,
            "alpha_po_alpha": 0.0, "trainer_loss_type": "simpo",
        })
    else:  # dpo
        native.update({
            "beta": float(args.beta), "loss_type": [str(x) for x in args.loss_type],
            "label_smoothing": float(args.label_smoothing),
            "disable_dropout": bool(args.disable_dropout),
            "f_divergence_type": str(args.f_divergence_type),
            "precompute_ref_log_probs": bool(args.precompute_ref_log_probs),
            "ref_model_is_plain_and_frozen": (
                trainer.ref_model is not None
                and not hasattr(trainer.ref_model, "peft_config")
                and all(not p.requires_grad for p in trainer.ref_model.parameters())),
        })
        expected.update({
            "beta": spec.beta, "loss_type": ["sigmoid"], "label_smoothing": 0.0,
            "disable_dropout": True, "f_divergence_type": "reverse_kl",
            "precompute_ref_log_probs": False, "ref_model_is_plain_and_frozen": True,
        })

    mismatches = {}
    for k, exp_v in expected.items():
        got_v = native.get(k)
        if not _strict_eq(exp_v, got_v):
            mismatches[k] = {"expected": exp_v, "observed": got_v}
    if mismatches:
        _fail("PREFERENCE_CONSUMPTION_MISMATCH", "native TRL config readback differs from PreferenceTrainSpec",
              mismatches=mismatches)

    non_consumed = {}
    if method == "cpo":
        non_consumed["simpo_gamma"] = {"native_default": float(args.simpo_gamma), "reason": "not used by loss_type='sigmoid'"}
    elif method == "simpo":
        non_consumed["alpha_po_alpha"] = {"value": 0.0, "reason": "fixed 0 so AlphaPO reward transform stays disabled"}

    # Deterministic config identity: excludes volatile local paths (e.g. output_dir) and never
    # short-circuits on falsy values such as seed=0.
    config_digest = digest({"method": method, "spec_digest": spec.identity, "native_config": native})
    return {
        "consumption_verified": True, "all_consumed": True, "mismatches": [],
        "consumed_parameters": expected, "native_config": native,
        "non_consumed_native_defaults": non_consumed,
        "sampler": type(trainer.get_train_dataloader().sampler).__name__,
        "config_digest": config_digest,
    }


# ---------------------------------------------------------------------------
# Trainer subclass factory with sequential order, mask and finite-grad checks
# ---------------------------------------------------------------------------


def _make_trainer_subclass(base_cls, method, spec, expected_by_pid, ordered_ids, eos_id, ctx):
    from torch.utils.data import SequentialSampler

    class _CheckedPreferenceTrainer(base_cls):
        def _get_train_sampler(self, dataset=None):
            ds = dataset if dataset is not None else self.train_dataset
            return SequentialSampler(ds)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            import torch

            clean = dict(inputs)
            pair_ids = clean.pop("pair_id", None)
            if len(pair_ids or []) != spec.per_device_train_batch_size:
                _fail("MICRO_BATCH_SIZE_MISMATCH",
                      f"micro-batch has {len(pair_ids or [])} pairs, expected per_device_train_batch_size {spec.per_device_train_batch_size}")
            info = _inspect_collated_batch(clean, method, expected_by_pid, eos_id, pair_ids, record_tokens=True)
            if model.training:
                offset = len(ctx["consumed_pair_ids"])
                n_take = len(pair_ids)
                if spec.allow_sample_repeat:
                    exp_ids = [ordered_ids[(offset + j) % len(ordered_ids)] for j in range(n_take)]
                else:
                    exp_ids = ordered_ids[offset:offset + n_take]
                if list(pair_ids) != list(exp_ids):
                    _fail("SAMPLE_ORDER_DRIFT",
                          "observed training pair_ids diverge from unified PreferenceView sample_order",
                          offset=offset, expected=exp_ids, observed=list(pair_ids))
                ctx["consumed_pair_ids"].extend(pair_ids)
                ctx["chosen_token_seqs"].extend(info["chosen_sup_seqs"])
                ctx["chosen_tokens"] += info["chosen_tokens"]
                ctx["rejected_tokens"] += info["rejected_tokens"]
                ctx["mask_witness"]["batches_checked"] += 1

            loss_out = super().compute_loss(model, clean, return_outputs=return_outputs, **kwargs)
            loss_t = loss_out[0] if isinstance(loss_out, tuple) else loss_out
            if not bool(torch.isfinite(loss_t).all().item()):
                _fail("NONFINITE_LOSS", "trainer produced non-finite loss")
            return loss_out

    return _CheckedPreferenceTrainer


def _make_witness_callback(TrainerCallback, spec, ctx):
    class _Witness(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            # Fresh optimizer / fresh Trainer state: warm start never resumes prior optimizer or step.
            if state.global_step != 0:
                _fail("OPTIMIZER_NOT_RESET", "trainer state global_step non-zero at fresh preference arm start")
            ctx["optimizer_reset"] = True

        def on_backward_end(self, args, state, control, model=None, **kwargs):
            import torch

            m = model if model is not None else kwargs.get("model")
            if m is None:
                return
            for n, p in m.named_parameters():
                if p.requires_grad and p.grad is not None:
                    if not bool(torch.isfinite(p.grad).all().item()):
                        ctx["all_gradients_finite"] = False
                        _fail("NONFINITE_GRADIENT", f"non-finite gradient in parameter {n} at step {state.global_step}")

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            tr = ctx.get("trainer_obj")
            if tr is not None and getattr(tr, "optimizer", None) is not None:
                lr = float(tr.optimizer.param_groups[0]["lr"])
                ctx["learning_rates"].append(lr)

        def on_step_end(self, args, state, control, **kwargs):
            ctx["steps_seen"].append(int(state.global_step))
            if int(state.global_step) >= spec.max_steps:
                control.should_training_stop = True
            return control

    return _Witness()


# ---------------------------------------------------------------------------
# Helpers for digests / paths / model loading
# ---------------------------------------------------------------------------


def _non_lora_param_digest(model):
    import hashlib

    h = hashlib.sha256()
    for n, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if "lora_" in n:
            continue
        import torch
        t = p.detach()
        h.update(canonical([n, list(t.shape), str(t.dtype)]))
        h.update(t.cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _trainable_layout_digest(model):
    return digest(sorted((n, list(p.shape), str(p.dtype)) for n, p in model.named_parameters() if p.requires_grad))


def _probe_logits(model, prompt_id_lists):
    import torch

    was = model.training
    model.eval()
    out = []
    try:
        with torch.no_grad():
            for pids in prompt_id_lists:
                ids = torch.tensor([list(pids)], dtype=torch.long)
                att = torch.ones_like(ids)
                logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits.detach().cpu()
                out.append(logits)
    finally:
        model.train(was)
    return out


def _max_abs_tensor_diff(a_list, b_list):
    import torch

    worst = 0.0
    for a, b in zip(a_list, b_list):
        if a.shape != b.shape:
            return float("inf")
        d = float((a.float() - b.float()).abs().max().item())
        worst = max(worst, d)
    return worst


def _write_new_json(path, obj):
    path = Path(path)
    if path.exists() or path.is_symlink():
        _fail("OUTPUT_FILE_EXISTS", f"refusing to overwrite existing file {path.name}")
    payload = canonical(obj) + b"\n"
    with path.open("xb") as f:
        f.write(payload)
        f.flush()
        import os

        os.fsync(f.fileno())


def _build_trainer_args_cls(spec, out_dir, tok, method):
    common = dict(
        output_dir=str(out_dir / "hf_trainer"),
        max_steps=spec.max_steps,
        per_device_train_batch_size=spec.per_device_train_batch_size,
        gradient_accumulation_steps=spec.gradient_accumulation_steps,
        learning_rate=spec.learning_rate,
        lr_scheduler_type=spec.lr_scheduler_type,
        warmup_steps=spec.warmup_steps,
        max_grad_norm=spec.max_grad_norm,
        weight_decay=spec.weight_decay,
        seed=spec.seed,
        data_seed=spec.seed,
        optim="adamw_torch",
        save_strategy="no",
        eval_strategy="no",
        logging_steps=1,
        logging_nan_inf_filter=False,
        report_to=[],
        disable_tqdm=True,
        dataloader_num_workers=0,
        use_cpu=True,
        fp16=False,
        bf16=False,
        tf32=False,
        gradient_checkpointing=False,
        remove_unused_columns=False,
        max_length=spec.max_length,
    )
    if method == "chosen_only_sft":
        from trl import SFTConfig

        return SFTConfig(
            **common, packing=False, padding_free=False, completion_only_loss=True,
            assistant_only_loss=False, shuffle_dataset=False, eos_token=tok.eos_token,
            pad_token=tok.pad_token, loss_type="nll",
        ), "trl.SFTTrainer", "trl.SFTTrainer"
    if method in ("cpo", "simpo"):
        from trl.experimental.cpo import CPOConfig

        kw = dict(
            **common, beta=spec.beta, cpo_alpha=spec.cpo_alpha, loss_type=spec.loss_type,
            label_smoothing=spec.label_smoothing, disable_dropout=True, alpha=0.0,
            max_completion_length=None,
        )
        if method == "simpo":
            kw["simpo_gamma"] = spec.simpo_gamma
        return CPOConfig(**kw), "trl.experimental.cpo.CPOTrainer", "trl.experimental.cpo.CPOTrainer"
    from trl import DPOConfig

    return DPOConfig(
        **common, beta=spec.beta, loss_type=["sigmoid"], label_smoothing=0.0,
        disable_dropout=True, precompute_ref_log_probs=False, padding_free=False,
        f_divergence_type="reverse_kl",
    ), "trl.DPOTrainer", "trl.DPOTrainer"


# ---------------------------------------------------------------------------
# Core training implementation (shared by PreferenceView and SequenceKDProjection)
# ---------------------------------------------------------------------------


def train_preference(
    view,
    spec,
    *,
    model_dir=None,
    base_model=None,
    base_loader=None,
    tokenizer=None,
    start_ref=None,
    start_adapter=None,
    adapter_dir=None,
    reference_model=None,
    output_dir,
    project_id=None,
    allow_cpu_fixture=False,
    approve_gpu=False,
    probe_pairs=None,
):
    if not isinstance(view, PreferenceView):
        _fail("PREFERENCE_VIEW_REQUIRED", "train_preference requires a PreferenceView")
    if not isinstance(spec, PreferenceTrainSpec):
        _fail("SPEC_REQUIRED", "spec must be a PreferenceTrainSpec")
    ordered_items = [
        {"pair_id": r["pair_id"], "prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
        for r in view.ordered_rows()
    ]
    return _train_impl(
        ordered_items=ordered_items, sample_order_ids=list(view.sample_order),
        sample_order_digest=view.sample_order_digest, view_digest=view.digest,
        sequence_kd_projection_digest=None, source_preference_view_digest=view.digest,
        view_project_id=view.project_id, admission_mode=view.admission_mode,
        verified_admission=view.verified_admission,
        view_start_mode=view.start_mode, view_start_weights_digest=view.start_weights_digest,
        view_start_ref_digest=view.start_ref_digest,
        spec=spec, model_dir=model_dir, base_model=base_model, base_loader=base_loader,
        tokenizer=tokenizer, start_ref=start_ref, start_adapter=start_adapter, adapter_dir=adapter_dir,
        reference_model=reference_model, output_dir=output_dir, project_id=project_id,
        allow_cpu_fixture=allow_cpu_fixture, approve_gpu=approve_gpu, probe_pairs=probe_pairs,
    )


def train_sequence_kd_projection(
    projection,
    spec,
    *,
    model_dir=None,
    base_model=None,
    base_loader=None,
    tokenizer=None,
    start_ref=None,
    start_adapter=None,
    adapter_dir=None,
    reference_model=None,
    output_dir,
    project_id=None,
    allow_cpu_fixture=False,
    approve_gpu=False,
    probe_pairs=None,
):
    if not isinstance(projection, SequenceKDProjection):
        _fail("SEQUENCE_KD_PROJECTION_REQUIRED", "requires SequenceKDProjection from project_sequence_kd")
    if not isinstance(spec, PreferenceTrainSpec) or spec.method != "chosen_only_sft":
        _fail("SEQUENCE_KD_SPEC_METHOD_MISMATCH",
              "sequence-level hard target projection trains via chosen_only_sft supervision")
    ordered_items = [
        {"pair_id": r["pair_id"], "prompt": r["prompt"], "chosen": r["target"], "rejected": ""}
        for r in projection.ordered_rows()
    ]
    return _train_impl(
        ordered_items=ordered_items, sample_order_ids=list(projection.sample_order),
        sample_order_digest=projection.sample_order_digest, view_digest=projection.digest,
        sequence_kd_projection_digest=projection.digest,
        source_preference_view_digest=projection.preference_view_digest,
        view_project_id=projection.project_id, admission_mode=projection.admission_mode,
        verified_admission=projection.verified_admission,
        view_start_mode="base", view_start_weights_digest=None,
        view_start_ref_digest=None,
        spec=spec, model_dir=model_dir, base_model=base_model, base_loader=base_loader,
        tokenizer=tokenizer, start_ref=start_ref, start_adapter=start_adapter, adapter_dir=adapter_dir,
        reference_model=reference_model, output_dir=output_dir, project_id=project_id,
        allow_cpu_fixture=allow_cpu_fixture, approve_gpu=approve_gpu, probe_pairs=probe_pairs,
        check_view_start_pin=False,
    )


def _train_impl(
    *, ordered_items, sample_order_ids, sample_order_digest, view_digest,
    sequence_kd_projection_digest, source_preference_view_digest,
    view_project_id, admission_mode, verified_admission,
    view_start_mode, view_start_weights_digest, view_start_ref_digest,
    spec, model_dir, base_model, base_loader, tokenizer, start_ref, start_adapter, adapter_dir,
    reference_model, output_dir, project_id, allow_cpu_fixture, approve_gpu, probe_pairs,
    check_view_start_pin=True,
):
    import torch
    from datasets import Dataset, disable_progress_bars
    disable_progress_bars()
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import TrainerCallback

    started = time.monotonic()
    method = spec.method
    pair_methods = method in ("cpo", "simpo", "dpo")

    # Project ID binding checks (cross-project views or mismatched pins refused pre-start).
    if project_id is not None and view_project_id is not None and project_id != view_project_id:
        _fail("CROSS_PROJECT_VIEW", "project_id disagrees with PreferenceView project_id")
    pid_eff = project_id or spec.project_id or view_project_id
    if spec.project_id is not None and view_project_id is not None and spec.project_id != view_project_id:
        _fail("CROSS_PROJECT_VIEW", "spec.project_id disagrees with view project_id")

    if type(approve_gpu) is not bool or type(allow_cpu_fixture) is not bool:
        _fail("INVALID_FLAG_TYPE", "allow_cpu_fixture and approve_gpu must be bool")
    if approve_gpu is True:
        _fail("GPU_APPROVAL_ON_CPU_ROUTE_REFUSED",
              "approve_gpu=True is a GPU execution approval flag and cannot be silently accepted on the CPU-only route")

    # Budget & anti-padding checks before touching model or output_dir.
    n_pairs = len(ordered_items)
    if n_pairs != len(sample_order_ids) or n_pairs == 0:
        _fail("VIEW_ORDER_INVALID", "ordered items and sample_order length mismatch")
    eff = spec.effective_batch_size
    draws = spec.max_steps * eff
    if eff > n_pairs or (not spec.allow_sample_repeat and draws > n_pairs):
        _fail("INSUFFICIENT_PAIRS_NO_PADDING",
              f"budget requires {draws} draws at effective batch {eff}, but view has only {n_pairs} unique pairs; "
              "copy padding / repeated epoch padding forbidden by default",
              unique_pairs=n_pairs, effective_batch_size=eff, budget_draws=draws,
              shortfall=max(eff - n_pairs, draws - n_pairs) if not spec.allow_sample_repeat else eff - n_pairs)
    if not verified_admission and not allow_cpu_fixture:
        _fail("CPU_FIXTURE_ADMISSION_OPT_IN_REQUIRED",
              "view is not verified registry-admitted; explicit allow_cpu_fixture=True required for fixture execution")

    # Start pin consistency against the view (before output dir creation / model loading).
    start_source_path = adapter_dir or (getattr(start_adapter, "path", None) if hasattr(start_adapter, "path") else start_adapter)
    if adapter_dir is not None and start_adapter is not None:
        sa_path = Path(getattr(start_adapter, "path", start_adapter)).expanduser().resolve()
        if Path(adapter_dir).expanduser().resolve() != sa_path:
            _fail("AMBIGUOUS_START_ADAPTER", "adapter_dir and start_adapter resolve to different directories")

    if start_ref is not None:
        from ...contracts.studio import StartRef
        sr = start_ref if isinstance(start_ref, StartRef) else StartRef.from_dict(start_ref, project_id=pid_eff)
        if pid_eff is not None and sr.project_id != pid_eff:
            _fail("CROSS_PROJECT_START_REF", "StartRef belongs to another project")
    else:
        sr = None

    start_info = None
    start_weights_digest = None
    if check_view_start_pin:
        if view_start_mode == "adapter_warm_start":
            if start_source_path is None:
                _fail("START_WEIGHTS_MISMATCH", "view requires warm-start adapter weights but no start_adapter/adapter_dir given")
            start_info = nh.inspect_start_adapter(start_source_path)
            if start_info["dir_digest"] != view_start_weights_digest:
                _fail("START_WEIGHTS_MISMATCH", "start adapter dir digest differs from PreferenceView start_weights_digest")
            if view_start_ref_digest is not None and (sr is None or sr.digest != view_start_ref_digest):
                _fail("START_REF_MISMATCH", "StartRef differs from PreferenceView start_ref_digest")
        elif start_source_path is not None:
            _fail("START_MODE_MISMATCH", "view is bound to base start_mode but start adapter was supplied")
    else:
        if start_source_path is not None:
            start_info = nh.inspect_start_adapter(start_source_path)

    # DPO reference policy guard for warm start before model load.
    if method == "dpo" and start_source_path is not None and reference_model is None:
        _fail("DPO_REFERENCE_POLICY_REQUIRED",
              "warm-start DPO from an adapter refuses adapter-disable reference (which would drop start adapter weights); "
              "supply an explicit plain merged PreTrainedModel reference_model")
    if method == "dpo" and reference_model is not None and hasattr(reference_model, "peft_config"):
        _fail("DPO_REF_MODEL_MUST_BE_PLAIN_MODEL", "reference_model must be a plain PreTrainedModel, not a PeftModel")

    if sr is not None and start_source_path is None:
        # A warm-start StartRef without adapter source cannot be honored faithfully.
        _fail("START_SOURCE_REQUIRED", "StartRef supplied without start_adapter/adapter_dir source directory")

    # Fresh output_dir and non-overlap checks (never modify base or start adapter inputs).
    out_abs = Path(output_dir).expanduser().resolve()
    if out_abs.exists() or out_abs.is_symlink():
        _fail("OUTPUT_EXISTS", f"output_dir must be fresh (already exists): {out_abs}")
    for label, p in (("model_dir", model_dir), ("start_adapter", start_source_path)):
        if p is not None:
            rp = Path(p).expanduser().resolve()
            if out_abs == rp or rp in out_abs.parents or out_abs in rp.parents:
                _fail("OUTPUT_OVERLAPS_INPUT", f"output_dir overlaps {label}")

    # Tokenizer (local copy; no downloads ever).
    if tokenizer is not None:
        tok = copy.deepcopy(tokenizer)
    elif model_dir is not None:
        from transformers import AutoTokenizer

        model_dir_p = Path(model_dir)
        if not model_dir_p.is_dir():
            _fail("LOCAL_MODEL_DIR_REQUIRED", "model_dir must be an existing local directory (no hub downloads)")
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    else:
        _fail("TOKENIZER_REQUIRED", "tokenizer required when model_dir not supplied")
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    if type(getattr(tok, "eos_token_id", None)) is not int or type(getattr(tok, "pad_token_id", None)) is not int:
        _fail("EOS_PAD_REQUIRED", "tokenizer must have integer eos_token_id and pad_token_id")
    tok_digest = nh._tokenizer_obj_digest(tok)

    # Base model directory digest (matches 06C file-manifest digest) and expected pin.
    if model_dir is not None:
        from ...workflow.df13_arms import student_ref
        base_digest = student_ref(model_dir).content_digest
        base_identity_kind = "LOCAL_MODEL_FILE_MANIFEST_DIGEST"
    else:
        base_digest = None
        base_identity_kind = "BASE_MODEL_STATE_DICT_DIGEST"

    # Load fresh base model into CPU FP32 (never reuse caller model object for training).
    if base_loader is not None:
        raw_base = base_loader()
        raw_base = raw_base.to("cpu").float()
    elif base_model is not None:
        raw_base = copy.deepcopy(base_model).to("cpu").float()
    elif model_dir is not None:
        raw_base = nh.load_native_hf_base(
            str(model_dir), dtype="float32", load_quantization="none", device="cpu", check_profile_size=False)
    else:
        _fail("BASE_MODEL_REQUIRED", "model_dir, base_model or base_loader required")

    if getattr(raw_base.config, "is_encoder_decoder", False):
        _fail("CAUSAL_LM_REQUIRED", "causal language model required")
    raw_base.config.use_cache = False
    for n, p in raw_base.named_parameters():
        if p.device.type != "cpu" or (p.is_floating_point() and p.dtype != torch.float32):
            _fail("CPU_FP32_BASE_REQUIRED", f"parameter {n} must be CPU float32", dtype=str(p.dtype))
        if not bool(torch.isfinite(p.detach()).all().item()):
            _fail("NONFINITE_MODEL_WEIGHTS", f"base model parameter {n} contains non-finite weights")
    if base_digest is None:
        base_digest = nh._state_dict_digest(raw_base.state_dict())
    # Fresh base factory for post-training reload on an independent model instance.
    fresh_base_template = None
    if model_dir is not None:
        def fresh_base_loader():
            return nh.load_native_hf_base(
                str(model_dir), dtype="float32", load_quantization="none", device="cpu", check_profile_size=False)
    elif base_loader is not None:
        fresh_base_loader = lambda: base_loader().to("cpu").float()
    else:
        fresh_base_template = copy.deepcopy(raw_base)
        fresh_base_loader = lambda: copy.deepcopy(fresh_base_template)

    # Pre-tokenize ALL training rows and refuse any silent truncation / mask drift before creating output dir.
    expected_by_pid = {}
    ordered_ids = []
    train_ds_rows = []
    for item in ordered_items:
        pid = item["pair_id"]
        prompt = item["prompt"]
        chosen = item["chosen"]
        p_ids, sup_c = _expected_side_ids(tok, prompt, chosen, spec.max_length, label=f"chosen({pid})")
        sup_r = None
        if pair_methods:
            _, sup_r = _expected_side_ids(tok, prompt, item["rejected"], spec.max_length, label=f"rejected({pid})")
        expected_by_pid[pid] = {"prompt_ids": p_ids, "chosen_sup": sup_c, "rejected_sup": sup_r}
        ordered_ids.append(pid)
        if method == "chosen_only_sft":
            train_ds_rows.append({"prompt": prompt, "completion": chosen, "pair_id": pid})
        else:
            train_ds_rows.append({"prompt": prompt, "chosen": chosen, "rejected": item["rejected"], "pair_id": pid})

    if ordered_ids != list(sample_order_ids):
        _fail("VIEW_ORDER_MISMATCH", "ordered items do not follow view sample_order")

    # Probe subset (deterministic prefix in sample_order) tensors for pre/post metrics and logits.
    n_probe = min(len(ordered_items), probe_pairs if probe_pairs is not None else max(4, min(8, eff)))
    if type(n_probe) is not int or not (1 <= n_probe <= len(ordered_items)):
        _fail("INVALID_PROBE_COUNT", "probe_pairs out of range")
    probe_items = ordered_items[:n_probe]
    pad_id = int(tok.pad_token_id)
    eos_id = int(tok.eos_token_id)
    probe_tensors = []
    for it in probe_items:
        p_ids = expected_by_pid[it["pair_id"]]["prompt_ids"]
        sc = expected_by_pid[it["pair_id"]]["chosen_sup"]
        sr_ids = expected_by_pid[it["pair_id"]]["rejected_sup"]
        has_rej = True
        if sr_ids is None:
            # SFT trains on chosen only; rejected text (when present) is encoded only for diagnostic probes.
            rej_text = it.get("rejected")
            if isinstance(rej_text, str) and rej_text.strip():
                try:
                    _, sr_ids = _expected_side_ids(tok, it["prompt"], rej_text, 8192, label=f"probe_rejected({it['pair_id']})")
                except PreferenceTrainError:
                    sr_ids, has_rej = sc, False
            else:
                sr_ids, has_rej = sc, False
        ids_c = p_ids + sc
        ids_r = p_ids + sr_ids
        probe_tensors.append({
            "ids_c": torch.tensor(ids_c, dtype=torch.long),
            "labels_c": torch.tensor([-100] * len(p_ids) + list(sc), dtype=torch.long),
            "att_c": torch.ones(len(ids_c), dtype=torch.long),
            "ids_r": torch.tensor(ids_r, dtype=torch.long),
            "labels_r": torch.tensor([-100] * len(p_ids) + list(sr_ids), dtype=torch.long),
            "att_r": torch.ones(len(ids_r), dtype=torch.long),
            "pad_id": pad_id,
            "has_rejected": has_rej,
        })
    probe_prompt_ids = [expected_by_pid[it["pair_id"]]["prompt_ids"] for it in probe_items]

    out_created = False
    started_training = False
    try:
        # --- Policy model and warm-start weights loading ---
        parent_step = 0
        start_ref_digest = sr.digest if sr is not None else None
        pre_update_match = None
        ref_m = None
        ref_digest_before = None

        ref_base_snapshot = copy.deepcopy(raw_base) if (method == "dpo" and reference_model is None) else None
        if start_source_path is not None:
            if start_info is None:
                start_info = nh.inspect_start_adapter(start_source_path)
            acfg = start_info["adapter_config"]
            if int(acfg.get("r")) != spec.rank or float(acfg.get("lora_alpha")) != float(spec.lora_alpha) or \
                    sorted(str(x) for x in acfg.get("target_modules", [])) != sorted(spec.target_modules):
                _fail("ADAPTER_CONFIG_MISMATCH",
                      "warm-start adapter r/lora_alpha/target_modules must match PreferenceTrainSpec")
            pins = nh._verify_adapter_base_for_warm(start_info, actual_base_digest=base_digest, base_dir=model_dir)
            if sr is not None:
                nh.verify_start_ref_pins(
                    sr, base_digest=base_digest, tokenizer_digest=tok_digest,
                    adapter_info=start_info, adapter_decl=nh.ADAPTER_MODE_WARM)
            if not pins and sr is None:
                _fail("BASE_PIN_REQUIRED", "no independent base pin verified for warm start (binding/start_ref needed)")
            policy = PeftModel.from_pretrained(raw_base, str(start_info["adapter_dir"]), is_trainable=True,
                                               local_files_only=True)
            policy.config.use_cache = False
            for n, p in policy.named_parameters():
                p.requires_grad_("lora_" in n)
            start_weights_digest = start_info["dir_digest"]
            parent_step = (sr.step if sr is not None and sr.step is not None else
                           (start_info["global_step"] if type(start_info.get("global_step")) is int else 0))
            sd_now = get_peft_model_state_dict(policy)
            saved_tensors = start_info["tensors"]
            pre_update_match = (
                set(sd_now.keys()) == set(saved_tensors.keys())
                and all(torch.equal(v.detach().cpu(), saved_tensors[k].detach().cpu()) for k, v in sd_now.items()))
            if not pre_update_match:
                _fail("START_WEIGHTS_LOAD_MISMATCH", "loaded policy LoRA tensors differ from start adapter files")
            start_mode_receipt = "warm_start"
        else:
            lcfg = LoraConfig(
                r=spec.rank, lora_alpha=spec.lora_alpha, lora_dropout=spec.lora_dropout,
                bias="none", target_modules=list(spec.target_modules), task_type="CAUSAL_LM")
            policy = get_peft_model(raw_base, lcfg)
            policy.config.use_cache = False
            for n, p in policy.named_parameters():
                p.requires_grad_("lora_" in n)
            start_weights_digest = None
            start_mode_receipt = "base"

        # Apply spec lora_dropout on both base and warm-started policies (PEFT uses Identity when 0).
        _set_lora_dropout(policy, spec.lora_dropout)

        # DPO reference model built from pristine base snapshot (before PEFT wrapping).
        if method == "dpo":
            if reference_model is not None:
                ref_m = copy.deepcopy(reference_model).to("cpu").float()
            else:
                ref_m = ref_base_snapshot.to("cpu").float()
            for p in ref_m.parameters():
                p.requires_grad_(False)
            ref_m.eval()
            ref_m.config.use_cache = False
            ref_digest_before = nh._state_dict_digest(ref_m.state_dict())
            reference_policy_label = "FROZEN_EXTERNAL_MODEL"
        else:
            reference_policy_label = "NONE_REFERENCE_FREE" if pair_methods else "NONE_CHOSEN_ONLY_SFT"

        trainable_params = [p for p in policy.parameters() if p.requires_grad]
        trainable_count = sum(int(p.numel()) for p in trainable_params)
        non_lora_trainable = [n for n, p in policy.named_parameters() if p.requires_grad and "lora_" not in n]
        lora_not_trainable = [n for n, p in policy.named_parameters() if (not p.requires_grad) and "lora_" in n]
        if trainable_count <= 0 or non_lora_trainable or lora_not_trainable:
            _fail("TRAINABLE_LAYOUT_INVALID", "only LoRA parameters may be trainable, and all LoRA params must train")
        layout_digest = _trainable_layout_digest(policy)
        frozen_digest_before = _non_lora_param_digest(policy)
        initial_sd = {k: v.detach().clone() for k, v in get_peft_model_state_dict(policy).items()}

        out_abs.mkdir(parents=True, exist_ok=False)
        out_created = True

        cfg, trl_backend_label, trl_module_path = _build_trainer_args_cls(spec, out_abs, tok, method)
        ctx = {
            "consumed_pair_ids": [], "chosen_token_seqs": [], "chosen_tokens": 0, "rejected_tokens": 0,
            "mask_witness": {"batches_checked": 0}, "steps_seen": [], "learning_rates": [],
            "all_gradients_finite": True, "optimizer_reset": False,
        }

        if method == "chosen_only_sft":
            BaseCls = __import__("trl", fromlist=["SFTTrainer"]).SFTTrainer
        elif method in ("cpo", "simpo"):
            BaseCls = __import__("trl.experimental.cpo", fromlist=["CPOTrainer"]).CPOTrainer
        else:
            BaseCls = __import__("trl", fromlist=["DPOTrainer"]).DPOTrainer

        TrainerCls = _make_trainer_subclass(BaseCls, method, spec, expected_by_pid, ordered_ids, eos_id, ctx)
        cb = _make_witness_callback(TrainerCallback, spec, ctx)

        tr_kwargs = dict(model=policy, args=cfg, train_dataset=Dataset.from_list(train_ds_rows),
                         processing_class=tok, callbacks=[cb])
        if method == "dpo":
            tr_kwargs["ref_model"] = ref_m
        trainer = TrainerCls(**tr_kwargs)
        # Keep Trainer.state.log_history recording but silence PrinterCallback stdout spam.
        from transformers import PrinterCallback
        trainer.remove_callback(PrinterCallback)
        ctx["trainer_obj"] = trainer
        trainer.data_collator = _PairCollator(trainer.data_collator)

        # Dataset-level masks & order verified before training begins.
        ds_check = _verify_trainer_dataset_masks(trainer, method, ordered_ids, expected_by_pid, spec.max_length, eos_id)
        sampler_type = type(trainer.get_train_dataloader().sampler).__name__
        if sampler_type != "SequentialSampler":
            _fail("SAMPLER_NOT_SEQUENTIAL", f"expected SequentialSampler, got {sampler_type}")

        # Native TRL config + PEFT LoRA consumption verification before optimizer steps.
        consumption = _build_consumption(trainer, spec, method)

        # Collator-level batch verification on first micro-batch before training.
        b0_n = min(spec.per_device_train_batch_size, len(trainer.train_dataset))
        batch0 = trainer.data_collator([trainer.train_dataset[i] for i in range(b0_n)])
        _inspect_collated_batch({k: v for k, v in batch0.items() if k != "pair_id"}, method,
                                expected_by_pid, eos_id, batch0["pair_id"], record_tokens=False)

        # Manual formula vs native TRL compute_loss check on a fixed batch (eval mode, no grad).
        policy.eval()
        with torch.no_grad():
            native_loss_val = float(trainer.compute_loss(policy, dict(batch0), return_outputs=False))
            manual_loss_val = float(_manual_loss_from_batch(policy, batch0, spec, ref_m))
        loss_formula_diff = abs(native_loss_val - manual_loss_val)
        formula_tol = 5e-3 if method == "dpo" else 2e-4
        if not math.isfinite(loss_formula_diff) or loss_formula_diff > formula_tol:
            _fail("LOSS_FORMULA_MISMATCH",
                  f"manual documented loss formula differs from native TRL loss by {loss_formula_diff} > {formula_tol}",
                  native_loss=native_loss_val, manual_loss=manual_loss_val, diff=loss_formula_diff)

        # Autograd direction probe on fixed probe batch before updates.
        probe_batch = _batch_from_probe_tensors(probe_tensors, torch)
        ld_pre = analyze_loss_direction(policy, probe_batch, spec, reference_model=ref_m)
        if not ld_pre["direction_ok"] or ld_pre["swap_identity_max_abs_err"] > 1e-5:
            _fail("LOSS_DIRECTION_CHECK_FAILED", "loss direction gradient signs or swap identity failed pre-update")

        pre_probe = _probe_metrics(policy, ref_m, probe_tensors, spec)

        # Execute native TRL trainer updates.
        started_training = True
        policy.train()
        trainer.train()
        policy.eval()

        expected_updates = spec.max_steps
        if trainer.state.global_step != expected_updates or ctx["steps_seen"] != list(range(1, expected_updates + 1)):
            _fail("ACTUAL_UPDATES_MISMATCH", "trainer global_step or step sequence != spec.max_steps")
        if not ctx["all_gradients_finite"]:
            _fail("NONFINITE_GRADIENT", "non-finite gradients observed")

        loss_history = [float(h["loss"]) for h in trainer.state.log_history if "loss" in h and "train_runtime" not in h]
        if not loss_history or not all(math.isfinite(x) for x in loss_history):
            _fail("LOSS_HISTORY_NONFINITE_OR_EMPTY", "training loss history missing or non-finite")
        learning_rates = [float(x) for x in ctx["learning_rates"]]
        if len(learning_rates) != expected_updates or not all(math.isfinite(x) and x >= 0 for x in learning_rates):
            _fail("LEARNING_RATE_RECORD_MISMATCH", "actual per-step learning rates missing or invalid")

        post_probe = _probe_metrics(policy, ref_m, probe_tensors, spec)
        frozen_digest_after = _non_lora_param_digest(policy)
        base_unchanged = (frozen_digest_after == frozen_digest_before)
        if not base_unchanged:
            _fail("FROZEN_BASE_CHANGED", "non-LoRA base parameters changed during preference training")
        if model_dir is not None:
            base_dir_unchanged = student_ref(model_dir).content_digest == base_digest
            if not base_dir_unchanged:
                _fail("BASE_DIRECTORY_CHANGED", "base model directory files changed during training")

        reference_frozen = None
        if ref_m is not None:
            ref_digest_after = nh._state_dict_digest(ref_m.state_dict())
            reference_frozen = (ref_digest_after == ref_digest_before and all(not p.requires_grad for p in ref_m.parameters()))
            if not reference_frozen:
                _fail("REFERENCE_POLICY_CHANGED", "frozen DPO reference model changed during training")

        final_sd = get_peft_model_state_dict(policy)
        adapter_moved = any(not torch.equal(initial_sd[k].detach().cpu(), final_sd[k].detach().cpu()) for k in initial_sd)
        if not adapter_moved:
            _fail("ADAPTER_NOT_MOVED", "adapter weights did not change after non-zero optimizer updates")

        post_logits = _probe_logits(policy, probe_prompt_ids)

        # Save adapter and write 06C-compatible binding metadata.
        out_adapter = out_abs / "adapter"
        if out_adapter.exists():
            _fail("EXPORT_DIR_EXISTS", "export adapter path already exists")
        policy.save_pretrained(str(out_adapter), safe_serialization=True)
        weights_file = out_adapter / "adapter_model.safetensors"
        config_file = out_adapter / "adapter_config.json"
        if not weights_file.is_file() or not config_file.is_file():
            _fail("EXPORT_INCOMPLETE", "saved adapter missing safetensors or config")

        local_step_final = int(spec.max_steps)
        global_step_final = parent_step + local_step_final
        binding_body = {
            "base_digest": base_digest, "tokenizer_digest": tok_digest,
            "rank": int(spec.rank), "alpha": int(spec.lora_alpha),
            "target_modules": sorted(spec.target_modules),
            "global_step": global_step_final, "local_step": local_step_final,
            "effective_config_digest": spec.identity,
            "parent_digest": sr.digest if sr is not None else None,
            "method": method, "preference_view_digest": view_digest,
        }
        binding_payload = nh._make_binding_payload(binding_body)
        _write_new_json(out_adapter / nh.BINDING_FILENAME, binding_payload)

        artifact_digest = digest(nh._files(out_adapter))
        saved_disk = load_file(str(weights_file), device="cpu")
        tensor_exact_save = (
            bool(saved_disk) and set(saved_disk.keys()) == set(final_sd.keys())
            and all(torch.equal(saved_disk[k].detach().cpu(), final_sd[k].detach().cpu()) for k in saved_disk))
        if not tensor_exact_save:
            _fail("SAVED_TENSOR_MISMATCH", "saved adapter safetensors differ from in-memory trained adapter tensors")

        # Fresh base reload and finite/reproduced logits + tensor equality.
        fresh_base = fresh_base_loader().to("cpu").float()
        fresh_peft = PeftModel.from_pretrained(fresh_base, str(out_adapter), is_trainable=False, local_files_only=True).eval()
        fresh_peft.config.use_cache = False
        loaded_sd = get_peft_model_state_dict(fresh_peft)
        tensor_exact_reload = (
            bool(loaded_sd) and set(loaded_sd.keys()) == set(saved_disk.keys())
            and all(torch.equal(loaded_sd[k].detach().cpu(), saved_disk[k].detach().cpu()) for k in saved_disk))
        reload_logits = _probe_logits(fresh_peft, probe_prompt_ids)
        finite_reload = all(bool(torch.isfinite(t).all().item()) for t in reload_logits)
        max_diff = _max_abs_tensor_diff(post_logits, reload_logits)
        reproduced = bool(tensor_exact_reload and finite_reload and max_diff <= 1e-5)
        if not reproduced:
            _fail("RELOAD_VERIFICATION_FAILED", f"fresh-base reload failed (diff={max_diff}, finite={finite_reload})")

        adapter_obj = nh.Adapter(
            path=str(out_adapter), artifact_digest=artifact_digest, base_digest=base_digest,
            tokenizer_digest=tok_digest, rank=int(spec.rank), alpha=int(spec.lora_alpha),
            target_modules=sorted(spec.target_modules), projections=list(spec.target_modules),
            weights_sha256=_sha256_file(weights_file), config_sha256=_sha256_file(config_file),
            tensor_count=len(saved_disk), trainable_parameters=int(trainable_count),
            effective_config_digest=spec.identity, global_step=global_step_final, local_step=local_step_final,
            parent_digest=sr.digest if sr is not None else None, binding_digest=binding_payload["digest"],
            reload_verified=True)
        adapter_obj.verify()  # 06C Adapter byte/binding/tensor verification on exported artifact

        reference_digest_field = ref_digest_before if ref_m is not None else None
        reference_policy_field = reference_policy_label

        avg_logp_val = True if method == "simpo" else (False if method in ("cpo", "dpo") else None)
        mv = {
            "checked_rows": ds_check["checked_rows"], "dataset_rows_matched": ds_check["dataset_rows_matched"],
            "batches_checked": ctx["mask_witness"]["batches_checked"],
            "all_prompts_masked": True, "all_eos_supervised": True, "no_truncation": True,
            "no_early_eos": True, "pair_prompt_context_identical": pair_methods,
            "batch_pair_ids_verified": True, "pre_training_batch_collator_checked": True,
        }
        loss_dir_block = {
            **{k: ld_pre[k] for k in (
                "direction_ok", "autograd_direction_verified", "objective_formula",
                "reference_policy", "cpo_alpha", "dloss_d_logp_chosen", "dloss_d_logp_rejected", "swap_identity_max_abs_err")},
            "manual_vs_native_loss_abs_diff": loss_formula_diff,
            "manual_vs_native_tolerance": formula_tol,
            "pre_probe": pre_probe, "post_probe": post_probe,
            "chosen_nll_delta": post_probe["chosen_nll"] - pre_probe["chosen_nll"],
            "score_margin_delta": post_probe["score_margin"] - pre_probe["score_margin"],
            "preference_loss_delta": post_probe["preference_loss"] - pre_probe["preference_loss"],
        }

        chosen_tokens = int(ctx["chosen_tokens"])
        consumed_ids = list(ctx["consumed_pair_ids"])
        unique_drawn = len(set(consumed_ids))
        consumed_token_seqs = ctx["chosen_token_seqs"]
        if len(consumed_token_seqs) != draws:
            _fail("TOKEN_SEQUENCE_COUNT_MISMATCH", "recorded supervised sequences count != budget_draws")

        wall = time.monotonic() - started
        receipt = PreferenceTrainReceipt(
            state="COMPLETE", method=method, project_id=pid_eff, view_digest=view_digest,
            sequence_kd_projection_digest=sequence_kd_projection_digest,
            source_preference_view_digest=source_preference_view_digest,
            spec_digest=spec.identity, route=ROUTE, trl_backend=trl_backend_label, trl_module_path=trl_module_path,
            base_digest=base_digest, base_identity_kind=base_identity_kind, tokenizer_digest=tok_digest,
            start_mode=start_mode_receipt, start_weights_digest=start_weights_digest, start_ref_digest=start_ref_digest,
            parent_step=int(parent_step), global_step=int(global_step_final), local_step=int(local_step_final),
            initial_step=0,
            max_steps=spec.max_steps, effective_batch_size=eff,
            per_device_train_batch_size=spec.per_device_train_batch_size,
            gradient_accumulation_steps=spec.gradient_accumulation_steps,
            actual_updates=spec.max_steps, seed=spec.seed, allow_sample_repeat=spec.allow_sample_repeat,
            zero_sample_repeat=(unique_drawn == draws),
            consumed_pair_ids=tuple(consumed_ids), consumed_pair_ids_digest=digest(consumed_ids),
            sample_order_digest=sample_order_digest,
            chosen_token_ids_digest=digest(consumed_token_seqs),
            supervised_token_ids_digest=digest(consumed_token_seqs),
            chosen_tokens=chosen_tokens,
            rejected_tokens=int(ctx["rejected_tokens"]) if pair_methods else 0,
            actual_tokens=chosen_tokens, rejected_branch_present=pair_methods,
            token_measure="CHOSEN_SUPERVISED_NEXT_TOKEN_POSITIONS",
            unique_pairs_drawn=unique_drawn, repeated_draws=draws - unique_drawn,
            loss_history=tuple(loss_history), learning_rates=tuple(learning_rates),
            all_losses_finite=True, all_gradients_finite=True,
            beta=spec.beta, cpo_alpha=spec.cpo_alpha, simpo_gamma=spec.simpo_gamma,
            label_smoothing=spec.label_smoothing, loss_type=spec.loss_type, average_log_prob=avg_logp_val,
            reference_policy=reference_policy_field, reference_policy_digest=reference_digest_field,
            reference_policy_frozen=reference_frozen,
            mask_verification=mv, loss_direction=loss_dir_block, consumption=consumption,
            reload={
                "verified": True, "finite": True, "reproduced": True, "tensor_exact_match": tensor_exact_reload,
                "max_abs_logit_diff": max_diff, "tolerance": 1e-5, "fresh_base_reload": True,
                "saved_tensors_exact_to_memory": tensor_exact_save, "native_hf_adapter_verify": True,
                "artifact_digest": artifact_digest,
            },
            base_unchanged=base_unchanged, frozen_digest=frozen_digest_before, adapter_moved=adapter_moved,
            pre_update_adapter_matches_start=pre_update_match,
            optimizer_reset=bool(ctx["optimizer_reset"]) and start_mode_receipt in ("base", "warm_start"),
            optimizer="adamw_torch", trainable_parameters=int(trainable_count),
            trainable_layout_digest=layout_digest, adapter_tensor_count=len(saved_disk),
            rank=spec.rank, alpha=spec.lora_alpha, target_modules=tuple(spec.target_modules),
            lora_dropout=spec.lora_dropout, max_length=spec.max_length, max_grad_norm=spec.max_grad_norm,
            warmup_steps=spec.warmup_steps, lr_scheduler_type=spec.lr_scheduler_type,
            learning_rate=spec.learning_rate, lora_alpha=spec.lora_alpha,
            artifact_digest=artifact_digest, adapter_digest=adapter_obj.digest, adapter_path=str(out_adapter),
            adapter=adapter_obj.to_dict(), admission_mode=admission_mode, verified_admission=verified_admission,
            evidence_scope=("CPU_FIXTURE" if not verified_admission else "CPU_ON_VERIFIED_ADMITTED_FIT"),
            execution_device="cpu", dtype="float32",
            precision_evidence="CPU_FP32_ONLY_NOT_FP16_OR_NF4", gpu_status="NOT_RUN",
            model_quality_status="NOT_EVALUATED", package_versions=_versions_dict(),
            wall_seconds=round(wall, 6),
            non_consumed_native_defaults=consumption.get("non_consumed_native_defaults", {}),
            runnable=False, training_authorized=False, candidate_only=True,
            holdout_read=False, independent_eval_read=False, adoption="NOT_DETERMINED",
        )
        _write_new_json(out_abs / "preference-receipt.json", receipt.to_dict())
        return PreferenceTrainResult(receipt=receipt, adapter=adapter_obj)
    except Exception:
        if out_created and not started_training:
            shutil.rmtree(out_abs, ignore_errors=True)
        raise


def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _versions_dict():
    return {k: _pkg_version(k) for k in ("torch", "transformers", "trl", "peft", "accelerate", "datasets")}


# ---------------------------------------------------------------------------
# D2 matched comparison: chosen-only SFT vs CPO; SimPO/DPO separately listed
# ---------------------------------------------------------------------------


def run_d2_comparison(
    view,
    *,
    output_root,
    params=None,
    sft_overrides=None,
    cpo_overrides=None,
    simpo_overrides=None,
    dpo_overrides=None,
    run_simpo=False,
    run_dpo=False,
    **train_kwargs,
):
    if not isinstance(view, PreferenceView):
        _fail("PREFERENCE_VIEW_REQUIRED", "run_d2_comparison requires a PreferenceView")
    root = Path(output_root).expanduser()
    if root.exists() or root.is_symlink():
        _fail("OUTPUT_ROOT_EXISTS", "output_root must be a fresh non-existing directory")
    root_abs = root.resolve()
    for label, p in (("model_dir", train_kwargs.get("model_dir")),):
        if p is not None:
            rp = Path(p).expanduser().resolve()
            if root_abs == rp or rp in root_abs.parents or root_abs in rp.parents:
                _fail("OUTPUT_OVERLAPS_INPUT", f"output_root overlaps {label}")
    if "output_dir" in train_kwargs:
        _fail("AMBIGUOUS_OUTPUT", "do not pass output_dir to run_d2_comparison; pass output_root")

    sft_spec, cpo_spec = _compile_d2_pair_specs(params, sft_overrides, cpo_overrides)
    if (view.project_id is not None and sft_spec.project_id is not None and sft_spec.project_id != view.project_id):
        _fail("CROSS_PROJECT_VIEW", "sft_spec project_id differs from view project_id")

    root_abs.mkdir(parents=True, exist_ok=False)
    sft_res = train_preference(view, sft_spec, output_dir=str(root_abs / "chosen_only_sft"), **train_kwargs)
    cpo_res = train_preference(view, cpo_spec, output_dir=str(root_abs / "cpo"), **train_kwargs)
    s_r, c_r = sft_res.receipt, cpo_res.receipt

    ordered_ids = list(view.sample_order)
    budget_draws = s_r.max_steps * s_r.effective_batch_size
    expected_draws = [ordered_ids[i % len(ordered_ids)] for i in range(budget_draws)]
    order_eq = (s_r.consumed_pair_ids == c_r.consumed_pair_ids)
    expected_eq = (list(s_r.consumed_pair_ids) == expected_draws)
    chosen_tok_eq = (s_r.chosen_token_ids_digest == c_r.chosen_token_ids_digest)
    start_eq = (s_r.start_weights_digest == c_r.start_weights_digest and s_r.base_digest == c_r.base_digest
                and s_r.start_mode == c_r.start_mode)
    budget_eq = all(getattr(s_r, f) == getattr(c_r, f) for f in
                    ("max_steps", "effective_batch_size", "per_device_train_batch_size", "gradient_accumulation_steps", "seed"))
    zero_rep_ok = (s_r.zero_sample_repeat and c_r.zero_sample_repeat) if not s_r.allow_sample_repeat else True

    matched_controls = {
        "same_sample_order": bool(order_eq and expected_eq),
        "consumed_pair_ids_equal": bool(order_eq),
        "consumed_pair_ids_match_view_order": bool(expected_eq),
        "consumed_pair_ids_digest": s_r.consumed_pair_ids_digest,
        "chosen_supervised_token_ids_equal": bool(chosen_tok_eq),
        "chosen_tokens_equal": s_r.chosen_tokens == c_r.chosen_tokens,
        "chosen_tokens_sft": s_r.chosen_tokens, "chosen_tokens_cpo": c_r.chosen_tokens,
        "effective_batch_size": s_r.effective_batch_size, "max_steps": s_r.max_steps,
        "per_device_train_batch_size": s_r.per_device_train_batch_size,
        "gradient_accumulation_steps": s_r.gradient_accumulation_steps,
        "budget_draws_per_arm": budget_draws,
        "unique_pairs_in_view": len(view.rows),
        "zero_sample_repeat": bool(s_r.zero_sample_repeat and c_r.zero_sample_repeat),
        "zero_repeat_required_and_met": bool(zero_rep_ok),
        "same_start_weights": bool(start_eq), "start_weights_digest": s_r.start_weights_digest,
        "start_mode": s_r.start_mode, "same_base_digest": s_r.base_digest == c_r.base_digest,
        "same_seed": s_r.seed == c_r.seed, "same_learning_rate": s_r.learning_rate == c_r.learning_rate,
        "learning_rate": s_r.learning_rate, "warmup_steps": s_r.warmup_steps,
        "same_matched_budget": bool(budget_eq),
        "unique_pairs_in_sft_draw": s_r.unique_pairs_drawn, "unique_pairs_in_cpo_draw": c_r.unique_pairs_drawn,
    }
    if not (matched_controls["same_sample_order"] and matched_controls["consumed_pair_ids_equal"]
            and matched_controls["chosen_supervised_token_ids_equal"] and matched_controls["same_start_weights"]
            and matched_controls["same_base_digest"] and matched_controls["zero_repeat_required_and_met"]
            and matched_controls["same_matched_budget"]):
        _fail("MATCHED_CONTROL_VERIFICATION_FAILED", "post-training matched arm verification failed",
              controls=matched_controls)

    # Separate method statuses: SimPO and DPO NEVER merge into primary D2 pair arms.
    simpo_base = {
        "method": "simpo", "listed_separately": True, "in_primary_d2_pair": False,
        "implementation": "trl.experimental.cpo.CPOTrainer(loss_type='simpo', cpo_alpha=0.0)",
        "r41_trigger_condition": "CPO_GAIN_OR_LENGTH_BIAS_ON_DEV_E1", "r41_trigger_met": False,
        "quality_status": "NOT_EVALUATED", "gpu_status": "NOT_RUN",
        "reference_policy": "NONE_REFERENCE_FREE",
    }
    dpo_base = {
        "method": "dpo", "listed_separately": True, "in_primary_d2_pair": False,
        "implementation": "trl.DPOTrainer(loss_type=['sigmoid'])",
        "reference_policy_requirement": "FROZEN_PLAIN_REFERENCE_MODEL", "quality_status": "NOT_EVALUATED",
        "gpu_status": "NOT_RUN", "dpo_reference_policy_note": "reference model is independent of CPO (reference-free)",
    }

    if run_simpo:
        s_params = {k: getattr(sft_spec, k) for k in _COMMON_SIMPO_DPO_FROM_SFT}
        s_params.update(simpo_overrides or {})
        try:
            s_spec = compile_preference_spec("simpo", s_params)
            s_res = train_preference(view, s_spec, output_dir=str(root_abs / "simpo_separate_probe"), **train_kwargs)
            simpo_entry = {
                **simpo_base, "run_status": "CPU_FIXTURE_VERIFIED", "engineering_probe_only": True,
                "reason": "explicit CPU engineering probe requested; does not establish R41 quality trigger",
                "probe_receipt_digest": s_res.receipt.digest, "probe_adapter_digest": s_res.adapter.digest,
                "probe_receipt": s_res.receipt.to_dict(), "probe_adapter": s_res.adapter.to_dict(),
            }
        except PreferenceTrainError as exc:
            simpo_entry = {
                **simpo_base, "run_status": "BLOCKED", "error_code": exc.code, "error_message": str(exc)[:300],
                "probe_receipt_digest": None,
            }
    else:
        simpo_entry = {
            **simpo_base, "run_status": "NOT_RUN", "engineering_probe_only": False,
            "reason": "R41 SimPO is conditional on CPO gain or length-bias evidence; not run in primary D2",
            "probe_receipt_digest": None,
        }

    if run_dpo:
        d_params = {k: getattr(sft_spec, k) for k in _COMMON_SIMPO_DPO_FROM_SFT}
        d_params.update(dpo_overrides or {})
        try:
            d_spec = compile_preference_spec("dpo", d_params)
            d_res = train_preference(view, d_spec, output_dir=str(root_abs / "dpo_separate_probe"), **train_kwargs)
            dpo_entry = {
                **dpo_base, "run_status": "CPU_FIXTURE_VERIFIED", "engineering_probe_only": True,
                "reason": "explicit CPU engineering probe requested; separate from primary CPO comparison",
                "probe_receipt_digest": d_res.receipt.digest, "probe_adapter_digest": d_res.adapter.digest,
                "probe_receipt": d_res.receipt.to_dict(), "probe_adapter": d_res.adapter.to_dict(),
            }
        except PreferenceTrainError as exc:
            dpo_entry = {
                **dpo_base, "run_status": "BLOCKED", "error_code": exc.code, "error_message": str(exc)[:300],
                "probe_receipt_digest": None,
            }
    else:
        dpo_entry = {
            **dpo_base, "run_status": "NOT_RUN", "engineering_probe_only": False,
            "reason": "DPO is a separate comparison (R5.3/R41.1), not part of the chosen-only SFT vs CPO pair",
            "probe_receipt_digest": None,
        }

    def _arm_entry(method, res):
        return {
            "method": method, "arm_status": "CPU_FIXTURE_VERIFIED", "gpu_status": "NOT_RUN",
            "implementation": res.receipt.trl_backend,
            "receipt_digest": res.receipt.digest, "receipt": res.receipt.to_dict(),
            "adapter_digest": res.adapter.digest, "adapter_artifact_digest": res.adapter.artifact_digest,
            "adapter": res.adapter.to_dict(),
            "model": {
                "kind": "Adapter", "port_type": "ModelRef", "role": "student",
                "candidate_only": True, "path": res.adapter.path, "artifact_digest": res.adapter.artifact_digest,
            },
        }

    ev_scope = "CPU_FIXTURE" if not view.verified_admission else "CPU_ON_VERIFIED_ADMITTED_FIT"
    return PreferenceD2Report(
        project_id=view.project_id, view_digest=view.digest,
        preference_view={
            "port_type": "PreferenceView", "kind": "PreferenceView", "role": "FIT", "view": "FIT_PREFERENCE",
            "digest": view.digest, "rows": len(view.rows), "counts_by_direction": view.counts_by_direction,
            "sample_order_digest": view.sample_order_digest,
        },
        start={
            "start_mode": s_r.start_mode, "start_weights_digest": s_r.start_weights_digest,
            "start_ref_digest": s_r.start_ref_digest, "base_digest": s_r.base_digest,
            "tokenizer_digest": s_r.tokenizer_digest,
        },
        arms={"chosen_only_sft": _arm_entry("chosen_only_sft", sft_res), "cpo": _arm_entry("cpo", cpo_res)},
        matched_controls=matched_controls,
        separate_method_status={"simpo": simpo_entry, "dpo": dpo_entry},
        package_versions=_versions_dict(), evidence_scope=ev_scope,
    )
