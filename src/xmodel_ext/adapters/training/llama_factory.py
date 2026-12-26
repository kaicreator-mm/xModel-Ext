"""R6 06F isolated LLaMA-Factory backend adapter: EffectiveConfig -> argv+YAML -> Receipt.

Boundary and safety invariants
------------------------------
- Pure ``compile`` never touches the filesystem, never probes processes, never imports
  torch/transformers, and never launches training. It projects a verified 04B
  ``EffectiveConfig`` (``backend='llama_factory'``) into a deterministic ``argv`` list
  (never a shell string), an isolated LLaMA-Factory SFT YAML mapping and ``env``.
- ``preflight`` is observation/verification only. It runs bounded read-only metadata and
  LLaMA-Factory ``get_train_args`` parser subprocesses with ``shell=False``, controlled
  argv/env/cwd/timeout/cancel, offline flags and an empty working directory. It never
  starts training and never creates ``attempt_dir``.
- ``execute`` is never triggered automatically (module import, compile and preflight do
  not call it, and nothing here registers handlers into 06A or supervisor). ``execute``
  additionally requires literal ``allow_launch=True``; otherwise it persists and returns
  a ``BLOCKED`` Receipt with ``code='EXPLICIT_LAUNCH_REQUIRED'`` and ``launched=False``.
- Isolation: every run uses a fresh NEW_ATTEMPT_ONLY ``attempt_dir`` (refuses an existing
  path), private ``dataset_dir`` containing only our materialized FIT Alpaca JSON and
  ``dataset_info.json``, private HF/torch/tmp/cache directories, offline env built from
  scratch (never inheriting ``os.environ``, proxy settings or credential variables),
  ``trust_remote_code=False`` and ``val_size=0``/``do_eval=False``/``eval_strategy='no'``.
  Child env never contains proxy URLs, HF tokens, API keys or caller ``PATH``.
- Config consumption is proven, never assumed: before launch the target environment's
  own ``llamafactory.hparams.get_train_args`` parses the exact YAML in a subprocess and
  ``verify_backend_consumption`` type-strictly verifies every EffectiveConfig parameter
  and fixed target plus runtime/safety bindings. Any parser rejection, dropped parameter,
  value/type drift (including int 0 vs float 0.0) or safety deviation blocks launch with
  ``failure_category='CONFIG_DEVIATION'`` and ``launched=False``.
- Post-run success requires exit_code==0, unchanged YAML bytes, native
  ``trainer_state.json`` with finite losses and exact ``global_step == max_steps``, no
  ``eval_*`` history entries, PEFT ``adapter_config.json`` matching rank/alpha/dropout/
  target_modules, valid non-symlink safetensors artifacts and final hash re-checks.
  Backend consumption receipt evidence digest commits to native output file hashes.
  Receipts never grant execution authority (``runnable=False``,
  ``training_authorized=False``) and never read holdout/Test data (``holdout_read=False``).
- ``BLOCKED`` receipts are guaranteed by construction to have ``launched=False`` and
  ``exit_code=None`` (training process was never spawned). Probe subprocess results are
  recorded separately in ``probe_runs``; ``exit_code`` on a Receipt always refers to the
  training command (or is None if training never started).
- Evidence classes: ``module_paths`` non-empty marks ``FIXTURE_MODULE_OVERRIDE`` (used by
  deterministic fixture doubles), custom ``argv_prefix`` marks ``CUSTOM_ARGV_LAUNCHER``;
  only standard interpreter/CLI without overrides is ``RUNTIME_ENVIRONMENT``. Fixture
  PASS is never real LLaMA-Factory evidence.
- HF/TRL/native adapters and 04B ``config.py`` are not modified or downgraded here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import ctypes
import hashlib
from math import isfinite
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

from ...contracts import canonical, digest, loads
from ...contracts.recipe import FieldError
from ...contracts.studio import EffectiveConfig
from .config import FORBIDDEN_AUTHORITY_KEYS, HYMT_PROFILES, LORA_TARGET_GROUPS
from .native import write_exclusive_bytes, write_exclusive_json

LLAMA_FACTORY_ADAPTER_VERSION = "r6-06f-llama-factory-adapter-v1"
PLAN_SCHEMA = "xmodel.r6.isolated-command-plan.v1"
PREFLIGHT_SCHEMA = "xmodel.r6.isolated-preflight.v1"
RECEIPT_SCHEMA = "xmodel.r6.isolated-backend-receipt.v1"
SUPPORT_SCHEMA = "xmodel.r6.isolated-backend-support.v1"

RECEIPT_FILENAME = "isolated-backend-receipt.json"
PLAN_FILENAME = "isolated-command-plan.json"
PREFLIGHT_FILENAME = "isolated-preflight.json"
YAML_FILENAME = "llama-factory-sft.yaml"
DATASET_FILENAME = "fit_dataset.json"
DATASET_INFO_FILENAME = "dataset_info.json"
DEFAULT_DATASET_NAME = "xmodel_fit_sft"
JSON_MARKER = "__XMODEL_ISOLATED_JSON__"

MAX_DATASET_BYTES = 64 * 1024 * 1024
MAX_DATASET_ROWS = 100000
MAX_FIELD_CHARS = 65536
MAX_CONFIG_JSON_BYTES = 2 * 1024 * 1024
MAX_LOCK_BYTES = 16 * 1024 * 1024
MAX_PROBE_TAIL_BYTES = 4 * 1024 * 1024
MAX_LOG_HASH_BYTES = 16 * 1024 * 1024
MAX_LOG_TAIL_BYTES = 8192
MAX_LOG_PAGE_BYTES = 1024 * 1024
MAX_RECEIPT_BYTES = 32 * 1024 * 1024
MAX_TRAINER_STATE_BYTES = 64 * 1024 * 1024
MAX_TRAIN_RESULTS_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_CHILD_LOG_BYTES = 128 * 1024 * 1024
MAX_HISTORY_ITEMS = 1000
MAX_FAILURE_ITEMS = 64

RECEIPT_STATUSES = frozenset({"SUCCEEDED", "FAILED", "CANCELLED", "BLOCKED"})
FAILURE_CATEGORIES = frozenset({
    "NONE", "CLI_MISSING", "VERSION_LOCK", "COMBINATION_DISABLED",
    "CONFIG_DEVIATION", "DATA_ADMISSION", "MODEL_ADMISSION", "RESOURCE",
    "LAUNCH_ADMISSION", "SPAWN_ERROR", "NONZERO_EXIT", "CANCELLED",
    "TIMEOUT", "RESULT_READBACK", "WORKER_CHECK",
})

GENERAL_SFT_MODEL_TYPES = frozenset({"qwen3", "gpt2"})
HYMT_MODEL_TYPES = frozenset({"hunyuan_v1_dense", "hunyuan_v1_moe", "hunyuan"})

_FORBIDDEN_EXE_SUFFIXES = (".cmd", ".bat", ".ps1")
_VERSION_PIN_RE = re.compile(r"\d[A-Za-z0-9.!+_-]{0,63}\Z")
_TEMPLATE_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_DATASET_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_NONFINITE_JSON_RE = re.compile(r"(?<![A-Za-z0-9_])(NaN|-?Infinity)(?![A-Za-z0-9_])")
_OOM_HINT_RE = re.compile(r"out of memory|outofmemoryerror|cuda error: out of memory", re.I)

# 04B static informational placeholders superseded by live 06F preflight checks.
# All other explicit method/memory/quantization hold codes below remain enforced.
_HONORED_RESOURCE_BLOCKERS = frozenset({
    "ESTIMATED_MEMORY_EXCEEDS_AVAILABLE_VRAM", "ESTIMATED_MEMORY_EXCEEDS_AVAILABLE_RAM",
})
_HONORED_COMBINATION_BLOCKERS = frozenset({
    "BACKEND_OUTSIDE_METHOD_DECLARED_CANDIDATES", "SELECTED_BACKEND_NOT_BOUND_TO_METHOD_DEFAULT",
    "BITSANDBYTES_NF4_BACKEND_UNVERIFIED", "NATIVE_4BIT_KERNEL_AND_BACKWARD_UNVERIFIED",
})

_ASSESSMENT_CATEGORY = {
    "HYMT_COMBINATION_UNVERIFIED": "COMBINATION_DISABLED",
    "MODEL_FAMILY_UNVERIFIED": "COMBINATION_DISABLED",
    "FULL_SFT_UNVERIFIED": "COMBINATION_DISABLED",
    "QUANTIZATION_UNVERIFIED": "COMBINATION_DISABLED",
    "OPTIMIZER_UNVERIFIED": "COMBINATION_DISABLED",
    "BF16_UNVERIFIED_ON_LF": "COMBINATION_DISABLED",
    "CUDA_FP32_UNVERIFIED_ON_LF": "COMBINATION_DISABLED",
    "CUDA_CAPABILITY_UNVERIFIED": "COMBINATION_DISABLED",
    "ESTIMATED_MEMORY_EXCEEDS_AVAILABLE_VRAM": "RESOURCE",
    "ESTIMATED_MEMORY_EXCEEDS_AVAILABLE_RAM": "RESOURCE",
    "BACKEND_OUTSIDE_METHOD_DECLARED_CANDIDATES": "COMBINATION_DISABLED",
    "SELECTED_BACKEND_NOT_BOUND_TO_METHOD_DEFAULT": "COMBINATION_DISABLED",
    "BITSANDBYTES_NF4_BACKEND_UNVERIFIED": "COMBINATION_DISABLED",
    "NATIVE_4BIT_KERNEL_AND_BACKWARD_UNVERIFIED": "COMBINATION_DISABLED",
    "METHOD_ADAPTATION_REQUIREMENT": "COMBINATION_DISABLED",
}

_LOG_STREAM_FILES = {
    "stdout": "logs/train.stdout.log",
    "stderr": "logs/train.stderr.log",
    "config_inspect_stdout": "logs/config-inspect.stdout.log",
    "config_inspect_stderr": "logs/config-inspect.stderr.log",
    "runtime_probe_stdout": "logs/runtime-probe.stdout.log",
    "runtime_probe_stderr": "logs/runtime-probe.stderr.log",
}

_SECRET_PATTERNS = (
    (re.compile(r"hf_[A-Za-z0-9]{10,}"), "hf_[REDACTED]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{8,}"), "sk-[REDACTED]"),
    (re.compile(r"(?i)\b(token|api[_-]?key|secret|password|authorization|credential)\b(\s*[=:]\s*)([^\s,;\"']{3,})"),
     lambda m: m.group(1) + m.group(2) + "[REDACTED]"),
    (re.compile(r"(://)[^/\s@]+@"), r"\1[REDACTED]@"),
)


def _redact_text(text):
    out = str(text)
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


class IsolatedBackendError(FieldError):
    """ValueError/ContractError-compatible 06F contract or integrity rejection."""

    def __init__(self, code, reason, *, field="isolated_backend", details=None):
        super().__init__(field, reason, None, code=str(code))
        self.details = _json_copy(details or {}, "error details")
        self.code = str(code)

    def to_dict(self):
        body = super().to_dict()
        body["details"] = _json_copy(self.details, "error details")
        body["training_authorized"] = False
        return body


def _yaml_module():
    try:
        import yaml
    except ImportError as exc:
        raise IsolatedBackendError("YAML_BACKEND_UNAVAILABLE", "PyYAML is required for isolated YAML serialization") from exc
    return yaml


def _json_copy(value, label="value"):
    try:
        raw = canonical(value)
    except (TypeError, ValueError) as exc:
        raise IsolatedBackendError("NON_CANONICAL_JSON", label + " must be finite canonical JSON") from exc
    return loads(raw.decode("utf-8"))


def _assert_finite_tree(value, label="value", depth=0):
    if depth > 64:
        raise ValueError(label + " nesting too deep")
    if type(value) is float:
        if not isfinite(value):
            raise ValueError(label + " contains non-finite float")
    elif type(value) is dict:
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(label + " object keys must be strings")
            _assert_finite_tree(v, label, depth + 1)
    elif type(value) in (list, tuple):
        for item in value:
            _assert_finite_tree(item, label, depth + 1)
    elif value is not None and type(value) not in (int, str, bool):
        raise ValueError(label + " contains unsupported type " + type(value).__name__)
    return True


def _is_strict_int(value):
    return type(value) is int


def _is_number(value):
    return type(value) in (int, float) and isfinite(value)


def _values_equal(expected, observed):
    """Type-strict equality matching 04B consumption semantics (bool is never int)."""
    if type(expected) is bool or type(observed) is bool:
        return type(expected) is type(observed) and expected == observed
    if type(expected) is int:
        return type(observed) is int and expected == observed
    if type(expected) is float:
        return type(observed) in (int, float) and isfinite(observed) and float(observed) == expected
    try:
        return canonical(expected) == canonical(observed)
    except (TypeError, ValueError):
        return False


def _validate_version_pin(value, label="version_pin"):
    if value is None or value == "":
        return None
    if not isinstance(value, str) or value != value.strip() or not _VERSION_PIN_RE.fullmatch(value):
        raise IsolatedBackendError("INVALID_VERSION_PIN", label + " must be one exact version like 0.9.3, never a range or wildcard")
    return value


def _validate_timeout(value, label, *, lo=0.05, hi=86400.0):
    if not _is_number(value) or not (lo <= float(value) <= hi):
        raise IsolatedBackendError("INVALID_TIMEOUT", f"{label} must be a finite number in [{lo}, {hi}]", field=label)
    return float(value)


def _validate_exe_path(value, label, *, require_abs=True):
    if isinstance(value, Path):
        value = str(value)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise IsolatedBackendError("INVALID_EXECUTABLE_PATH", label + " must be a non-empty path string", field=label)
    if any(ord(ch) < 32 for ch in value) or "://" in value:
        raise IsolatedBackendError("INVALID_EXECUTABLE_PATH", label + " contains forbidden characters", field=label)
    if value.lower().endswith(_FORBIDDEN_EXE_SUFFIXES):
        raise IsolatedBackendError("FORBIDDEN_EXECUTABLE_WRAPPER", label + " must be a real binary, never .cmd/.bat/.ps1 shell wrappers", field=label)
    expanded = os.path.expanduser(value)
    if require_abs and not os.path.isabs(expanded):
        raise IsolatedBackendError("INVALID_EXECUTABLE_PATH", label + " must be an absolute executable path (no PATH lookup)", field=label)
    return os.path.abspath(expanded)


def _abs_local_path(value, label, *, require_abs=False):
    if isinstance(value, Path):
        value = str(value)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise IsolatedBackendError("LOCAL_PATH_REQUIRED", label + " must be a non-empty local path", field=label)
    if "://" in value or value.startswith(("\\\\", "//")) or any(ord(ch) < 32 for ch in value):
        raise IsolatedBackendError("LOCAL_PATH_REQUIRED", label + " must be a local path (no URLs or UNC network shares)", field=label)
    expanded = os.path.expanduser(value)
    if require_abs and not os.path.isabs(expanded):
        raise IsolatedBackendError("LOCAL_PATH_REQUIRED", label + " must be absolute", field=label)
    return os.path.abspath(expanded)


def _is_inside(child, parent):
    c = os.path.normcase(os.path.abspath(str(child)))
    p = os.path.normcase(os.path.abspath(str(parent)))
    try:
        return os.path.commonpath([c, p]) == p
    except ValueError:
        return False


def _sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read_regular_bytes(path, max_bytes, label):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError(label + " must be an existing regular non-symlink file")
    size = p.stat().st_size
    if size > max_bytes:
        raise ValueError(label + " exceeds bounded size limit")
    raw = p.read_bytes()
    if len(raw) != size:
        raise ValueError(label + " changed size while reading")
    return raw


def _read_tail_text(path, max_bytes):
    try:
        p = Path(path)
        if not p.is_file() or p.is_symlink():
            return ""
        size = p.stat().st_size
        with p.open("rb") as stream:
            if size > max_bytes:
                stream.seek(size - max_bytes)
            return stream.read(max_bytes).decode("utf-8", errors="replace")
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# Support matrix: general small-model SFT candidate and separate Hy-MT section.
# ---------------------------------------------------------------------------


def hy_mt_native_reference():
    """Static Hy-MT native contract reference (metadata only; never executed by 06F).

    Grounded in PR97 ``workflow/hymt.py`` (62a2f60) and 04B ``config.py`` constants.
    06F does not execute this native route (owned by 06C) and never falls back to it.
    """
    body = {
        "route_owner": "06C Native HF / hymt_hf route (separate from LLaMA-Factory 06F)",
        "backend": "hymt_hf",
        "model_types": sorted(HYMT_MODEL_TYPES),
        "architectures": ["HunYuanDenseV1ForCausalLM"],
        "profiles": {k: dict(v) for k, v in HYMT_PROFILES.items()},
        "pr97_seed_minimum": 1,
        "r6_06c_loop_seed_minimum": 0,
        "seed_note": "PR97 hymt.options required seed>=1; R6 06C native_hf loop (adapters/training/config.py, concurrent 06C) admits seed=0",
        "even_accumulation_required": True,
        "target_groups": {k: list(v) for k, v in LORA_TARGET_GROUPS.items()},
        "directions": ["zh-my", "my-zh"],
        "prompt_and_mask_contract": (
            "PR97 hymt.py encode(): model chat_template with translation instruction prefix, "
            "prompt tokens masked to -100, target and terminal EOS supervised; "
            "seed>=1 and even accumulation for balanced zh-my/my-zh micro-batches"
        ),
        "executable_by_06f": False,
        "automatic_fallback_target": False,
    }
    return body


def isolated_backend_support_catalog():
    """Deterministic static 06F support matrix (never grants execution authority)."""
    general = {
        "support_family": "general_sft",
        "candidate_model_types": sorted(GENERAL_SFT_MODEL_TYPES),
        "candidate_adaptation": ["lora"],
        "candidate_quantization": ["none"],
        "candidate_optimizers": ["adamw_torch"],
        "candidate_precision": {
            "cpu": ["float32"],
            "cuda": ["float16 (compute_capability >= 7.0)"],
        },
        "qualification": "CANDIDATE_REQUIRES_RUNTIME_PREFLIGHT_PROOF",
        "enabled_for_candidate_combinations": True,
        "in_default_menu": False,
        "in_recommendations": False,
        "requires": [
            "local safetensors model without auto_map and tokenizer files",
            "explicit model_type from local config.json in candidate allowlist",
            "explicit LLaMA-Factory template binding (never guessed across versions)",
            "exact llamafactory version_pin (and optional lock_file) matching live probe",
            "pre-launch LLaMA-Factory get_train_args readback matching every parameter",
            "literal allow_launch=True at explicit execute call",
        ],
        "real_llama_factory_verified": False,
        "quality_proven": False,
    }
    hy_mt = {
        "support_family": "hy_mt",
        "listed_separately": True,
        "llama_factory": {
            "enabled": False,
            "status": "UNVERIFIED_DISABLED",
            "model_types": sorted(HYMT_MODEL_TYPES),
            "code": "HYMT_COMBINATION_UNVERIFIED",
            "failure_category": "COMBINATION_DISABLED",
            "in_default_menu": False,
            "unproven": [
                "LLaMA-Factory template name and chat template prefix/EOS parity with PR97 hymt.zh-my encoder",
                "prompt mask and EOS supervision equivalence on HunYuanDenseV1",
                "bidirectional balanced sampling and even-accumulation semantics",
                "seven-projection / target_modules coverage parity",
                "1.8B FP16 LoRA and 7B NF4 QLoRA profile compatibility on LLaMA-Factory",
            ],
            "fallback_to_hf_automatic": False,
            "note": "R5.5 verifies common general small-model SFT first; Hy-MT LLaMA-Factory compatibility is judged separately. Unverified here means hard-disabled, never auto-downgraded to HF.",
        },
        "native_hf_reference": hy_mt_native_reference(),
    }
    disabled = [
        {"rule": "full parameter SFT on LLaMA-Factory", "enabled": False, "code": "FULL_SFT_UNVERIFIED"},
        {"rule": "NF4/INT8/QLoRA or quantized base load on LLaMA-Factory", "enabled": False, "code": "QUANTIZATION_UNVERIFIED"},
        {"rule": "adamw_8bit or non-adamw_torch optimizer on LLaMA-Factory", "enabled": False, "code": "OPTIMIZER_UNVERIFIED"},
        {"rule": "CUDA BF16 or CUDA FP32 on LLaMA-Factory", "enabled": False, "code": "BF16_UNVERIFIED_ON_LF / CUDA_FP32_UNVERIFIED_ON_LF"},
        {"rule": "model_type outside general_sft candidate allowlist", "enabled": False, "code": "MODEL_FAMILY_UNVERIFIED"},
        {"rule": "any Hy-MT model on LLaMA-Factory", "enabled": False, "code": "HYMT_COMBINATION_UNVERIFIED"},
    ]
    body = {
        "schema": SUPPORT_SCHEMA,
        "adapter_version": LLAMA_FACTORY_ADAPTER_VERSION,
        "backend": "llama_factory",
        "general_sft": general,
        "hy_mt": hy_mt,
        "disabled_combinations": disabled,
        "hf_isolation": {
            "modifies_hf_config_compiler": False,
            "modifies_native_hf_adapters": False,
            "auto_registers_06a_handlers": False,
            "silent_hf_fallback": False,
        },
        "runnable": False,
        "training_authorized": False,
    }
    return {**body, "catalog_digest": digest(body)}


def isolated_failure_mapping():
    """Machine-readable failure taxonomy for acceptance evidence and callers."""
    table = {
        "SUCCEEDED": {"status": "SUCCEEDED", "failure_category": "NONE", "codes": ["OK"], "training_spawned": True},
        "CLI_MISSING": {
            "status": "BLOCKED", "failure_category": "CLI_MISSING",
            "codes": ["CLI_MISSING", "CLI_PROBE_FAILED", "CLI_PROBE_TIMEOUT", "RUNTIME_DEPENDENCY_MISSING"],
            "training_spawned": False,
            "meaning": "python/cli executable absent, wrapper script refused, llamafactory module missing, or probe failed before training",
        },
        "VERSION_LOCK": {
            "status": "BLOCKED", "failure_category": "VERSION_LOCK",
            "codes": ["VERSION_LOCK_REQUIRED", "VERSION_LOCK_MISMATCH", "VERSION_LOCK_FILE_MISSING"],
            "status_note": "BLOCKED before launch; FAILED (VERSION_LOCK_MISMATCH) if lock file changes during run",
            "training_spawned": "False (or True only for lock tamper during run)",
            "meaning": "exact llamafactory version_pin or lock file entry missing/mismatched against live isolated probe",
        },
        "COMBINATION_DISABLED": {
            "status": "BLOCKED", "failure_category": "COMBINATION_DISABLED",
            "codes": sorted(k for k, v in _ASSESSMENT_CATEGORY.items() if v == "COMBINATION_DISABLED"),
            "training_spawned": False,
            "meaning": "unverified or disallowed backend/method/architecture/precision combination; never silently downgraded",
        },
        "RESOURCE": {
            "status": "BLOCKED", "failure_category": "RESOURCE",
            "codes": sorted(_HONORED_RESOURCE_BLOCKERS) + ["LOG_LIMIT_EXCEEDED"],
            "training_spawned": False,
            "meaning": "compile-time memory estimate exceeded or bounded child log limit exceeded",
        },
        "LAUNCH_ADMISSION": {
            "status": "BLOCKED", "failure_category": "LAUNCH_ADMISSION",
            "codes": ["EXPLICIT_LAUNCH_REQUIRED", "WORKDIR_NOT_EMPTY"],
            "training_spawned": False,
            "meaning": "preflight passed or path unsafe, but explicit launch confirmation/workdir invariant not satisfied",
        },
        "DATA_ADMISSION": {
            "status": "BLOCKED", "failure_category": "DATA_ADMISSION",
            "codes": ["DATA_ROLE_NOT_TRAINABLE", "DATASET_INVALID"],
            "training_spawned": False,
            "meaning": "non-FIT role/split or invalid/oversized dataset rejected before launch",
        },
        "MODEL_ADMISSION": {
            "status": "BLOCKED", "failure_category": "MODEL_ADMISSION",
            "codes": [
                "MODEL_PATH_INVALID", "MODEL_CONFIG_MISSING", "MODEL_CONFIG_INVALID",
                "REMOTE_CODE_FORBIDDEN", "ENCODER_DECODER_UNSUPPORTED", "MODEL_WEIGHTS_MISSING",
                "TOKENIZER_MISSING", "TARGET_LAYOUT_UNSUPPORTED", "TARGET_LAYOUT_PROBE_FAILED",
                "MODEL_MUTATED_BEFORE_SPAWN",
            ],
            "training_spawned": False,
            "meaning": "local model/config/tokenizer/safetensors/target layout failed admission or model changed before spawn (TOCTOU)",
        },
        "SPAWN_ERROR": {
            "status": "BLOCKED_OR_FAILED", "failure_category": "SPAWN_ERROR",
            "codes": ["SPAWN_FAILED", "WORKER_CHECK_ABORTED"],
            "training_spawned": "depends_on_stage",
            "meaning": "Popen failed before child start (BLOCKED) or worker check callback aborted execution (FAILED/CANCELLED by exception)",
        },
        "NONZERO_EXIT": {
            "status": "FAILED", "failure_category": "NONZERO_EXIT",
            "codes": ["NONZERO_EXIT"],
            "training_spawned": True,
            "meaning": "training child exited with non-zero exit_code; actual exit_code and partial native readback preserved",
        },
        "CANCELLED": {
            "status": "CANCELLED", "failure_category": "CANCELLED",
            "codes": ["RUN_CANCELLED"],
            "training_spawned": "true_if_after_training_spawn_else_false",
            "meaning": "cancel_event set or DagRunCancelled from check(); process tree terminated and reaped",
        },
        "TIMEOUT": {
            "status": "FAILED", "failure_category": "TIMEOUT",
            "codes": ["RUN_TIMEOUT"],
            "training_spawned": True,
            "meaning": "training exceeded timeout_seconds; timed_out=True and process tree terminated and reaped",
        },
        "CONFIG_DEVIATION": {
            "status": "BLOCKED_BEFORE_LAUNCH_OR_FAILED_AFTER_SPAWN", "failure_category": "CONFIG_DEVIATION",
            "codes": [
                "LLAMA_FACTORY_CONFIG_REJECTED", "CONFIG_INSPECT_FAILED", "CONFIG_INSPECT_TIMEOUT",
                "CONFIG_INSPECT_INVALID", "YAML_MUTATED_DURING_INSPECTION", "DATASET_DIGEST_MISMATCH",
                "PARAMETER_NOT_CONSUMED", "PARAMETER_CONSUMPTION_MISMATCH",
                "RUNTIME_BINDING_MISMATCH", "BACKEND_SAFETY_CONFIG_DEVIATION", "MODEL_BINDING_MISMATCH",
                "CONSUMPTION_IDENTITY_MISMATCH", "YAML_READBACK_MISMATCH", "YAML_MUTATED_DURING_RUN",
                "ARTIFACT_CONFIG_MISMATCH",
            ],
            "training_spawned": "False when BLOCKED (pre-launch); True when FAILED after exit_code==0",
            "meaning": "parser/YAML/runtime binding/safety/dataset deviation before launch (BLOCKED) or on-disk YAML/adapter/dataset deviation after exit 0 (FAILED, exit_code preserved)",
        },
        "RESULT_READBACK": {
            "status": "FAILED", "failure_category": "RESULT_READBACK",
            "codes": [
                "OUTPUT_DIR_INVALID", "TRAINER_STATE_MISSING", "TRAINER_STATE_INVALID",
                "TRAINER_STEP_MISMATCH", "NONFINITE_METRIC", "UNEXPECTED_EVAL_OBSERVED",
                "ARTIFACT_MISSING", "ARTIFACT_INVALID", "TRAIN_RESULTS_INVALID",
            ],
            "training_spawned": True,
            "meaning": "native terminal/result/artifact verification failed (missing, nonfinite, unexpected eval, step mismatch); exit_code preserved",
        },
    }
    for row in table.values():
        row["codes"] = sorted(set(row["codes"]))
    body = {"schema": "xmodel.r6.isolated-failure-mapping.v1", "mappings": table,
            "runnable": False, "training_authorized": False}
    return {**body, "mapping_digest": digest(body)}


def _model_family_for_type(model_type):
    if isinstance(model_type, str) and model_type in HYMT_MODEL_TYPES:
        return "hy_mt"
    return "general_sft"


def _combination_assessment(eff, bindings, *, model_type=None):
    effective_model_type = model_type if model_type is not None else bindings.expected_model_type
    family = _model_family_for_type(effective_model_type) if effective_model_type is not None else (
        "hy_mt" if bindings.model_family == "hy_mt" else "general_sft")
    reasons = []
    dev_type = eff.device.get("device_type")
    dtype = eff.parameters.get("dtype")
    cc = eff.device.get("compute_capability")

    if family == "hy_mt":
        reasons.append("HYMT_COMBINATION_UNVERIFIED")
    else:
        if effective_model_type is None or effective_model_type not in GENERAL_SFT_MODEL_TYPES:
            reasons.append("MODEL_FAMILY_UNVERIFIED")
        if eff.config.get("finetuning_type") != "lora" or eff.route_details.get("adaptation_method") != "lora":
            reasons.append("FULL_SFT_UNVERIFIED")
        lq = eff.route_details.get("load_quantization", "none")
        if lq != "none" or eff.parameters.get("load_quantization", "none") not in (None, "none"):
            reasons.append("QUANTIZATION_UNVERIFIED")
        if eff.parameters.get("optimizer") != "adamw_torch":
            reasons.append("OPTIMIZER_UNVERIFIED")
        if dev_type == "cpu":
            if dtype != "float32":
                reasons.append("DTYPE_DEVICE_MISMATCH")
        elif dev_type == "cuda":
            if dtype == "bfloat16":
                reasons.append("BF16_UNVERIFIED_ON_LF")
            elif dtype == "float32":
                reasons.append("CUDA_FP32_UNVERIFIED_ON_LF")
            elif dtype == "float16":
                if not (type(cc) is list and len(cc) == 2 and all(type(x) is int for x in cc)) or tuple(cc) < (7, 0):
                    reasons.append("CUDA_CAPABILITY_UNVERIFIED")
            else:
                reasons.append("CUDA_CAPABILITY_UNVERIFIED")

    compile_blockers = list(eff.blockers or ())
    honored_resource = [c for c in compile_blockers if c in _HONORED_RESOURCE_BLOCKERS]
    honored_combo = [c for c in compile_blockers if c in _HONORED_COMBINATION_BLOCKERS]
    adaptation_holds = bool(eff.adaptation_requirements)
    reasons.extend(honored_resource)
    reasons.extend(honored_combo)
    if adaptation_holds:
        reasons.append("METHOD_ADAPTATION_REQUIREMENT")
    # Keep deterministic first-seen order (combination capability reasons before compile holds).
    reasons = list(dict.fromkeys(reasons))

    dev_tag = "cpu" if dev_type == "cpu" else ("cuda-" + str(dtype))
    enabled = not reasons
    support = {
        "support_id": f"llama_factory.{family}.{effective_model_type or 'unknown'}.{dev_tag}",
        "support_family": family,
        "model_type": effective_model_type,
        "enabled": bool(enabled),
        "status": "CANDIDATE_PREFLIGHT_GATED" if enabled else "DISABLED_UNVERIFIED",
        "reason_codes": reasons,
        "in_default_menu": False,
        "qualification": ("CANDIDATE_REQUIRES_RUNTIME_PREFLIGHT_PROOF" if enabled else "UNVERIFIED_DISABLED"),
    }
    return support


def _lora_target_yaml(value):
    """Validate lora_target and return (yaml string, expected suffix set or None)."""
    if isinstance(value, str):
        if value == "all":
            return "all", None
        parts = value.split(",")
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        raise IsolatedBackendError("INVALID_LORA_TARGET", "lora_target must be 'all', comma-separated names or a list of identifiers")
    if not parts or any(not isinstance(p, str) or not _IDENT_RE.fullmatch(p) for p in parts):
        raise IsolatedBackendError("INVALID_LORA_TARGET", "lora_target entries must be non-empty module identifiers")
    if len(set(parts)) != len(parts):
        raise IsolatedBackendError("INVALID_LORA_TARGET", "lora_target entries must be unique")
    return ",".join(parts), set(parts)


# ---------------------------------------------------------------------------
# Typed bindings and isolated runtime contracts.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LLaMAFactoryBindings:
    """Runtime bindings not owned by 04B EffectiveConfig (model, data, template, batch).

    Exactly one of ``rows`` (inline FIT rows) or ``dataset_file`` (local .json/.jsonl FIT
    file) must be supplied. ``template`` is explicit (never guessed across LF versions).
    """

    model_path: str
    template: str
    rows: list | None = None
    dataset_file: str | None = None
    data_role: str = "FIT"
    dataset_name: str = DEFAULT_DATASET_NAME
    dataset_sha256: str | None = None
    lora_target: str | list = "all"
    per_device_train_batch_size: int = 1
    expected_model_type: str | None = None
    model_family: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "model_path", _abs_local_path(self.model_path, "model_path"))
        if not isinstance(self.template, str) or not _TEMPLATE_RE.fullmatch(self.template):
            raise IsolatedBackendError("INVALID_TEMPLATE", "template must match [a-z0-9][a-z0-9_-]{0,63}", field="template")
        if self.data_role != "FIT":
            raise IsolatedBackendError("DATA_ROLE_NOT_TRAINABLE", "isolated training bindings require data_role='FIT'", field="data_role")
        if not isinstance(self.dataset_name, str) or not _DATASET_NAME_RE.fullmatch(self.dataset_name):
            raise IsolatedBackendError("INVALID_DATASET_NAME", "dataset_name must be a safe identifier", field="dataset_name")
        if (self.rows is None) == (self.dataset_file is None):
            raise IsolatedBackendError("INVALID_DATASET_BINDING", "exactly one of rows or dataset_file must be supplied")
        if self.dataset_file is not None:
            ds = _abs_local_path(self.dataset_file, "dataset_file")
            if not ds.lower().endswith((".json", ".jsonl")):
                raise IsolatedBackendError("DATASET_INVALID", "dataset_file must end with .json or .jsonl", field="dataset_file")
            object.__setattr__(self, "dataset_file", ds)
        if self.rows is not None:
            _validate_raw_rows(self.rows)
            object.__setattr__(self, "rows", _json_copy(self.rows, "rows"))
        if self.dataset_sha256 is not None:
            if not isinstance(self.dataset_sha256, str) or not _HEX64_RE.fullmatch(self.dataset_sha256):
                raise IsolatedBackendError("INVALID_DATASET_DIGEST", "dataset_sha256 must be lowercase sha256 hex")
        lora_yaml, _ = _lora_target_yaml(self.lora_target)
        object.__setattr__(self, "lora_target", lora_yaml)
        if not _is_strict_int(self.per_device_train_batch_size) or not (1 <= self.per_device_train_batch_size <= 64):
            raise IsolatedBackendError("INVALID_BATCH_SIZE", "per_device_train_batch_size must be int in 1..64")
        if self.expected_model_type is not None:
            if not isinstance(self.expected_model_type, str) or not _IDENT_RE.fullmatch(self.expected_model_type):
                raise IsolatedBackendError("INVALID_MODEL_TYPE", "expected_model_type must be a model_type identifier")
        if self.model_family is not None and self.model_family not in ("general_sft", "hy_mt"):
            raise IsolatedBackendError("INVALID_MODEL_FAMILY", "model_family must be 'general_sft', 'hy_mt' or None")

    @property
    def lora_target_suffixes(self):
        _, suffixes = _lora_target_yaml(self.lora_target)
        return suffixes

    def to_dict(self):
        return _json_copy(asdict(self), "bindings")

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, cls):
            return cls.from_dict(value.to_dict())
        if type(value) is not dict:
            raise IsolatedBackendError("INVALID_BINDINGS", "bindings must be a mapping or LLaMAFactoryBindings")
        bad_auth = sorted(set(value) & FORBIDDEN_AUTHORITY_KEYS)
        if bad_auth:
            raise IsolatedBackendError("FORBIDDEN_AUTHORITY_KEY", "bindings must not contain execution authority keys: " + ", ".join(bad_auth))
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise IsolatedBackendError("UNKNOWN_BINDING_FIELD", "unknown bindings fields: " + ", ".join(unknown))
        try:
            return cls(**value)
        except IsolatedBackendError:
            raise
        except TypeError as exc:
            raise IsolatedBackendError("INVALID_BINDINGS", "invalid bindings constructor arguments") from exc


@dataclass(frozen=True, slots=True)
class IsolatedRuntime:
    """Isolated Python/CLI environment binding with exact version lock.

    ``python_executable`` is always an absolute binary path (never resolved via PATH).
    ``version_pin`` is required before training can launch (``None`` compiles previews but
    preflight blocks with VERSION_LOCK_REQUIRED). ``module_paths`` (when non-empty) is
    passed as an explicit PYTHONPATH and always labels evidence as fixture override.
    """

    python_executable: str
    version_pin: str | None = None
    cli_executable: str | None = None
    argv_prefix: list | tuple | None = None
    module_paths: list | tuple = ()
    lock_file: str | None = None
    expected_transformers_version: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "python_executable", _validate_exe_path(self.python_executable, "python_executable"))
        object.__setattr__(self, "version_pin", _validate_version_pin(self.version_pin, "version_pin"))
        object.__setattr__(self, "expected_transformers_version",
                           _validate_version_pin(self.expected_transformers_version, "expected_transformers_version"))
        if self.cli_executable is not None and self.argv_prefix is not None:
            raise IsolatedBackendError("AMBIGUOUS_CLI", "pass either cli_executable or argv_prefix, never both")
        if self.cli_executable is not None:
            object.__setattr__(self, "cli_executable", _validate_exe_path(self.cli_executable, "cli_executable"))
        if self.argv_prefix is not None:
            if type(self.argv_prefix) not in (list, tuple) or not self.argv_prefix:
                raise IsolatedBackendError("INVALID_ARGV", "argv_prefix must be a non-empty list/tuple of strings, never a shell string")
            prefix = []
            for item in self.argv_prefix:
                if not isinstance(item, str) or not item or any(ord(ch) < 32 for ch in item):
                    raise IsolatedBackendError("INVALID_ARGV", "argv_prefix items must be non-empty strings without control characters")
                prefix.append(item)
            prefix[0] = _validate_exe_path(prefix[0], "argv_prefix[0]")
            object.__setattr__(self, "argv_prefix", prefix)
        if type(self.module_paths) not in (list, tuple):
            raise IsolatedBackendError("INVALID_MODULE_PATHS", "module_paths must be a list/tuple of directories")
        mpaths = []
        for p in self.module_paths:
            ap = _abs_local_path(p, "module_paths entry", require_abs=True)
            mpaths.append(ap)
        object.__setattr__(self, "module_paths", mpaths)
        if self.lock_file is not None:
            object.__setattr__(self, "lock_file", _abs_local_path(self.lock_file, "lock_file"))

    def to_dict(self):
        return {
            "python_executable": self.python_executable,
            "version_pin": self.version_pin,
            "cli_executable": self.cli_executable,
            "argv_prefix": list(self.argv_prefix) if self.argv_prefix is not None else None,
            "module_paths": list(self.module_paths),
            "lock_file": self.lock_file,
            "expected_transformers_version": self.expected_transformers_version,
        }

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, cls):
            return cls.from_dict(value.to_dict())
        if type(value) is not dict:
            raise IsolatedBackendError("INVALID_RUNTIME", "runtime must be an IsolatedRuntime or mapping")
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise IsolatedBackendError("UNKNOWN_RUNTIME_FIELD", "unknown runtime fields: " + ", ".join(unknown))
        try:
            return cls(**value)
        except IsolatedBackendError:
            raise
        except TypeError as exc:
            raise IsolatedBackendError("INVALID_RUNTIME", "invalid runtime constructor arguments") from exc


def _evidence_class(runtime):
    if runtime.module_paths:
        return "FIXTURE_MODULE_OVERRIDE"
    if runtime.argv_prefix is not None:
        return "CUSTOM_ARGV_LAUNCHER"
    return "RUNTIME_ENVIRONMENT"


# ---------------------------------------------------------------------------
# FIT dataset validation and deterministic Alpaca materialization (pure helpers).
# ---------------------------------------------------------------------------

_HOLDOUT_SPLITS = frozenset({"dev", "test", "val", "validation", "holdout", "retention",
                            "independent_eval", "dev_selection",
                            "DEV", "TEST", "VAL", "VALIDATION", "HOLDOUT", "RETENTION",
                            "INDEPENDENT_EVAL", "DEV_SELECTION"})


def _validate_raw_rows(rows):
    if type(rows) is not list or not (1 <= len(rows) <= MAX_DATASET_ROWS):
        raise IsolatedBackendError("DATASET_INVALID", "rows must be a non-empty bounded list", field="rows")
    try:
        raw = canonical(rows)
    except (TypeError, ValueError) as exc:
        raise IsolatedBackendError("DATASET_INVALID", "rows must be finite canonical JSON", field="rows") from exc
    if len(raw) > MAX_DATASET_BYTES:
        raise IsolatedBackendError("DATASET_INVALID", "rows payload exceeds bounded dataset size", field="rows")
    for idx, row in enumerate(rows):
        if type(row) is not dict:
            raise IsolatedBackendError("DATASET_INVALID", f"row {idx} must be an object", field="rows")
        for role_key in ("role", "data_role"):
            if role_key in row and row[role_key] != "FIT":
                raise IsolatedBackendError("DATA_ROLE_NOT_TRAINABLE", f"row {idx} {role_key} is not FIT", field="rows")
        if "split" in row and row["split"] in _HOLDOUT_SPLITS:
            raise IsolatedBackendError("DATA_ROLE_NOT_TRAINABLE", f"row {idx} split is reserved/non-FIT", field="rows")


def _text_field(value, label):
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_FIELD_CHARS or "\x00" in value:
        raise IsolatedBackendError("DATASET_INVALID", label + " must be non-empty bounded text without NUL", field=label)
    return value


def _normalize_alpaca_rows(rows):
    _validate_raw_rows(rows)
    normalized = []
    for idx, row in enumerate(rows):
        if ("prompt" in row) != ("completion" in row) and "completion" in row:
            raise IsolatedBackendError("DATASET_INVALID", f"row {idx} prompt/completion must both be present", field="rows")
        if "prompt" in row and "completion" in row:
            instr = _text_field(row["prompt"], "prompt")
            inp = _text_field(row["input"], "input") if "input" in row and row["input"] is not None and row["input"] != "" else ""
            if inp and len(inp) > MAX_FIELD_CHARS:
                raise IsolatedBackendError("DATASET_INVALID", "input exceeds max length", field="rows")
            comp = _text_field(row["completion"], "completion")
            normalized.append({"instruction": instr, "input": inp, "output": comp})
        elif "instruction" in row or "output" in row:
            if "instruction" not in row or "output" not in row:
                raise IsolatedBackendError("DATASET_INVALID", f"row {idx} instruction/output must both be present", field="rows")
            instr = _text_field(row["instruction"], "instruction")
            inp_val = row.get("input", "")
            inp = "" if inp_val in (None, "") else _text_field(inp_val, "input")
            comp = _text_field(row["output"], "output")
            normalized.append({"instruction": instr, "input": inp, "output": comp})
        elif "source" in row or "target" in row:
            if "source" not in row or "target" not in row:
                raise IsolatedBackendError("DATASET_INVALID", f"row {idx} source/target must both be present", field="rows")
            src = _text_field(row["source"], "source")
            tgt = _text_field(row["target"], "target")
            direction = row.get("direction")
            if direction is not None and direction not in ("zh-my", "my-zh"):
                raise IsolatedBackendError("DATASET_INVALID", "direction must be zh-my or my-zh when present", field="rows")
            instr = f"[{direction}] {src}" if direction else src
            normalized.append({"instruction": instr, "input": "", "output": tgt})
        else:
            raise IsolatedBackendError(
                "DATASET_INVALID",
                f"row {idx} needs prompt/completion, instruction/output or source/target fields",
                field="rows")
    materialized = canonical(normalized)
    source_digest = digest(rows)
    return normalized, {
        "row_count": len(normalized),
        "source_rows_digest": source_digest,
        "materialized_sha256": _sha256_bytes(materialized),
        "materialized_bytes": len(materialized),
    }


def _load_dataset_file_rows(dataset_file):
    p = Path(dataset_file)
    if p.is_symlink() or not p.is_file():
        raise IsolatedBackendError("DATASET_INVALID", "dataset_file must be an existing non-symlink regular file")
    try:
        raw = _read_regular_bytes(p, MAX_DATASET_BYTES, "dataset_file")
        text = raw.decode("utf-8")
        if p.name.lower().endswith(".jsonl"):
            rows = [loads(line) for line in text.splitlines() if line.strip()]
        else:
            rows = loads(text)
    except IsolatedBackendError:
        raise
    except Exception as exc:
        raise IsolatedBackendError("DATASET_INVALID", "dataset_file parse failed: " + type(exc).__name__) from exc
    if type(rows) is not list:
        raise IsolatedBackendError("DATASET_INVALID", "dataset_file JSON root must be a list")
    return rows


# ---------------------------------------------------------------------------
# Pure EffectiveConfig -> argv + YAML compilation and IsolatedCommandPlan.
# ---------------------------------------------------------------------------

_YAML_SAFE_KEY_RE = _IDENT_RE


def _build_env(runtime, device, attempt_dir):
    """Construct child env from scratch (never inheriting os.environ or secrets)."""
    env = {
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HOME": os.path.join(attempt_dir, "cache", "hf"),
        "HUGGINGFACE_HUB_CACHE": os.path.join(attempt_dir, "cache", "hf", "hub"),
        "HF_DATASETS_CACHE": os.path.join(attempt_dir, "cache", "hf", "datasets"),
        "TORCH_HOME": os.path.join(attempt_dir, "cache", "torch"),
        "XDG_CACHE_HOME": os.path.join(attempt_dir, "cache", "xdg"),
        "WANDB_MODE": "disabled",
        "WANDB_DISABLED": "true",
        "TOKENIZERS_PARALLELISM": "false",
        "NO_PROXY": "*",
        "no_proxy": "*",
        "TMP": os.path.join(attempt_dir, "tmp"),
        "TEMP": os.path.join(attempt_dir, "tmp"),
        "TMPDIR": os.path.join(attempt_dir, "tmp"),
        "CUDA_VISIBLE_DEVICES": "",
    }
    if device.get("device_type") == "cuda":
        idx = device.get("index")
        env["CUDA_VISIBLE_DEVICES"] = str(idx if type(idx) is int and idx >= 0 else 0)
    if os.name == "nt":
        py_dir = os.path.dirname(runtime.python_executable)
        sysroot = r"C:\Windows"
        env["SystemRoot"] = sysroot
        env["SYSTEMROOT"] = sysroot
        env["PATH"] = py_dir + os.pathsep + os.path.join(sysroot, "System32") + os.pathsep + sysroot
    else:
        py_dir = os.path.dirname(runtime.python_executable)
        env["PATH"] = py_dir + os.pathsep + "/usr/bin:/bin"
    if runtime.module_paths:
        env["PYTHONPATH"] = os.pathsep.join(runtime.module_paths)
    return env


def _build_yaml_and_text(eff, bindings, *, output_dir, dataset_dir):
    yaml_cfg = {}
    for name in sorted(eff.parameters):
        target_values = eff.trace[name].get("target_values") or {}
        for path, expected in sorted(target_values.items()):
            if not isinstance(path, str) or not _YAML_SAFE_KEY_RE.fullmatch(path):
                raise IsolatedBackendError("UNSUPPORTED_TARGET_PATH", "LLaMA-Factory flat YAML target key must be an identifier: " + str(path))
            if path not in eff.config:
                raise IsolatedBackendError("PARAMETER_NOT_CONSUMED", "EffectiveConfig target missing from config: " + path)
            observed = eff.config[path]
            if not _values_equal(observed, expected) and canonical(observed) != canonical(expected):
                raise IsolatedBackendError("PARAMETER_CONSUMPTION_MISMATCH", "EffectiveConfig config disagrees with trace target: " + path)
            yaml_cfg[path] = _json_copy(observed, "yaml target")
    for path, val in (eff.consumption_contract.get("fixed_targets") or {}).items():
        if not isinstance(path, str) or not _YAML_SAFE_KEY_RE.fullmatch(path):
            raise IsolatedBackendError("UNSUPPORTED_TARGET_PATH", "invalid fixed target path for flat YAML")
        if path in yaml_cfg and canonical(yaml_cfg[path]) != canonical(val):
            raise IsolatedBackendError("CONFIG_BINDING_CONFLICT", "fixed target conflicts with parameter target: " + path)
        yaml_cfg[path] = _json_copy(val, "fixed target")

    if "finetuning_type" in eff.config:
        ft = eff.config["finetuning_type"]
        if ft not in ("lora", "full"):
            raise IsolatedBackendError("INVALID_FINETUNING_TYPE", "finetuning_type must be lora or full")
        yaml_cfg["finetuning_type"] = ft
    referenced = set(yaml_cfg)
    referenced.add("finetuning_type")
    for row in eff.trace.values():
        if isinstance(row, dict) and row.get("disposition") == "route_control":
            referenced.update((row.get("target_values") or {}).keys())
    unmapped = sorted(set(eff.config) - referenced)
    if unmapped:
        raise IsolatedBackendError("UNMAPPED_NATIVE_CONFIG_KEY",
                                   "EffectiveConfig native config keys have no declared target mapping: " + ", ".join(unmapped))

    yaml_cfg["stage"] = yaml_cfg.get("stage", "sft")
    if yaml_cfg["stage"] != "sft" or yaml_cfg.get("do_train") is not True:
        raise IsolatedBackendError("STAGE_NOT_SFT", "isolated adapter only compiles stage='sft' with do_train=True")

    runtime_owned = {
        "model_name_or_path": bindings.model_path,
        "dataset": bindings.dataset_name,
        "dataset_dir": dataset_dir,
        "output_dir": output_dir,
        "template": bindings.template,
        "per_device_train_batch_size": bindings.per_device_train_batch_size,
        "trust_remote_code": False,
        "report_to": [],
        "logging_strategy": "steps",
        "logging_steps": 1,
        "eval_strategy": "no",
        "do_eval": False,
        "val_size": 0.0,
        "load_best_model_at_end": False,
        "disable_tqdm": True,
    }
    if yaml_cfg.get("finetuning_type") == "lora":
        runtime_owned["lora_target"] = bindings.lora_target
    for key, val in runtime_owned.items():
        if key in yaml_cfg and canonical(yaml_cfg[key]) != canonical(val):
            raise IsolatedBackendError("RUNTIME_BINDING_MISMATCH", "runtime binding collides with EffectiveConfig target: " + key)
        yaml_cfg[key] = _json_copy(val, "runtime binding " + key)

    yaml_mod = _yaml_module()
    text = yaml_mod.safe_dump(yaml_cfg, sort_keys=True, allow_unicode=True,
                              default_flow_style=False, width=1000)
    return yaml_cfg, text, _sha256_bytes(text.encode("utf-8"))


def _verify_plan_yaml_against_eff(eff, yaml_cfg):
    from ...workflow.extension_sdk import verify_backend_consumption
    try:
        return verify_backend_consumption(eff, native_config=yaml_cfg, config_digest=eff.identity)
    except Exception as exc:
        code = getattr(exc, "code", None) or "CONFIG_DEVIATION"
        raise IsolatedBackendError(code, "YAML deviates from EffectiveConfig trace/fixed targets",
                                   details={"cause_type": type(exc).__name__}) from exc


@dataclass(frozen=True, slots=True)
class IsolatedCommandPlan:
    """Self-contained, tamper-evident EffectiveConfig -> argv+YAML projection."""

    backend: str
    route: str
    config_digest: str
    argv: list
    yaml: dict
    yaml_text: str
    yaml_sha256: str
    yaml_path: str
    attempt_dir: str
    cwd: str
    output_dir: str
    dataset_dir: str
    dataset_info: dict
    env: dict
    timeout_seconds: float
    probe_timeout_seconds: float
    version_pin: str | None
    lock_file: str | None
    support_family: str
    support: dict
    evidence_class: str
    effective_config: dict
    bindings: dict
    runtime: dict
    dataset_content_sha256: str | None = None
    dataset_source_digest: str | None = None
    row_count: int | None = None
    schema: str = PLAN_SCHEMA
    runnable: bool = False
    training_authorized: bool = False

    def __post_init__(self):
        if self.schema != PLAN_SCHEMA or self.backend != "llama_factory":
            raise IsolatedBackendError("INVALID_PLAN_SCHEMA", "unsupported isolated command plan schema/backend")
        if self.runnable is not False or self.training_authorized is not False:
            raise IsolatedBackendError("FORBIDDEN_PLAN_AUTHORITY", "command plan never grants runnable/training_authorized")
        if self.evidence_class not in ("RUNTIME_ENVIRONMENT", "FIXTURE_MODULE_OVERRIDE", "CUSTOM_ARGV_LAUNCHER"):
            raise IsolatedBackendError("INVALID_PLAN", "unknown evidence_class")
        for attr in ("config_digest", "yaml_sha256"):
            v = getattr(self, attr)
            if not isinstance(v, str) or not _HEX64_RE.fullmatch(v):
                raise IsolatedBackendError("INVALID_PLAN_DIGEST", attr + " must be sha256 hex")
        if type(self.argv) is not list or len(self.argv) < 3 or any(not isinstance(a, str) or not a or "\x00" in a for a in self.argv):
            raise IsolatedBackendError("INVALID_ARGV", "argv must be a non-empty list of strings")
        if self.argv[-2:] != ["train", self.yaml_path]:
            raise IsolatedBackendError("ARGV_YAML_MISMATCH", "argv must end with ['train', yaml_path]")
        for p in (self.yaml_path, self.attempt_dir, self.cwd, self.output_dir, self.dataset_dir):
            if not isinstance(p, str) or not os.path.isabs(p):
                raise IsolatedBackendError("INVALID_PLAN_PATH", "plan paths must be absolute")
            if p != self.attempt_dir and not _is_inside(p, self.attempt_dir):
                raise IsolatedBackendError("INVALID_PLAN_PATH", "execution paths must stay inside attempt_dir")
        for attr in ("yaml", "env", "support", "effective_config", "bindings", "runtime", "dataset_info"):
            object.__setattr__(self, attr, _json_copy(getattr(self, attr), attr))
        object.__setattr__(self, "argv", list(self.argv))
        if _sha256_bytes(self.yaml_text.encode("utf-8")) != self.yaml_sha256:
            raise IsolatedBackendError("YAML_DIGEST_MISMATCH", "yaml_sha256 does not match yaml_text")
        eff = EffectiveConfig.from_dict(self.effective_config)
        if eff.identity != self.config_digest or eff.backend != self.backend:
            raise IsolatedBackendError("CONSUMPTION_IDENTITY_MISMATCH", "plan config_digest disagrees with EffectiveConfig")
        runtime = IsolatedRuntime.from_dict(self.runtime)
        bindings = LLaMAFactoryBindings.from_dict(self.bindings)
        if eff.device.get("device_type") != ("cpu" if yaml_cfg_get(self.yaml, "use_cpu") else "cuda"):
            raise IsolatedBackendError("CONFIG_DEVIATION", "YAML use_cpu disagrees with EffectiveConfig device")
        if self.yaml.get("output_dir") != self.output_dir or self.yaml.get("dataset_dir") != self.dataset_dir:
            raise IsolatedBackendError("CONFIG_BINDING_CONFLICT", "YAML output/dataset paths disagree with plan")
        if self.yaml.get("model_name_or_path") != bindings.model_path or self.yaml.get("dataset") != bindings.dataset_name:
            raise IsolatedBackendError("CONFIG_BINDING_CONFLICT", "YAML model/dataset binding disagrees with bindings")
        if self.version_pin != runtime.version_pin or self.lock_file != runtime.lock_file:
            raise IsolatedBackendError("CONFIG_BINDING_CONFLICT", "plan version_pin/lock_file disagree with runtime binding")
        expected_argv = _build_train_argv(runtime, self.yaml_path)
        if list(self.argv) != expected_argv:
            raise IsolatedBackendError("ARGV_YAML_MISMATCH", "plan argv disagrees with runtime and yaml_path")
        if self.yaml.get("finetuning_type") != eff.config.get("finetuning_type"):
            raise IsolatedBackendError("CONFIG_BINDING_CONFLICT", "YAML finetuning_type disagrees with EffectiveConfig")
        _verify_plan_yaml_against_eff(eff, self.yaml)

    def _body(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @property
    def plan_digest(self):
        return digest(self._body())

    @property
    def identity(self):
        return self.plan_digest

    def to_dict(self):
        body = _json_copy(self._body(), "plan body")
        body["plan_digest"] = self.plan_digest
        return body

    def __getitem__(self, key):
        return self.to_dict()[key]

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, cls):
            # Re-validate through roundtrip to guard against nested dict mutation.
            return cls.from_dict(value.to_dict())
        if type(value) is not dict:
            raise IsolatedBackendError("INVALID_PLAN", "plan must be a mapping or IsolatedCommandPlan")
        allowed = set(cls.__dataclass_fields__) | {"plan_digest"}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise IsolatedBackendError("INVALID_PLAN", "unsupported plan fields: " + ", ".join(unknown))
        claimed = value.get("plan_digest")
        if "plan_digest" not in value or not isinstance(claimed, str) or not claimed:
            raise IsolatedBackendError("PLAN_DIGEST_MISSING", "plan_digest is required; missing/null/empty plan_digest is refused")
        kwargs = {k: value[k] for k in cls.__dataclass_fields__ if k in value}
        try:
            obj = cls(**kwargs)
        except IsolatedBackendError:
            raise
        except TypeError as exc:
            raise IsolatedBackendError("INVALID_PLAN", "invalid plan fields") from exc
        if claimed != obj.plan_digest:
            raise IsolatedBackendError("PLAN_DIGEST_MISMATCH", "plan_digest mismatch (tampered or stale plan)")
        return obj


def yaml_cfg_get(mapping, key, default=None):
    return mapping.get(key, default) if isinstance(mapping, dict) else default


def _build_train_argv(runtime, yaml_path):
    if runtime.argv_prefix is not None:
        base = list(runtime.argv_prefix)
    elif runtime.cli_executable is not None:
        base = [runtime.cli_executable]
    else:
        base = [runtime.python_executable, "-s", "-m", "llamafactory.cli"]
    return [*base, "train", yaml_path]


def compile_isolated_plan(effective_config, bindings=None, *, runtime, attempt_dir,
                          timeout_seconds=600.0, probe_timeout_seconds=120.0):
    """Pure EffectiveConfig -> IsolatedCommandPlan (argv + YAML), never touches fs/processes."""
    eff = EffectiveConfig.from_dict(effective_config)
    if eff.backend != "llama_factory":
        raise IsolatedBackendError("BACKEND_MISMATCH", "isolated LLaMA-Factory plan requires EffectiveConfig.backend='llama_factory'")
    if eff.data_role != "FIT":
        raise IsolatedBackendError("DATA_ROLE_NOT_TRAINABLE", "isolated SFT requires EffectiveConfig.data_role='FIT'")
    b = LLaMAFactoryBindings.from_dict(bindings if bindings is not None else {})
    rt = IsolatedRuntime.from_dict(runtime)
    attempt_abs = _abs_local_path(attempt_dir, "attempt_dir")
    timeout_v = _validate_timeout(timeout_seconds, "timeout_seconds")
    probe_timeout_v = _validate_timeout(probe_timeout_seconds, "probe_timeout_seconds", lo=0.05, hi=600.0)

    cwd = os.path.join(attempt_abs, "workdir")
    output_dir = os.path.join(attempt_abs, "output")
    dataset_dir = os.path.join(attempt_abs, "dataset")
    yaml_path = os.path.join(attempt_abs, YAML_FILENAME)
    fit_path = os.path.join(dataset_dir, DATASET_FILENAME)

    yaml_cfg, yaml_text, yaml_sha = _build_yaml_and_text(
        eff, b, output_dir=output_dir, dataset_dir=dataset_dir)
    argv = _build_train_argv(rt, yaml_path)
    env = _build_env(rt, eff.device, attempt_abs)
    dataset_info = {
        b.dataset_name: {
            "file_name": fit_path,
            "formatting": "alpaca",
            "columns": {"prompt": "instruction", "query": "input", "response": "output"},
        }
    }
    assessment = _combination_assessment(eff, b)
    ds_content_sha = None
    ds_source_digest = None
    row_count = None
    if b.rows is not None:
        _, dsum = _normalize_alpaca_rows(b.rows)
        ds_content_sha = dsum["materialized_sha256"]
        ds_source_digest = dsum["source_rows_digest"]
        row_count = dsum["row_count"]
        if b.dataset_sha256 is not None and b.dataset_sha256 != ds_content_sha:
            raise IsolatedBackendError("DATASET_DIGEST_MISMATCH", "inline rows canonical digest disagrees with dataset_sha256")

    return IsolatedCommandPlan(
        backend=eff.backend, route=eff.route, config_digest=eff.identity,
        argv=argv, yaml=yaml_cfg, yaml_text=yaml_text, yaml_sha256=yaml_sha,
        yaml_path=yaml_path, attempt_dir=attempt_abs, cwd=cwd,
        output_dir=output_dir, dataset_dir=dataset_dir, dataset_info=dataset_info,
        env=env, timeout_seconds=timeout_v, probe_timeout_seconds=probe_timeout_v,
        version_pin=rt.version_pin, lock_file=rt.lock_file,
        support_family=assessment["support_family"], support=assessment,
        evidence_class=_evidence_class(rt), effective_config=eff.to_dict(),
        bindings=b.to_dict(), runtime=rt.to_dict(),
        dataset_content_sha256=ds_content_sha, dataset_source_digest=ds_source_digest,
        row_count=row_count,
    )


# ---------------------------------------------------------------------------
# Standalone child scripts (stdlib + target env packages only; never xmodel_ext).
# Output protocol: one final line JSON_MARKER + compact JSON, finite values only.
# ---------------------------------------------------------------------------

_RUNTIME_PROBE_SCRIPT = r'''
import importlib.metadata as md
import importlib.util
import json
import platform
import sys

MARKER = "__XMODEL_ISOLATED_JSON__"

def dist_ver(name):
    try:
        return md.version(name)
    except Exception:
        return None

mods = {}
for name in ("llamafactory", "llamafactory.cli", "llamafactory.hparams"):
    try:
        mods[name] = importlib.util.find_spec(name) is not None
    except Exception:
        mods[name] = False

pkgs = ("llamafactory", "torch", "transformers", "peft", "trl", "accelerate", "datasets", "pyyaml", "bitsandbytes")
versions = {p: dist_ver(p) for p in pkgs}
payload = {
    "schema": "xmodel.r6.lf-runtime-probe.v1",
    "python_version": platform.python_version(),
    "sys_executable": sys.executable,
    "module_present": mods["llamafactory"],
    "cli_module_present": mods["llamafactory.cli"],
    "hparams_module_present": mods["llamafactory.hparams"],
    "versions": versions,
}
sys.stdout.write("\n" + MARKER + json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
sys.stdout.flush()
'''

_CONFIG_INSPECT_SCRIPT = r'''
import dataclasses
import enum
import importlib.metadata as md
import json
import math
from pathlib import Path
import sys

MARKER = "__XMODEL_ISOLATED_JSON__"
yaml_path = sys.argv[-1]

def emit(payload):
    line = MARKER + json.dumps(payload, sort_keys=True, allow_nan=False, default=str)
    sys.stdout.write("\n" + line + "\n")
    sys.stdout.flush()

def safe_val(v, depth=0):
    if depth > 12:
        return str(v)[:200]
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    if isinstance(v, enum.Enum):
        return safe_val(v.value, depth + 1)
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (list, tuple)):
        return [safe_val(x, depth + 1) for x in list(v)[:10000]]
    if isinstance(v, dict):
        return {str(k): safe_val(val, depth + 1) for k, val in list(v.items())[:10000]}
    return str(v)

def main():
    import yaml
    with open(yaml_path, "r", encoding="utf-8") as stream:
        yaml_readback = yaml.safe_load(stream)
    try:
        dist_version = md.version("llamafactory")
    except Exception:
        dist_version = None
    # Mirror `llamafactory-cli train <yaml>`: cli.py pops "train" and calls run_exp(),
    # so get_train_args() sees sys.argv == [program, yaml_path].
    sys.argv = ["llamafactory-cli", yaml_path]
    from llamafactory.hparams import get_train_args
    parsed = get_train_args()
    items = list(parsed) if isinstance(parsed, (tuple, list)) else [parsed]
    sections = {}
    flat = {}
    for item in items:
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            fields_map = {}
            for f in dataclasses.fields(item):
                val = safe_val(getattr(item, f.name))
                fields_map[f.name] = val
                flat[f.name] = val
            sections[type(item).__name__] = fields_map
    payload = {
        "ok": True,
        "schema": "xmodel.r6.lf-config-inspect.v1",
        "dist_version": dist_version,
        "yaml_readback": yaml_readback,
        "sections": sections,
        "flat": flat,
    }
    emit(payload)

try:
    main()
except SystemExit as exc:
    emit({"ok": False, "error_type": "SystemExit", "error_message": "get_train_args exited with " + str(exc.code)})
except BaseException as exc:
    emit({"ok": False, "error_type": type(exc).__name__, "error_message": str(exc)[:1000]})
'''


# ---------------------------------------------------------------------------
# Process tree control and bounded subprocess runner (shell=False everywhere).
# ---------------------------------------------------------------------------


def _cancel_requested(cancel_event):
    if cancel_event is None:
        return False
    if hasattr(cancel_event, "is_set") and callable(cancel_event.is_set):
        return bool(cancel_event.is_set())
    if callable(cancel_event):
        return bool(cancel_event())
    raise IsolatedBackendError("INVALID_CANCEL_HANDLE", "cancel_event must implement is_set() or be callable")


def _validate_cancel_and_check(cancel_event, check):
    if cancel_event is not None and not (hasattr(cancel_event, "is_set") or callable(cancel_event)):
        raise IsolatedBackendError("INVALID_CANCEL_HANDLE", "cancel_event must implement is_set() or be callable")
    if check is not None and not callable(check):
        raise IsolatedBackendError("INVALID_CHECK_CALLBACK", "check must be callable or None")


class _ProcessTree:
    """Kill the whole spawned process tree without shell commands.

    POSIX: start_new_session=True process group (SIGTERM then SIGKILL).
    Windows: Job Object + TerminateJobObject (kills all job processes) plus native
    ``taskkill.exe /T /F`` (argv list, shell=False) while leader is alive to also
    cover processes outside an assignable job (e.g. venv launcher chains).
    """

    def __init__(self, proc):
        self.proc = proc
        self.job = None
        self.k32 = None
        if os.name == "nt":
            self._init_job()

    def _init_job(self):
        try:
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            job = k32.CreateJobObjectW(None, None)
            if not job:
                return
            proc_handle = int(getattr(self.proc, "_handle", 0) or 0)
            ok = bool(proc_handle) and bool(k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(proc_handle)))
            if not ok:
                hp = k32.OpenProcess(0x1F0FFF, False, int(self.proc.pid))
                if hp:
                    ok = bool(k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(hp)))
                    k32.CloseHandle(wintypes.HANDLE(hp))
            if not ok:
                k32.CloseHandle(wintypes.HANDLE(job))
                return
            self.k32 = k32
            self.job = job
        except Exception:
            self.k32 = None
            self.job = None

    def _posix_signal_group(self, sig):
        try:
            os.killpg(self.proc.pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def _taskkill_tree(self):
        if os.name != "nt" or self.proc.poll() is not None:
            return
        sysroot = os.environ.get("SystemRoot") or r"C:\Windows"
        tk = os.path.join(sysroot, "System32", "taskkill.exe")
        if not os.path.isfile(tk):
            return
        try:
            subprocess.run(
                [tk, "/PID", str(int(self.proc.pid)), "/T", "/F"],
                shell=False, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=15, close_fds=True,
                creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0)),
            )
        except Exception:
            pass

    def _win_terminate(self):
        if self.job and self.k32 is not None:
            try:
                self.k32.TerminateJobObject(wintypes_handle(self.job), 1)
            except Exception:
                pass
        if self.proc.poll() is None:
            self._taskkill_tree()
        if self.proc.poll() is None:
            try:
                self.proc.terminate()
            except OSError:
                pass

    def terminate(self):
        if os.name == "nt":
            self._win_terminate()
        else:
            self._posix_signal_group(getattr(signal, "SIGTERM", signal.SIGINT))

    def force_kill(self):
        if os.name == "nt":
            if self.job and self.k32 is not None:
                try:
                    self.k32.TerminateJobObject(wintypes_handle(self.job), 1)
                except Exception:
                    pass
            if self.proc.poll() is None:
                self._taskkill_tree()
            if self.proc.poll() is None:
                try:
                    self.proc.kill()
                except OSError:
                    pass
        else:
            self._posix_signal_group(getattr(signal, "SIGKILL", 9))
            if self.proc.poll() is None:
                try:
                    self.proc.kill()
                except OSError:
                    pass

    def close(self):
        if self.job and self.k32 is not None:
            try:
                self.k32.TerminateJobObject(wintypes_handle(self.job), 1)
            except Exception:
                pass
            try:
                self.k32.CloseHandle(wintypes_handle(self.job))
            except Exception:
                pass
        self.job = None
        self.k32 = None
        if os.name != "nt":
            # Sweep any orphaned background members of our dedicated process group.
            self._posix_signal_group(getattr(signal, "SIGKILL", 9))


def wintypes_handle(handle):
    from ctypes import wintypes
    return wintypes.HANDLE(int(handle))


def _child_popen_kwargs(cwd, env):
    kwargs = {
        "shell": False,
        "stdin": subprocess.DEVNULL,
        "cwd": (str(cwd) if cwd is not None else None),
        "env": dict(env),
        "close_fds": True,
        "start_new_session": (os.name != "nt"),
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            | int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
        )
    return kwargs


def _argv_display(argv, *, is_script_dash_c=False):
    out = []
    for idx, item in enumerate(argv):
        if is_script_dash_c and idx > 0 and argv[idx - 1] == "-c":
            out.append("<inline-fixed-script>")
        else:
            out.append(item)
    return out


def _run_controlled_child(argv, *, cwd, env, timeout_s, cancel_event, check,
                          poll_interval, terminate_grace, log_dir, log_prefix,
                          max_log_bytes=DEFAULT_MAX_CHILD_LOG_BYTES, records=None,
                          kind="probe"):
    """Run one controlled subprocess and always reap its tree before returning/raising.

    ``result`` is appended to ``records`` immediately so callers observing an exception
    raised by ``check()`` still see the reaped child exit code.
    """
    os.makedirs(log_dir, exist_ok=True)
    out_path = os.path.join(log_dir, log_prefix + ".stdout.log")
    err_path = os.path.join(log_dir, log_prefix + ".stderr.log")
    result = {
        "kind": kind,
        "argv": _argv_display(argv, is_script_dash_c=("-c" in argv)),
        "argv_digest": digest(list(argv)),
        "pid": None,
        "launched": False,
        "exit_code": None,
        "timed_out": False,
        "cancelled": False,
        "log_limit_exceeded": False,
        "check_aborted": False,
        "spawn_error": None,
        "duration_seconds": 0.0,
    }
    if records is not None:
        records.append(result)

    out_f = open(out_path, "wb", buffering=0)
    err_f = open(err_path, "wb", buffering=0)
    proc = None
    tree = None
    t0 = time.monotonic()
    try:
        try:
            popen_kw = _child_popen_kwargs(cwd, env)
            popen_kw["stdout"] = out_f
            popen_kw["stderr"] = err_f
            proc = subprocess.Popen(list(argv), **popen_kw)
        except (OSError, ValueError) as exc:
            result["spawn_error"] = type(exc).__name__
            return result

        result["launched"] = True
        result["pid"] = int(proc.pid)
        tree = _ProcessTree(proc)
        stop_reason = None
        stop_at = None
        while True:
            rc = proc.poll()
            if rc is not None:
                result["exit_code"] = int(rc)
                break
            now = time.monotonic()
            if stop_reason is None:
                if _cancel_requested(cancel_event):
                    stop_reason = "cancel"
                if stop_reason is None and check is not None:
                    try:
                        verdict = check()
                    except Exception:
                        stop_reason = "check"
                        result["check_aborted"] = True
                        tree.force_kill()
                        try:
                            proc.wait(timeout=20)
                        except Exception:
                            pass
                        raise
                    else:
                        if verdict is True:
                            stop_reason = "cancel"
                if stop_reason is None and (now - t0) >= timeout_s:
                    stop_reason = "timeout"
                if stop_reason is None:
                    try:
                        total_log = os.path.getsize(out_path) + os.path.getsize(err_path)
                    except OSError:
                        total_log = 0
                    if total_log > max_log_bytes:
                        stop_reason = "log_limit"

                if stop_reason is not None:
                    if stop_reason == "cancel":
                        result["cancelled"] = True
                    elif stop_reason == "timeout":
                        result["timed_out"] = True
                    elif stop_reason == "log_limit":
                        result["log_limit_exceeded"] = True
                    stop_at = now
                    tree.terminate()
            elif stop_at is not None and (now - stop_at) >= terminate_grace:
                tree.force_kill()
            time.sleep(poll_interval)

        if stop_reason is not None:
            # Leader exited (or was killed); sweep any surviving group/job descendants.
            tree.force_kill()
            try:
                rc = proc.wait(timeout=20)
                result["exit_code"] = int(rc)
            except Exception:
                pass
        return result
    finally:
        if proc is not None and proc.poll() is None:
            try:
                if tree is not None:
                    tree.force_kill()
                else:
                    proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=20)
            except Exception:
                pass
        if proc is not None and type(proc.returncode) is int:
            result["exit_code"] = int(proc.returncode)
        result["duration_seconds"] = round(time.monotonic() - t0, 6)
        if tree is not None:
            tree.close()
        out_f.close()
        err_f.close()


def _extract_marker_payload(stdout_path):
    try:
        raw = _read_regular_bytes(stdout_path, DEFAULT_MAX_CHILD_LOG_BYTES, "probe stdout")
    except Exception:
        raw = b""
    if len(raw) > MAX_PROBE_TAIL_BYTES:
        # Marker is written on the final line; tail is enough unless log was huge.
        raw = raw[-MAX_PROBE_TAIL_BYTES:]
    lines = raw.decode("utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        if line.startswith(JSON_MARKER):
            try:
                payload = loads(line[len(JSON_MARKER):])
                _assert_finite_tree(payload, "probe payload")
            except Exception:
                return None
            return payload if type(payload) is dict else None
    return None


def _sha256_head_tail(path, limit):
    """Bounded hash of first limit//2 and last remainder bytes (total read <= limit)."""
    half = limit // 2
    tail_n = limit - half
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        h.update(stream.read(half))
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(half, size - tail_n))
        h.update(stream.read(max(0, size - max(half, size - tail_n))))
    return h.hexdigest()


def _log_descriptor(path, *, max_hash_bytes=None):
    """Log metadata with strictly bounded hashing IO and bounded redacted tail."""
    limit = MAX_LOG_HASH_BYTES if max_hash_bytes is None else max_hash_bytes
    if not _is_strict_int(limit) or limit < 1024:
        raise IsolatedBackendError("INVALID_LOG_HASH_LIMIT", "max_hash_bytes must be an int >= 1024")
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        return {"path": str(p), "exists": False, "bytes": 0, "sha256": None,
                "hash_scope": "NONE", "hashed_bytes": 0, "tail": ""}
    size = int(p.stat().st_size)
    if size <= limit:
        sha = _sha256_file(p)
        scope = "FULL_FILE"
        hashed = size
    else:
        sha = _sha256_head_tail(p, limit)
        scope = "BOUNDED_HEAD_TAIL_SHA256"
        hashed = min(size, limit)
    return {
        "path": str(p),
        "exists": True,
        "bytes": size,
        "sha256": sha,
        "hash_scope": scope,
        "hashed_bytes": hashed,
        "tail": _redact_text(_read_tail_text(p, MAX_LOG_TAIL_BYTES)),
    }


def read_isolated_logs(attempt_dir, *, stream="stdout", offset=0, limit=65536):
    """Bounded, redacted log page with byte cursor (never interpolates caller path)."""
    if stream not in _LOG_STREAM_FILES:
        raise IsolatedBackendError("INVALID_LOG_STREAM", "unsupported log stream name: " + str(stream))
    if not _is_strict_int(offset) or offset < 0:
        raise IsolatedBackendError("INVALID_LOG_CURSOR", "offset must be an integer >= 0")
    if not _is_strict_int(limit) or not (1 <= limit <= MAX_LOG_PAGE_BYTES):
        raise IsolatedBackendError("INVALID_LOG_LIMIT", f"limit must be int in 1..{MAX_LOG_PAGE_BYTES}")
    base = os.path.realpath(os.path.abspath(str(attempt_dir)))
    rel = _LOG_STREAM_FILES[stream]
    p = Path(base) / Path(rel)
    resolved = os.path.realpath(p)
    if not _is_inside(resolved, base):
        raise IsolatedBackendError("INVALID_LOG_STREAM", "log path escapes attempt_dir")
    if p.is_symlink() or not p.is_file():
        return {"stream": stream, "exists": False, "offset": offset, "next_offset": offset,
                "limit": limit, "file_bytes": 0, "eof": True, "text": ""}
    size = p.stat().st_size
    with p.open("rb") as stream_obj:
        stream_obj.seek(min(offset, size))
        chunk = stream_obj.read(max(0, min(limit, size - min(offset, size)))) if offset < size else b""
    next_offset = min(offset, size) + len(chunk)
    return {
        "stream": stream, "exists": True, "offset": offset, "next_offset": next_offset,
        "limit": limit, "file_bytes": int(size), "eof": next_offset >= size,
        "text": _redact_text(chunk.decode("utf-8", errors="replace")),
    }


# ---------------------------------------------------------------------------
# Preflight: static admission + live version lock + LF parser consumption proof.
# ---------------------------------------------------------------------------


def _probe_argv(runtime, script):
    return [runtime.python_executable, "-s", "-c", script]


def _read_model_config(model_path):
    """Read and minimally validate local config.json -> (model_type, cfg, raw_cfg, error_info)."""
    p = Path(model_path)
    if p.is_symlink() or not p.is_dir():
        return None, None, None, ("MODEL_PATH_INVALID", "model_path must be an existing non-symlink local directory")
    cfg_path = p / "config.json"
    try:
        raw_cfg = _read_regular_bytes(cfg_path, MAX_CONFIG_JSON_BYTES, "config.json")
        cfg = loads(raw_cfg.decode("utf-8"))
        _assert_finite_tree(cfg, "model config.json")
    except Exception as exc:
        code = "MODEL_CONFIG_MISSING" if not cfg_path.exists() else "MODEL_CONFIG_INVALID"
        return None, None, None, (code, "model config.json missing or invalid: " + type(exc).__name__)
    if type(cfg) is not dict or not isinstance(cfg.get("model_type"), str) or not cfg["model_type"]:
        return None, None, None, ("MODEL_CONFIG_INVALID", "model config.json must declare string model_type")
    return cfg["model_type"], cfg, raw_cfg, None


def _model_files_block(cfg, model_path):
    """Remaining model directory admission after combination gate passes."""
    p = Path(model_path)
    if cfg.get("auto_map") or any(x.name.endswith(".py") and x.is_file() for x in p.iterdir()):
        return _preflight_block("REMOTE_CODE_FORBIDDEN", "MODEL_ADMISSION", "model directory declares auto_map or custom .py code")
    if cfg.get("is_encoder_decoder"):
        return _preflight_block("ENCODER_DECODER_UNSUPPORTED", "MODEL_ADMISSION", "isolated SFT requires causal LM decoder")
    safetensors = sorted(x.name for x in p.iterdir() if x.is_file() and not x.is_symlink() and x.name.endswith(".safetensors"))
    if not safetensors:
        return _preflight_block("MODEL_WEIGHTS_MISSING", "MODEL_ADMISSION", "local safetensors weights required")
    has_tok_cfg = (p / "tokenizer_config.json").is_file()
    has_tok_data = any((p / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "vocab.json", "vocab.txt"))
    if not (has_tok_cfg and has_tok_data):
        return _preflight_block("TOKENIZER_MISSING", "MODEL_ADMISSION", "local tokenizer files missing")
    return None


def _weight_file_stats(p):
    """Sorted (name, bytes, mtime_ns) of top-level regular non-symlink safetensors."""
    p = Path(p)
    out = []
    for x in sorted(p.iterdir(), key=lambda q: q.name):
        if x.is_file() and not x.is_symlink() and x.name.endswith(".safetensors"):
            st = x.stat()
            out.append({"name": x.name, "bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    return out


def _build_model_info(model_path, model_type, cfg, raw_cfg):
    p = Path(model_path)
    archs = cfg.get("architectures") if type(cfg.get("architectures")) is list else []
    stats = _weight_file_stats(p)
    weight_entries = [{"name": w["name"], "bytes": w["bytes"]} for w in stats]
    cfg_sha = _sha256_bytes(raw_cfg)
    return {
        "model_path": str(p),
        "model_type": model_type,
        "actual_family": _model_family_for_type(model_type),
        "architectures": [a for a in archs if isinstance(a, str)][:16],
        "config_sha256": cfg_sha,
        "weight_files": weight_entries,
        "weight_file_stats": stats,
        "model_identity_digest": digest({"config_sha256": cfg_sha, "weight_files": weight_entries}),
        "identity_basis": "config_sha256_and_weight_size_manifest",
    }


def _check_model_unchanged_for_spawn(model_path, model_info):
    """Low-cost pre-spawn TOCTOU recheck against preflight model fingerprint."""
    if not isinstance(model_info, dict) or not model_info.get("config_sha256") or "weight_file_stats" not in model_info:
        return False, {"reason": "preflight model fingerprint missing"}
    p = Path(model_path)
    if p.is_symlink() or not p.is_dir():
        return False, {"reason": "model_dir_missing_or_symlink"}
    try:
        raw_cfg = _read_regular_bytes(p / "config.json", MAX_CONFIG_JSON_BYTES, "config.json")
    except Exception:
        return False, {"reason": "model_config_unreadable_at_spawn"}
    obs_sha = _sha256_bytes(raw_cfg)
    if obs_sha != model_info["config_sha256"]:
        return False, {"reason": "model_config_sha256_changed", "expected": model_info["config_sha256"], "observed": obs_sha}
    try:
        obs_stats = _weight_file_stats(p)
    except Exception:
        return False, {"reason": "weight_manifest_unreadable_at_spawn"}
    if obs_stats != model_info["weight_file_stats"]:
        return False, {"reason": "weight_files_or_stat_changed", "expected": model_info["weight_file_stats"], "observed": obs_stats}
    return True, {}


def _check_model_combination(eff, bindings, model_info):
    model_type = model_info["model_type"] if model_info else bindings.expected_model_type
    support = _combination_assessment(eff, bindings, model_type=model_type)
    if support["enabled"]:
        return None
    first = support["reason_codes"][0] if support["reason_codes"] else "MODEL_FAMILY_UNVERIFIED"
    category = _ASSESSMENT_CATEGORY.get(first, "COMBINATION_DISABLED")
    details = {"reason_codes": support["reason_codes"], "support_status": support["status"]}
    if support.get("model_type") in HYMT_MODEL_TYPES or support["support_family"] == "hy_mt":
        details["unproven"] = isolated_backend_support_catalog()["hy_mt"]["llama_factory"]["unproven"]
    return _preflight_block(first, category, "combination disabled by 06F support policy", support=support, details=details)


def _preflight_block(code, category, reason, *, support=None, details=None, probe_runs=None,
                     versions=None, extra=None):
    body = {
        "schema": PREFLIGHT_SCHEMA,
        "decision": "BLOCKED",
        "code": str(code),
        "failure_category": category if category in FAILURE_CATEGORIES else "COMBINATION_DISABLED",
        "reason": _redact_text(reason)[:500],
        "blockers": [str(code)],
        "support": _json_copy(support or {}, "support"),
        "details": _json_copy(details or {}, "details"),
        "versions": _json_copy(versions or {}, "versions"),
        "probe_runs": _json_copy(list(probe_runs or []), "probe_runs"),
        "prelaunch_config_verified": False,
        "training_launched": False,
        "runnable": False,
        "training_authorized": False,
    }
    if extra:
        safe_extra = {k: v for k, v in extra.items() if k not in ("runnable", "training_authorized", "training_launched")}
        body.update(_json_copy(safe_extra, "preflight extra"))
    return body


def _preflight_cancel(probe_runs):
    return {
        "schema": PREFLIGHT_SCHEMA, "decision": "CANCELLED", "code": "RUN_CANCELLED",
        "failure_category": "CANCELLED", "reason": "cancel requested during preflight",
        "blockers": ["RUN_CANCELLED"], "probe_runs": _json_copy(list(probe_runs or []), "probe_runs"),
        "prelaunch_config_verified": False, "training_launched": False,
        "runnable": False, "training_authorized": False,
    }


def _verify_parser_flat(eff, bindings, flat, sections):
    """Verify all EffectiveConfig parameters plus runtime/safety keys on LF dataclasses."""
    from ...workflow.extension_sdk import (
        ConsumptionVerificationError, _consumption_values_equal,
        verify_backend_consumption,
    )
    parser_receipt = None
    try:
        parser_receipt = verify_backend_consumption(
            eff, native_config=flat, config_digest=eff.identity,
            adapter_version=None)
    except ConsumptionVerificationError as exc:
        report = getattr(exc, "consumption_report", {}) or {}
        unconsumed = report.get("unconsumed") or {}
        mismatches = report.get("mismatches") or []
        u_items = dict(list(unconsumed.items())[:MAX_FAILURE_ITEMS])
        details = {
            "unconsumed": _json_copy(u_items, "unconsumed"),
            "unconsumed_count": len(unconsumed),
            "mismatches": _json_copy(list(mismatches)[:MAX_FAILURE_ITEMS], "mismatches"),
            "mismatch_count": len(mismatches),
            "consumption_errors": list(exc.field_errors)[:MAX_FAILURE_ITEMS],
        }
        code = exc.code or ("PARAMETER_NOT_CONSUMED" if unconsumed else "PARAMETER_CONSUMPTION_MISMATCH")
        return None, _preflight_block(code, "CONFIG_DEVIATION", "LLaMA-Factory parsed config deviates from EffectiveConfig", details=details)

    # Cross-section collision guard: no dataclass section may disagree on a target key.
    for name in sorted(eff.parameters):
        for path, exp_val in (eff.trace[name].get("target_values") or {}).items():
            for sec_name, sec_map in sections.items():
                if path in sec_map and not _consumption_values_equal(exp_val, sec_map[path]):
                    return None, _preflight_block(
                        "PARAMETER_CONSUMPTION_MISMATCH", "CONFIG_DEVIATION",
                        f"section {sec_name} disagrees with EffectiveConfig on {path}",
                        details={"parameter": name, "section": sec_name, "path": path})

    def mismatch(binding_key, expected, observed):
        return _preflight_block(
            "RUNTIME_BINDING_MISMATCH", "CONFIG_DEVIATION",
            f"LLaMA-Factory parser did not preserve binding {binding_key}",
            details={"binding": binding_key, "expected": expected, "observed": _safe_observed(observed)})

    if not _is_strict_int(flat.get("per_device_train_batch_size")) or flat["per_device_train_batch_size"] != bindings.per_device_train_batch_size:
        return None, mismatch("per_device_train_batch_size", bindings.per_device_train_batch_size, flat.get("per_device_train_batch_size"))
    if flat.get("template") != bindings.template:
        return None, mismatch("template", bindings.template, flat.get("template"))
    if flat.get("dataset") != bindings.dataset_name:
        return None, mismatch("dataset", bindings.dataset_name, flat.get("dataset"))
    obs_model = flat.get("model_name_or_path")
    if not isinstance(obs_model, str) or (
        os.path.normcase(os.path.abspath(obs_model)) != os.path.normcase(os.path.abspath(bindings.model_path))
    ):
        return None, mismatch("model_name_or_path", bindings.model_path, obs_model)

    if yaml_cfg_get(flat, "finetuning_type") == "lora" or "lora_target" in flat:
        obs_lt = flat.get("lora_target")
        expected_lt = bindings.lora_target
        if expected_lt == "all":
            lt_ok = (obs_lt == "all")
        elif isinstance(obs_lt, str):
            lt_ok = set(x for x in obs_lt.split(",") if x) == bindings.lora_target_suffixes
        elif type(obs_lt) is list:
            lt_ok = all(isinstance(x, str) for x in obs_lt) and set(obs_lt) == bindings.lora_target_suffixes
        else:
            lt_ok = False
        if not lt_ok:
            return None, mismatch("lora_target", expected_lt, obs_lt)

    required_safety = ("val_size", "do_eval", "eval_strategy", "trust_remote_code")
    missing_safety = [k for k in required_safety if k not in flat]
    if missing_safety:
        return None, _preflight_block(
            "BACKEND_SAFETY_CONFIG_DEVIATION", "CONFIG_DEVIATION",
            "backend parser flat readback is missing required safety keys: " + ", ".join(missing_safety),
            details={"missing_keys": missing_safety,
                     "expected": {"val_size": 0.0, "do_eval": False, "eval_strategy": "no", "trust_remote_code": False}})

    for key in ("trust_remote_code", "do_eval", "load_best_model_at_end"):
        if key in flat and flat[key] is not False:
            return None, _preflight_block(
                "BACKEND_SAFETY_CONFIG_DEVIATION", "CONFIG_DEVIATION",
                f"backend safety invariant {key} must remain False",
                details={"field": key, "expected": False, "observed": _safe_observed(flat[key])})
    vs = flat["val_size"]
    if not _is_number(vs) or float(vs) != 0.0:
        return None, _preflight_block(
            "BACKEND_SAFETY_CONFIG_DEVIATION", "CONFIG_DEVIATION",
            "backend val_size must remain 0 (no validation/holdout split carved from FIT)",
            details={"field": "val_size", "expected": 0.0, "observed": _safe_observed(vs)})
    if flat["eval_strategy"] != "no":
        return None, _preflight_block(
            "BACKEND_SAFETY_CONFIG_DEVIATION", "CONFIG_DEVIATION",
            "backend eval_strategy must remain 'no'",
            details={"field": "eval_strategy", "expected": "no", "observed": _safe_observed(flat["eval_strategy"])})

    return parser_receipt.to_dict(), None


def _safe_observed(value):
    try:
        return _json_copy(value, "observed")
    except Exception:
        return str(value)[:200]


def _check_lock_file(runtime, *, versions):
    if runtime.lock_file is None:
        return None, None
    p = Path(runtime.lock_file)
    if not p.is_file():
        return _preflight_block("VERSION_LOCK_FILE_MISSING", "VERSION_LOCK", "declared lock_file does not exist",
                                versions=versions), None
    try:
        raw = _read_regular_bytes(p, MAX_LOCK_BYTES, "lock_file")
        text = raw.decode("utf-8")
    except Exception as exc:
        return _preflight_block("VERSION_LOCK_FILE_MISSING", "VERSION_LOCK", "lock_file unreadable: " + type(exc).__name__,
                                versions=versions), None
    pins = []
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if s.endswith("\\"):
            s = s[:-1].rstrip()
        m = re.match(r"^llamafactory\s*==\s*([^\s;]+)", s, re.I)
        if m:
            pins.append(m.group(1))
    sha = _sha256_bytes(raw)
    if not pins:
        return _preflight_block("VERSION_LOCK_MISMATCH", "VERSION_LOCK", "lock_file has no llamafactory== entry",
                                versions=versions, details={"lock_file_sha256": sha}), sha
    if any(v != runtime.version_pin for v in pins):
        return _preflight_block("VERSION_LOCK_MISMATCH", "VERSION_LOCK", "lock_file llamafactory pin disagrees with version_pin",
                                versions=versions, details={"lock_file_sha256": sha, "lock_pins": pins[:8]}), sha
    return None, sha


def _check_compile_holds(eff, bindings, support):
    for code in sorted(_HONORED_RESOURCE_BLOCKERS):
        if code in eff.blockers:
            return _preflight_block(code, "RESOURCE", "04B resource estimate blocker still active", support=support,
                                    details={"blockers": list(eff.blockers)})
    for code in support["reason_codes"]:
        if code in _HONORED_COMBINATION_BLOCKERS:
            return _preflight_block(code, "COMBINATION_DISABLED", "04B method/backend hold blocker active", support=support,
                                    details={"blockers": list(eff.blockers)})
    if eff.adaptation_requirements:
        codes = [str(r.get("code")) for r in eff.adaptation_requirements[:16] if isinstance(r, dict) and r.get("code")]
        return _preflight_block("METHOD_ADAPTATION_REQUIREMENT", "COMBINATION_DISABLED",
                                "method declares blocking adaptation requirements", support=support,
                                details={"adaptation_codes": codes})
    return None


def _dataset_preflight(bindings, plan):
    try:
        rows = bindings.rows if bindings.rows is not None else _load_dataset_file_rows(bindings.dataset_file)
        _, summary = _normalize_alpaca_rows(rows)
    except IsolatedBackendError as exc:
        category = "DATA_ADMISSION" if exc.code in ("DATA_ROLE_NOT_TRAINABLE", "DATASET_INVALID") else "DATA_ADMISSION"
        return None, _preflight_block(exc.code, category, exc.reason)
    expected_declared = bindings.dataset_sha256 or plan.dataset_content_sha256
    if expected_declared is not None and summary["materialized_sha256"] != expected_declared:
        return None, _preflight_block(
            "DATASET_DIGEST_MISMATCH", "CONFIG_DEVIATION", "dataset digest differs from bound dataset_sha256",
            details={"expected_sha256": expected_declared, "observed_sha256": summary["materialized_sha256"]})
    summary["dataset_name"] = bindings.dataset_name
    summary["source"] = "inline_rows" if bindings.rows is not None else "dataset_file"
    if bindings.dataset_file is not None:
        summary["dataset_file"] = bindings.dataset_file
    return summary, None


def _run_preflight(plan, *, cancel_event=None, check=None, poll_interval=0.05,
                   terminate_grace=2.0, yaml_inspect_path, workdir, log_dir,
                   max_log_bytes=DEFAULT_MAX_CHILD_LOG_BYTES, records=None,
                   env_override=None):
    eff = EffectiveConfig.from_dict(plan.effective_config)
    bindings = LLaMAFactoryBindings.from_dict(plan.bindings)
    runtime = IsolatedRuntime.from_dict(plan.runtime)
    probe_records = records if records is not None else []
    child_env = dict(plan.env if env_override is None else env_override)

    if _cancel_requested(cancel_event):
        return _preflight_cancel(probe_records)

    model_type, cfg, raw_cfg, err = _read_model_config(bindings.model_path)
    if err is not None:
        return _preflight_block(err[0], "MODEL_ADMISSION", err[1], probe_runs=probe_records)

    expected_family = _model_family_for_type(model_type)
    family_support = _combination_assessment(eff, bindings, model_type=model_type)
    if bindings.expected_model_type is not None and bindings.expected_model_type != model_type:
        return _preflight_block(
            "MODEL_BINDING_MISMATCH", "CONFIG_DEVIATION", "declared expected_model_type disagrees with local config.json",
            support=family_support, probe_runs=probe_records,
            details={"expected": bindings.expected_model_type, "observed": model_type, "actual_family": expected_family})
    if bindings.model_family is not None and bindings.model_family != expected_family:
        return _preflight_block(
            "MODEL_BINDING_MISMATCH", "CONFIG_DEVIATION", "declared model_family disagrees with local config.json model_type",
            support=family_support, probe_runs=probe_records,
            details={"expected": bindings.model_family, "actual": expected_family, "model_type": model_type})

    comb_block = _check_model_combination(eff, bindings, {"model_type": model_type})
    if comb_block is not None:
        comb_block["probe_runs"] = _json_copy(probe_records, "probe_runs")
        return comb_block

    hold_block = _check_compile_holds(eff, bindings, family_support)
    if hold_block is not None:
        hold_block["probe_runs"] = _json_copy(probe_records, "probe_runs")
        return hold_block

    files_block = _model_files_block(cfg, bindings.model_path)
    if files_block is not None:
        files_block["probe_runs"] = _json_copy(probe_records, "probe_runs")
        files_block["support"] = _json_copy(family_support, "support")
        return files_block
    model_info = _build_model_info(bindings.model_path, model_type, cfg, raw_cfg)

    # Model target layout meta-check (qwen3 repo-grounded layout; no weights allocated).
    if model_info["model_type"] in ("qwen3",):
        try:
            from ...workflow.df13_arms import assess_target_layout
            layout = assess_target_layout(
                bindings.model_path, rank=eff.parameters.get("rank"),
                target_modules=sorted(bindings.lora_target_suffixes) if bindings.lora_target_suffixes is not None else None)
            layout_summary = {
                "performed": True, "supported": bool(layout.get("supported")),
                "matched_module_count": layout.get("matched_module_count"),
                "target_modules": list(layout.get("target_modules") or [])[:32],
                "reasons": [str(r)[:240] for r in (layout.get("reasons") or [])[:16]],
            }
        except Exception as exc:
            return _preflight_block("TARGET_LAYOUT_PROBE_FAILED", "MODEL_ADMISSION",
                                    "target layout probe failed: " + type(exc).__name__,
                                    support=_combination_assessment(eff, bindings, model_type=model_info["model_type"]),
                                    details={"model": model_info}, probe_runs=probe_records)
        if not layout_summary["supported"]:
            return _preflight_block("TARGET_LAYOUT_UNSUPPORTED", "MODEL_ADMISSION",
                                    "requested LoRA targets do not match model linear modules",
                                    support=_combination_assessment(eff, bindings, model_type=model_info["model_type"]),
                                    details={"layout": layout_summary, "model": model_info}, probe_runs=probe_records)
    else:
        layout_summary = {"performed": False, "reason": "outside df13 meta-layout allowlist; verified by LF parser and adapter_config readback"}

    ds_summary, ds_block = _dataset_preflight(bindings, plan)
    if ds_block is not None:
        ds_block["probe_runs"] = _json_copy(probe_records, "probe_runs")
        return ds_block

    # Executable and CLI path checks.
    py_path = Path(runtime.python_executable)
    if not py_path.is_file():
        return _preflight_block("CLI_MISSING", "CLI_MISSING", "python_executable does not exist",
                                details={"missing_component": "python_executable"}, probe_runs=probe_records)
    for label, exe in (("cli_executable", runtime.cli_executable),
                       ("argv_prefix[0]", runtime.argv_prefix[0] if runtime.argv_prefix else None)):
        if exe is not None and not Path(exe).is_file():
            return _preflight_block("CLI_MISSING", "CLI_MISSING", label + " does not exist",
                                    details={"missing_component": label}, probe_runs=probe_records)
    for mp in runtime.module_paths:
        if not Path(mp).is_dir():
            return _preflight_block("CLI_PROBE_FAILED", "CLI_MISSING", "declared module_paths directory missing",
                                    details={"missing_component": "module_paths"}, probe_runs=probe_records)

    if runtime.version_pin is None:
        return _preflight_block("VERSION_LOCK_REQUIRED", "VERSION_LOCK", "exact llamafactory version_pin is required for launch",
                                probe_runs=probe_records)

    # Read-only metadata probe in target interpreter.
    rt_argv = _probe_argv(runtime, _RUNTIME_PROBE_SCRIPT)
    rt_res = _run_controlled_child(
        rt_argv, cwd=workdir, env=child_env, timeout_s=plan.probe_timeout_seconds,
        cancel_event=cancel_event, check=check, poll_interval=poll_interval,
        terminate_grace=terminate_grace, log_dir=log_dir, log_prefix="runtime-probe",
        max_log_bytes=max_log_bytes, records=probe_records, kind="runtime_probe")
    if rt_res["cancelled"]:
        return _preflight_cancel(probe_records)
    rt_payload = _extract_marker_payload(os.path.join(log_dir, "runtime-probe.stdout.log"))
    versions = dict((rt_payload or {}).get("versions") or {})
    py_version = (rt_payload or {}).get("python_version")
    versions["python"] = py_version
    if rt_res["spawn_error"] is not None:
        code = "CLI_MISSING" if rt_res["spawn_error"] == "FileNotFoundError" else "CLI_PROBE_FAILED"
        return _preflight_block(code, "CLI_MISSING", "runtime probe failed to spawn: " + rt_res["spawn_error"],
                                versions=versions, probe_runs=probe_records)
    if rt_res["timed_out"]:
        return _preflight_block("CLI_PROBE_TIMEOUT", "CLI_MISSING", "runtime metadata probe timed out",
                                versions=versions, probe_runs=probe_records, extra={"probe_timed_out": True})
    if rt_res["log_limit_exceeded"]:
        return _preflight_block("LOG_LIMIT_EXCEEDED", "RESOURCE", "runtime probe exceeded log size bound",
                                versions=versions, probe_runs=probe_records)
    if rt_payload is None or rt_res["exit_code"] != 0:
        return _preflight_block("CLI_PROBE_FAILED", "CLI_MISSING", "runtime metadata probe failed or returned invalid output",
                                versions=versions, probe_runs=probe_records,
                                details={"probe_exit_code": rt_res["exit_code"],
                                         "stderr_tail": _redact_text(_read_tail_text(os.path.join(log_dir, "runtime-probe.stderr.log"), 4096))[-800:]})

    if not rt_payload.get("module_present") or not rt_payload.get("cli_module_present") or not rt_payload.get("hparams_module_present"):
        missing = []
        if not rt_payload.get("module_present"):
            missing.append("llamafactory_distribution")
        if not rt_payload.get("cli_module_present"):
            missing.append("llamafactory.cli")
        if not rt_payload.get("hparams_module_present"):
            missing.append("llamafactory.hparams")
        return _preflight_block("CLI_MISSING", "CLI_MISSING", "LLaMA-Factory package/CLI module is not installed in target interpreter",
                                versions=versions, probe_runs=probe_records,
                                details={"missing_component": "llamafactory_module", "missing_modules": missing},
                                extra={"version_lock_verified": False})

    obs_lf = versions.get("llamafactory")
    if obs_lf != runtime.version_pin:
        return _preflight_block("VERSION_LOCK_MISMATCH", "VERSION_LOCK", "installed llamafactory version differs from version_pin",
                                versions=versions, probe_runs=probe_records,
                                details={"package": "llamafactory", "expected": runtime.version_pin, "observed": obs_lf},
                                extra={"version_lock_verified": False})
    missing_pkgs = [p for p in ("torch", "transformers", "peft", "accelerate", "datasets", "pyyaml") if not versions.get(p)]
    if missing_pkgs:
        return _preflight_block("RUNTIME_DEPENDENCY_MISSING", "CLI_MISSING", "required runtime packages missing in target interpreter",
                                versions=versions, probe_runs=probe_records,
                                details={"missing_packages": missing_pkgs}, extra={"version_lock_verified": False})
    if runtime.expected_transformers_version is not None and versions.get("transformers") != runtime.expected_transformers_version:
        return _preflight_block("VERSION_LOCK_MISMATCH", "VERSION_LOCK", "transformers version differs from expected_transformers_version",
                                versions=versions, probe_runs=probe_records,
                                details={"package": "transformers", "expected": runtime.expected_transformers_version,
                                         "observed": versions.get("transformers")}, extra={"version_lock_verified": False})

    lock_block, lock_sha = _check_lock_file(runtime, versions=versions)
    if lock_block is not None:
        lock_block["probe_runs"] = _json_copy(probe_records, "probe_runs")
        return lock_block

    # Pre-launch LLaMA-Factory own parser readback of exact YAML bytes.
    yaml_path = Path(yaml_inspect_path)
    try:
        yaml_bytes = _read_regular_bytes(yaml_path, MAX_DATASET_BYTES, "yaml_inspect_file")
    except OSError:
        return _preflight_block("CONFIG_INSPECT_INVALID", "CONFIG_DEVIATION",
                                "YAML file missing before config inspection", probe_runs=probe_records)
    except ValueError as exc:
        return _preflight_block("YAML_MUTATED_DURING_INSPECTION", "CONFIG_DEVIATION", str(exc)[:200],
                                probe_runs=probe_records)
    yaml_before_sha = _sha256_bytes(yaml_bytes)
    if yaml_before_sha != plan.yaml_sha256:
        return _preflight_block("YAML_MUTATED_DURING_INSPECTION", "CONFIG_DEVIATION", "YAML sha256 before inspection differs from plan",
                                probe_runs=probe_records)

    ci_argv = [runtime.python_executable, "-s", "-c", _CONFIG_INSPECT_SCRIPT, str(yaml_path)]
    ci_res = _run_controlled_child(
        ci_argv, cwd=workdir, env=child_env, timeout_s=plan.probe_timeout_seconds,
        cancel_event=cancel_event, check=check, poll_interval=poll_interval,
        terminate_grace=terminate_grace, log_dir=log_dir, log_prefix="config-inspect",
        max_log_bytes=max_log_bytes, records=probe_records, kind="config_inspect")
    if ci_res["cancelled"]:
        return _preflight_cancel(probe_records)
    try:
        yaml_after_sha = _sha256_file(yaml_path)
    except OSError:
        yaml_after_sha = None
    if yaml_after_sha != plan.yaml_sha256:
        return _preflight_block("YAML_MUTATED_DURING_INSPECTION", "CONFIG_DEVIATION", "YAML changed during config inspection",
                                versions=versions, probe_runs=probe_records)

    ci_payload = _extract_marker_payload(os.path.join(log_dir, "config-inspect.stdout.log"))
    if ci_res["log_limit_exceeded"]:
        return _preflight_block("LOG_LIMIT_EXCEEDED", "RESOURCE", "config inspection exceeded log size bound",
                                versions=versions, probe_runs=probe_records)
    if ci_res["timed_out"]:
        return _preflight_block("CONFIG_INSPECT_TIMEOUT", "CONFIG_DEVIATION", "LLaMA-Factory config parser readback timed out",
                                versions=versions, probe_runs=probe_records, extra={"probe_timed_out": True})
    if ci_res["spawn_error"] is not None or ci_res["exit_code"] != 0 or not isinstance(ci_payload, dict):
        stderr_tail = _redact_text(_read_tail_text(os.path.join(log_dir, "config-inspect.stderr.log"), 8192))[-1000:]
        stdout_tail = _redact_text(_read_tail_text(os.path.join(log_dir, "config-inspect.stdout.log"), 8192))[-600:]
        return _preflight_block("CONFIG_INSPECT_FAILED", "CONFIG_DEVIATION",
                                "LLaMA-Factory config inspection subprocess failed",
                                versions=versions, probe_runs=probe_records,
                                details={"inspect_exit_code": ci_res["exit_code"], "stderr_tail": stderr_tail, "stdout_tail": stdout_tail})

    if ci_payload.get("ok") is not True:
        err_type = str(ci_payload.get("error_type") or "ValueError")[:100]
        err_msg = _redact_text(ci_payload.get("error_message") or "")[:600]
        return _preflight_block("LLAMA_FACTORY_CONFIG_REJECTED", "CONFIG_DEVIATION",
                                "LLaMA-Factory get_train_args rejected compiled YAML",
                                versions=versions, probe_runs=probe_records,
                                details={"error_type": err_type, "error_message": err_msg},
                                extra={"version_lock_verified": True, "lock_file_sha256": lock_sha})

    if ci_payload.get("dist_version") != runtime.version_pin:
        return _preflight_block("VERSION_LOCK_MISMATCH", "VERSION_LOCK", "config inspector observed different llamafactory version",
                                versions=versions, probe_runs=probe_records,
                                details={"expected": runtime.version_pin, "observed": ci_payload.get("dist_version")},
                                extra={"version_lock_verified": False})
    flat = ci_payload.get("flat")
    sections = ci_payload.get("sections")
    yaml_readback = ci_payload.get("yaml_readback")
    if type(flat) is not dict or type(sections) is not dict or type(yaml_readback) is not dict:
        return _preflight_block("CONFIG_INSPECT_INVALID", "CONFIG_DEVIATION", "config inspection payload shape invalid",
                                versions=versions, probe_runs=probe_records)
    try:
        yaml_file_parsed = _yaml_module().safe_load(plan.yaml_text)
        if canonical(yaml_readback) != canonical(yaml_file_parsed) or canonical(yaml_file_parsed) != canonical(plan.yaml):
            raise ValueError("yaml readback differs from plan YAML")
    except Exception:
        return _preflight_block("YAML_READBACK_MISMATCH", "CONFIG_DEVIATION", "parsed YAML readback differs from plan YAML",
                                versions=versions, probe_runs=probe_records)

    parser_receipt_dict, parser_block = _verify_parser_flat(eff, bindings, flat, sections)
    if parser_block is not None:
        parser_block["versions"] = _json_copy(versions, "versions")
        parser_block["probe_runs"] = _json_copy(probe_records, "probe_runs")
        parser_block["version_lock_verified"] = True
        parser_block["lock_file_sha256"] = lock_sha
        parser_block["support"] = _json_copy(_combination_assessment(eff, bindings, model_type=model_info["model_type"]), "support")
        return parser_block

    support = _combination_assessment(eff, bindings, model_type=model_info["model_type"])
    return {
        "schema": PREFLIGHT_SCHEMA,
        "decision": "READY",
        "code": "OK",
        "failure_category": "NONE",
        "reason": "",
        "blockers": [],
        "details": {"layout": layout_summary},
        "versions": _json_copy(versions, "versions"),
        "version_pin": runtime.version_pin,
        "version_lock_verified": True,
        "lock_file_sha256": lock_sha,
        "support": support,
        "support_family": support["support_family"],
        "model": model_info,
        "dataset": ds_summary,
        "prelaunch_config_verified": True,
        "parser_consumption": parser_receipt_dict,
        "probe_runs": _json_copy(probe_records, "probe_runs"),
        "training_launched": False,
        "runnable": False,
        "training_authorized": False,
    }


def preflight_isolated_plan(plan, *, cancel_event=None, check=None, poll_interval=0.05,
                            terminate_grace_seconds=2.0):
    """Non-training preflight. Never creates ``plan.attempt_dir`` or launches training."""
    p = IsolatedCommandPlan.from_dict(plan)
    poll_v = _validate_timeout(poll_interval, "poll_interval", lo=0.005, hi=2.0)
    grace_v = _validate_timeout(terminate_grace_seconds, "terminate_grace_seconds", lo=0.05, hi=60.0)
    _validate_cancel_and_check(cancel_event, check)
    with tempfile.TemporaryDirectory(prefix="xmodel-06f-preflight-") as tmp:
        workdir = os.path.join(tmp, "workdir")
        log_dir = os.path.join(tmp, "logs")
        os.makedirs(workdir, exist_ok=True)
        yaml_tmp = os.path.join(tmp, YAML_FILENAME)
        write_exclusive_bytes(yaml_tmp, p.yaml_text.encode("utf-8"))
        probe_env = dict(p.env)
        probe_tmp = os.path.join(tmp, "tmp")
        os.makedirs(probe_tmp, exist_ok=True)
        for tk in ("TMP", "TEMP", "TMPDIR"):
            probe_env[tk] = probe_tmp
        for hk in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_DATASETS_CACHE", "TORCH_HOME", "XDG_CACHE_HOME"):
            hdir = os.path.join(tmp, "cache", hk.lower())
            os.makedirs(hdir, exist_ok=True)
            probe_env[hk] = hdir
        report = _run_preflight(
            p, cancel_event=cancel_event, check=check, poll_interval=poll_v,
            terminate_grace=grace_v, yaml_inspect_path=yaml_tmp, workdir=workdir, log_dir=log_dir,
            env_override=probe_env)
    report["plan_digest"] = p.plan_digest
    report["config_digest"] = p.config_digest
    report["yaml_sha256"] = p.yaml_sha256
    report["attempt_dir_untouched"] = not os.path.lexists(p.attempt_dir)
    report["evidence_class"] = p.evidence_class
    report["report_digest"] = digest(report)
    return report


def preflight_isolated_backend(effective_config, bindings=None, *, runtime, attempt_dir,
                               timeout_seconds=600.0, probe_timeout_seconds=120.0, **kw):
    plan = compile_isolated_plan(
        effective_config, bindings, runtime=runtime, attempt_dir=attempt_dir,
        timeout_seconds=timeout_seconds, probe_timeout_seconds=probe_timeout_seconds)
    report = preflight_isolated_plan(plan, **kw)
    report["plan"] = plan.to_dict()
    return report


# ---------------------------------------------------------------------------
# IsolatedBackendReceipt and result/artifact readback.
# ---------------------------------------------------------------------------


def _utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class IsolatedBackendReceipt:
    """Durable, tamper-evident 06F receipt; never execution authority."""

    status: str
    code: str
    failure_category: str
    backend: str
    route: str
    config_digest: str
    plan_digest: str
    argv: list
    yaml: dict
    yaml_path: str
    yaml_sha256: str
    cwd: str
    env: dict
    timeout_seconds: float
    evidence_class: str
    adapter_version: str
    support: dict
    versions: dict
    version_pin: str | None
    version_lock_verified: bool
    lock_file_sha256: str | None
    launched: bool
    exit_code: int | None
    pid: int | None
    cancel_requested: bool
    timed_out: bool
    prelaunch_config_verified: bool
    consumption_verified: bool
    config_verified: bool
    consumption_receipt: dict | None
    parser_consumption: dict | None
    native_evidence_digest: str | None
    results: dict
    logs: dict
    probe_runs: list
    reason: str
    config_deviation: dict
    preflight_digest: str | None
    started_at: str
    finished_at: str
    duration_seconds: float
    receipt_path: str
    holdout_read: bool = False
    eval_observed: bool = False
    runnable: bool = False
    training_authorized: bool = False
    schema: str = RECEIPT_SCHEMA

    def __post_init__(self):
        if self.schema != RECEIPT_SCHEMA or self.backend != "llama_factory":
            raise IsolatedBackendError("INVALID_RECEIPT", "invalid isolated backend receipt schema/backend")
        if self.status not in RECEIPT_STATUSES or self.failure_category not in FAILURE_CATEGORIES:
            raise IsolatedBackendError("INVALID_RECEIPT", "unknown receipt status or failure_category")
        if not isinstance(self.code, str) or not self.code:
            raise IsolatedBackendError("INVALID_RECEIPT", "receipt code required")
        for flag in ("launched", "version_lock_verified", "cancel_requested", "timed_out",
                     "prelaunch_config_verified", "consumption_verified", "config_verified", "eval_observed"):
            if type(getattr(self, flag)) is not bool:
                raise IsolatedBackendError("INVALID_RECEIPT", flag + " must be bool")
        if self.runnable is not False or self.training_authorized is not False or self.holdout_read is not False:
            raise IsolatedBackendError("FORBIDDEN_RECEIPT_AUTHORITY", "receipt never grants run authority or holdout access")
        if self.evidence_class not in ("RUNTIME_ENVIRONMENT", "FIXTURE_MODULE_OVERRIDE", "CUSTOM_ARGV_LAUNCHER"):
            raise IsolatedBackendError("INVALID_RECEIPT", "invalid evidence_class")
        for field_name in ("config_digest", "plan_digest", "yaml_sha256"):
            v = getattr(self, field_name)
            if not isinstance(v, str) or not _HEX64_RE.fullmatch(v):
                raise IsolatedBackendError("INVALID_RECEIPT", field_name + " must be sha256 hex")
        for field_name in ("lock_file_sha256", "native_evidence_digest", "preflight_digest"):
            v = getattr(self, field_name)
            if v is not None and (not isinstance(v, str) or not _HEX64_RE.fullmatch(v)):
                raise IsolatedBackendError("INVALID_RECEIPT", field_name + " must be sha256 hex or null")
        if self.exit_code is not None and type(self.exit_code) is not int:
            raise IsolatedBackendError("INVALID_RECEIPT", "exit_code must be int or null")
        if self.pid is not None and (type(self.pid) is not int or self.pid <= 0):
            raise IsolatedBackendError("INVALID_RECEIPT", "pid must be positive int or null")
        if not self.launched and self.exit_code is not None:
            raise IsolatedBackendError("INVALID_RECEIPT", "exit_code must be null when training was never launched")
        if self.launched and self.pid is None:
            raise IsolatedBackendError("INVALID_RECEIPT", "launched receipt must record child pid")
        if self.evidence_class not in ("RUNTIME_ENVIRONMENT", "FIXTURE_MODULE_OVERRIDE", "CUSTOM_ARGV_LAUNCHER"):
            raise IsolatedBackendError("INVALID_RECEIPT", "invalid evidence class")

        if self.status == "SUCCEEDED":
            if (self.exit_code != 0 or type(self.exit_code) is not int or not self.launched
                    or self.cancel_requested or self.timed_out or self.failure_category != "NONE"
                    or self.code != "OK" or not self.prelaunch_config_verified
                    or not self.consumption_verified or not self.config_verified or self.eval_observed):
                raise IsolatedBackendError("INVALID_RECEIPT", "SUCCEEDED receipt invariants violated")
            if type(self.consumption_receipt) is not dict or type(self.results.get("artifact_digest")) is not str \
                    or not _HEX64_RE.fullmatch(self.results["artifact_digest"]):
                raise IsolatedBackendError("INVALID_RECEIPT", "SUCCEEDED receipt requires consumption_receipt and artifact_digest")
        else:
            if self.consumption_verified or self.config_verified:
                raise IsolatedBackendError("INVALID_RECEIPT", "non-SUCCEEDED receipt cannot claim verified consumption")
        if self.status == "BLOCKED":
            if self.launched or self.exit_code is not None:
                raise IsolatedBackendError("INVALID_RECEIPT", "BLOCKED receipt must never have launched training")
        if self.status == "CANCELLED":
            if self.failure_category != "CANCELLED" or self.code != "RUN_CANCELLED" or not self.cancel_requested:
                raise IsolatedBackendError("INVALID_RECEIPT", "CANCELLED receipt requires RUN_CANCELLED and cancel_requested")
        if self.eval_observed and self.status != "FAILED":
            raise IsolatedBackendError("INVALID_RECEIPT", "eval_observed=True is only a FAILED outcome")
        if self.timed_out and (self.status != "FAILED" or self.code != "RUN_TIMEOUT"):
            raise IsolatedBackendError("INVALID_RECEIPT", "timed_out requires FAILED RUN_TIMEOUT")

        for attr in ("yaml", "env", "support", "versions", "results", "logs", "config_deviation"):
            object.__setattr__(self, attr, _json_copy(getattr(self, attr), attr))
        object.__setattr__(self, "argv", list(self.argv))
        for attr in ("consumption_receipt", "parser_consumption"):
            v = getattr(self, attr)
            if v is not None:
                object.__setattr__(self, attr, _json_copy(v, attr))
        object.__setattr__(self, "probe_runs", _json_copy(list(self.probe_runs), "probe_runs"))
        _assert_finite_tree(self.results, "receipt results")
        _assert_finite_tree(self.config_deviation, "receipt config_deviation")

    @property
    def state(self):
        return self.status

    @property
    def identity(self):
        return self.receipt_digest

    @property
    def receipt_digest(self):
        return digest(asdict(self))

    def to_dict(self):
        body = _json_copy(asdict(self), "receipt body")
        body["receipt_digest"] = self.receipt_digest
        return body

    def __getitem__(self, key):
        return self.to_dict()[key]

    @classmethod
    def from_dict(cls, value):
        if isinstance(value, cls):
            return cls.from_dict(value.to_dict())
        if type(value) is not dict:
            raise IsolatedBackendError("INVALID_RECEIPT", "receipt must be a mapping or IsolatedBackendReceipt")
        allowed = set(cls.__dataclass_fields__) | {"receipt_digest"}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise IsolatedBackendError("INVALID_RECEIPT", "unsupported receipt fields: " + ", ".join(unknown))
        claimed = value.get("receipt_digest")
        if "receipt_digest" not in value or not isinstance(claimed, str) or not claimed:
            raise IsolatedBackendError("RECEIPT_DIGEST_MISSING", "receipt_digest is required; missing/null/empty receipt_digest is refused")
        kwargs = {k: value[k] for k in cls.__dataclass_fields__ if k in value}
        try:
            obj = cls(**kwargs)
        except IsolatedBackendError:
            raise
        except TypeError as exc:
            raise IsolatedBackendError("INVALID_RECEIPT", "invalid receipt fields") from exc
        if claimed != obj.receipt_digest:
            raise IsolatedBackendError("RECEIPT_DIGEST_MISMATCH", "receipt_digest mismatch (tampered or stale receipt)")
        return obj


def load_isolated_receipt(path):
    """Load and digest-verify a persisted isolated-backend-receipt.json (no symlinks)."""
    p = Path(path)
    try:
        raw = _read_regular_bytes(p, MAX_RECEIPT_BYTES, "receipt file")
        value = loads(raw.decode("utf-8"))
        _assert_finite_tree(value, "receipt file")
    except IsolatedBackendError:
        raise
    except Exception as exc:
        raise IsolatedBackendError("RECEIPT_INVALID", "receipt file unreadable or non-finite: " + type(exc).__name__) from exc
    return IsolatedBackendReceipt.from_dict(value)


def _valid_safetensors_file(path):
    """Validate safetensors header and tensor byte offsets with stdlib (never unpickles)."""
    p = Path(path)
    try:
        if p.is_symlink() or not p.is_file():
            return False
        total = p.stat().st_size
        if total < 12:
            return False
        with p.open("rb") as stream:
            n = int.from_bytes(stream.read(8), "little")
            if n <= 0 or n > min(64 * 1024 * 1024, total - 8):
                return False
            hdr = loads(stream.read(n).decode("utf-8"))
        if type(hdr) is not dict or not hdr:
            return False
        data_bytes = total - 8 - n
        tensors = 0
        for key, spec in hdr.items():
            if key == "__metadata__":
                continue
            if type(spec) is not dict:
                return False
            offs = spec.get("data_offsets")
            if type(offs) is list and len(offs) == 2 and all(type(x) is int for x in offs):
                if not (0 <= offs[0] < offs[1] <= data_bytes):
                    return False
            tensors += 1
        return tensors > 0
    except Exception:
        return False


def _bounded_loss_history(log_history):
    items = []
    for entry in log_history:
        if not isinstance(entry, dict) or "loss" not in entry:
            continue
        row = {}
        for k in ("step", "loss", "learning_rate", "epoch"):
            if k in entry and _is_number(entry[k]):
                row[k] = int(entry[k]) if k == "step" and type(entry[k]) is int else entry[k]
        if "loss" in row:
            items.append(row)
    total = len(items)
    if total <= MAX_HISTORY_ITEMS:
        return items, False, total
    half = MAX_HISTORY_ITEMS // 2
    return items[:half] + items[-half:], True, total


def _partial_results_best_effort(output_dir):
    """Best-effort native progress readback on non-zero exit/cancel/timeout (never complete proof)."""
    out = {
        "partial": True, "complete": False, "global_step": None, "expected_max_steps": None,
        "loss_history": [], "log_history_total": 0, "metrics": {}, "artifact_digest": None,
        "actual_tokens": None, "token_measure": "SUPERVISED_TOKENS_NOT_REPORTED_BY_BACKEND",
    }
    try:
        state_path = Path(output_dir) / "trainer_state.json"
        if state_path.is_file() and not state_path.is_symlink() and state_path.stat().st_size <= MAX_TRAINER_STATE_BYTES:
            raw = state_path.read_bytes()
            if not _NONFINITE_JSON_RE.search(raw.decode("utf-8", errors="replace")):
                st = loads(raw.decode("utf-8"))
                _assert_finite_tree(st, "trainer_state")
                if type(st.get("global_step")) is int and st["global_step"] >= 0:
                    out["global_step"] = int(st["global_step"])
                lh = st.get("log_history")
                if type(lh) is list:
                    items, trunc, tot = _bounded_loss_history(lh)
                    out["loss_history"] = items
                    out["log_history_total"] = tot
                    out["log_history_truncated"] = trunc
                if type(st.get("num_input_tokens_seen")) is int and st["num_input_tokens_seen"] >= 0:
                    out["input_tokens_seen"] = int(st["num_input_tokens_seen"])
    except Exception:
        pass
    try:
        tr_path = Path(output_dir) / "train_results.json"
        if tr_path.is_file() and not tr_path.is_symlink() and tr_path.stat().st_size <= MAX_TRAIN_RESULTS_BYTES:
            tr = loads(tr_path.read_text(encoding="utf-8"))
            _assert_finite_tree(tr, "train_results")
            if type(tr) is dict:
                out["metrics"] = {k: v for k, v in tr.items() if _is_number(v)} if all(
                    isinstance(k, str) for k in tr) else {}
                if _is_number(tr.get("train_loss")):
                    out["train_loss"] = float(tr["train_loss"])
                if _is_number(tr.get("train_runtime")):
                    out["train_runtime"] = float(tr["train_runtime"])
    except Exception:
        pass
    return out


def _fail_collect(code, category, reason, results, *, config_deviation=None, eval_observed=False):
    results = dict(results)
    results.setdefault("partial", True)
    results.setdefault("complete", False)
    results.setdefault("artifact_digest", None)
    results.setdefault("actual_tokens", None)
    results.setdefault("token_measure", "SUPERVISED_TOKENS_NOT_REPORTED_BY_BACKEND")
    results["eval_observed"] = bool(eval_observed)
    return {
        "ok": False, "code": code, "failure_category": category, "reason": reason,
        "results": results, "config_deviation": dict(config_deviation or {}),
        "eval_observed": bool(eval_observed), "consumption_receipt": None, "native_evidence_digest": None,
    }


def _collect_verified_success(plan, eff, bindings, *, expected_dataset_sha, lock_file_sha=None, adapter_version=None):
    from ...workflow.extension_sdk import ConsumptionVerificationError, verify_backend_consumption
    output_dir = Path(plan.output_dir)
    base_results = _partial_results_best_effort(output_dir)
    base_results["expected_max_steps"] = int(eff.parameters["max_steps"])

    # 1. YAML file on disk unchanged and type-strictly matches EffectiveConfig targets.
    yaml_path = Path(plan.yaml_path)
    try:
        yaml_raw = _read_regular_bytes(yaml_path, MAX_DATASET_BYTES, "yaml file")
    except Exception:
        return _fail_collect("YAML_MUTATED_DURING_RUN", "CONFIG_DEVIATION", "YAML file missing or unreadable after run", base_results)
    if _sha256_bytes(yaml_raw) != plan.yaml_sha256:
        return _fail_collect("YAML_MUTATED_DURING_RUN", "CONFIG_DEVIATION", "YAML bytes changed during training run", base_results)
    try:
        native_yaml = _yaml_module().safe_load(yaml_raw.decode("utf-8"))
        if canonical(native_yaml) != canonical(plan.yaml):
            raise ValueError("parsed YAML differs from plan YAML")
    except Exception:
        return _fail_collect("YAML_READBACK_MISMATCH", "CONFIG_DEVIATION", "YAML readback differs from plan YAML", base_results)

    # 2. Private dataset file unchanged.
    fit_path = Path(plan.dataset_dir) / DATASET_FILENAME
    try:
        fit_sha_now = _sha256_file(fit_path)
    except Exception:
        fit_sha_now = None
    if fit_sha_now != expected_dataset_sha:
        return _fail_collect("DATASET_DIGEST_MISMATCH", "CONFIG_DEVIATION", "materialized FIT dataset changed during training", base_results)

    # 3. Output directory containment and non-symlink.
    try:
        if output_dir.is_symlink() or not output_dir.is_dir():
            raise ValueError("output_dir missing or symlink")
        if not _is_inside(os.path.realpath(output_dir), os.path.realpath(plan.attempt_dir)):
            raise ValueError("output_dir escapes attempt_dir")
    except Exception:
        return _fail_collect("OUTPUT_DIR_INVALID", "RESULT_READBACK", "output_dir missing, symlink or outside attempt_dir", base_results)

    # 4. trainer_state.json strict verification.
    state_path = output_dir / "trainer_state.json"
    try:
        state_raw = _read_regular_bytes(state_path, MAX_TRAINER_STATE_BYTES, "trainer_state.json")
    except Exception:
        return _fail_collect("TRAINER_STATE_MISSING", "RESULT_READBACK", "native trainer_state.json missing or invalid file", base_results)
    if _NONFINITE_JSON_RE.search(state_raw.decode("utf-8", errors="replace")):
        return _fail_collect("NONFINITE_METRIC", "RESULT_READBACK", "trainer_state.json contains NaN/Infinity literal", base_results)
    try:
        state = loads(state_raw.decode("utf-8"))
        _assert_finite_tree(state, "trainer_state")
    except Exception:
        return _fail_collect("TRAINER_STATE_INVALID", "RESULT_READBACK", "trainer_state.json invalid JSON or non-finite number", base_results)
    if type(state) is not dict or not _is_strict_int(state.get("global_step")) or state["global_step"] < 0 or type(state.get("log_history")) is not list:
        return _fail_collect("TRAINER_STATE_INVALID", "RESULT_READBACK", "trainer_state.json missing global_step/log_history", base_results)

    log_history = state["log_history"]
    for entry in log_history:
        if type(entry) is not dict:
            return _fail_collect("TRAINER_STATE_INVALID", "RESULT_READBACK", "log_history entry must be object", base_results)
        if "eval_loss" in entry or any(str(k).startswith("eval_") for k in entry):
            return _fail_collect("UNEXPECTED_EVAL_OBSERVED", "RESULT_READBACK",
                                 "unexpected evaluation metrics observed in trainer log history (eval forbidden)",
                                 base_results, eval_observed=True)
        for mk in ("loss", "learning_rate", "grad_norm"):
            if mk in entry and not _is_number(entry[mk]):
                return _fail_collect("NONFINITE_METRIC", "RESULT_READBACK", f"log_history metric {mk} is not finite numeric", base_results)

    gs = int(state["global_step"])
    base_results["global_step"] = gs
    loss_items, trunc, hist_total = _bounded_loss_history(log_history)
    base_results["loss_history"] = loss_items
    base_results["log_history_total"] = hist_total
    base_results["log_history_truncated"] = trunc
    if type(state.get("num_input_tokens_seen")) is int and state["num_input_tokens_seen"] >= 0:
        base_results["input_tokens_seen"] = int(state["num_input_tokens_seen"])
    else:
        base_results["input_tokens_seen"] = None

    # 5. train_results.json (optional file, strict content when present).
    metrics = {}
    tr_path = output_dir / "train_results.json"
    if tr_path.exists() or tr_path.is_symlink():
        try:
            tr_raw = _read_regular_bytes(tr_path, MAX_TRAIN_RESULTS_BYTES, "train_results.json")
            tr_val = loads(tr_raw.decode("utf-8"))
            _assert_finite_tree(tr_val, "train_results")
        except Exception:
            return _fail_collect("TRAIN_RESULTS_INVALID", "RESULT_READBACK", "train_results.json invalid JSON or non-finite value", base_results)
        if type(tr_val) is not dict:
            return _fail_collect("TRAIN_RESULTS_INVALID", "RESULT_READBACK", "train_results.json must be an object", base_results)
        metrics = {k: v for k, v in tr_val.items() if isinstance(k, str) and (_is_number(v) or type(v) is str and len(v) <= 120)}
        base_results["metrics"] = metrics
        if _is_number(tr_val.get("train_loss")):
            base_results["train_loss"] = float(tr_val["train_loss"])
        if _is_number(tr_val.get("train_runtime")):
            base_results["train_runtime"] = float(tr_val["train_runtime"])
    base_results["final_logged_loss"] = loss_items[-1]["loss"] if loss_items else None

    if gs != int(eff.parameters["max_steps"]):
        return _fail_collect("TRAINER_STEP_MISMATCH", "RESULT_READBACK",
                             f"trainer global_step {gs} != expected max_steps {eff.parameters['max_steps']}", base_results)

    # 6. Model artifact existence, format and PEFT config consistency.
    ft_type = native_yaml.get("finetuning_type")
    if ft_type == "lora":
        cfg_path = output_dir / "adapter_config.json"
        weight_path = output_dir / "adapter_model.safetensors"
        if not cfg_path.is_file() or cfg_path.is_symlink() or not weight_path.is_file() or weight_path.is_symlink():
            return _fail_collect("ARTIFACT_MISSING", "RESULT_READBACK", "adapter_config.json or adapter_model.safetensors missing", base_results)
        if not _valid_safetensors_file(weight_path):
            return _fail_collect("ARTIFACT_INVALID", "RESULT_READBACK", "adapter_model.safetensors header/offsets invalid", base_results)
        try:
            raw_acfg = _read_regular_bytes(cfg_path, MAX_CONFIG_JSON_BYTES, "adapter_config.json")
            acfg = loads(raw_acfg.decode("utf-8"))
            _assert_finite_tree(acfg, "adapter_config")
        except Exception:
            return _fail_collect("ARTIFACT_INVALID", "RESULT_READBACK", "adapter_config.json unreadable or non-finite", base_results)
        if type(acfg) is not dict:
            return _fail_collect("ARTIFACT_INVALID", "RESULT_READBACK", "adapter_config.json must be object", base_results)

        exp_rank = eff.parameters["rank"]
        exp_alpha = eff.parameters["alpha"]
        exp_dropout = eff.parameters.get("dropout", 0.0)
        obs_tm = acfg.get("target_modules")
        if bindings.lora_target_suffixes is not None:
            tm_ok = type(obs_tm) is list and bool(obs_tm) and all(isinstance(x, str) for x in obs_tm) \
                and set(obs_tm) == bindings.lora_target_suffixes
        else:
            tm_ok = type(obs_tm) is list and bool(obs_tm) and all(isinstance(x, str) for x in obs_tm)
        peft_ok = ("peft_type" not in acfg or (isinstance(acfg["peft_type"], str) and acfg["peft_type"].upper() == "LORA"))
        checks = {
            "r": _values_equal(exp_rank, acfg.get("r")),
            "lora_alpha": _values_equal(exp_alpha, acfg.get("lora_alpha")),
            "lora_dropout": _values_equal(exp_dropout, acfg.get("lora_dropout")),
            "target_modules": tm_ok,
            "peft_type": peft_ok,
        }
        if not all(checks.values()):
            return _fail_collect(
                "ARTIFACT_CONFIG_MISMATCH", "CONFIG_DEVIATION",
                "saved PEFT adapter_config.json deviates from EffectiveConfig/bindings",
                base_results,
                config_deviation={
                    "checks": checks,
                    "expected": {"r": exp_rank, "lora_alpha": exp_alpha, "lora_dropout": exp_dropout,
                                 "target_modules": (sorted(bindings.lora_target_suffixes) if bindings.lora_target_suffixes is not None else "non-empty")},
                    "observed": {k: _safe_observed(acfg.get(k)) for k in ("r", "lora_alpha", "lora_dropout", "target_modules", "peft_type")},
                })
        model_files = []
        for p in (cfg_path, weight_path):
            model_files.append({
                "path": p.relative_to(plan.attempt_dir).as_posix(),
                "bytes": int(p.stat().st_size),
                "sha256": _sha256_file(p),
            })
    else:
        weight_path = output_dir / "model.safetensors"
        if not weight_path.is_file() or not _valid_safetensors_file(weight_path):
            return _fail_collect("ARTIFACT_MISSING", "RESULT_READBACK", "model.safetensors missing or invalid", base_results)
        model_files = [{"path": weight_path.relative_to(plan.attempt_dir).as_posix(),
                        "bytes": int(weight_path.stat().st_size), "sha256": _sha256_file(weight_path)}]

    native_files = [{"path": state_path.relative_to(plan.attempt_dir).as_posix(),
                     "bytes": int(state_path.stat().st_size), "sha256": _sha256_bytes(state_raw)}]
    if tr_path.is_file() and not tr_path.is_symlink():
        native_files.append({"path": tr_path.relative_to(plan.attempt_dir).as_posix(),
                             "bytes": int(tr_path.stat().st_size), "sha256": _sha256_file(tr_path)})

    # 7. Final TOCTOU re-checks of YAML and lock file after artifact readback.
    try:
        if _sha256_file(yaml_path) != plan.yaml_sha256:
            return _fail_collect("YAML_MUTATED_DURING_RUN", "CONFIG_DEVIATION", "YAML changed during result collection", base_results)
    except Exception:
        return _fail_collect("YAML_MUTATED_DURING_RUN", "CONFIG_DEVIATION", "YAML unreadable during result collection", base_results)
    if plan.lock_file is not None:
        try:
            if _sha256_file(plan.lock_file) != lock_file_sha:
                return _fail_collect("VERSION_LOCK_MISMATCH", "VERSION_LOCK",
                                     "lock_file changed between preflight and result collection", base_results)
        except Exception:
            return _fail_collect("VERSION_LOCK_MISMATCH", "VERSION_LOCK",
                                 "lock_file unreadable during result collection", base_results)

    artifact_digest = digest(model_files)
    base_results.update({
        "partial": False, "complete": True, "artifact_digest": artifact_digest,
        "model_files": model_files, "native_files": native_files,
        "output_dir": str(output_dir), "dataset_sha256": fit_sha_now,
        "actual_tokens": None, "token_measure": "SUPERVISED_TOKENS_NOT_REPORTED_BY_BACKEND",
        "eval_observed": False, "holdout_read": False,
    })
    native_evidence_digest = digest({
        "config_digest": eff.identity, "plan_digest": plan.plan_digest,
        "yaml_sha256": plan.yaml_sha256, "dataset_sha256": fit_sha_now,
        "model_files": model_files, "native_files": native_files,
    })
    try:
        cr = verify_backend_consumption(
            eff, native_config=native_yaml, config_digest=eff.identity,
            adapter_version=adapter_version,
            evidence_digest=native_evidence_digest)
    except ConsumptionVerificationError as exc:
        return _fail_collect(exc.code or "PARAMETER_CONSUMPTION_MISMATCH", "CONFIG_DEVIATION",
                             "post-run YAML consumption verification failed", base_results,
                             config_deviation={"unconsumed": dict(list(((getattr(exc, "consumption_report", {}) or {}).get("unconsumed") or {}).items())[:MAX_FAILURE_ITEMS])})
    return {
        "ok": True, "code": "OK", "failure_category": "NONE", "reason": "",
        "results": base_results, "config_deviation": {}, "eval_observed": False,
        "consumption_receipt": cr.to_dict(), "native_evidence_digest": native_evidence_digest,
    }


def _train_logs(output_dir, logs_dir):
    logs = {
        "stdout": _log_descriptor(os.path.join(logs_dir, "train.stdout.log")),
        "stderr": _log_descriptor(os.path.join(logs_dir, "train.stderr.log")),
    }
    tlog = Path(output_dir) / "trainer_log.jsonl"
    if tlog.is_file() and not tlog.is_symlink():
        logs["trainer_log"] = _log_descriptor(tlog)
    return logs


def execute_isolated_plan(plan, *, allow_launch=False, cancel_event=None, check=None,
                          poll_interval=0.05, terminate_grace_seconds=2.0,
                          max_log_bytes=DEFAULT_MAX_CHILD_LOG_BYTES):
    """Execute one isolated attempt and return/persist an ``IsolatedBackendReceipt``.

    Raises ``IsolatedBackendError`` before creating anything for invalid/tampered plans,
    non-fresh ``attempt_dir`` or invalid callback/timeout arguments. Once ``attempt_dir``
    is created, expected operational outcomes return a Receipt persisted exclusively at
    ``<attempt_dir>/isolated-backend-receipt.json``. If ``check()`` raises (e.g. 06A
    ``DagRunCancelled`` or lease-loss ``StateConflict``), the child tree is killed and
    reaped, a local Receipt is persisted best-effort, and the original exception is
    re-raised unmodified so the durable engine/supervisor arbitrates authority.
    """
    p = IsolatedCommandPlan.from_dict(plan)
    poll_v = _validate_timeout(poll_interval, "poll_interval", lo=0.005, hi=2.0)
    grace_v = _validate_timeout(terminate_grace_seconds, "terminate_grace_seconds", lo=0.05, hi=60.0)
    if type(max_log_bytes) is not int or not (65536 <= max_log_bytes <= 4 * 1024 * 1024 * 1024):
        raise IsolatedBackendError("INVALID_LOG_LIMIT", "max_log_bytes must be int in [65536, 4294967296]")
    _validate_cancel_and_check(cancel_event, check)

    attempt_abs = p.attempt_dir
    if os.path.lexists(attempt_abs) or Path(attempt_abs).is_symlink():
        raise IsolatedBackendError("ATTEMPT_ROOT_EXISTS", "attempt_dir must be a fresh NEW_ATTEMPT_ONLY path")
    Path(attempt_abs).mkdir(parents=True, exist_ok=False)
    workdir = Path(p.cwd)
    workdir.mkdir(parents=True, exist_ok=False)
    logs_dir = Path(attempt_abs) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=False)
    for key in ("TMP", "TEMP", "TMPDIR", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_DATASETS_CACHE", "TORCH_HOME", "XDG_CACHE_HOME"):
        Path(p.env[key]).mkdir(parents=True, exist_ok=True)

    eff = EffectiveConfig.from_dict(p.effective_config)
    bindings = LLaMAFactoryBindings.from_dict(p.bindings)
    runtime = IsolatedRuntime.from_dict(p.runtime)
    receipt_path = os.path.join(attempt_abs, RECEIPT_FILENAME)
    started_iso = _utc_now()
    t0 = time.monotonic()

    st = {
        "receipt_written": False,
        "training_launched": False,
        "training_exit_code": None,
        "training_pid": None,
        "cancel_requested": False,
        "timed_out": False,
        "prelaunch_config_verified": False,
        "versions": {},
        "version_lock_verified": False,
        "lock_file_sha256": None,
        "support": dict(p.support),
        "parser_consumption": None,
        "preflight_digest": None,
        "probe_runs": [],
    }
    probe_records = []
    train_records = []

    def _emit(status, code, failure_category, *, reason="", results=None, logs=None,
              config_deviation=None, consumption_receipt=None, native_evidence_digest=None,
              eval_observed=False):
        if st["receipt_written"]:
            raise IsolatedBackendError("RECEIPT_ALREADY_WRITTEN", "attempt receipt already published")
        finished_iso = _utc_now()
        dur = round(time.monotonic() - t0, 6)
        rec = IsolatedBackendReceipt(
            status=status, code=str(code), failure_category=failure_category,
            backend=p.backend, route=p.route, config_digest=p.config_digest, plan_digest=p.plan_digest,
            argv=list(p.argv), yaml=_json_copy(p.yaml, "yaml"), yaml_path=p.yaml_path, yaml_sha256=p.yaml_sha256,
            cwd=p.cwd, env=_json_copy(p.env, "env"), timeout_seconds=p.timeout_seconds,
            evidence_class=p.evidence_class, adapter_version=LLAMA_FACTORY_ADAPTER_VERSION,
            support=_json_copy(st["support"], "support"), versions=_json_copy(st["versions"], "versions"),
            version_pin=runtime.version_pin, version_lock_verified=bool(st["version_lock_verified"]),
            lock_file_sha256=st["lock_file_sha256"],
            launched=bool(st["training_launched"]),
            exit_code=(int(st["training_exit_code"]) if st["training_exit_code"] is not None and st["training_launched"] else None),
            pid=(int(st["training_pid"]) if st["training_pid"] is not None and st["training_launched"] else None),
            cancel_requested=bool(st["cancel_requested"]), timed_out=bool(st["timed_out"]),
            prelaunch_config_verified=bool(st["prelaunch_config_verified"]),
            consumption_verified=(status == "SUCCEEDED"), config_verified=(status == "SUCCEEDED"),
            consumption_receipt=consumption_receipt if status == "SUCCEEDED" else None,
            parser_consumption=st["parser_consumption"],
            native_evidence_digest=native_evidence_digest if status == "SUCCEEDED" else None,
            results=_json_copy(results or {}, "results"),
            logs=_json_copy(logs if logs is not None else _train_logs(p.output_dir, str(logs_dir)), "logs"),
            probe_runs=_json_copy([r for r in probe_records], "probe_runs"),
            reason=_redact_text(reason)[:600],
            config_deviation=_json_copy(config_deviation or {}, "config_deviation"),
            preflight_digest=st["preflight_digest"],
            started_at=started_iso, finished_at=finished_iso, duration_seconds=dur,
            receipt_path=receipt_path, eval_observed=bool(eval_observed),
        )
        write_exclusive_json(receipt_path, rec.to_dict())
        st["receipt_written"] = True
        return rec

    try:
        # Write plan and exact YAML into the fresh attempt root before any subprocess.
        write_exclusive_json(os.path.join(attempt_abs, PLAN_FILENAME), p.to_dict())
        write_exclusive_bytes(p.yaml_path, p.yaml_text.encode("utf-8"))
        if _sha256_file(p.yaml_path) != p.yaml_sha256:
            return _emit("BLOCKED", "YAML_READBACK_MISMATCH", "CONFIG_DEVIATION", reason="written YAML sha256 mismatch")

        if _cancel_requested(cancel_event):
            st["cancel_requested"] = True
            return _emit("CANCELLED", "RUN_CANCELLED", "CANCELLED", reason="cancel requested before preflight")

        report = _run_preflight(
            p, cancel_event=cancel_event, check=check, poll_interval=poll_v,
            terminate_grace=grace_v, yaml_inspect_path=p.yaml_path, workdir=p.cwd,
            log_dir=str(logs_dir), max_log_bytes=max_log_bytes, records=probe_records)
        st["preflight_digest"] = digest(report)
        st["versions"] = report.get("versions") or {}
        st["version_lock_verified"] = bool(report.get("version_lock_verified", False))
        st["lock_file_sha256"] = report.get("lock_file_sha256")
        st["prelaunch_config_verified"] = bool(report.get("prelaunch_config_verified", False))
        st["support"] = report.get("support") or p.support
        st["parser_consumption"] = report.get("parser_consumption")
        write_exclusive_json(os.path.join(attempt_abs, PREFLIGHT_FILENAME), report)

        if report["decision"] == "CANCELLED":
            st["cancel_requested"] = True
            return _emit("CANCELLED", "RUN_CANCELLED", "CANCELLED", reason="cancel requested during preflight",
                         results={"preflight_decision": "CANCELLED"})
        if report["decision"] != "READY":
            fc = report["failure_category"]
            cd = report.get("details") if fc == "CONFIG_DEVIATION" else {}
            return _emit("BLOCKED", report["code"], fc, reason=report.get("reason", ""),
                         results={"preflight_decision": report["decision"],
                                  "preflight_details": report.get("details") or {}},
                         config_deviation=cd or {})

        # Materialize FIT dataset into private dataset_dir and bind exact bytes to preflight summary.
        try:
            raw_rows = bindings.rows if bindings.rows is not None else _load_dataset_file_rows(bindings.dataset_file)
            normalized, dsum = _normalize_alpaca_rows(raw_rows)
        except IsolatedBackendError as exc:
            return _emit("BLOCKED", exc.code, "DATA_ADMISSION", reason=exc.reason)
        expected_ds_sha = (report.get("dataset") or {}).get("materialized_sha256")
        if dsum["materialized_sha256"] != expected_ds_sha or (
                bindings.dataset_sha256 is not None and dsum["materialized_sha256"] != bindings.dataset_sha256):
            return _emit("BLOCKED", "DATASET_DIGEST_MISMATCH", "CONFIG_DEVIATION",
                         reason="dataset changed between preflight and materialization")
        dataset_dir = Path(p.dataset_dir)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        fit_path = dataset_dir / DATASET_FILENAME
        write_exclusive_bytes(str(fit_path), canonical(normalized))
        if _sha256_file(fit_path) != dsum["materialized_sha256"]:
            return _emit("BLOCKED", "DATASET_DIGEST_MISMATCH", "CONFIG_DEVIATION", reason="written FIT dataset sha256 mismatch")
        write_exclusive_json(str(dataset_dir / DATASET_INFO_FILENAME), p.dataset_info)

        # Defence-in-depth: compile/preflight never train; literal allow_launch=True required here.
        if allow_launch is not True:
            return _emit("BLOCKED", "EXPLICIT_LAUNCH_REQUIRED", "LAUNCH_ADMISSION",
                         reason="explicit allow_launch=True is required to spawn isolated training",
                         results={"preflight_decision": "READY", "dataset_sha256": dsum["materialized_sha256"]})

        if _cancel_requested(cancel_event):
            st["cancel_requested"] = True
            return _emit("CANCELLED", "RUN_CANCELLED", "CANCELLED", reason="cancel requested before training spawn",
                         results={"preflight_decision": "READY"})
        if check is not None:
            verdict = check()
            if verdict is True:
                st["cancel_requested"] = True
                return _emit("CANCELLED", "RUN_CANCELLED", "CANCELLED", reason="check callback requested cancel before spawn",
                             results={"preflight_decision": "READY"})

        # TOCTOU checks right before Popen: YAML, lock file and clean empty workdir.
        if _sha256_file(p.yaml_path) != p.yaml_sha256:
            return _emit("BLOCKED", "YAML_MUTATED_DURING_INSPECTION", "CONFIG_DEVIATION", reason="YAML changed after preflight")
        if runtime.lock_file is not None:
            try:
                lock_now = _sha256_file(runtime.lock_file)
            except Exception:
                lock_now = None
            if lock_now != st["lock_file_sha256"]:
                return _emit("BLOCKED", "VERSION_LOCK_MISMATCH", "VERSION_LOCK", reason="lock_file changed after preflight")
        if any(workdir.iterdir()):
            return _emit("BLOCKED", "WORKDIR_NOT_EMPTY", "LAUNCH_ADMISSION",
                         reason="controlled working directory must be empty at spawn to prevent module shadowing")
        model_same, model_dev = _check_model_unchanged_for_spawn(bindings.model_path, report.get("model"))
        if not model_same:
            return _emit("BLOCKED", "MODEL_MUTATED_BEFORE_SPAWN", "MODEL_ADMISSION",
                         reason="model directory changed between preflight and training spawn (TOCTOU guard)",
                         results={"preflight_decision": "READY", "model_spawn_recheck": model_dev})

        _run_controlled_child(
            p.argv, cwd=p.cwd, env=p.env, timeout_s=p.timeout_seconds,
            cancel_event=cancel_event, check=check, poll_interval=poll_v,
            terminate_grace=grace_v, log_dir=str(logs_dir), log_prefix="train",
            max_log_bytes=max_log_bytes, records=train_records, kind="train")
        tr = train_records[0] if train_records else {
            "launched": False, "exit_code": None, "pid": None, "cancelled": False,
            "timed_out": False, "log_limit_exceeded": False, "spawn_error": "Unknown", "duration_seconds": 0.0,
        }
        st["training_launched"] = bool(tr["launched"])
        st["training_exit_code"] = tr["exit_code"] if st["training_launched"] else None
        st["training_pid"] = tr.get("pid")
        st["cancel_requested"] = bool(tr["cancelled"])
        st["timed_out"] = bool(tr["timed_out"])

        if tr["spawn_error"] is not None or not st["training_launched"]:
            code = "CLI_MISSING" if tr["spawn_error"] == "FileNotFoundError" else "SPAWN_FAILED"
            cat = "CLI_MISSING" if code == "CLI_MISSING" else "SPAWN_ERROR"
            st["timed_out"] = False
            st["cancel_requested"] = False
            return _emit("BLOCKED", code, cat, reason="training subprocess failed to start",
                         config_deviation={}, results={"spawn_error": tr.get("spawn_error")})

        partial = _partial_results_best_effort(p.output_dir)
        partial["expected_max_steps"] = int(eff.parameters["max_steps"])

        if tr["cancelled"]:
            st["timed_out"] = False
            return _emit("CANCELLED", "RUN_CANCELLED", "CANCELLED", reason="training cancelled; process tree terminated and reaped",
                         results=partial)
        if tr["log_limit_exceeded"]:
            st["timed_out"] = False
            st["cancel_requested"] = False
            return _emit("FAILED", "LOG_LIMIT_EXCEEDED", "RESOURCE",
                         reason="child stdout/stderr exceeded bounded log size limit", results=partial)
        if tr["timed_out"]:
            st["cancel_requested"] = False
            return _emit("FAILED", "RUN_TIMEOUT", "TIMEOUT",
                         reason="training exceeded timeout_seconds; process tree terminated and reaped", results=partial)
        if tr["exit_code"] is None or int(tr["exit_code"]) != 0:
            ec = int(tr["exit_code"]) if tr["exit_code"] is not None else -1
            st["training_exit_code"] = ec
            err_tail = _read_tail_text(os.path.join(str(logs_dir), "train.stderr.log"), 16384)
            out_tail = _read_tail_text(os.path.join(str(logs_dir), "train.stdout.log"), 16384)
            partial["oom_suspected"] = bool(_OOM_HINT_RE.search(err_tail + "\n" + out_tail))
            partial["oom_scope"] = "LOG_TEXT_HEURISTIC_ONLY"
            return _emit("FAILED", "NONZERO_EXIT", "NONZERO_EXIT",
                         reason=f"training CLI exited with non-zero exit_code={ec}", results=partial)

        outcome = _collect_verified_success(
            p, eff, bindings, expected_dataset_sha=dsum["materialized_sha256"],
            lock_file_sha=st["lock_file_sha256"], adapter_version=st["versions"].get("llamafactory"))
        if outcome["ok"]:
            return _emit("SUCCEEDED", "OK", "NONE", results=outcome["results"],
                         consumption_receipt=outcome["consumption_receipt"],
                         native_evidence_digest=outcome["native_evidence_digest"])
        return _emit("FAILED", outcome["code"], outcome["failure_category"], reason=outcome["reason"],
                     results=outcome["results"], config_deviation=outcome["config_deviation"],
                     eval_observed=outcome["eval_observed"])
    except Exception as exc:
        if train_records:
            tr = train_records[0]
            st["training_launched"] = bool(tr.get("launched"))
            st["training_exit_code"] = tr.get("exit_code") if st["training_launched"] else None
            st["training_pid"] = tr.get("pid")
        status = "CANCELLED" if type(exc).__name__ == "DagRunCancelled" else "FAILED"
        st["cancel_requested"] = status == "CANCELLED"
        st["timed_out"] = False
        if not st["receipt_written"]:
            try:
                partial = _partial_results_best_effort(p.output_dir) if st["training_launched"] else {}
                partial["worker_exception_type"] = type(exc).__name__
                _emit(status, "RUN_CANCELLED" if status == "CANCELLED" else "WORKER_CHECK_ABORTED",
                      "CANCELLED" if status == "CANCELLED" else "WORKER_CHECK",
                      reason=_redact_text(str(exc) or type(exc).__name__)[:300], results=partial)
            except Exception:
                pass
        raise


def execute_isolated_backend(effective_config, bindings=None, *, runtime, attempt_dir,
                             timeout_seconds=600.0, probe_timeout_seconds=120.0,
                             allow_launch=False, cancel_event=None, check=None,
                             poll_interval=0.05, terminate_grace_seconds=2.0,
                             max_log_bytes=DEFAULT_MAX_CHILD_LOG_BYTES):
    """Compile EffectiveConfig -> argv+YAML, preflight and explicitly execute -> Receipt."""
    plan = compile_isolated_plan(
        effective_config, bindings, runtime=runtime, attempt_dir=attempt_dir,
        timeout_seconds=timeout_seconds, probe_timeout_seconds=probe_timeout_seconds)
    return execute_isolated_plan(
        plan, allow_launch=allow_launch, cancel_event=cancel_event, check=check,
        poll_interval=poll_interval, terminate_grace_seconds=terminate_grace_seconds,
        max_log_bytes=max_log_bytes)


def execute_isolated_worker_request(request):
    """Explicit worker-process entry for a server-owned request dict (never auto-called).

    Only server-owned spec fields are accepted; unknown keys are rejected and training
    still requires literal ``allow_launch=True`` inside ``execute_isolated_backend``.
    """
    if type(request) is not dict:
        raise IsolatedBackendError("INVALID_WORKER_REQUEST", "worker request must be a mapping")
    allowed = {
        "effective_config", "bindings", "runtime", "attempt_dir", "timeout_seconds",
        "probe_timeout_seconds", "allow_launch", "max_log_bytes",
    }
    unknown = sorted(set(request) - allowed)
    if unknown:
        raise IsolatedBackendError("INVALID_WORKER_REQUEST", "unknown worker request fields: " + ", ".join(unknown))
    missing = sorted(k for k in ("effective_config", "bindings", "runtime", "attempt_dir") if k not in request)
    if missing:
        raise IsolatedBackendError("INVALID_WORKER_REQUEST", "worker request missing fields: " + ", ".join(missing))
    rec = execute_isolated_backend(
        request["effective_config"], request["bindings"], runtime=request["runtime"],
        attempt_dir=request["attempt_dir"],
        timeout_seconds=request.get("timeout_seconds", 600.0),
        probe_timeout_seconds=request.get("probe_timeout_seconds", 120.0),
        allow_launch=request.get("allow_launch", False),
        max_log_bytes=request.get("max_log_bytes", DEFAULT_MAX_CHILD_LOG_BYTES))
    return rec.to_dict()


class IsolatedLLaMAFactoryAdapter:
    """Reusable adapter object bound to one ``IsolatedRuntime`` (stateless per attempt)."""

    backend = "llama_factory"
    adapter_version = LLAMA_FACTORY_ADAPTER_VERSION

    def __init__(self, runtime):
        self.runtime = IsolatedRuntime.from_dict(runtime)

    def compile(self, effective_config, bindings=None, *, attempt_dir,
                timeout_seconds=600.0, probe_timeout_seconds=120.0):
        return compile_isolated_plan(
            effective_config, bindings, runtime=self.runtime, attempt_dir=attempt_dir,
            timeout_seconds=timeout_seconds, probe_timeout_seconds=probe_timeout_seconds)

    def preflight(self, effective_config_or_plan, bindings=None, *, attempt_dir=None, **kw):
        if isinstance(effective_config_or_plan, IsolatedCommandPlan) or (
                type(effective_config_or_plan) is dict and effective_config_or_plan.get("schema") == PLAN_SCHEMA):
            return preflight_isolated_plan(effective_config_or_plan, **kw)
        if attempt_dir is None:
            raise IsolatedBackendError("ATTEMPT_DIR_REQUIRED", "attempt_dir is required when preflighting an EffectiveConfig")
        plan = self.compile(effective_config_or_plan, bindings, attempt_dir=attempt_dir, **{
            k: v for k, v in kw.items() if k in ("timeout_seconds", "probe_timeout_seconds")})
        pf_kw = {k: v for k, v in kw.items() if k not in ("timeout_seconds", "probe_timeout_seconds")}
        return preflight_isolated_plan(plan, **pf_kw)

    def execute(self, effective_config_or_plan, bindings=None, *, attempt_dir=None, **kw):
        if isinstance(effective_config_or_plan, IsolatedCommandPlan) or (
                type(effective_config_or_plan) is dict and effective_config_or_plan.get("schema") == PLAN_SCHEMA):
            bad_overrides = sorted(k for k in ("timeout_seconds", "probe_timeout_seconds") if k in kw)
            if bad_overrides:
                raise IsolatedBackendError("PLAN_TIMEOUT_ALREADY_BOUND",
                                           "timeouts are bound into plan_digest; recompile plan to change them",
                                           details={"fields": bad_overrides})
            return execute_isolated_plan(effective_config_or_plan, **kw)
        if attempt_dir is None:
            raise IsolatedBackendError("ATTEMPT_DIR_REQUIRED", "attempt_dir is required when executing an EffectiveConfig")
        compile_kw = {k: kw[k] for k in ("timeout_seconds", "probe_timeout_seconds") if k in kw}
        plan = self.compile(effective_config_or_plan, bindings, attempt_dir=attempt_dir, **compile_kw)
        exec_kw = {k: v for k, v in kw.items() if k not in ("timeout_seconds", "probe_timeout_seconds")}
        return execute_isolated_plan(plan, **exec_kw)
