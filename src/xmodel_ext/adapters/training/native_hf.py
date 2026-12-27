"""R6 06C Native HF LoRA / NF4 QLoRA + J warm-start and exact-resume engine.

Contract: ``EffectiveConfig + StartRef -> TrainReceipt + Adapter``.

Reuses existing native components rather than reimplementing them:
- #97 ``workflow.hymt`` chat-template prompt/suffix/EOS encoding (``encode_translation``
  is the single shared implementation; ``hymt.encode`` delegates to it);
- R40.2/R41 J training math (``mean_of_sentence_means``, direction weights, linear
  warmup + cosine to explicit ``end_lr``, AdamW + grad clipping);
- PEFT native LoRA construction / state-dict load/save and safetensors tensors;
- ``workflow.state.save_checkpoint`` / ``load_checkpoint`` immutable hash-verified
  snapshots (model, optimizer, scheduler, scaler, RNG, sampler cursor and step);
- ``plan_compiler._compare_start_to_model`` strict StartRef pins (05C semantics);
- ``adapters.training.native`` failure classification, exclusive receipt writes and
  partial-artifact retention; 04B ``verify_backend_consumption`` runtime proof.

No torch/transformers/peft/CUDA import happens at module import time. Real CUDA runs
require explicit ``approve_gpu=True``, ``ApplicationService`` approved roots,
typed-registry FIT training admission and a 07B physical device GPU lease (external
PID exclusion, live VRAM checks, serial per device UUID). ``allow_cpu_fixture=True``
explicitly runs a labelled FP32 CPU fixture and never claims FP16/NF4/V100 evidence.
"""
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from typing import NamedTuple
import collections
import gc
import hashlib
import io
import math
import os
from pathlib import Path
import random
import re
import tempfile
import time

from ...contracts import (
    DIRECTIONS,
    TrainingReceipt,
    canonical,
    digest,
    loads,
    require,
)
from ...contracts.identity import NAMESPACES
from . import _files

BACKEND = "hymt_hf"
ADAPTER_VERSION = "native-hf-hymt-lora-v1"
ADAPTER_FORMAT = "peft-lora-safetensors-v1"
SNAPSHOT_SCHEMA = "xmodel.r6.native-hf-snapshot.v1"
SAMPLER_SCHEMA = "xmodel.r6.native-hf-sampler.v1"
BINDING_SCHEMA = "xmodel.r6.native-hf-adapter-binding.v1"
RECEIPT_SCHEMA = "xmodel.r6.train-receipt.v1"
TERMINAL_SCOPE = "XMODEL_R6_06C_NATIVE_HF_TERMINAL"
TERMINAL_FILENAME = "native-terminal.json"
FAILURE_FILENAME = "failure.json"
RECEIPT_FILENAME = "train-receipt.json"
BINDING_FILENAME = "adapter-binding.json"
TOKEN_MEASURE = "SUPERVISED_NEXT_TOKEN_POSITIONS"
RECOVERY_POLICY = "VERIFIED_CHECKPOINT_RESUME_NEW_ATTEMPT"
LOSS_WEIGHTING = "mean_of_sentence_means"

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
SEVEN_PROJECTIONS = list(ATTN) + list(MLP)
TARGET_GROUPS = {"attention": list(ATTN), "mlp": list(MLP), "all": list(SEVEN_PROJECTIONS)}
DIRECTION_ORDER = ("my-zh", "zh-my")
LORA_SUFFIX_SET = frozenset(SEVEN_PROJECTIONS)
PROFILES = {
    "1.8b": {"route": "fp16-lora", "minimum_free_gib": 8,
             "dtype": "float16", "load_quantization": "none"},
    "7b": {"route": "nf4-double-fp16-qlora", "minimum_free_gib": 12,
           "dtype": "float16", "load_quantization": "nf4"},
}
ADAPTER_MODE_WARM = "continue_J_weights_reset_optimizer"
ADAPTER_MODE_BASE = "fresh_base_adapter"
ROUTE_CONTROL_KEYS = frozenset({
    "backend", "device", "compute_capability", "training_objective", "teacher_output",
    "teacher_source", "adaptation_method", "profile",
})

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


# ---------------------------------------------------------------------------
# Stable errors and pure helpers
# ---------------------------------------------------------------------------


class NativeHFContractError(ValueError):
    """Deterministic contract/identity refusal with a stable machine code."""

    def __init__(self, code, message, *, details=None):
        self.code = str(code)
        self.details = list(details or [])
        super().__init__(f"{self.code}: {message}")


class SnapshotCorruptionError(NativeHFContractError):
    """Checkpoint/snapshot missing, tampered, non-finite or internally inconsistent."""

    def __init__(self, message, *, code="SNAPSHOT_CORRUPT", details=None):
        super().__init__(code, message, details=details)


class StartRefVerificationError(NativeHFContractError):
    """StartRef pins or adapter/base binding disagree with actual artifacts."""

    def __init__(self, message, *, code="WRONG_START_J", details=None):
        super().__init__(code, message, details=details)


class _ControlledStop(Exception):
    """Cooperative stop after completed optimizer steps (checkpoint and PAUSED)."""

    def __init__(self, reason):
        self.reason = str(reason)
        super().__init__(self.reason)


class _NonFiniteSignal(Exception):
    """Non-finite loss or gradient detected in real tensors."""

    def __init__(self, kind, names=(), norm=None, step=None):
        self.kind = str(kind)
        self.names = list(names)
        self.norm = norm
        self.step = step
        super().__init__(f"non-finite {self.kind} at step {step}")


class _Bag:
    """plan_compiler bag-compatible error collector."""

    def __init__(self):
        self.errors = []

    def error(self, code, field, reason, node=None, **extra):
        self.errors.append({"code": code, "field": field, "reason": str(reason)})


def _is_hex64(v):
    return isinstance(v, str) and _HEX64.fullmatch(v) is not None


def _canon_copy(value, label="value"):
    try:
        return loads(canonical(value).decode("utf-8"))
    except Exception as exc:
        raise NativeHFContractError("NON_CANONICAL_JSON", f"{label} must be finite canonical JSON") from exc


def _require_hex64(value, label):
    if not _is_hex64(value):
        raise NativeHFContractError("INVALID_DIGEST", f"{label} must be lowercase sha256 hex")
    return value


def _num_ok(v, lo=None, hi=None, *, lo_open=False):
    if isinstance(v, bool) or type(v) not in (int, float) or not math.isfinite(v):
        return False
    if lo is not None and (v <= lo if lo_open else v < lo):
        return False
    if hi is not None and v > hi:
        return False
    return True


def _int_ok(v, lo, hi):
    return type(v) is int and lo <= v <= hi


def _jsonable_tree(value):
    if isinstance(value, tuple):
        return [_jsonable_tree(v) for v in value]
    if isinstance(value, list):
        return [_jsonable_tree(v) for v in value]
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise SnapshotCorruptionError("non-finite float in RNG/sampler state")
        return value
    raise SnapshotCorruptionError(f"unsupported state value type {type(value).__name__}")


def _tuple_tree(value):
    if isinstance(value, list):
        return tuple(_tuple_tree(v) for v in value)
    return value


def _canon_bytes_obj(obj):
    return canonical(obj) + b"\n"


def _read_canon_json_bytes(raw, label):
    if type(raw) is not bytes or not raw:
        raise SnapshotCorruptionError(f"{label} bytes required")
    try:
        obj = loads(raw.decode("utf-8"))
    except Exception as exc:
        raise SnapshotCorruptionError(f"invalid JSON in {label}") from exc
    if canonical(obj) + b"\n" != raw and canonical(obj) != raw:
        raise SnapshotCorruptionError(f"non-canonical JSON bytes in {label}")
    return obj


def _load_canon_json_file(path, label):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise SnapshotCorruptionError(f"missing or symlink {label}")
    return _read_canon_json_bytes(path.read_bytes(), label)


def _write_new_canon_json(path, obj):
    path = Path(path)
    raw = _canon_bytes_obj(obj)
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _torch_save_bytes(obj):
    import torch
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _torch_load_bytes(path, label):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise SnapshotCorruptionError(f"cannot load {label} state (corrupt or unsafe)") from exc


def _assert_finite_tensors(tree, label):
    import torch
    bad = []

    def walk(node, path):
        if isinstance(node, dict):
            for k in sorted(node, key=lambda x: str(x)):
                walk(node[k], f"{path}.{k}" if path else str(k))
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
        elif torch.is_tensor(node):
            if node.is_floating_point() or node.is_complex():
                if not bool(torch.isfinite(node).all().item()):
                    bad.append(path)

    walk(tree, label)
    if bad:
        raise SnapshotCorruptionError(f"non-finite tensors in {label}", details=bad[:20])


def _move_state_to_cpu(obj):
    import torch
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _move_state_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_state_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_state_to_cpu(v) for v in obj)
    return obj


def _safe_module_digest(model, trainable):
    import torch
    h = hashlib.sha256()
    for n, p in sorted(model.named_parameters(), key=lambda x: x[0]):
        if bool(p.requires_grad) != trainable:
            continue
        h.update(canonical([n, list(p.shape), str(p.dtype)]))
        t = p.detach().cpu().contiguous()
        try:
            h.update(t.numpy().tobytes())
        except (TypeError, RuntimeError):
            h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _state_dict_digest(tensors):
    h = hashlib.sha256()
    for k in sorted(tensors):
        t = tensors[k].detach().cpu().contiguous()
        h.update(canonical([k, list(t.shape), str(t.dtype)]))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _state_max_abs_diff(tensors_a, tensors_b):
    import torch
    if set(tensors_a) != set(tensors_b) or not tensors_a:
        return None
    worst = 0.0
    for k in tensors_a:
        a, b = tensors_a[k].detach().cpu(), tensors_b[k].detach().cpu()
        if a.shape != b.shape:
            return None
        worst = max(worst, float((a.float() - b.float()).abs().max().item()))
    return worst


def _tokenizer_obj_digest(tok):
    vocab = sorted((str(k), int(v)) for k, v in tok.get_vocab().items()) if hasattr(tok, "get_vocab") else []
    return digest({
        "vocab": vocab,
        "eos_token_id": getattr(tok, "eos_token_id", None),
        "bos_token_id": getattr(tok, "bos_token_id", None),
        "pad_token_id": getattr(tok, "pad_token_id", None),
        "chat_template": getattr(tok, "chat_template", None),
    })


# ---------------------------------------------------------------------------
# Immutable TrainReceipt / Adapter contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TrainReceipt:
    """Native HF training receipt (runnable/training_authorized always False)."""

    namespace: str
    effective_config_digest: str
    base_digest: str
    tokenizer_digest: str
    manifest_digest: str
    artifact_digest: str
    actual_updates: int
    actual_tokens: int
    seed: int
    route: str
    start_mode: str = "base"
    start_ref_digest: str | None = None
    parent_step: int = 0
    initial_step: int = 0
    completed_step: int = 0
    global_step: int = 0
    cumulative_supervised_tokens: int = 0
    peak_allocated_bytes: int | None = None
    wall_seconds: float = 0.0
    projections: list = field(default_factory=list)
    trainable_parameters: int = 0
    trainable_layout_digest: str = ""
    adapter_tensor_count: int = 0
    loss_weighting: str = LOSS_WEIGHTING
    loss_weights: dict = field(default_factory=dict)
    max_grad_norm: float = 1.0
    lr_schedule: dict = field(default_factory=dict)
    optimizer_reset: bool = True
    restored_components: list = field(default_factory=list)
    sampler: dict = field(default_factory=dict)
    reload: dict = field(default_factory=dict)
    zero_update: dict = field(default_factory=dict)
    base_unchanged: bool = True
    frozen_digest: str = ""
    consumption: dict = field(default_factory=dict)
    training_receipt: dict = field(default_factory=dict)
    evidence_scope: str = "CPU_FIXTURE"
    execution_device: str = "cpu"
    dtype: str = "float32"
    planned_dtype: str = "float16"
    precision_evidence: str = "CPU_FP32_ONLY_NOT_FP16_OR_NF4"
    package_versions: dict = field(default_factory=dict)
    checkpoints: list = field(default_factory=list)
    resume_from_digest: str | None = None
    adapter_path: str = ""
    lease_evidence: dict = field(default_factory=dict)
    runnable: bool = False
    training_authorized: bool = False
    candidate_only: bool = True
    holdout_read: bool = False
    independent_eval_read: bool = False
    adoption: str = "NOT_DETERMINED"
    schema: str = RECEIPT_SCHEMA

    def __post_init__(self):
        require(self.schema == RECEIPT_SCHEMA, "unsupported TrainReceipt schema")
        require(self.namespace in NAMESPACES, "invalid evidence namespace")
        for name in ("effective_config_digest", "base_digest", "tokenizer_digest",
                     "manifest_digest", "artifact_digest"):
            _require_hex64(getattr(self, name), name)
        for name in ("start_ref_digest", "resume_from_digest"):
            v = getattr(self, name)
            if v is not None:
                _require_hex64(v, name)
        for name in ("trainable_layout_digest", "frozen_digest"):
            if getattr(self, name) != "":
                _require_hex64(getattr(self, name), name)
        for name in ("actual_updates", "actual_tokens", "seed", "parent_step", "initial_step",
                     "completed_step", "global_step", "cumulative_supervised_tokens",
                     "trainable_parameters", "adapter_tensor_count"):
            require(type(getattr(self, name)) is int and getattr(self, name) >= 0,
                    f"invalid non-negative int {name}")
        require(self.peak_allocated_bytes is None or
                (type(self.peak_allocated_bytes) is int and self.peak_allocated_bytes >= 0),
                "invalid peak_allocated_bytes")
        require(type(self.wall_seconds) in (int, float) and math.isfinite(self.wall_seconds)
                and self.wall_seconds >= 0, "invalid wall_seconds")
        for name in ("optimizer_reset", "base_unchanged", "runnable", "training_authorized",
                     "candidate_only", "holdout_read", "independent_eval_read"):
            require(type(getattr(self, name)) is bool, f"{name} must be bool")
        require(self.runnable is False and self.training_authorized is False and
                self.candidate_only is True and self.holdout_read is False and
                self.independent_eval_read is False and self.adoption == "NOT_DETERMINED",
                "TrainReceipt never grants runnable/authority/adoption or holdout access")
        require(self.start_mode in ("base", "warm_start", "resume"), "invalid start_mode")
        require(self.completed_step == self.initial_step + self.actual_updates,
                "completed_step must equal initial_step + actual_updates")
        require(self.cumulative_supervised_tokens >= self.actual_tokens,
                "cumulative tokens cannot be smaller than segment tokens")
        for name in ("projections", "restored_components", "loss_weights", "lr_schedule",
                     "sampler", "reload", "zero_update", "consumption", "training_receipt",
                     "package_versions", "checkpoints", "lease_evidence"):
            object.__setattr__(self, name, _canon_copy(getattr(self, name), name))
        if self.training_receipt:
            tr = self.canonical_training_receipt()
            require(tr.actual_updates == self.actual_updates and
                    tr.actual_tokens == self.actual_tokens and
                    tr.artifact_digest == self.artifact_digest and
                    tr.base_digest == self.base_digest and tr.seed == self.seed and
                    tr.manifest_digest == self.manifest_digest,
                    "embedded TrainingReceipt disagrees with TrainReceipt")

    def canonical_training_receipt(self):
        return TrainingReceipt(**self.training_receipt)

    def body(self):
        return asdict(self)

    @property
    def digest(self):
        return digest(self.body())

    @property
    def identity(self):
        return self.digest

    @property
    def id(self):
        return f"native-hf-{self.digest[:24]}"

    def to_dict(self):
        return {**self.body(), "digest": self.digest, "id": self.id}

    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "TrainReceipt dict required")
        allowed = set(cls.__dataclass_fields__) | {"digest", "id"}
        require(set(value) <= allowed,
                "unknown TrainReceipt fields: " + ",".join(sorted(set(value) - allowed)))
        kwargs = {k: value[k] for k in cls.__dataclass_fields__ if k in value}
        obj = cls(**kwargs)
        if value.get("digest") is not None and value["digest"] != obj.digest:
            raise NativeHFContractError("DIGEST_MISMATCH", "TrainReceipt digest mismatch")
        return obj


@dataclass(frozen=True, slots=True)
class Adapter:
    """Immutable exported PEFT LoRA adapter bound to one original base digest."""

    path: str
    artifact_digest: str
    base_digest: str
    tokenizer_digest: str
    rank: int
    alpha: int
    target_modules: list
    projections: list
    weights_sha256: str
    config_sha256: str
    tensor_count: int
    trainable_parameters: int
    effective_config_digest: str
    global_step: int
    local_step: int
    parent_digest: str | None = None
    binding_digest: str | None = None
    format: str = ADAPTER_FORMAT
    reload_verified: bool = True

    def __post_init__(self):
        require(isinstance(self.path, str) and bool(self.path.strip()), "Adapter path required")
        for name in ("artifact_digest", "base_digest", "tokenizer_digest",
                     "weights_sha256", "config_sha256", "effective_config_digest"):
            _require_hex64(getattr(self, name), name)
        for name in ("parent_digest", "binding_digest"):
            v = getattr(self, name)
            if v is not None:
                _require_hex64(v, name)
        require(type(self.rank) is int and self.rank >= 1 and type(self.alpha) is int and self.alpha >= 1,
                "invalid Adapter rank/alpha")
        require(type(self.tensor_count) is int and self.tensor_count >= 1 and
                type(self.trainable_parameters) is int and self.trainable_parameters >= 1,
                "invalid Adapter tensor/parameter counts")
        require(type(self.global_step) is int and self.global_step >= 0 and
                type(self.local_step) is int and self.local_step >= 0, "invalid Adapter steps")
        require(type(self.reload_verified) is bool and self.reload_verified is True,
                "Adapter only represents reload-verified artifacts")
        require(self.format == ADAPTER_FORMAT, "unsupported Adapter format")
        require(isinstance(self.target_modules, list) and bool(self.target_modules) and
                isinstance(self.projections, list), "Adapter modules required")
        object.__setattr__(self, "target_modules", sorted(set(self.target_modules)))
        object.__setattr__(self, "projections", list(self.projections))

    def body(self):
        return asdict(self)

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

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "Adapter dict required")
        allowed = set(cls.__dataclass_fields__) | {"digest"}
        require(set(value) <= allowed, "unknown Adapter fields")
        obj = cls(**{k: value[k] for k in cls.__dataclass_fields__ if k in value})
        if value.get("digest") is not None and value["digest"] != obj.digest:
            raise NativeHFContractError("DIGEST_MISMATCH", "Adapter digest mismatch")
        return obj

    def verify(self, path=None):
        """Re-verify on-disk adapter bytes, safetensors finiteness and binding digest."""
        root = Path(path or self.path)
        if digest(_files(root)) != self.artifact_digest:
            raise NativeHFContractError("ADAPTER_CHANGED", "adapter directory content changed")
        if _sha256_file(root / "adapter_model.safetensors") != self.weights_sha256 or \
                _sha256_file(root / "adapter_config.json") != self.config_sha256:
            raise NativeHFContractError("ADAPTER_CHANGED", "adapter weights/config sha256 mismatch")
        binding = _load_binding(root)
        if binding is None or binding["digest"] != self.binding_digest or \
                binding["base_digest"] != self.base_digest:
            raise NativeHFContractError("ADAPTER_BINDING_MISMATCH", "adapter binding changed")
        import torch
        from safetensors.torch import load_file
        try:
            tensors = load_file(str(root / "adapter_model.safetensors"), device="cpu")
        except Exception as exc:
            raise NativeHFContractError("ADAPTER_CORRUPT",
                                        f"cannot deserialize adapter safetensors: {type(exc).__name__}") from exc
        if len(tensors) != self.tensor_count or not tensors or \
                not all(bool(torch.isfinite(t).all().item()) for t in tensors.values()):
            raise NativeHFContractError("ADAPTER_TENSOR_INVALID", "adapter tensors invalid")
        return True


class NativeHFResult(NamedTuple):
    """Tuple-unpackable ``(TrainReceipt, Adapter)`` result of ``train_native_hf``."""

    receipt: TrainReceipt
    adapter: Adapter

    @property
    def train_receipt(self):
        return self.receipt

    @property
    def model(self):
        return self.adapter

    def to_dict(self):
        return {"receipt": self.receipt.to_dict(), "adapter": self.adapter.to_dict()}


# ---------------------------------------------------------------------------
# #97 exact encoding and R40.2 sentence loss / LR math
# ---------------------------------------------------------------------------


def encode_translation(tok, row, limit, train):
    """Exact #97 Hy-MT chat-template encoding (prompt -100, target+EOS supervised)."""
    q = chr(96)
    text = row["source"]
    require(row["direction"] in DIRECTIONS, "invalid direction")
    prefix = ("将以下文本翻译为 " + q + "缅甸语" + q + "，注意**只需要输出翻译后的结果，不要额外解释**："
              if row["direction"] == "zh-my" else
              "Translate the following text into " + q + "Chinese" + q +
              ". Note that you should **only output the translated result without any additional explanation**:")
    messages = [dict(role="user", content=prefix + "\n\n" + q + text + q)]

    def render(prompt):
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=prompt,
                                      return_dict=False)
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        return list(ids)

    prompt_ids = render(True)
    require(0 < len(prompt_ids) <= limit, "prompt length exceeded")
    if not train:
        return prompt_ids
    messages.append(dict(role="assistant", content=""))
    empty = render(False)
    messages[-1]["content"] = row["target"]
    ids = render(False)
    n = len(prompt_ids)
    require(empty[:n] == prompt_ids and tok.eos_token_id in empty[n:], "chat template prefix/EOS mismatch")
    suffix = empty[n:]
    require(ids[:n] == prompt_ids and len(ids) >= n + len(suffix) and ids[-len(suffix):] == suffix,
            "chat template suffix mismatch")
    end = len(ids) - len(suffix) + suffix.index(tok.eos_token_id)
    require(end > n and end + 1 <= limit, "empty target or sequence too long")
    require(tok.eos_token_id not in ids[n:end], "early EOS in target")
    return ids[:end + 1], [-100] * n + ids[n:end + 1]


def sentence_loss(logits, labels):
    """Mean of per-sentence token means (R40.2 loss_weighting=mean_of_sentence_means)."""
    import torch
    from torch.nn import functional as F
    if logits.dim() != 3 or labels.shape != logits.shape[:2] or logits.shape[0] == 0:
        raise NativeHFContractError("LOSS_SHAPE_MISMATCH", "logits/labels shape mismatch")
    shifted = labels[:, 1:]
    mask = shifted.ne(-100)
    counts = mask.sum(dim=1)
    if not bool(torch.all(counts > 0).item()):
        raise NativeHFContractError("EMPTY_SUPERVISION", "empty supervised sentence")
    selected = logits[:, :-1, :][mask].float()
    losses = F.cross_entropy(selected, shifted[mask], reduction="none")
    inv = counts.float().reciprocal().unsqueeze(1).expand_as(mask)[mask]
    return (losses * inv).sum() / logits.shape[0]


def lr_at(step_index, total_steps, warmup_steps, peak_lr, end_lr, schedule="cosine"):
    """Exact 0-based-update-index LR: linear warmup then cosine/linear decay to end_lr."""
    if type(step_index) is not int or step_index < 0 or type(total_steps) is not int or total_steps < 1:
        raise NativeHFContractError("INVALID_SCHEDULE", "invalid step_index/total_steps")
    if type(warmup_steps) is not int or warmup_steps < 0 or warmup_steps >= total_steps:
        raise NativeHFContractError("INVALID_SCHEDULE", "warmup_steps must satisfy 0 <= warmup < total_steps")
    if not _num_ok(peak_lr, 0, None, lo_open=True) or not _num_ok(end_lr, 0, None):
        raise NativeHFContractError("INVALID_SCHEDULE", "finite peak_lr > 0 and end_lr >= 0 required")
    if schedule == "constant":
        if warmup_steps > 0 and step_index < warmup_steps:
            return float(peak_lr * (step_index + 1) / warmup_steps)
        return float(peak_lr)
    if warmup_steps > 0 and step_index < warmup_steps:
        return float(peak_lr * (step_index + 1) / warmup_steps)
    progress = (step_index - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    progress = min(1.0, max(0.0, progress))
    if schedule == "linear":
        return float(end_lr + (peak_lr - end_lr) * (1.0 - progress))
    if schedule != "cosine":
        raise NativeHFContractError("INVALID_SCHEDULE", f"unsupported lr schedule {schedule}")
    return float(end_lr + (peak_lr - end_lr) * (0.5 * (1.0 + math.cos(math.pi * progress))))


def make_lr_scheduler(optimizer, params, total_steps):
    """Native torch LRScheduler applying ``lr_at`` so state_dict/last_epoch work."""
    from torch.optim.lr_scheduler import LRScheduler

    class WarmupCosineLR(LRScheduler):
        def __init__(self, opt, hp, steps_total):
            self.warmup_steps = int(hp["warmup_steps"])
            self.end_lr = float(hp["end_lr"])
            self.peak_lr = float(hp["learning_rate"])
            self.total_steps = int(steps_total)
            self.schedule_name = hp["lr_scheduler_type"]
            super().__init__(opt)

        def get_lr(self):
            return [lr_at(self.last_epoch, self.total_steps, self.warmup_steps,
                          self.peak_lr, self.end_lr, self.schedule_name)
                    for _ in self.base_lrs]

        def get_last_lr(self):
            return [lr_at(self.last_epoch, self.total_steps, self.warmup_steps,
                          self.peak_lr, self.end_lr, self.schedule_name)
                    for _ in self.base_lrs]

    return WarmupCosineLR(optimizer, params, total_steps)


def load_native_hf_base(student_dir, dtype="float16", load_quantization="none", *,
                        profile=None, device="cuda", check_profile_size=True, device_index=0):
    """Load local base weights for Native HF FP16 LoRA or NF4 double-quant QLoRA."""
    import torch
    from transformers import AutoModelForCausalLM
    torch_dtype = {"float32": torch.float32, "float16": torch.float16,
                   "bfloat16": torch.bfloat16}.get(dtype)
    require(torch_dtype is not None, "unsupported dtype for native HF base")
    require(load_quantization in ("none", "nf4"), "unsupported load_quantization")
    require(device in ("cuda", "cpu"), "device must be cuda or cpu")
    kw = {}
    if load_quantization == "nf4":
        require(device == "cuda", "NF4 requires CUDA device")
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
    load_kw = dict(local_files_only=True, trust_remote_code=False, use_safetensors=True,
                   dtype=torch_dtype, attn_implementation="eager")
    if device == "cuda":
        load_kw["device_map"] = {"": int(device_index)}
    model = AutoModelForCausalLM.from_pretrained(str(student_dir), **load_kw, **kw)
    if device == "cpu":
        model = model.to("cpu")
    require(not getattr(model.config, "is_encoder_decoder", False), "causal LM required")
    model.config.use_cache = False
    if device == "cuda":
        require(all(p.device.type == "cuda" for p in model.parameters()), "offload unsupported")
        require(bool(getattr(model, "is_loaded_in_4bit", False)) == (load_quantization == "nf4"),
                "precision mismatch (is_loaded_in_4bit)")
    if profile is not None and check_profile_size:
        require(profile in PROFILES, "unsupported profile")
        size = model.num_parameters()
        low, high = (5e9, 9e9) if profile == "7b" else (1.4e9, 2.3e9)
        require(low <= size <= high, "wrong model size for profile")
    return model


# ---------------------------------------------------------------------------
# Deterministic directional sampler with serializable cursor and repeat cap
# ---------------------------------------------------------------------------


class DirectionalSampler:
    """Per-direction independent stratified shuffle streams with cursor & cap."""

    def __init__(self, rows, *, seed, per_direction_per_step, stratum_key=None,
                 max_repeats_per_row=None, dataset_digest=None):
        require(isinstance(rows, list) and rows, "sampler rows required")
        require(type(seed) is int and seed >= 0, "sampler seed must be non-negative int")
        require(type(per_direction_per_step) is int and per_direction_per_step >= 1,
                "per_direction_per_step must be positive int")
        if max_repeats_per_row is not None:
            require(type(max_repeats_per_row) is int and max_repeats_per_row >= 1,
                    "max_repeats_per_row must be positive int or None")
        self.rows_count = len(rows)
        self.seed = int(seed)
        self.per_direction_per_step = int(per_direction_per_step)
        self.stratum_key = stratum_key if stratum_key is not None else "__auto__"
        require(isinstance(self.stratum_key, str) and bool(self.stratum_key), "invalid stratum_key")
        self.max_repeats_per_row = max_repeats_per_row
        self.dataset_digest = dataset_digest if dataset_digest is not None else digest(rows)
        _require_hex64(self.dataset_digest, "dataset_digest")
        self.pools = {d: [i for i, r in enumerate(rows) if r.get("direction") == d]
                      for d in DIRECTION_ORDER}
        for d, pool in self.pools.items():
            require(bool(pool), f"sampler pool empty for direction {d}")
        self._row_direction = {i: r.get("direction") for i, r in enumerate(rows)}
        self._strata = [self._stratum_of(r) for r in rows]
        self._rngs = {d: random.Random(self._stream_seed(d)) for d in DIRECTION_ORDER}
        self._queues = {d: collections.deque() for d in DIRECTION_ORDER}
        self.cursor = {d: 0 for d in DIRECTION_ORDER}
        self.row_draws = {}

    def _stratum_of(self, row):
        if self.stratum_key != "__auto__":
            val = row.get(self.stratum_key)
        else:
            val = None
            for k in ("stratum", "group", "semantic_family", "family"):
                if row.get(k) is not None and row.get(k) != "":
                    val = row.get(k)
                    break
        return "_all" if val is None else str(val)

    def _stream_seed(self, direction):
        h = digest({"schema": SAMPLER_SCHEMA, "seed": self.seed, "direction": direction})
        return int(h[:16], 16)

    def _refill(self, direction):
        pool = self.pools[direction]
        rng = self._rngs[direction]
        by_stratum = {}
        for i in pool:
            by_stratum.setdefault(self._strata[i], []).append(i)
        strata_names = sorted(by_stratum)
        groups = []
        for s in strata_names:
            items = list(by_stratum[s])
            rng.shuffle(items)
            groups.append(items)
        order = list(range(len(groups)))
        rng.shuffle(order)
        out = []
        pos = [0] * len(groups)
        while True:
            progressed = False
            for gi in order:
                if pos[gi] < len(groups[gi]):
                    out.append(groups[gi][pos[gi]])
                    pos[gi] += 1
                    progressed = True
            if not progressed:
                break
        self._queues[direction] = collections.deque(out)

    def _draw_one(self, direction):
        pool_size = len(self.pools[direction])
        cap = self.max_repeats_per_row
        for _attempt in range(2 * pool_size + 16):
            if not self._queues[direction]:
                self._refill(direction)
            if not self._queues[direction]:
                break
            i = self._queues[direction].popleft()
            used = self.row_draws.get(str(i), 0)
            if cap is not None and used >= cap:
                continue
            return i
        raise NativeHFContractError(
            "SAMPLING_REPEAT_CAP_EXHAUSTED",
            f"direction {direction} repeat cap {self.max_repeats_per_row} exhausted before budget")

    def next_batch(self):
        batch = []
        for d in DIRECTION_ORDER:
            for _ in range(self.per_direction_per_step):
                i = self._draw_one(d)
                self.cursor[d] += 1
                key = str(i)
                self.row_draws[key] = self.row_draws.get(key, 0) + 1
                batch.append(i)
        return batch

    def summary(self):
        total_draws = sum(self.cursor.values())
        unique_drawn = len(self.row_draws)
        max_row = max(self.row_draws.values(), default=0)
        return {
            "draws_per_direction": dict(self.cursor),
            "samples_consumed": total_draws,
            "cursor": int(sum(self.cursor.values())),
            "unique_rows": unique_drawn,
            "repeat_draw_rate": (float(total_draws - unique_drawn) / float(total_draws)) if total_draws else 0.0,
            "max_row_draws": max_row,
            "max_repeats_per_row": self.max_repeats_per_row,
            "per_direction_per_step": self.per_direction_per_step,
        }

    def state_dict(self):
        return {
            "schema": SAMPLER_SCHEMA,
            "dataset_digest": self.dataset_digest,
            "seed": self.seed,
            "per_direction_per_step": self.per_direction_per_step,
            "stratum_key": self.stratum_key,
            "max_repeats_per_row": self.max_repeats_per_row,
            "cursor": dict(self.cursor),
            "samples_consumed": sum(self.cursor.values()),
            "row_draws": dict(self.row_draws),
            "pools": {d: list(self.pools[d]) for d in DIRECTION_ORDER},
            "rng_states": {d: _jsonable_tree(self._rngs[d].getstate()) for d in DIRECTION_ORDER},
            "queues": {d: list(self._queues[d]) for d in DIRECTION_ORDER},
        }

    def load_state_dict(self, state):
        if type(state) is not dict or state.get("schema") != SAMPLER_SCHEMA:
            raise SnapshotCorruptionError("sampler state/schema invalid")
        try:
            _canon_copy(state, "sampler state")
        except NativeHFContractError as exc:
            raise SnapshotCorruptionError("sampler state non-canonical") from exc
        if state.get("dataset_digest") != self.dataset_digest or state.get("seed") != self.seed or \
                state.get("per_direction_per_step") != self.per_direction_per_step or \
                state.get("stratum_key") != self.stratum_key or \
                state.get("max_repeats_per_row") != self.max_repeats_per_row:
            raise SnapshotCorruptionError("sampler configuration/dataset identity mismatch")
        cursor = state.get("cursor")
        row_draws = state.get("row_draws")
        queues = state.get("queues")
        rng_states = state.get("rng_states")
        pools = state.get("pools")
        if not all(isinstance(x, dict) for x in (cursor, row_draws, queues, rng_states, pools)) or \
                set(cursor) != set(DIRECTION_ORDER) or set(pools) != set(DIRECTION_ORDER) or \
                set(rng_states) != set(DIRECTION_ORDER) or set(queues) != set(DIRECTION_ORDER):
            raise SnapshotCorruptionError("sampler state missing direction keys")
        if any(type(v) is not int or v < 0 for v in cursor.values()):
            raise SnapshotCorruptionError("invalid sampler cursor values")
        if state.get("samples_consumed") != sum(cursor.values()):
            raise SnapshotCorruptionError("sampler samples_consumed disagrees with cursor")
        clean_draws = {}
        for k, v in row_draws.items():
            if not isinstance(k, str) or not k.isdigit() or type(v) is not int or v < 1:
                raise SnapshotCorruptionError("invalid sampler row_draws entry")
            idx = int(k)
            if idx < 0 or idx >= self.rows_count or idx not in self._row_direction:
                raise SnapshotCorruptionError("sampler row_draws index out of range")
            clean_draws[k] = v
        if sum(clean_draws.values()) != sum(cursor.values()):
            raise SnapshotCorruptionError("sampler row_draws total disagrees with cursor")
        for k, count in clean_draws.items():
            d = self._row_direction[int(k)]
            if count > cursor[d] or (self.max_repeats_per_row is not None and count > self.max_repeats_per_row):
                raise SnapshotCorruptionError("sampler row_draws exceeds cursor/cap")
        clean_queues, clean_rng = {}, {}
        for d in DIRECTION_ORDER:
            if pools[d] != list(self.pools[d]) or type(queues[d]) is not list:
                raise SnapshotCorruptionError("sampler pool/queue layout mismatch")
            q = queues[d]
            if len(q) > len(self.pools[d]) or any(type(i) is not int or i not in self.pools[d] for i in q) or \
                    len(set(q)) != len(q):
                raise SnapshotCorruptionError("sampler queue entries invalid")
            clean_queues[d] = collections.deque(q)
            st = _tuple_tree(rng_states[d])
            if type(st) is not tuple or len(st) != 3 or st[0] != 3 or type(st[1]) is not tuple:
                raise SnapshotCorruptionError("sampler RNG state structure invalid")
            r = random.Random()
            try:
                r.setstate(st)
            except Exception as exc:
                raise SnapshotCorruptionError("sampler RNG state rejected") from exc
            clean_rng[d] = r
        for d in DIRECTION_ORDER:
            self._rngs[d] = clean_rng[d]
            self._queues[d] = clean_queues[d]
            self.cursor[d] = cursor[d]
        self.row_draws = clean_draws


# ---------------------------------------------------------------------------
# Hyperparameter resolution from EffectiveConfig
# ---------------------------------------------------------------------------


def resolve_hymt_params(effective_config):
    """Extract and strictly validate native loop parameters from EffectiveConfig."""
    from ...contracts.studio import EffectiveConfig
    eff = EffectiveConfig.from_dict(effective_config)
    if eff.backend != BACKEND:
        raise NativeHFContractError("BACKEND_MISMATCH",
                                    f"native HF loop requires backend={BACKEND!r}, got {eff.backend!r}")
    p = dict(eff.parameters)
    ml = eff.config.get("model_loading") or {}
    profile = eff.config.get("profile") or (eff.route_details or {}).get("profile")
    for k in ("dtype", "load_quantization"):
        if k in ml and k in p and p[k] != ml[k]:
            raise NativeHFContractError("CONFIG_TARGET_MISMATCH", f"{k} disagrees with model_loading")
    raw = {
        "rank": p.get("rank"), "alpha": p.get("alpha"),
        "learning_rate": p.get("learning_rate"), "max_steps": p.get("max_steps"),
        "gradient_accumulation_steps": p.get("gradient_accumulation_steps"),
        "max_length": p.get("max_length"), "seed": p.get("seed"),
        "targets": p.get("targets"), "target_modules": p.get("target_modules"),
        "dtype": p.get("dtype"), "load_quantization": p.get("load_quantization", ml.get("load_quantization")),
        "profile": profile,
        "has_end_lr": "end_lr" in p, "has_pdir": "per_direction_per_step" in p,
    }
    for k in ("max_grad_norm", "dropout", "weight_decay", "warmup_steps", "lr_scheduler_type",
              "end_lr", "loss_weights", "loss_weighting", "per_direction_per_step",
              "micro_batch_size", "max_supervised_tokens_per_microbatch"):
        if k in p:
            raw[k] = p[k]
    for k in eff.overrides:
        if k not in ROUTE_CONTROL_KEYS and k not in eff.non_training_parameters and k not in p:
            raise NativeHFContractError("PARAMETER_NOT_CONSUMED",
                                        f"explicit override {k!r} missing from EffectiveConfig.parameters")
    return _validate_loop_params(raw)


def _validate_loop_params(raw):
    profile = raw.get("profile")
    if profile not in PROFILES:
        raise NativeHFContractError("INVALID_PROFILE", "profile must be '1.8b' or '7b'")
    pmeta = PROFILES[profile]
    dtype = raw.get("dtype", "float16")
    lq = raw.get("load_quantization", pmeta["load_quantization"])
    if dtype != pmeta["dtype"] or lq != pmeta["load_quantization"]:
        raise NativeHFContractError(
            "ROUTE_DTYPE_MISMATCH",
            f"profile {profile} requires dtype={pmeta['dtype']} load_quantization={pmeta['load_quantization']}")
    if not _int_ok(raw.get("rank"), 1, 128) or not _int_ok(raw.get("alpha"), 1, 512):
        raise NativeHFContractError("INVALID_PARAMETER", "rank/alpha out of range")
    if not _num_ok(raw.get("learning_rate"), 0, 0.01, lo_open=True):
        raise NativeHFContractError("INVALID_PARAMETER", "learning_rate out of range")
    if not _int_ok(raw.get("max_steps"), 1, 1000000):
        raise NativeHFContractError("INVALID_PARAMETER", "max_steps out of range")
    g = raw.get("gradient_accumulation_steps")
    if not _int_ok(g, 2, 256) or g % 2 != 0:
        raise NativeHFContractError("INVALID_PARAMETER", "gradient_accumulation_steps must be even in [2,256]")
    if not _int_ok(raw.get("max_length"), 8, 4096):
        raise NativeHFContractError("INVALID_PARAMETER", "max_length out of range")
    if not _int_ok(raw.get("seed"), 0, 2 ** 31 - 1):
        raise NativeHFContractError("INVALID_PARAMETER", "seed must be int in [0, 2**31-1] (seed=0 allowed)")

    tm = raw.get("target_modules")
    if tm is not None:
        if not isinstance(tm, list) or not tm or len(set(tm)) != len(tm) or \
                any(x not in LORA_SUFFIX_SET for x in tm):
            raise NativeHFContractError("INVALID_TARGETS", "target_modules must be unique known LoRA suffixes")
        target_modules = sorted(set(tm))
        targets_label = raw.get("targets") if raw.get("targets") is not None else "custom"
    else:
        tg = raw.get("targets")
        if tg not in TARGET_GROUPS:
            raise NativeHFContractError("INVALID_TARGETS", "targets must be attention/mlp/all")
        target_modules = list(TARGET_GROUPS[tg])
        targets_label = tg

    max_grad_norm = raw.get("max_grad_norm", 1.0)
    dropout = raw.get("dropout", 0.0)
    weight_decay = raw.get("weight_decay", 0.0)
    warmup_steps = raw.get("warmup_steps", 0)
    schedule = raw.get("lr_scheduler_type", "cosine")
    end_lr = raw.get("end_lr", raw["learning_rate"])
    lw = raw.get("loss_weights", {"zh-my": 0.5, "my-zh": 0.5})
    lw_mode = raw.get("loss_weighting", LOSS_WEIGHTING)
    micro_bs = raw.get("micro_batch_size", 4)
    max_sup = raw.get("max_supervised_tokens_per_microbatch", 512)
    pdir = raw.get("per_direction_per_step", g // 2)

    if not _num_ok(max_grad_norm, 0, 1000.0, lo_open=True) or not _num_ok(dropout, 0.0, 0.9) or \
            not _num_ok(weight_decay, 0.0, 10.0):
        raise NativeHFContractError("INVALID_PARAMETER", "clip/dropout/weight_decay out of range")
    if type(warmup_steps) is not int or warmup_steps < 0 or warmup_steps >= raw["max_steps"]:
        raise NativeHFContractError("INVALID_PARAMETER", "warmup_steps must satisfy 0 <= warmup_steps < max_steps")
    if schedule not in ("cosine", "linear", "constant"):
        raise NativeHFContractError("INVALID_PARAMETER", "unsupported lr_scheduler_type")
    if not _num_ok(end_lr, 0, raw["learning_rate"], lo_open=True):
        raise NativeHFContractError("INVALID_PARAMETER", "end_lr must satisfy 0 < end_lr <= learning_rate")
    if schedule == "constant" and raw.get("has_end_lr"):
        raise NativeHFContractError("PARAMETER_NOT_CONSUMED", "constant schedule cannot consume end_lr")
    if not isinstance(lw, dict) or set(lw) != {"zh-my", "my-zh"} or \
            not all(_num_ok(v, 0.0, None) for v in lw.values()) or sum(lw.values()) <= 0:
        raise NativeHFContractError("INVALID_LOSS_WEIGHTS", "loss_weights must be zh-my/my-zh non-negative finite with sum>0")
    if lw_mode != LOSS_WEIGHTING:
        raise NativeHFContractError("UNSUPPORTED_LOSS_WEIGHTING", "loss_weighting must be mean_of_sentence_means")
    if type(pdir) is not int or pdir < 1 or 2 * pdir != g or (raw.get("has_pdir") and 2 * pdir != g):
        raise NativeHFContractError("AMBIGUOUS_PARAMETER",
                                    "per_direction_per_step must satisfy 2*per_direction_per_step == accumulation")
    if not _int_ok(micro_bs, 1, 256) or not _int_ok(max_sup, 1, 1000000):
        raise NativeHFContractError("INVALID_PARAMETER", "micro_batch_size/max_supervised_tokens out of range")

    out = {
        "profile": profile, "route": pmeta["route"], "minimum_free_gib": pmeta["minimum_free_gib"],
        "rank": int(raw["rank"]), "alpha": int(raw["alpha"]),
        "learning_rate": float(raw["learning_rate"]), "max_steps": int(raw["max_steps"]),
        "gradient_accumulation_steps": int(g), "max_length": int(raw["max_length"]),
        "seed": int(raw["seed"]), "dtype": dtype, "load_quantization": lq,
        "target_modules": target_modules, "targets": targets_label,
        "max_grad_norm": float(max_grad_norm), "dropout": float(dropout),
        "weight_decay": float(weight_decay), "warmup_steps": int(warmup_steps),
        "lr_scheduler_type": schedule, "end_lr": float(end_lr),
        "loss_weights": {d: float(lw[d]) for d in sorted(lw)}, "loss_weighting": lw_mode,
        "per_direction_per_step": int(pdir), "micro_batch_size": int(micro_bs),
        "max_supervised_tokens_per_microbatch": int(max_sup),
    }
    _canon_copy(out, "resolved loop params")
    return out


def normalize_legacy_params(p_raw, profile):
    """Normalize a #97-style parameter mapping into the shared loop param dict."""
    p = dict(p_raw or {})
    accum = p.get("accumulation", p.get("gradient_accumulation_steps", 4))
    lr = p.get("lr", p.get("learning_rate", 5e-5))
    rank = p.get("rank", 16)
    raw = {
        "profile": profile,
        "rank": rank, "alpha": p.get("alpha", 2 * int(rank or 16)),
        "learning_rate": lr,
        "max_steps": p.get("steps", p.get("max_steps", 2)),
        "gradient_accumulation_steps": accum,
        "max_length": p.get("max_length", 512), "seed": p.get("seed", 42),
        "targets": p.get("targets", "attention"), "target_modules": p.get("target_modules"),
        "dtype": PROFILES[profile]["dtype"], "load_quantization": PROFILES[profile]["load_quantization"],
        "max_grad_norm": p.get("max_grad_norm", p.get("clip", 1.0)),
        "dropout": p.get("dropout", 0.0), "weight_decay": p.get("weight_decay", 0.0),
        "warmup_steps": p.get("warmup_steps", 0),
        "lr_scheduler_type": p.get("lr_scheduler_type", "cosine"),
        "end_lr": p.get("end_lr", lr),
        "loss_weights": p.get("loss_weights", {"zh-my": 0.5, "my-zh": 0.5}),
        "loss_weighting": p.get("loss_weighting", LOSS_WEIGHTING),
        "micro_batch_size": p.get("micro_batch_size", 1),
        "max_supervised_tokens_per_microbatch": p.get("max_supervised_tokens_per_microbatch", 512),
        "has_end_lr": "end_lr" in p,
        "has_pdir": "per_direction_per_step" in p,
    }
    if "per_direction_per_step" in p:
        raw["per_direction_per_step"] = p["per_direction_per_step"]
    return _validate_loop_params(raw)


# ---------------------------------------------------------------------------
# Adapter bindings, start artifact inspection and StartRef verification
# ---------------------------------------------------------------------------


def _make_binding_payload(body):
    body = dict(body)
    body.pop("digest", None)
    body["schema"] = BINDING_SCHEMA
    return {**body, "digest": digest({**body, "schema": BINDING_SCHEMA})}


def _load_binding(adapter_dir):
    p = Path(adapter_dir) / BINDING_FILENAME
    if not p.exists():
        return None
    obj = _load_canon_json_file(p, BINDING_FILENAME)
    if not isinstance(obj, dict) or obj.get("schema") != BINDING_SCHEMA:
        raise NativeHFContractError("ADAPTER_BINDING_CORRUPT", "invalid adapter binding schema")
    body = {k: v for k, v in obj.items() if k != "digest"}
    if not _is_hex64(obj.get("digest")) or digest(body) != obj["digest"]:
        raise NativeHFContractError("ADAPTER_BINDING_CORRUPT", "adapter binding digest mismatch")
    _require_hex64(obj.get("base_digest"), "binding.base_digest")
    return obj


def _resolve_adapter_dir(source):
    if source is None:
        raise NativeHFContractError("START_ADAPTER_MISSING", "start adapter path required")
    p = Path(source).expanduser().resolve(strict=True)
    if p.is_file():
        if p.name != "adapter_model.safetensors":
            raise NativeHFContractError("START_ADAPTER_INVALID", f"unexpected start weight file {p.name}")
        p = p.parent
    if not p.is_dir():
        raise NativeHFContractError("START_ADAPTER_INVALID", "start adapter directory required")
    if (p / "adapter_model.safetensors").is_file():
        return p
    if (p / "adapter" / "adapter_model.safetensors").is_file():
        return p / "adapter"
    raise NativeHFContractError("START_ADAPTER_MISSING", "adapter_model.safetensors not found")


def inspect_start_adapter(source):
    """Verify start adapter directory hashes, bindings and tensor shapes/finiteness."""
    import torch
    from safetensors.torch import load_file
    from ...workflow.state import load_checkpoint

    raw_root = Path(source).expanduser().resolve(strict=True)
    manifest_info = None
    if raw_root.is_dir() and (raw_root / "manifest.json").is_file() and \
            not (raw_root / "adapter_model.safetensors").is_file():
        try:
            manifest = load_checkpoint(raw_root)
        except Exception as exc:
            raise SnapshotCorruptionError(f"start checkpoint manifest invalid: {type(exc).__name__}") from exc
        manifest_info = {
            "manifest_digest": digest(manifest),
            "local_step": manifest.get("step"),
            "global_step": manifest.get("global_step", manifest.get("step")),
            "supervised_tokens": manifest.get("supervised_tokens"),
        }

    adir = _resolve_adapter_dir(source)
    files = _files(adir)
    names = {f["path"] for f in files}
    if {"adapter_config.json", "adapter_model.safetensors"} - names:
        raise NativeHFContractError("START_ADAPTER_INVALID", "incomplete adapter files")
    config_path = adir / "adapter_config.json"
    weights_path = adir / "adapter_model.safetensors"
    try:
        cfg = loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise NativeHFContractError("START_ADAPTER_INVALID", "invalid adapter_config.json") from exc
    if not isinstance(cfg, dict) or type(cfg.get("r")) is not int or \
            type(cfg.get("lora_alpha")) not in (int, float):
        raise NativeHFContractError("START_ADAPTER_INVALID", "adapter_config missing r/lora_alpha")
    tm_sorted = sorted(str(x) for x in (cfg.get("target_modules") or []))

    r402_step = None
    ext_binding = adir / "binding.json"
    if ext_binding.is_file() and not ext_binding.is_symlink():
        try:
            eb = loads(ext_binding.read_text(encoding="utf-8"))
        except Exception as exc:
            raise NativeHFContractError("START_ADAPTER_CORRUPT", "invalid binding.json") from exc
        if isinstance(eb, dict) and ("weights" in eb or "config" in eb):
            if eb.get("weights") != _sha256_file(weights_path) or \
                    eb.get("config") != _sha256_file(config_path):
                raise NativeHFContractError("START_ADAPTER_CORRUPT",
                                            "external binding.json sha256 pin mismatch")
            if type(eb.get("step")) is int and eb["step"] >= 0:
                r402_step = eb["step"]

    binding = _load_binding(adir)
    try:
        tensors = load_file(str(weights_path), device="cpu")
    except Exception as exc:
        raise NativeHFContractError("START_ADAPTER_CORRUPT",
                                    f"cannot deserialize adapter safetensors: {type(exc).__name__}") from exc
    if not tensors:
        raise NativeHFContractError("START_ADAPTER_CORRUPT", "empty adapter safetensors")
    for k, t in tensors.items():
        if not t.is_floating_point() or not bool(torch.isfinite(t).all().item()):
            raise StartRefVerificationError(f"start adapter tensor non-finite: {k}",
                                            code="START_ADAPTER_NONFINITE")
    r_val = int(cfg["r"])
    for k, t in tensors.items():
        if ".lora_A." in k and t.shape[0] != r_val:
            raise NativeHFContractError("START_ADAPTER_CORRUPT", f"lora_A rank mismatch {k}")
        if ".lora_B." in k and t.shape[1] != r_val:
            raise NativeHFContractError("START_ADAPTER_CORRUPT", f"lora_B rank mismatch {k}")

    global_step = local_step = None
    if binding is not None:
        global_step, local_step = binding.get("global_step"), binding.get("local_step")
    elif manifest_info is not None:
        global_step, local_step = manifest_info.get("global_step"), manifest_info.get("local_step")
    elif r402_step is not None:
        global_step = r402_step

    weight_hashes = {digest(files), _sha256_file(weights_path)}
    if manifest_info is not None:
        weight_hashes.add(manifest_info["manifest_digest"])
    binding_obj = None
    if isinstance(binding, dict):
        # Full binding dict kept in memory only for metadata; digest verified above.
        binding_obj = binding

    return {
        "adapter_dir": adir,
        "files": files,
        "dir_digest": digest(files),
        "weights_sha256": _sha256_file(weights_path),
        "config_sha256": _sha256_file(config_path),
        "adapter_config": cfg,
        "target_modules": tm_sorted,
        "tensors": tensors,
        "binding": binding_obj,
        "weight_hashes": weight_hashes,
        "global_step": global_step if type(global_step) is int else None,
        "local_step": local_step if type(local_step) is int else None,
        "manifest_digest": manifest_info.get("manifest_digest") if manifest_info else None,
    }


def _verify_adapter_base_for_warm(adapter_info, *, actual_base_digest, base_dir):
    """Fail closed on wrong-base adapter: binding, verifiable path or base pin required."""
    binding = adapter_info.get("binding")
    pins_checked = []
    if binding is not None:
        pins_checked.append("adapter-binding.base_digest")
        if binding["base_digest"] != actual_base_digest:
            raise StartRefVerificationError(
                "start adapter was trained on a different base (adapter-binding base_digest mismatch)",
                code="BASE_MODEL_MISMATCH")
    declared = adapter_info["adapter_config"].get("base_model_name_or_path")
    if isinstance(declared, str) and declared.strip():
        dp = Path(declared).expanduser()
        try:
            from ...workflow.df13_arms import student_ref
            if dp.is_dir() and (dp / "config.json").is_file():
                declared_digest = student_ref(dp.resolve()).content_digest
                pins_checked.append("adapter_config.base_model_name_or_path")
                if declared_digest != actual_base_digest:
                    raise StartRefVerificationError(
                        "adapter_config declared base content differs from bound base",
                        code="BASE_MODEL_MISMATCH")
        except StartRefVerificationError:
            raise
        except Exception:
            pass
    return pins_checked


def _resolve_model_ref_record(sr, model_resolver=None, service=None):
    if sr.model_ref is None:
        return None
    mr = sr.model_ref
    if mr["project_id"] != sr.project_id:
        raise StartRefVerificationError("model_ref cross-project", code="CROSS_PROJECT_REFERENCE")
    try:
        if model_resolver is not None:
            detail = model_resolver(mr)
        elif service is not None and hasattr(service, "model_revision"):
            detail = service.model_revision(mr["project_id"], mr["id"],
                                            revision=mr["revision"], digest=mr["digest"])
        else:
            detail = None
    except Exception as exc:
        raise StartRefVerificationError(f"model_ref could not be resolved: {type(exc).__name__}",
                                        code="MODEL_REF_UNVERIFIED") from exc
    if not isinstance(detail, dict) or detail.get("ref") != mr:
        raise StartRefVerificationError("resolved model_ref does not match pinned ref",
                                        code="MODEL_REF_MISMATCH")
    bag = _Bag()
    from ...workflow.plan_compiler import _model_info
    m_info = _model_info(detail, mr["project_id"], "start_ref.model_ref", bag)
    if bag.errors or not m_info.get("ref") or m_info.get("is_clue"):
        raise StartRefVerificationError("model_ref body evidence invalid", code="MODEL_REF_UNVERIFIED",
                                        details=[e["code"] for e in bag.errors])
    return m_info


def verify_start_ref_pins(sr, *, base_digest, tokenizer_digest, adapter_info,
                          adapter_decl, model_resolver=None, service=None):
    """Run 05C ``_compare_start_to_model`` against verified runtime evidence."""
    from ...workflow.plan_compiler import _compare_start_to_model
    if sr.base_digest is not None and sr.base_digest != base_digest:
        raise StartRefVerificationError("StartRef base_digest disagrees with actual base model",
                                        code="WRONG_BASE")
    if sr.tokenizer_digest is not None and sr.tokenizer_digest != tokenizer_digest:
        raise StartRefVerificationError("StartRef tokenizer_digest disagrees with actual tokenizer",
                                        code="WRONG_START_J")
    bag = _Bag()
    ref_info = _resolve_model_ref_record(sr, model_resolver=model_resolver, service=service)
    weight_hashes = set(adapter_info.get("weight_hashes") or ())
    if ref_info is not None:
        weight_hashes |= set(ref_info.get("weight_hashes") or ())
    model_info = {
        "present": True,
        "ref": ref_info.get("ref") if ref_info else None,
        "content_digest": adapter_info.get("dir_digest"),
        "weight_hashes": weight_hashes,
        "base_digest": (adapter_info.get("binding") or {}).get("base_digest"),
        "step": adapter_info.get("global_step") if adapter_info.get("global_step") is not None
        else (ref_info.get("step") if ref_info else None),
        "checkpoint_label": (ref_info.get("checkpoint_label") if ref_info else None),
        "is_adapter": True, "weight_count": 1, "weights_present": True,
    }
    base_model_info = {"content_digest": base_digest, "weight_hashes": {base_digest}, "ref": None}
    _compare_start_to_model(sr, model_info, base_model_info, tokenizer_digest, adapter_decl, bag,
                            field="bindings.start_ref")
    if bag.errors:
        codes = sorted({e["code"] for e in bag.errors})
        raise StartRefVerificationError(
            "StartRef pin verification failed: " + "; ".join(
                f"{e['code']}:{e['reason']}" for e in bag.errors[:5]),
            code=codes[0] if codes else "WRONG_START_J", details=bag.errors)
    return {"verified": True, "start_ref_digest": sr.digest, "resolved_model_ref": ref_info is not None}


# ---------------------------------------------------------------------------
# Immutable checkpoint snapshots (state.save_checkpoint / load_checkpoint)
# ---------------------------------------------------------------------------


def _sampler_snapshot_payload(sampler, local_step):
    return _canon_bytes_obj({
        "schema": "xmodel.r6.native-hf-sampler-snapshot.v1",
        "local_step": int(local_step),
        "state": sampler.state_dict(),
        "summary": sampler.summary(),
    })


def save_training_checkpoint(directory, *, model, optimizer, scheduler, scaler, sampler,
                             local_step, global_step, supervised_tokens, loss_history,
                             eff_digest, base_digest, tokenizer_digest, data_digest,
                             start_ref_obj, parent_step, device, namespace, extra_meta=None):
    """Publish an immutable hash-verified snapshot via workflow.state.save_checkpoint."""
    import shutil
    import torch
    from ...workflow.state import save_checkpoint

    directory = Path(directory)
    if directory.exists() or directory.is_symlink():
        raise NativeHFContractError("CHECKPOINT_EXISTS", f"checkpoint directory already exists: {directory}")
    parent = directory.parent
    parent.mkdir(parents=True, exist_ok=True)

    adapter_files = {}
    tmp_root = Path(tempfile.mkdtemp(prefix=".native-hf-ck-", dir=str(parent)))
    try:
        tmp_ad = tmp_root / "ad"
        model.save_pretrained(str(tmp_ad), safe_serialization=True)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            src = tmp_ad / name
            if not src.is_file():
                raise NativeHFContractError("CHECKPOINT_SAVE_FAILED", f"missing {name} after save_pretrained")
            adapter_files["adapter/" + name] = src.read_bytes()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    opt_cpu = _move_state_to_cpu(optimizer.state_dict())
    sch_sd = scheduler.state_dict()
    scaler_sd = scaler.state_dict()
    scaler_enabled = bool(scaler.is_enabled()) if hasattr(scaler, "is_enabled") else bool(getattr(scaler, "_enabled", False))

    rng_payload = {"python": random.getstate(), "torch_cpu": torch.get_rng_state()}
    if device == "cuda":
        rng_payload["torch_cuda"] = torch.cuda.get_rng_state_all()
    try:
        import numpy as np
        ns = np.random.get_state()
        # Pure Python ints/floats only: torch weights_only=True never touches numpy pickles.
        rng_payload["numpy"] = [str(ns[0]), [int(x) for x in ns[1]], int(ns[2]), int(ns[3]), float(ns[4])]
    except Exception:
        pass

    sampler_bytes = _sampler_snapshot_payload(sampler, local_step)
    sampler_doc = _read_canon_json_bytes(sampler_bytes, "sampler-position.json")
    sampler_comp = {
        "consumed_samples": int(sum(sampler.cursor.values())),
        "cursor": int(sum(sampler.cursor.values())),
        "cursor_per_direction": dict(sampler.cursor),
        "local_step": int(local_step),
        "per_direction_per_step": int(sampler.per_direction_per_step),
        "dataset_digest": sampler.dataset_digest,
        "position_source": "DirectionalSampler cursor + RNG + queues state_dict",
        "sampler_state_digest": digest(sampler_doc["state"]),
    }

    opt_bytes = _torch_save_bytes(opt_cpu)
    sch_bytes = _torch_save_bytes(sch_sd)
    scaler_bytes = _torch_save_bytes(scaler_sd)
    rng_bytes = _torch_save_bytes(rng_payload)
    scaler_small = {}
    for k, v in dict(scaler_sd or {}).items():
        if type(v) in (int, float, bool) and (type(v) is bool or math.isfinite(float(v))):
            scaler_small[k] = v

    opt_comp = {
        "file_sha256": hashlib.sha256(opt_bytes).hexdigest(),
        "position_source": "AdamW param state step", "step": int(local_step),
        "param_groups": len(opt_cpu.get("param_groups", [])),
    }
    sch_comp = {
        "last_epoch": int(getattr(scheduler, "last_epoch", -1)),
        "total_steps": int(getattr(scheduler, "total_steps", 0)),
        "file_sha256": hashlib.sha256(sch_bytes).hexdigest(),
        "position_source": "LRScheduler last_epoch + state_dict",
    }
    scaler_comp = {"enabled": scaler_enabled, "state": scaler_small,
                   "file_sha256": hashlib.sha256(scaler_bytes).hexdigest()}
    model_comp = {
        "base_digest": base_digest, "tokenizer_digest": tokenizer_digest,
        "step": int(local_step), "global_step": int(global_step), "local_step": int(local_step),
        "adapter_config_sha256": hashlib.sha256(adapter_files["adapter/adapter_config.json"]).hexdigest(),
        "adapter_sha256": hashlib.sha256(adapter_files["adapter/adapter_model.safetensors"]).hexdigest(),
    }
    from peft import get_peft_model_state_dict
    model_comp["adapter_param_digest"] = _state_dict_digest(get_peft_model_state_dict(model))
    data_comp = {
        "data_digest": data_digest, "role": "FIT", "dataset_digest": sampler.dataset_digest,
        "namespace": namespace, "position_source": "sampler row_draws + cursor",
    }
    backend_comp = {
        "backend": BACKEND, "engine": ADAPTER_VERSION, "effective_config_digest": eff_digest,
        "device_type": device, "namespace": namespace,
    }
    rng_comp = {
        "file_sha256": hashlib.sha256(rng_bytes).hexdigest(),
        "streams": sorted(rng_payload.keys()),
        "position_source": "python + torch CPU/CUDA + numpy RNG states",
    }

    components = {
        "model": model_comp, "data": data_comp, "backend": backend_comp,
        "optimizer": opt_comp, "scheduler": sch_comp, "scaler": scaler_comp,
        "rng": rng_comp, "sampler": sampler_comp,
    }
    run_state_body = {
        "schema": SNAPSHOT_SCHEMA,
        "plan_id": eff_digest, "effective_config_digest": eff_digest,
        "base_digest": base_digest, "tokenizer_digest": tokenizer_digest,
        "data_digest": data_digest, "dataset_digest": sampler.dataset_digest,
        "namespace": namespace, "device_type": device,
        "local_step": int(local_step), "global_step": int(global_step),
        "parent_step": int(parent_step), "supervised_tokens": int(supervised_tokens),
        "start_ref": start_ref_obj.to_dict() if start_ref_obj is not None else None,
        "start_ref_digest": start_ref_obj.digest if start_ref_obj is not None else None,
        "sampler_summary": sampler.summary(),
        "sampler_state_digest": sampler_comp["sampler_state_digest"],
        "loss_history": list(loss_history),
        "components": components,
        "scaler_enabled": scaler_enabled,
        "extra_meta": _canon_copy(extra_meta or {}, "extra_meta"),
        "holdout_read": False, "independent_eval_read": False, "training_authorized": False,
    }
    run_state_bytes = _canon_bytes_obj(run_state_body)
    trainer_bytes = _canon_bytes_obj({
        "global_step": int(local_step), "lineage_global_step": int(global_step),
        "log_history": list(loss_history),
    })

    files = {
        **adapter_files,
        "optimizer.pt": opt_bytes, "scheduler.pt": sch_bytes, "scaler.pt": scaler_bytes,
        "rng_state.pth": rng_bytes, "sampler-position.json": sampler_bytes,
        "run-state.json": run_state_bytes, "trainer_state.json": trainer_bytes,
    }
    record = {
        "plan_id": eff_digest, "step": int(local_step), "supervised_tokens": int(supervised_tokens),
        "global_step": int(global_step), "local_step": int(local_step),
        "schema": SNAPSHOT_SCHEMA, "components": components,
    }
    manifest = save_checkpoint(directory, record, files=files)
    return {
        "directory": str(directory), "step": int(local_step), "local_step": int(local_step),
        "global_step": int(global_step), "supervised_tokens": int(supervised_tokens),
        "manifest_digest": digest(manifest),
    }


def _plain_scaler_summary(scaler_sd):
    out = {}
    for k, v in dict(scaler_sd or {}).items():
        if type(v) in (int, float, bool) and (type(v) is bool or math.isfinite(float(v))):
            out[k] = v
    return out


def load_training_checkpoint(directory, *, eff_digest, base_digest, tokenizer_digest,
                             data_digest, expected_start_ref=None):
    """Verify snapshot hashes and internal state consistency before any tensor restore."""
    import torch
    from safetensors.torch import load_file
    from ...workflow.state import load_checkpoint

    try:
        manifest = load_checkpoint(directory, expected_plan_id=eff_digest)
    except Exception as exc:
        raise SnapshotCorruptionError(f"checkpoint manifest/hash verification failed: {exc}") from exc
    ck = Path(directory)
    components = manifest.get("components") or {}
    for required_key in ("model", "data", "backend", "optimizer", "scheduler", "rng", "sampler"):
        if required_key not in components or not isinstance(components[required_key], dict):
            raise SnapshotCorruptionError(f"checkpoint missing component {required_key}")

    rs = _load_canon_json_file(ck / "run-state.json", "run-state.json")
    if not isinstance(rs, dict) or rs.get("schema") != SNAPSHOT_SCHEMA:
        raise SnapshotCorruptionError("unsupported run-state schema")
    if rs.get("effective_config_digest") != eff_digest or manifest.get("plan_id") != eff_digest:
        raise SnapshotCorruptionError("snapshot effective_config_digest mismatch", code="SNAPSHOT_PLAN_MISMATCH")
    for key, expected in (("base_digest", base_digest), ("tokenizer_digest", tokenizer_digest),
                          ("data_digest", data_digest)):
        if expected is not None and rs.get(key) != expected:
            raise SnapshotCorruptionError(
                f"snapshot {key} mismatch (wrong base/tokenizer/data)",
                code="WRONG_BASE" if key == "base_digest" else "SNAPSHOT_MISMATCH")
    local_step = rs.get("local_step")
    sup_tokens = rs.get("supervised_tokens")
    global_step = rs.get("global_step")
    if type(local_step) is not int or local_step < 0 or manifest.get("step") != local_step or \
            type(sup_tokens) is not int or sup_tokens < 0 or manifest.get("supervised_tokens") != sup_tokens or \
            type(global_step) is not int or global_step < 0 or manifest.get("global_step") != global_step or \
            type(rs.get("parent_step")) is not int or rs["parent_step"] < 0 or \
            rs["global_step"] != rs["parent_step"] + local_step:
        raise SnapshotCorruptionError("snapshot step/token counters inconsistent with manifest")

    sr = None
    if rs.get("start_ref") is not None:
        from ...contracts.studio import StartRef
        try:
            sr = StartRef.from_dict(rs["start_ref"])
        except Exception as exc:
            raise SnapshotCorruptionError("snapshot start_ref invalid") from exc
        if sr.digest != rs.get("start_ref_digest"):
            raise SnapshotCorruptionError("snapshot start_ref digest mismatch")
    if expected_start_ref is not None and (sr is None or sr.digest != expected_start_ref.digest):
        raise SnapshotCorruptionError("snapshot start_ref differs from requested StartRef",
                                      code="SNAPSHOT_START_REF_MISMATCH")

    loss_history = rs.get("loss_history")
    if type(loss_history) is not list or len(loss_history) != local_step:
        raise SnapshotCorruptionError("snapshot loss_history length disagrees with local_step")
    for idx, row in enumerate(loss_history, 1):
        if not isinstance(row, dict) or row.get("step") != idx or not _num_ok(row.get("loss"), None, None) or \
                type(row.get("supervised_tokens")) is not int or row["supervised_tokens"] < 0 or \
                not _num_ok(row.get("gradient_norm"), None, None) or not _num_ok(row.get("lr"), 0.0, None):
            raise SnapshotCorruptionError("snapshot loss_history row invalid/non-finite")

    opt_sd = _torch_load_bytes(ck / "optimizer.pt", "optimizer.pt")
    sch_sd = _torch_load_bytes(ck / "scheduler.pt", "scheduler.pt")
    scaler_sd = _torch_load_bytes(ck / "scaler.pt", "scaler.pt")
    rng = _torch_load_bytes(ck / "rng_state.pth", "rng_state.pth")
    if not isinstance(opt_sd, dict) or not isinstance(opt_sd.get("state"), dict) or \
            not isinstance(opt_sd.get("param_groups"), list) or not opt_sd["param_groups"]:
        raise SnapshotCorruptionError("optimizer.pt structure invalid")
    _assert_finite_tensors(opt_sd, "optimizer")
    for st in opt_sd["state"].values():
        if isinstance(st, dict) and "step" in st:
            sv = st["step"]
            sv = float(sv.item() if hasattr(sv, "item") else sv)
            if not math.isfinite(sv) or not sv.is_integer() or int(sv) != local_step:
                raise SnapshotCorruptionError("optimizer step state disagrees with snapshot local_step")
    if not isinstance(sch_sd, dict) or sch_sd.get("last_epoch") != local_step:
        raise SnapshotCorruptionError("scheduler last_epoch disagrees with snapshot local_step")
    if not isinstance(scaler_sd, dict) or _plain_scaler_summary(scaler_sd) != (components["scaler"].get("state") or {}):
        raise SnapshotCorruptionError("scaler state disagrees with manifest component")
    if not isinstance(rng, dict) or "python" not in rng or "torch_cpu" not in rng or \
            not torch.is_tensor(rng["torch_cpu"]) or rng["torch_cpu"].dtype != torch.uint8:
        raise SnapshotCorruptionError("rng_state.pth missing required streams")
    if type(rng["python"]) is not tuple or len(rng["python"]) != 3:
        raise SnapshotCorruptionError("python RNG state invalid")

    sampler_bytes = (ck / "sampler-position.json").read_bytes()
    sampler_doc = _read_canon_json_bytes(sampler_bytes, "sampler-position.json")
    if sampler_doc.get("local_step") != local_step or not isinstance(sampler_doc.get("state"), dict) or \
            not isinstance(sampler_doc.get("summary"), dict) or \
            digest(sampler_doc["state"]) != rs.get("sampler_state_digest") or \
            sampler_doc["summary"] != rs.get("sampler_summary"):
        raise SnapshotCorruptionError("sampler summary digest mismatch across files")
    comp_sampler = components.get("sampler") or {}
    if comp_sampler.get("consumed_samples") != sampler_doc["summary"].get("samples_consumed") or \
            comp_sampler.get("cursor_per_direction") != sampler_doc["summary"].get("draws_per_direction"):
        raise SnapshotCorruptionError("sampler manifest component disagrees with sampler payload")

    tensors = load_file(str(ck / "adapter" / "adapter_model.safetensors"), device="cpu")
    if not tensors or any(not bool(torch.isfinite(t).all().item()) for t in tensors.values()):
        raise SnapshotCorruptionError("snapshot adapter tensors missing or non-finite")
    model_comp = components.get("model") or {}
    if model_comp.get("base_digest") != rs.get("base_digest") or \
            model_comp.get("local_step") != local_step or \
            model_comp.get("adapter_sha256") != _sha256_file(ck / "adapter" / "adapter_model.safetensors") or \
            model_comp.get("adapter_param_digest") != _state_dict_digest(tensors):
        raise SnapshotCorruptionError("snapshot model component inconsistent with adapter file")

    trainer_state = _load_canon_json_file(ck / "trainer_state.json", "trainer_state.json")
    if trainer_state.get("global_step") != local_step:
        raise SnapshotCorruptionError("trainer_state.json global_step mismatch")

    manifest_hash = hashlib.sha256((ck / "manifest.json").read_bytes()).hexdigest()
    return {
        "manifest": manifest, "manifest_digest": digest(manifest),
        "manifest_file_sha256": manifest_hash, "run_state": rs, "start_ref": sr,
        "local_step": local_step, "global_step": global_step, "supervised_tokens": sup_tokens,
        "loss_history": loss_history, "optimizer": opt_sd, "scheduler": sch_sd,
        "scaler": scaler_sd, "rng": rng, "sampler_state": sampler_doc["state"],
        "sampler_summary": sampler_doc["summary"], "tensors": tensors,
    }


# ---------------------------------------------------------------------------
# Loop execution, probe forwards and consumption readback
# ---------------------------------------------------------------------------


def _autocast_ctx(torch, device_type, dtype_name):
    if device_type == "cuda" and dtype_name == "float16":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _collate_encoded(encoded_batch, pad_id, torch, device):
    width = max(len(ids) for ids, _ in encoded_batch)
    xs, masks, ys = [], [], []
    for ids, labels in encoded_batch:
        if len(ids) != len(labels) or len(ids) > width:
            raise NativeHFContractError("ENCODED_MISMATCH", "ids/labels length mismatch")
        pad_n = width - len(ids)
        xs.append(list(ids) + [pad_id] * pad_n)
        masks.append([1] * len(ids) + [0] * pad_n)
        ys.append(list(labels) + [-100] * pad_n)
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(masks, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


def _pack_direction_parts(group_indices, row_sup_tokens, micro_bs, max_sup_tokens):
    ordered = sorted(group_indices, key=lambda i: row_sup_tokens[i])
    parts, part, tokens_in_part = [], [], 0
    for i in ordered:
        n = row_sup_tokens[i]
        if part and (len(part) >= micro_bs or tokens_in_part + n > max_sup_tokens):
            parts.append(part)
            part, tokens_in_part = [], 0
        part.append(i)
        tokens_in_part += n
    if part:
        parts.append(part)
    return parts


def _eval_logits(torch, model, probe_prompts, device_type, dtype_actual, device):
    was_training = model.training
    model.eval()
    out = []
    try:
        with torch.inference_mode():
            for ids in probe_prompts:
                t_ids = torch.tensor([ids], dtype=torch.long, device=device)
                t_mask = torch.ones_like(t_ids)
                with _autocast_ctx(torch, device_type, dtype_actual):
                    logits = model(input_ids=t_ids, attention_mask=t_mask, use_cache=False).logits
                if not bool(torch.isfinite(logits).all().item()):
                    raise _NonFiniteSignal("probe_logits", ["probe_forward"])
                out.append(logits.detach().float().cpu())
    finally:
        if was_training:
            model.train()
    return out


def _max_abs_diff(lists_a, lists_b):
    if len(lists_a) != len(lists_b) or not lists_a:
        raise NativeHFContractError("PROBE_MISMATCH", "probe count mismatch")
    worst = 0.0
    for a, b in zip(lists_a, lists_b):
        if a.shape != b.shape:
            raise NativeHFContractError("PROBE_SHAPE_MISMATCH", "probe logits shape mismatch")
        worst = max(worst, float((a - b).abs().max().item()))
    return worst


def _run_training_loop(*, torch, model, optimizer, scheduler, scaler, sampler, params,
                       encoded, fit_rows, device_type, dtype_actual, start_local_step,
                       target_local_step, tokens_prior, loss_history, saved_checkpoints,
                       fault_hook, check, should_stop_cb, save_checkpoint_cb,
                       should_snapshot_cb, on_step_complete=None, on_boundary_broken=None):
    """Execute bounded updates with per-sentence norm, direction weights, clip and cosine.

    Each iteration snapshots the sampler/RNG boundary before drawing its batch. In
    ``pre_update`` (before scaler.step), exceptions roll back sampler, RNG and gradients
    to the completed-step boundary. In ``updating`` (commit window from scaler.step to
    scheduler step), weights cannot be rolled back here: boundary failure is reported
    via ``on_boundary_broken`` and callers must mark the state non-resumable.
    """
    from .native import NativeAttemptError, EXIT_NONFINITE, EXIT_TRAINING

    lr_weights = dict(params["loss_weights"])
    micro_bs = int(params["micro_batch_size"])
    max_sup_tok = int(params["max_supervised_tokens_per_microbatch"])
    pdir = int(params["per_direction_per_step"])
    max_grad_norm = float(params["max_grad_norm"])
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise NativeHFContractError("NO_TRAINABLE_PARAMETERS", "no trainable LoRA parameters")

    row_sup_tokens = [sum(1 for x in labels[1:] if x != -100) for _, labels in encoded]
    pad_id = 0
    loss_hist = loss_history  # mutate caller's list in place so pause/error paths see exact rows
    seg_tokens = 0

    model.train()
    for local_step_idx in range(start_local_step, target_local_step):
        boundary_sampler = sampler.state_dict()
        boundary_py_rng = random.getstate()
        boundary_cpu_rng = torch.get_rng_state()
        boundary_cuda_rng = (torch.cuda.get_rng_state_all()
                             if (device_type == "cuda" and torch.cuda.is_available()) else None)
        phase = "pre_update"
        try:
            if check is not None:
                check()
            if should_stop_cb is not None and should_stop_cb(local_step_idx):
                raise _ControlledStop("lease_should_stop")

            batch_indices = sampler.next_batch()
            groups = {d: [i for i in batch_indices if fit_rows[i]["direction"] == d]
                      for d in DIRECTION_ORDER}
            for d in DIRECTION_ORDER:
                if len(groups[d]) != pdir:
                    raise NativeHFContractError("SAMPLER_DIRECTION_IMBALANCE",
                                                f"direction {d} batch count != per_direction_per_step")

            optimizer.zero_grad(set_to_none=True)
            expected_lr = lr_at(local_step_idx, params["max_steps"], params["warmup_steps"],
                                params["learning_rate"], params["end_lr"], params["lr_scheduler_type"])
            current_lr = float(optimizer.param_groups[0]["lr"])
            if not math.isclose(current_lr, expected_lr, rel_tol=1e-9, abs_tol=1e-15):
                raise NativeHFContractError("SCHEDULER_LR_MISMATCH",
                                            f"optimizer lr {current_lr} != schedule {expected_lr} at step {local_step_idx}")

            if fault_hook is not None:
                fault_hook("before_microbatches", {
                    "local_step": local_step_idx, "next_step": local_step_idx + 1,
                    "batch": list(batch_indices)})

            loss_sum = 0.0
            step_tokens = 0
            for d in DIRECTION_ORDER:
                group = groups[d]
                parts = _pack_direction_parts(group, row_sup_tokens, micro_bs, max_sup_tok)
                for part in parts:
                    batch_rows = [encoded[i] for i in part]
                    x_ids, x_mask, y_labels = _collate_encoded(batch_rows, pad_id, torch, device_type)
                    part_sup = int(y_labels[:, 1:].ne(-100).sum().item())
                    expected_sup = sum(row_sup_tokens[i] for i in part)
                    if part_sup != expected_sup or part_sup <= 0:
                        raise NativeHFContractError("SUPERVISED_TOKEN_MISMATCH",
                                                    "supervised next-token count mismatch in microbatch")
                    with _autocast_ctx(torch, device_type, dtype_actual):
                        logits = model(input_ids=x_ids, attention_mask=x_mask, use_cache=False).logits
                        per_sentence = sentence_loss(logits, y_labels)
                        loss = per_sentence * (lr_weights[d] * len(part) / float(len(group)))
                    if not bool(torch.isfinite(loss.detach()).item()):
                        raise _NonFiniteSignal("LOSS", ["loss"], step=local_step_idx + 1)
                    loss_sum += float(loss.detach().item())
                    step_tokens += part_sup
                    scaler.scale(loss).backward()
                    del logits, loss, per_sentence, x_ids, x_mask, y_labels

            scaler.unscale_(optimizer)
            if fault_hook is not None:
                fault_hook("before_grad_check", {"local_step": local_step_idx, "next_step": local_step_idx + 1})

            missing_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
            if missing_grad:
                raise NativeAttemptError("MISSING_PROJECTION_GRADIENT", "TRAINING",
                                         "trainable LoRA parameters without gradient: " + ",".join(missing_grad[:5]),
                                         exit_code=EXIT_TRAINING)
            bad_grads = [n for n, p in model.named_parameters()
                         if p.requires_grad and p.grad is not None and not bool(torch.isfinite(p.grad).all().item())]
            if bad_grads:
                raise _NonFiniteSignal("GRADIENTS", bad_grads, step=local_step_idx + 1)

            norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            norm_f = float(norm.detach().item() if torch.is_tensor(norm) else norm)
            if not math.isfinite(norm_f):
                raise _NonFiniteSignal("GRADIENTS", ["<global_grad_norm>"], norm=norm_f, step=local_step_idx + 1)
            if norm_f <= 0.0:
                raise NativeAttemptError("ZERO_GRADIENT", "TRAINING",
                                         f"zero gradient norm at step {local_step_idx + 1}", exit_code=EXIT_TRAINING)

            # Commit window: once scaler.step runs, weights/optimizer moments may have
            # advanced and cannot be transactionally rolled back by sampler/RNG restore alone.
            phase = "updating"
            scaler.step(optimizer)
            if fault_hook is not None:
                fault_hook("after_scaler_step", {"local_step": local_step_idx,
                                                "next_step": local_step_idx + 1})
            scaler.update()
            scheduler.step()

            local_step = local_step_idx + 1
            seg_tokens += step_tokens
            row = {"step": local_step, "loss": float(loss_sum), "supervised_tokens": int(step_tokens),
                   "gradient_norm": norm_f, "lr": float(current_lr)}
            loss_hist.append(row)
            if on_step_complete is not None:
                on_step_complete(local_step, row, seg_tokens)
            phase = "committed"
            if fault_hook is not None:
                fault_hook("after_optimizer_step", {"step": local_step, "loss": float(loss_sum)})

            if should_snapshot_cb is not None and should_snapshot_cb(local_step):
                ck = save_checkpoint_cb(local_step, loss_hist, tokens_prior + seg_tokens)
                saved_checkpoints.append(ck)

            if check is not None:
                check()
        except BaseException:
            if phase == "pre_update":
                # Forward/backward/clip never mutate weights or AdamW moments: rollback is exact.
                sampler.load_state_dict(boundary_sampler)
                random.setstate(boundary_py_rng)
                torch.set_rng_state(boundary_cpu_rng)
                if boundary_cuda_rng is not None:
                    torch.cuda.set_rng_state_all(boundary_cuda_rng)
                optimizer.zero_grad(set_to_none=True)
            elif phase == "updating":
                # Fail closed: never roll back sampler/cursor as if weights rolled back.
                if on_boundary_broken is not None:
                    on_boundary_broken("UPDATE_WINDOW_UNCOMMITTED_WEIGHTS_MAY_HAVE_ADVANCED")
            raise

    final_step = target_local_step
    return {
        "local_step": final_step,
        "segment_updates": final_step - start_local_step,
        "segment_tokens": seg_tokens,
        "cumulative_tokens": int(tokens_prior) + seg_tokens,
        "loss_history": loss_hist,
        "last_lr": (loss_hist[-1]["lr"] if (loss_hist and target_local_step > start_local_step)
                    else lr_at(start_local_step, params["max_steps"], params["warmup_steps"],
                               params["learning_rate"], params["end_lr"], params["lr_scheduler_type"])),
    }

def _set_nested(root, dotted, value):
    parts = dotted.split(".")
    cur = root
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _verify_runtime_consumption(eff, *, model, optimizer, scheduler, sampler, params,
                                max_length_used, clip_used, loss_weights_used, dtype_actual,
                                actual_lq, cpu_fixture):
    from ...workflow.extension_sdk import (
        ConsumptionVerificationError,
        verify_backend_consumption,
    )
    import torch
    active_cfg = model.peft_config[model.active_adapter]
    target_set = sorted(active_cfg.target_modules)
    initial_lr = float(optimizer.param_groups[0].get("initial_lr", params["learning_rate"]))
    readback_all = {
        "rank": int(active_cfg.r),
        "alpha": int(active_cfg.lora_alpha),
        "learning_rate": initial_lr,
        "seed": int(torch.initial_seed()),
        "max_steps": int(getattr(scheduler, "total_steps")),
        "gradient_accumulation_steps": int(sampler.per_direction_per_step * 2),
        "max_length": int(max_length_used),
        "targets": params["targets"],
        "target_modules": target_set,
        "dtype": dtype_actual,
        "load_quantization": actual_lq,
        "max_grad_norm": float(clip_used),
        "dropout": float(active_cfg.lora_dropout),
        "weight_decay": float(optimizer.param_groups[0]["weight_decay"]),
        "warmup_steps": int(scheduler.warmup_steps),
        "lr_scheduler_type": scheduler.schedule_name,
        "end_lr": float(scheduler.end_lr),
        "loss_weights": dict(loss_weights_used),
        "loss_weighting": params["loss_weighting"],
        "per_direction_per_step": int(sampler.per_direction_per_step),
        "micro_batch_size": int(params["micro_batch_size"]),
        "max_supervised_tokens_per_microbatch": int(params["max_supervised_tokens_per_microbatch"]),
    }
    unknown = sorted(set(eff.parameters) - set(readback_all))
    if unknown:
        raise NativeHFContractError("UNKNOWN_BACKEND_PARAMETER", "unmapped parameter: " + ",".join(unknown))
    actual_map = {k: readback_all[k] for k in eff.parameters}
    if "targets" in actual_map and actual_map["targets"] in TARGET_GROUPS:
        if sorted(TARGET_GROUPS[actual_map["targets"]]) != target_set:
            raise NativeHFContractError("TARGETS_CONSUMPTION_MISMATCH",
                                        "targets group does not match constructed LoRA target_modules")

    native_cfg = {"profile": params["profile"]}
    for name in eff.parameters:
        for path in eff.trace[name].get("target_values") or {}:
            _set_nested(native_cfg, path, actual_map[name])

    try:
        rcpt = verify_backend_consumption(
            eff, native_config=native_cfg,
            witness={"consumed_parameters": actual_map, "config_digest": eff.identity,
                     "adapter_version": ADAPTER_VERSION},
            strict=True)
        return {"consumption_verified": True, "receipt": rcpt.to_dict()}
    except ConsumptionVerificationError as exc:
        if not cpu_fixture:
            raise
        report = getattr(exc, "consumption_report", None) or {}
        unconsumed = set(report.get("unconsumed") or {})
        if not unconsumed or not unconsumed <= {"dtype", "load_quantization"}:
            raise
        return {
            "consumption_verified": False,
            "scope": "CPU_FIXTURE_VERIFIED_EXCEPT_PLANNED_PRECISION",
            "verified_parameters": report.get("consumed_parameters") or {},
            "unconsumed_due_to_fixture_precision_override": sorted(unconsumed),
            "fixture_precision_override": {
                "planned_dtype": params["dtype"], "actual_dtype": dtype_actual,
                "planned_load_quantization": params["load_quantization"],
                "actual_load_quantization": actual_lq,
            },
            "report": report,
        }


# ---------------------------------------------------------------------------
# Preflight: all deterministic refusals happen BEFORE root creation or GPU load
# ---------------------------------------------------------------------------


def _approved_future_path(service, path, label):
    p = Path(os.path.abspath(str(Path(path).expanduser())))
    if p.exists():
        return service.asset(str(p))
    roots = getattr(service, "approved_roots", ()) or ()
    if not roots or not any(p.is_relative_to(Path(r).resolve()) for r in roots):
        raise NativeHFContractError("PATH_OUTSIDE_APPROVED_ROOTS",
                                    f"{label} is outside ApplicationService approved_roots")
    if p.is_symlink():
        raise NativeHFContractError("PATH_SYMLINK_REFUSED", f"{label} symlink unsupported")
    return p


def _load_admitted_fit_rows(service, fit_credentials, project_id):
    """Load FIT rows only through typed-registry training admission (like #97 rows_for)."""
    require(service is not None, "service required for admitted FIT credentials")
    from ...data.typed_registry import (
        ENV_ADMISSION_KEY_FILE,
        ENV_ADMISSION_KEY_HEX,
        load_startup_training_admission_from_env,
    )
    reg = service._dataset_registry(project_id)
    env = os.environ
    if env.get(ENV_ADMISSION_KEY_HEX) or env.get(ENV_ADMISSION_KEY_FILE):
        load_startup_training_admission_from_env(reg)
    rows, vids, asset_digests = [], [], []
    for item in fit_credentials:
        if not isinstance(item, dict) or "vid" not in item or \
                not set(item) <= {"vid", "credential", "mapping", "projection"}:
            raise NativeHFContractError("FIT_CREDENTIAL_INVALID",
                                        "FIT credential items require vid and optional credential/mapping/projection")
        asset = reg.load_typed_for_training(
            project_id, item["vid"], credential=item.get("credential"),
            mapping=item.get("mapping"), projection=item.get("projection"))
        if getattr(asset, "kind", None) != "translation" or getattr(asset, "role", None) != "FIT":
            raise NativeHFContractError("FIT_ROLE_MISMATCH", "admitted training asset must be FIT translation")
        rows.extend(list(asset.rows))
        vids.append(item["vid"])
        md = getattr(getattr(asset, "manifest", None), "manifest_digest", None)
        if isinstance(md, str) and _is_hex64(md):
            asset_digests.append(md)
    return list(rows), {
        "source": "TYPED_REGISTRY_FIT_ADMISSION", "verified_admission": True,
        "vids": vids, "typed_manifest_digests": asset_digests, "row_count": len(rows),
    }


def _validate_fit_rows(rows, *, fixture):
    if not isinstance(rows, (list, tuple)) or not rows:
        raise NativeHFContractError("FIT_ROWS_REQUIRED", "non-empty FIT rows required")
    clean = []
    for r in rows:
        if not isinstance(r, dict):
            raise NativeHFContractError("FIT_ROW_INVALID", "each FIT row must be a dict")
        if r.get("role") not in (None, "FIT"):
            raise NativeHFContractError("FIT_ROLE_MISMATCH",
                                        f"training rows must be FIT role, got {r.get('role')!r} (holdout/eval refused)")
        if r.get("split") is not None and str(r.get("split")).lower() != "fit":
            raise NativeHFContractError("FIT_ROLE_MISMATCH", "row split must be fit")
        if r.get("direction") not in DIRECTIONS:
            raise NativeHFContractError("INVALID_DIRECTION", "row direction must be zh-my or my-zh")
        if not isinstance(r.get("source"), str) or not r["source"].strip() or \
                not isinstance(r.get("target"), str) or not r["target"].strip():
            raise NativeHFContractError("FIT_ROW_INVALID", "row source/target must be non-empty strings")
        clean.append(dict(r))
    dirs = {r["direction"] for r in clean}
    if dirs != set(DIRECTIONS):
        raise NativeHFContractError("DIRECTION_COVERAGE_REQUIRED",
                                    "both zh-my and my-zh directions are required in FIT rows")
    return clean


def _preflight_native_hf(
    effective_config, start_ref, *, model_dir, fit_rows, fit_credentials,
    adapter_dir, start_checkpoint, resume_from, output_dir, run_id, namespace,
    approve_gpu, allow_cpu_fixture, zero_update, adapter_mode, expected_base_digest,
    project_id, service, store, base_model_obj, base_loader, tokenizer, tokenizer_loader,
    snapshot_steps, snapshot_every, stop_after_steps, max_repeats_per_row, stratum_key,
    queue_idle_probe=None, queue_idle_receipt=None, queue_probe_max_age_seconds=60.0,
    queue_id=None,
):
    from ...contracts.studio import EffectiveConfig, StartRef

    eff = EffectiveConfig.from_dict(effective_config)
    params = resolve_hymt_params(eff)
    pid = eff.project_id
    if project_id is not None:
        require(isinstance(project_id, str) and project_id, "project_id must be non-empty string")
        if pid is not None and pid != project_id:
            raise NativeHFContractError("PROJECT_MISMATCH", "project_id disagrees with EffectiveConfig")
        pid = pid or project_id

    sr = None
    if start_ref is not None:
        if isinstance(start_ref, str):
            require(pid is not None, "string StartRef requires project_id")
            sr = StartRef.parse(start_ref, project_id=pid)
        else:
            sr = StartRef.from_dict(start_ref, project_id=pid)
        if pid is not None and sr.project_id != pid:
            raise NativeHFContractError("CROSS_PROJECT_REFERENCE", "StartRef belongs to another project")
        if pid is None:
            pid = sr.project_id
    if sr is not None and sr.model_ref is not None and sr.model_ref["project_id"] != sr.project_id:
        raise NativeHFContractError("CROSS_PROJECT_REFERENCE", "StartRef model_ref cross-project")

    if type(zero_update) is not bool:
        raise NativeHFContractError("INVALID_PARAMETER", "zero_update must be bool")
    source_start = adapter_dir or start_checkpoint
    if resume_from is not None:
        if zero_update:
            raise NativeHFContractError("AMBIGUOUS_START_MODE", "zero_update cannot combine with resume_from")
        if source_start is not None:
            raise NativeHFContractError("AMBIGUOUS_START_MODE",
                                        "pass resume_from for exact state resume OR adapter_dir for J warm start, not both")
        start_mode = "resume"
    elif source_start is not None or sr is not None:
        if source_start is None:
            raise NativeHFContractError("START_SOURCE_REQUIRED",
                                        "warm start StartRef requires adapter_dir or start_checkpoint path")
        start_mode = "warm_start"
    else:
        start_mode = "base"

    adapter_decl = adapter_mode or (ADAPTER_MODE_WARM if start_mode in ("warm_start", "resume") else ADAPTER_MODE_BASE)
    require(isinstance(adapter_decl, str) and bool(adapter_decl.strip()), "adapter_mode required")
    if sr is not None and sr.adapter is not None and sr.adapter != adapter_decl:
        raise StartRefVerificationError("StartRef adapter mode pin differs from runtime adapter_mode",
                                        code="WRONG_START_J")

    cpu_fixture = bool(allow_cpu_fixture)
    if eff.device.get("device_type") == "cpu" and not cpu_fixture:
        raise NativeHFContractError("CPU_FIXTURE_NOT_AUTHORIZED",
                                    "CPU execution requires explicit allow_cpu_fixture=True")
    execution_device = "cpu" if cpu_fixture else "cuda"
    dtype_actual = "float32" if cpu_fixture else params["dtype"]

    if not cpu_fixture:
        if type(approve_gpu) is not bool or approve_gpu is not True:
            raise NativeHFContractError("EXPLICIT_GPU_APPROVAL_REQUIRED",
                                        "real CUDA training requires explicit approve_gpu=True")
        if pid is None or eff.project_id != pid:
            raise NativeHFContractError("PROJECT_ID_REQUIRED",
                                        "real CUDA training requires EffectiveConfig.project_id")
        if service is None:
            raise NativeHFContractError("SERVICE_REQUIRED",
                                        "real CUDA training requires ApplicationService (approved_roots/admission)")
        if model_dir is None:
            raise NativeHFContractError("BASE_MODEL_REQUIRED", "model_dir required for CUDA training")
        model_dir = str(service.asset(str(model_dir)))
        if source_start is not None:
            source_start = str(service.asset(str(source_start)))
        if resume_from is not None:
            resume_from = str(service.asset(str(resume_from)))
        _approved_future_path(service, output_dir, "output_dir")
        if fit_rows is not None:
            raise NativeHFContractError("FIT_ROWS_REQUIRE_ADMISSION",
                                        "CUDA production refuses raw fit_rows; pass fit_credentials for typed admission")
        if not isinstance(fit_credentials, list) or not fit_credentials:
            raise NativeHFContractError("FIT_CREDENTIALS_REQUIRED",
                                        "CUDA production requires typed fit_credentials admission entries")
        if base_model_obj is not None:
            raise NativeHFContractError("PREBUILT_MODEL_REFUSED_ON_CUDA",
                                        "CUDA production loads base weights from approved model_dir in worker")
        ns = namespace or "application"
    else:
        if fit_rows is None and fit_credentials is None:
            raise NativeHFContractError("FIT_ROWS_REQUIRED", "CPU fixture requires fit_rows or fit_credentials")
        ns = namespace or "engineering_fixture"
        if model_dir is not None:
            model_dir = str(Path(model_dir).expanduser().resolve(strict=True))

    if ns not in NAMESPACES:
        raise NativeHFContractError("INVALID_NAMESPACE", f"namespace must be in {sorted(NAMESPACES)}")
    if type(run_id) is not str or not (0 < len(run_id) <= 128):
        run_id = "nh-" + digest({"eff": eff.identity, "pid": os.getpid(),
                                 "out": str(Path(os.path.abspath(str(output_dir))))})[:24]
    else:
        run_id = str(run_id)

    out_abs = Path(os.path.abspath(str(Path(output_dir).expanduser())))
    if out_abs.exists() or out_abs.is_symlink():
        raise NativeHFContractError("OUTPUT_EXISTS", f"attempt output_dir must be fresh: {out_abs}")
    overlap_roots = []
    if model_dir is not None:
        overlap_roots.append(("model_dir", Path(model_dir)))
    for label, p in (("start_source", source_start), ("resume_from", resume_from)):
        if p is not None:
            overlap_roots.append((label, Path(p).resolve()))
    for label, p in overlap_roots:
        rp = p.resolve()
        if out_abs == rp or rp in out_abs.parents or out_abs in rp.parents:
            raise NativeHFContractError("OUTPUT_OVERLAPS_INPUT",
                                        f"output_dir must not overlap {label} (never modify base/J/checkpoint inputs)")

    if model_dir is None and base_model_obj is None and base_loader is None:
        raise NativeHFContractError("BASE_MODEL_REQUIRED", "model_dir or base_model_obj required")

    # Mandatory external queue idle for CUDA production (never skip when probe is None).
    # Receipt path is verified here before root creation; callable probe runs ONCE at admission.
    from ...workflow.df13_cuda import (
        queue_idle_probe_binding, validate_queue_probe_max_age, verify_queue_idle_receipt,
    )
    queue_probe_for_gate = None
    queue_precheck = {"required": False}
    q_binding = None
    if not cpu_fixture:
        if queue_id is not None and (not isinstance(queue_id, str) or not queue_id or len(queue_id) > 128):
            raise NativeHFContractError("INVALID_PARAMETER", "queue_id must be a non-empty string <=128 chars")
        try:
            queue_probe_max_age_seconds = validate_queue_probe_max_age(queue_probe_max_age_seconds)
        except ValueError as exc:
            raise NativeHFContractError("INVALID_PARAMETER", str(exc)) from exc
        if queue_idle_probe is not None and queue_idle_receipt is not None:
            raise NativeHFContractError("AMBIGUOUS_QUEUE_IDLE_EVIDENCE",
                                        "pass either queue_idle_probe or queue_idle_receipt, not both")
        q_binding = queue_idle_probe_binding(
            effective_config_digest=eff.identity, project_id=pid,
            start_ref_digest=(sr.digest if sr is not None else None),
            model_dir=model_dir, output_dir=str(out_abs))
        if queue_idle_receipt is not None:
            try:
                verify_queue_idle_receipt(
                    queue_idle_receipt, expected_binding=q_binding,
                    max_age_seconds=queue_probe_max_age_seconds, require_idle=True)
                if queue_id is not None and queue_idle_receipt.get("queue_id") != queue_id:
                    raise ValueError("QUEUE_PROBE_BINDING_MISMATCH: queue_id differs from expected")
            except ValueError as exc:
                raise NativeHFContractError("QUEUE_IDLE_RECEIPT_REJECTED", str(exc)) from exc
            queue_precheck = {
                "verified": True, "source": "parent_receipt",
                "receipt_digest": queue_idle_receipt["receipt_digest"],
                "queue_id": queue_idle_receipt.get("queue_id"),
                "idle": True, "worker_rechecked_scheduler": False, "required": True,
            }
        else:
            svc_probe = getattr(service, "queue_idle_probe", None) if service is not None else None
            if queue_idle_probe is not None:
                if not callable(queue_idle_probe):
                    raise NativeHFContractError("QUEUE_IDLE_PROBE_REQUIRED",
                                                "queue_idle_probe must be a read-only callable")
                queue_probe_for_gate = queue_idle_probe
                queue_precheck = {"required": True, "source": "explicit_callable",
                                  "runs_once_at_admission": True}
            elif callable(svc_probe):
                queue_probe_for_gate = svc_probe
                queue_precheck = {"required": True, "source": "service_injected",
                                  "runs_once_at_admission": True}
            else:
                raise NativeHFContractError(
                    "QUEUE_IDLE_PROBE_REQUIRED",
                    "CUDA production requires an explicit queue_idle_probe (or service.queue_idle_probe / verified parent receipt)")

    # Pure CPU identity and data checks (no model weights loaded, no GPU touched).
    if model_dir is not None:
        from ...workflow.df13_arms import student_ref
        try:
            mref = student_ref(model_dir)
            base_digest = mref.content_digest
            base_identity_kind = "LOCAL_MODEL_FILE_MANIFEST_DIGEST"
        except Exception:
            base_digest = None
            base_identity_kind = None
    else:
        base_digest = base_identity_kind = None

    tok = tokenizer if tokenizer is not None else (
        tokenizer_loader() if tokenizer_loader is not None else
        __import__("transformers").AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False) if model_dir is not None else None)
    if tok is None:
        raise NativeHFContractError("TOKENIZER_REQUIRED", "tokenizer or tokenizer_loader required")
    if type(getattr(tok, "eos_token_id", None)) is not int:
        raise NativeHFContractError("EOS_REQUIRED", "tokenizer eos_token_id must be an int")
    if not getattr(tok, "chat_template", None):
        raise NativeHFContractError("CHAT_TEMPLATE_REQUIRED", "tokenizer chat_template required")
    tok_digest = _tokenizer_obj_digest(tok)
    if base_digest is None:
        # In-memory base fixture: bind content digest to exact base tensor bytes once loaded below.
        base_digest_pending = True
    else:
        base_digest_pending = False

    if fit_credentials is not None:
        if service is None or pid is None:
            raise NativeHFContractError("SERVICE_REQUIRED", "fit_credentials requires service and project_id")
        fit_rows, prov = _load_admitted_fit_rows(service, fit_credentials, pid)
    else:
        prov = ({"source": "CPU_FIXTURE_INLINE_FIT", "verified_admission": False, "fixture_only": True}
                if cpu_fixture else {})
    fit_rows = _validate_fit_rows(fit_rows, fixture=cpu_fixture)
    data_digest = digest(fit_rows)

    # Pre-encode every FIT row before creating output/GPU: EOS/suffix/length errors refuse pre-start.
    encoded = [encode_translation(tok, r, params["max_length"], True) for r in fit_rows]
    probe_indices = []
    for d in DIRECTION_ORDER:
        idx = next(i for i, r in enumerate(fit_rows) if r["direction"] == d)
        probe_indices.append(idx)
    probe_prompts = [encode_translation(tok, fit_rows[i], params["max_length"], False) for i in probe_indices]

    if expected_base_digest is not None and not base_digest_pending:
        _require_hex64(expected_base_digest, "expected_base_digest")
        if expected_base_digest != base_digest:
            raise StartRefVerificationError("expected_base_digest disagrees with actual base model",
                                            code="BASE_MODEL_MISMATCH")

    adapter_info = None
    snapshot_data = None
    model_info_sr = None
    adapter_base_pins = []
    parent_step_val = 0

    if start_mode == "warm_start":
        adapter_info = inspect_start_adapter(source_start)
        if adapter_info["adapter_config"]["r"] != params["rank"] or \
                float(adapter_info["adapter_config"]["lora_alpha"]) != float(params["alpha"]) or \
                sorted(adapter_info["target_modules"]) != sorted(params["target_modules"]):
            raise NativeHFContractError(
                "ADAPTER_CONFIG_MISMATCH",
                "warm start adapter r/lora_alpha/target_modules must match EffectiveConfig LoRA parameters")
        parent_step_val = (sr.step if sr is not None and sr.step is not None else
                           (adapter_info["global_step"] if adapter_info["global_step"] is not None else 0))
        if adapter_info["global_step"] is not None and sr is not None and sr.step is not None and \
                adapter_info["global_step"] != sr.step:
            raise StartRefVerificationError("StartRef.step disagrees with start adapter global_step",
                                            code="WRONG_START_J")
        if not base_digest_pending:
            adapter_base_pins = _verify_adapter_base_for_warm(
                adapter_info, actual_base_digest=base_digest, base_dir=model_dir)
            if sr is not None and sr.base_digest is not None:
                adapter_base_pins.append("start_ref.base_digest")
            if expected_base_digest is not None:
                adapter_base_pins.append("expected_base_digest")
            if sr is not None:
                model_info_sr = verify_start_ref_pins(
                    sr, base_digest=base_digest, tokenizer_digest=tok_digest,
                    adapter_info=adapter_info, adapter_decl=adapter_decl, service=service)
            if not adapter_base_pins:
                raise StartRefVerificationError("no independent base pin verified for warm start",
                                                code="BASE_PIN_REQUIRED")

    elif start_mode == "resume":
        resume_from_path = Path(resume_from).expanduser().resolve(strict=True)
        if resume_from_path == out_abs:
            raise NativeHFContractError("OUTPUT_OVERLAPS_INPUT", "resume_from cannot equal output_dir")
        if not resume_from_path.is_dir():
            raise SnapshotCorruptionError("resume_from directory does not exist", code="SNAPSHOT_MISSING")
        sd = load_training_checkpoint(
            resume_from_path, eff_digest=eff.identity, base_digest=base_digest,
            tokenizer_digest=tok_digest, data_digest=data_digest, expected_start_ref=sr)
        if sd["local_step"] < 0 or sd["local_step"] >= params["max_steps"]:
            raise NativeHFContractError("SNAPSHOT_STEP_OUT_OF_RANGE",
                                        "snapshot local_step must be < max_steps to resume updates")
        if sd["start_ref"] is not None and sr is None:
            sr = sd["start_ref"]
        parent_step_val = sd["run_state"]["parent_step"]
        snapshot_data = sd

    snap_list = []
    if snapshot_steps is not None:
        if type(snapshot_steps) not in (list, tuple):
            raise NativeHFContractError("INVALID_SNAPSHOT_STEPS", "snapshot_steps must be a list/tuple")
        for s in snapshot_steps:
            if type(s) is not int or not (0 < s <= params["max_steps"]):
                raise NativeHFContractError("INVALID_SNAPSHOT_STEPS",
                                            "snapshot_steps entries must be int in 1..max_steps")
            if s not in snap_list:
                snap_list.append(s)
        snap_list.sort()
    if snapshot_every is not None and (type(snapshot_every) is not int or snapshot_every < 1):
        raise NativeHFContractError("INVALID_SNAPSHOT_STEPS", "snapshot_every must be positive int or None")
    if stop_after_steps is not None and (type(stop_after_steps) is not int or
                                         not (1 <= stop_after_steps <= params["max_steps"])):
        raise NativeHFContractError("INVALID_STOP_AFTER", "stop_after_steps must be int in 1..max_steps")

    sampler = DirectionalSampler(
        fit_rows, seed=params["seed"], per_direction_per_step=params["per_direction_per_step"],
        stratum_key=stratum_key, max_repeats_per_row=max_repeats_per_row, dataset_digest=data_digest)
    if snapshot_data is not None:
        try:
            sampler.load_state_dict(snapshot_data["sampler_state"])
        except SnapshotCorruptionError:
            raise
        except Exception as exc:
            raise SnapshotCorruptionError("sampler state failed validation") from exc
        if sampler.summary() != snapshot_data["sampler_summary"]:
            raise SnapshotCorruptionError("sampler summary after load disagrees with snapshot summary")
        if sampler.cursor != snapshot_data["sampler_state"]["cursor"]:
            raise SnapshotCorruptionError("sampler cursor after load mismatch")

    return {
        "eff": eff, "params": params, "project_id": pid,
        "sr": sr,
        "start_mode": start_mode, "adapter_decl": adapter_decl,
        "source_start": source_start, "resume_from": str(Path(resume_from).expanduser().resolve()) if resume_from else None,
        "model_dir": model_dir, "output_dir": str(out_abs), "run_id": run_id, "namespace": ns,
        "cpu_fixture": cpu_fixture, "execution_device": execution_device, "dtype_actual": dtype_actual,
        "approve_gpu": bool(approve_gpu), "zero_update": zero_update, "fit_rows": fit_rows,
        "fit_provenance": prov,
        "data_digest": data_digest, "base_digest": base_digest, "base_digest_pending": base_digest_pending,
        "base_identity_kind": base_identity_kind or "BASE_MODEL_STATE_DICT_DIGEST",
        "tok": tok, "tok_digest": tok_digest, "encoded": encoded,
        "probe_indices": probe_indices, "probe_prompts": probe_prompts,
        "adapter_info": adapter_info, "adapter_base_pins": adapter_base_pins,
        "start_ref_verification": model_info_sr,
        "snapshot_data": snapshot_data,
        "parent_step": int(parent_step_val),
        "sampler": sampler, "snap_set": snap_list, "snapshot_every": snapshot_every,
        "stop_after_steps": stop_after_steps, "max_repeats_per_row": max_repeats_per_row,
        "expected_base_digest": expected_base_digest,
        "queue_idle_probe": queue_probe_for_gate, "queue_idle_receipt": queue_idle_receipt,
        "queue_probe_max_age_seconds": float(queue_probe_max_age_seconds), "queue_id": queue_id,
        "queue_idle_binding": q_binding, "queue_idle_precheck": queue_precheck,
    }


# ---------------------------------------------------------------------------
# Terminal receipt builder and verifier
# ---------------------------------------------------------------------------


def _lease_summary(lease_handle):
    if lease_handle is None:
        return {"present": False}
    grant = getattr(lease_handle, "grant", None)
    if grant is None:
        return {"present": True, "kind": type(lease_handle).__name__}
    out = {"present": True, "kind": "DeviceLeaseGrant"}
    for k in ("job_id", "device_uuid", "lease_generation", "lease_id", "generation",
              "resource_kind", "owner", "state"):
        v = getattr(grant, k, None)
        if isinstance(v, (str, int)) and (type(v) is int or len(v) <= 128):
            out[k] = v
    return out


def _build_terminal_body(pre, *, status, exit_code, local_step, segment_updates, segment_tokens,
                         cumulative_tokens, global_step, receipt_obj, adapter_obj, ck_info,
                         last_ck_info, checkpoints_list, peak_bytes, wall_seconds,
                         failure_block, partial_info, admission_summary, lease_handle,
                         resume_blocked=False, checkpoint_consistent=True):
    params = pre["params"]
    sr = pre["sr"]
    return {
        "scope": TERMINAL_SCOPE, "schema": "xmodel.r6.native-hf-terminal.v1", "receipt_version": 1,
        "kind": "NATIVE_HF_LORA_QLORA_J_START",
        "run_id": pre["run_id"], "plan_id": pre["eff"].identity,
        "plan_digest": pre["eff"].identity, "effective_config_digest": pre["eff"].identity,
        "config_digest": pre["eff"].identity,
        "status": status, "exit_code": int(exit_code),
        "step": int(local_step), "local_step": int(local_step),
        "updates": int(segment_updates), "completed_local_steps": int(local_step),
        "planned_updates": int(0 if pre["zero_update"] else params["max_steps"]),
        "supervised_tokens": int(cumulative_tokens), "segment_supervised_tokens": int(segment_tokens),
        "token_measure": TOKEN_MEASURE,
        "global_step": int(global_step),
        "base_digest": pre["base_digest"], "tokenizer_digest": pre["tok_digest"],
        "data_digest": pre["data_digest"], "fit_provenance": pre["fit_provenance"],
        "start_ref_digest": sr.digest if sr is not None else None, "start_mode": pre["start_mode"],
        "adapter_digest": adapter_obj.artifact_digest if adapter_obj is not None else None,
        "artifact_digest": adapter_obj.artifact_digest if adapter_obj is not None else None,
        "adapter_record_digest": adapter_obj.digest if adapter_obj is not None else None,
        "export": adapter_obj.path if adapter_obj is not None else None,
        "receipt": receipt_obj.to_dict() if receipt_obj is not None else None,
        "receipt_digest": receipt_obj.digest if receipt_obj is not None else None,
        "adapter": adapter_obj.to_dict() if adapter_obj is not None else None,
        "training_receipt": receipt_obj.training_receipt if receipt_obj is not None else None,
        "checkpoint": ck_info, "last_checkpoint": last_ck_info,
        "checkpoints": list(checkpoints_list),
        "resume_blocked": bool(resume_blocked), "checkpoint_consistent": bool(checkpoint_consistent),
        "evidence_scope": "CPU_FIXTURE" if pre["cpu_fixture"] else "CUDA_DEVICE_RUN",
        "device_type": pre["execution_device"], "dtype": pre["dtype_actual"],
        "planned_dtype": params["dtype"],
        "route": pre["eff"].route, "gpu_route": "CPU_FIXTURE" if pre["cpu_fixture"] else "CUDA",
        "peak_allocated_bytes": peak_bytes, "wall_seconds": round(float(wall_seconds), 6),
        "recovery_policy": RECOVERY_POLICY,
        "negative_result_retained": status != "COMPLETE",
        "partial_artifacts": partial_info, "failure": failure_block,
        "admission": admission_summary,
        "lease": _lease_summary(lease_handle),
        "independent_eval_read": False, "holdout_read": False,
        "training_authorized": False, "runnable": False, "candidate_only": True,
    }


def _publish_terminal(root, body):
    from .native import publish_native_terminal
    body = _canon_copy(body, "native terminal body")
    payload = {**body, "payload_digest": digest(body)}
    return publish_native_terminal(root, payload, filename=TERMINAL_FILENAME)


def load_and_verify_native_hf_terminal(directory, *, expected_config_digest=None,
                                       expected_plan_id=None, require_complete=None,
                                       verify_artifacts=True):
    """Strictly verify native-terminal.json, self-digest, failure hash and adapter/receipt."""
    directory = Path(directory)
    if directory.is_file() and directory.name == TERMINAL_FILENAME:
        directory = directory.parent
    raw = (directory / TERMINAL_FILENAME).read_bytes()
    obj = _read_canon_json_bytes(raw, TERMINAL_FILENAME)
    if not isinstance(obj, dict) or obj.get("scope") != TERMINAL_SCOPE:
        raise NativeHFContractError("TERMINAL_INVALID", "native-terminal scope mismatch")
    body = {k: v for k, v in obj.items() if k != "payload_digest"}
    if not _is_hex64(obj.get("payload_digest")) or digest(body) != obj["payload_digest"]:
        raise NativeHFContractError("TERMINAL_INVALID", "native-terminal payload_digest mismatch")
    if expected_config_digest is not None and obj.get("effective_config_digest") != expected_config_digest:
        raise NativeHFContractError("TERMINAL_MISMATCH", "terminal effective_config_digest mismatch")
    if expected_plan_id is not None and obj.get("plan_id") != expected_plan_id:
        raise NativeHFContractError("TERMINAL_MISMATCH", "terminal plan_id mismatch")
    status = obj.get("status")
    if status not in ("COMPLETE", "PAUSED", "FAILED", "INTERRUPTED"):
        raise NativeHFContractError("TERMINAL_INVALID", "invalid terminal status")
    is_complete = status == "COMPLETE"
    if is_complete != (obj.get("exit_code") == 0):
        raise NativeHFContractError("TERMINAL_INVALID", "status and exit_code disagree")
    if require_complete is True and not is_complete:
        raise NativeHFContractError("TERMINAL_NOT_COMPLETE", f"terminal status is {status}, not COMPLETE")
    if require_complete is False and is_complete:
        raise NativeHFContractError("TERMINAL_NOT_COMPLETE", "terminal is COMPLETE")

    if is_complete:
        receipt_obj = TrainReceipt.from_dict(obj["receipt"])
        adapter_obj = Adapter.from_dict(obj["adapter"])
        if obj.get("receipt_digest") != receipt_obj.digest or \
                obj.get("artifact_digest") != receipt_obj.artifact_digest or \
                adapter_obj.artifact_digest != receipt_obj.artifact_digest or \
                adapter_obj.base_digest != receipt_obj.base_digest or \
                receipt_obj.effective_config_digest != obj.get("effective_config_digest"):
            raise NativeHFContractError("TERMINAL_MISMATCH", "receipt/adapter/terminal cross-binding mismatch")
        if verify_artifacts:
            local_ad = directory / "adapter"
            adapter_obj.verify(path=local_ad if local_ad.is_dir() else adapter_obj.path)
    else:
        fb_path = directory / FAILURE_FILENAME
        if status == "FAILED" or obj.get("failure") is not None:
            if not fb_path.is_file() or fb_path.is_symlink() or not isinstance(obj.get("failure"), dict):
                raise NativeHFContractError("TERMINAL_INVALID", "failure.json missing or unbound")
            art = obj["failure"].get("artifact") or {}
            raw_f = fb_path.read_bytes()
            if art.get("sha256") != hashlib.sha256(raw_f).hexdigest() or \
                    art.get("bytes") != len(raw_f) or art.get("path") != FAILURE_FILENAME:
                raise NativeHFContractError("TERMINAL_INVALID", "failure.json sha256/bytes mismatch")
            fb = loads(raw_f.decode("utf-8"))
            for k, v in fb.items():
                if obj["failure"].get(k) != v:
                    raise NativeHFContractError("TERMINAL_INVALID", "failure.json body differs from terminal failure")
        if obj.get("receipt") is not None or obj.get("adapter_digest") is not None:
            raise NativeHFContractError("TERMINAL_INVALID", "non-COMPLETE terminal cannot claim final receipt/adapter")
    return obj


def make_native_hf_terminal_verifier(directory, *, expected_config_digest=None,
                                     expected_plan_id=None, require_complete=None):
    """Server callback for 07B lease / 06A receipt verification -> bool."""
    def verify(_candidate=None):
        try:
            load_and_verify_native_hf_terminal(
                directory, expected_config_digest=expected_config_digest,
                expected_plan_id=expected_plan_id, require_complete=require_complete)
            return True
        except Exception:
            return False
    return verify


# ---------------------------------------------------------------------------
# Core attempt body and execute_native_hf_attempt / train_native_hf entrypoints
# ---------------------------------------------------------------------------


def _restore_rng_states(torch, rng, device):
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch_cpu"].detach().cpu())
    if device == "cuda":
        if not torch.cuda.is_available() or "torch_cuda" not in rng:
            raise SnapshotCorruptionError("snapshot CUDA RNG state missing or CUDA unavailable")
        if len(rng["torch_cuda"]) != torch.cuda.device_count():
            raise SnapshotCorruptionError("snapshot CUDA RNG device count differs")
        torch.cuda.set_rng_state_all(rng["torch_cuda"])
    if "numpy" in rng:
        try:
            import numpy as np
            spec = rng["numpy"]
            np.random.set_state((str(spec[0]), np.array(spec[1], dtype=np.uint32),
                                 int(spec[2]), int(spec[3]), float(spec[4])))
        except Exception as exc:
            raise SnapshotCorruptionError("numpy RNG state restore failed") from exc


def _package_versions(profile, *, include_nf4=False):
    import importlib.metadata as md
    names = ["torch", "peft", "transformers", "accelerate"]
    if include_nf4:
        names.append("bitsandbytes")
    out = {}
    for n in names:
        try:
            out[n] = md.version(n)
        except Exception:
            out[n] = None
    return out


def _nonfinite_file(root, sig):
    from .native import write_exclusive_json
    norm = sig.norm
    norm_str = ("NaN" if isinstance(norm, float) and math.isnan(norm) else
                "Infinity" if isinstance(norm, float) and norm == float("inf") else
                "-Infinity" if isinstance(norm, float) and norm == float("-inf") else norm)
    payload = {
        "scope": "R6_06C_NONFINITE_TRAINING_STATE", "kind": sig.kind,
        "step": sig.step, "parameter_count": len(sig.names),
        "parameters": list(sig.names)[:50], "gradient_norm": norm_str,
        "negative_result_retained": True, "rejected": True,
    }
    try:
        write_exclusive_json(Path(root) / "nonfinite-state.json", payload)
    except ValueError:
        pass


class NativeHFRunRejected(ValueError):
    """Raised by ``train_native_hf`` when an attempt did not complete cleanly.

    Carries stable ``code``/``category``/``exit_code`` plus links to retained failure
    artifacts, terminal receipt and partial checkpoint.
    """

    def __init__(self, code, category, message, *, exit_code, status, root,
                 terminal=None, failure=None, checkpoint=None):
        self.code = str(code)
        self.category = str(category)
        self.exit_code = int(exit_code)
        self.status = str(status)
        self.root = str(root)
        self.terminal = terminal
        self.failure = failure
        self.checkpoint = checkpoint
        self.partial_checkpoint = checkpoint
        self.partial = dict(failure.get("partial_artifacts", {}) if isinstance(failure, dict) else {})
        super().__init__(f"{self.code} ({self.status}, exit={self.exit_code}): {message}")


def _mark_boundary_broken(attempt_state, reason):
    attempt_state["checkpoint_consistent"] = False
    attempt_state["boundary_broken_reason"] = str(reason)


def _execute_body_in_lease(pre, root, lease_handle, progress, admission_summary, opts,
                           lease_cursor_ref, attempt_state):
    """Runs inside lease context (or nullcontext for CPU fixture). Returns result dict."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import set_seed
    from .native import write_exclusive_json, EXIT_PARTIAL
    from . import trainable_layout_digest as _layout_digest

    params = pre["params"]
    eff = pre["eff"]
    device = pre["execution_device"]
    dtype_actual = pre["dtype_actual"]
    cpu_fixture = pre["cpu_fixture"]
    max_steps = int(params["max_steps"])
    fit_rows = pre["fit_rows"]
    encoded = pre["encoded"]
    probe_prompts = pre["probe_prompts"]
    tok_digest = pre["tok_digest"]
    data_digest = pre["data_digest"]

    write_exclusive_json(root / "attempt-effective.json", {
        "schema": "xmodel.r6.native-hf-attempt-effective.v1",
        "run_id": pre["run_id"], "effective_config": eff.to_dict(),
        "effective_config_digest": eff.identity,
        "start_ref": pre["sr"].to_dict() if pre["sr"] is not None else None,
        "start_mode": pre["start_mode"], "adapter_mode": pre["adapter_decl"],
        "resume_from": pre["resume_from"], "zero_update": pre["zero_update"],
        "training_authorized": False,
    })

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = float(opts.get("attempt_started") or time.monotonic())

    # 1. Fresh base weights from approved directory / factory inside worker.
    progress["stage"] = "load_base"
    if pre.get("base_model_obj") is not None:
        raw_base = pre["base_model_obj"]
    elif opts.get("base_loader") is not None:
        raw_base = opts["base_loader"]()
    else:
        raw_base = load_native_hf_base(
            pre["model_dir"], dtype=dtype_actual,
            load_quantization="none" if cpu_fixture else params["load_quantization"],
            profile=params["profile"], device=device, check_profile_size=not cpu_fixture)
    if raw_base is None:
        raise NativeHFContractError("BASE_MODEL_REQUIRED", "base_loader returned None")
    if any(p.device.type != device for p in raw_base.parameters()):
        raw_base = raw_base.to(device)
    if device == "cuda":
        require(all(p.device.type == "cuda" for p in raw_base.parameters()), "CUDA base required (no offload)")
    if cpu_fixture:
        require(all(p.dtype == torch.float32 for p in raw_base.parameters() if p.is_floating_point()),
                "CPU fixture base parameters must be float32")

    base_digest = pre["base_digest"]
    if pre["base_digest_pending"]:
        base_digest = _state_dict_digest({k: v for k, v in raw_base.state_dict().items()})
        pre["base_digest"] = base_digest
    if pre.get("expected_base_digest") is not None and base_digest != pre["expected_base_digest"]:
        raise StartRefVerificationError("expected_base_digest disagrees with loaded base weights",
                                        code="BASE_MODEL_MISMATCH")
    if pre["start_mode"] == "warm_start" and pre["base_digest_pending"]:
        adapter_base_pins = _verify_adapter_base_for_warm(
            pre["adapter_info"], actual_base_digest=base_digest, base_dir=pre["model_dir"])
        if pre["sr"] is not None and pre["sr"].base_digest is not None:
            adapter_base_pins.append("start_ref.base_digest")
        if pre["expected_base_digest"] is not None:
            adapter_base_pins.append("expected_base_digest")
        if pre["sr"] is not None:
            pre["start_ref_verification"] = verify_start_ref_pins(
                pre["sr"], base_digest=base_digest, tokenizer_digest=tok_digest,
                adapter_info=pre["adapter_info"], adapter_decl=pre["adapter_decl"], service=opts.get("service"))
        if not adapter_base_pins:
            raise StartRefVerificationError("no independent base pin verified for warm start",
                                            code="BASE_PIN_REQUIRED")

    if pre["start_mode"] == "resume":
        if base_digest != pre["snapshot_data"]["run_state"]["base_digest"]:
            raise SnapshotCorruptionError("restored base weights disagree with snapshot base_digest",
                                          code="WRONG_BASE")

    raw_base_ref = raw_base
    raw_base.config.use_cache = False
    if params["load_quantization"] == "nf4" and not cpu_fixture:
        from peft import prepare_model_for_kbit_training
        raw_base = prepare_model_for_kbit_training(raw_base, use_gradient_checkpointing=False)
        raw_base_ref = raw_base

    gc_enabled = (not cpu_fixture) if opts.get("gradient_checkpointing") is None else bool(opts["gradient_checkpointing"])
    if gc_enabled:
        raw_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        raw_base.config.use_cache = False

    set_seed(params["seed"])
    lcfg = LoraConfig(task_type="CAUSAL_LM", r=params["rank"], lora_alpha=params["alpha"],
                      lora_dropout=params["dropout"], target_modules=list(params["target_modules"]),
                      bias="none")
    model = get_peft_model(raw_base, lcfg)
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype=torch.float32)
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in trainable_named]
    require(trainable_params, "no trainable LoRA parameters")
    require(all(p.dtype == torch.float32 for p in trainable_params), "FP32 adapters only")
    for suffix in params["target_modules"]:
        if not any(f".{suffix}.lora_" in n for n, _ in trainable_named):
            raise NativeHFContractError("TARGET_PROJECTION_NOT_TRAINABLE",
                                        f"LoRA target suffix {suffix} has no trainable parameters")
    if gc_enabled and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    sampler = pre["sampler"]
    prior_tokens = 0
    start_local_step = 0
    optimizer_reset = True
    restored_components = []
    start_tensors_for_zero = None
    parent_step = int(pre["parent_step"])

    # 2. Weight initialization vs warm-start vs exact resume.
    progress["stage"] = "init_adapter"
    if pre["start_mode"] == "warm_start":
        saved_tensors = pre["adapter_info"]["tensors"]
        if set(get_peft_model_state_dict(model).keys()) != set(saved_tensors.keys()):
            raise NativeHFContractError("ADAPTER_WEIGHTS_MISMATCH",
                                        "J adapter tensor keys differ from constructed LoRA parameter keys")
        try:
            set_peft_model_state_dict(model, saved_tensors)
        except Exception as exc:
            raise NativeHFContractError("ADAPTER_WEIGHTS_MISMATCH",
                                        "failed to load J adapter tensors into LoRA model") from exc
        diff_start = _state_max_abs_diff(get_peft_model_state_dict(model), saved_tensors)
        if diff_start is None or diff_start != 0.0:
            raise NativeHFContractError("ADAPTER_WEIGHTS_MISMATCH",
                                        f"warm-start weights differ from J source tensors (max diff {diff_start})")
        start_tensors_for_zero = {k: v.detach().cpu().clone() for k, v in saved_tensors.items()}
        restored_components = ["model"]
        # Optimizer, scheduler, scaler, RNG, sampler intentionally NOT loaded from J.
        require(sampler.summary()["samples_consumed"] == 0, "warm start sampler cursor must be zero")

    elif pre["start_mode"] == "resume":
        sd = pre["snapshot_data"]
        saved_tensors = sd["tensors"]
        try:
            set_peft_model_state_dict(model, saved_tensors)
        except Exception as exc:
            raise SnapshotCorruptionError("snapshot adapter tensors do not fit model") from exc
        diff_r = _state_max_abs_diff(get_peft_model_state_dict(model), saved_tensors)
        if diff_r is None or diff_r != 0.0:
            raise SnapshotCorruptionError("restored adapter tensors differ from snapshot tensors")
        start_tensors_for_zero = {k: v.detach().cpu().clone() for k, v in saved_tensors.items()}

    optimizer = torch.optim.AdamW(trainable_params, lr=params["learning_rate"],
                                  weight_decay=params["weight_decay"], foreach=False)
    scheduler = make_lr_scheduler(optimizer, params, max_steps)
    scaler_enabled = device == "cuda" and params["dtype"] == "float16"
    scaler = torch.amp.GradScaler("cuda" if device == "cuda" else "cpu",
                                  init_scale=256.0, enabled=scaler_enabled)

    loss_history = []
    if pre["start_mode"] == "resume":
        sd = pre["snapshot_data"]
        if bool(scaler.is_enabled()) != bool(sd["run_state"]["scaler_enabled"]):
            raise SnapshotCorruptionError("snapshot scaler enabled flag differs from runtime scaler")
        try:
            optimizer.load_state_dict(sd["optimizer"])
            scheduler.load_state_dict(sd["scheduler"])
            scaler.load_state_dict(sd["scaler"])
        except Exception as exc:
            raise SnapshotCorruptionError("failed to restore optimizer/scheduler/scaler state") from exc
        if (int(scheduler.warmup_steps) != params["warmup_steps"] or
                not math.isclose(float(scheduler.end_lr), params["end_lr"], rel_tol=0, abs_tol=1e-15) or
                int(scheduler.total_steps) != max_steps or
                scheduler.schedule_name != params["lr_scheduler_type"] or
                int(scheduler.last_epoch) != sd["local_step"]):
            raise SnapshotCorruptionError("restored scheduler state disagrees with EffectiveConfig schedule")
        expected_next_lr = lr_at(sd["local_step"], max_steps, params["warmup_steps"],
                                 params["learning_rate"], params["end_lr"], params["lr_scheduler_type"])
        if not math.isclose(float(optimizer.param_groups[0]["lr"]), expected_next_lr, rel_tol=1e-9, abs_tol=1e-15):
            raise SnapshotCorruptionError("restored optimizer lr disagrees with schedule at snapshot step")
        start_local_step = int(sd["local_step"])
        prior_tokens = int(sd["supervised_tokens"])
        loss_history = list(sd["loss_history"])
        optimizer_reset = False
        restored_components = ["model", "optimizer", "scheduler", "scaler", "rng", "sampler",
                               "step", "supervised_tokens"]
        for st in optimizer.state.values():
            if "step" in st:
                sv = st["step"]
                sv = float(sv.item() if hasattr(sv, "item") else sv)
                if int(sv) != start_local_step:
                    raise SnapshotCorruptionError("optimizer in-memory step != snapshot local_step")

    frozen_digest = _safe_module_digest(model, False)
    layout_digest = _layout_digest(model)
    initial_trainable = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}

    progress["stage"] = "zero_update_precheck"
    if pre["start_mode"] in ("warm_start", "resume"):
        pre_diff = _state_max_abs_diff(get_peft_model_state_dict(model), start_tensors_for_zero)
        if pre_diff is None or pre_diff != 0.0:
            raise NativeHFContractError("ZERO_UPDATE_START_MISMATCH",
                                        f"pre-update adapter differs from start tensors by {pre_diff}")
    pre_logits = _eval_logits(torch, model, probe_prompts, device, dtype_actual, device)

    if pre["start_mode"] == "resume":
        _restore_rng_states(torch, pre["snapshot_data"]["rng"], device)

    saved_checkpoints = attempt_state.setdefault("checkpoints", [])
    last_ck_box = {"ck": None}

    def _save_ck(local_step_now, hist, tokens_now):
        ck_dir = Path(root) / "checkpoints" / f"step-{local_step_now}"
        if ck_dir.exists():
            from ...workflow.state import load_checkpoint
            m = load_checkpoint(ck_dir, expected_plan_id=eff.identity)
            info = {"directory": str(ck_dir), "local_step": local_step_now,
                    "global_step": parent_step + local_step_now, "step": local_step_now,
                    "supervised_tokens": tokens_now, "manifest_digest": digest(m),
                    "reused_existing": True}
        else:
            info = save_training_checkpoint(
                ck_dir, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                sampler=sampler, local_step=local_step_now, global_step=parent_step + local_step_now,
                supervised_tokens=tokens_now, loss_history=hist, eff_digest=eff.identity,
                base_digest=base_digest, tokenizer_digest=tok_digest, data_digest=data_digest,
                start_ref_obj=pre["sr"], parent_step=parent_step, device=device,
                namespace=pre["namespace"],
                extra_meta={"run_id": pre["run_id"], "start_mode": pre["start_mode"]})
            info = dict(info)
        last_ck_box["ck"] = info
        attempt_state["last_ck"] = info
        lease_cursor_ref["value"] = {
            "checkpoint": info["directory"], "manifest_digest": info["manifest_digest"],
            "local_step": local_step_now, "sampler": sampler.summary(),
        }
        return info

    emergency = {"ready": True, "local_step": start_local_step, "seg_tokens": 0,
                 "tokens": prior_tokens, "loss_history": loss_history}

    def _on_step_done(local_step_now, row, seg_tokens_now):
        emergency["local_step"] = local_step_now
        emergency["seg_tokens"] = seg_tokens_now
        emergency["tokens"] = prior_tokens + seg_tokens_now
        progress["local_step"] = local_step_now
        progress["step"] = local_step_now
        progress["segment_updates"] = local_step_now - start_local_step
        progress["segment_tokens"] = seg_tokens_now
        progress["supervised_tokens"] = prior_tokens + seg_tokens_now
        progress["last_lr"] = row["lr"]
        progress["last_loss"] = row["loss"]
        lease_cursor_ref["value"]["local_step"] = local_step_now
        lease_cursor_ref["value"]["sampler"] = sampler.summary()

    def _emergency_save(tag):
        if not attempt_state.get("checkpoint_consistent", True):
            return None
        if not emergency.get("ready"):
            return None
        ls = int(emergency["local_step"])
        hist_now = list(emergency["loss_history"])
        tok_now = int(emergency["tokens"])
        from ...workflow.state import load_checkpoint
        candidate = Path(root) / "checkpoints" / f"step-{ls}"
        try:
            if candidate.is_dir() and (candidate / "manifest.json").is_file():
                m = load_checkpoint(candidate, expected_plan_id=eff.identity)
                if m["step"] == ls and m["supervised_tokens"] == tok_now:
                    info = {"directory": str(candidate), "local_step": ls,
                            "global_step": parent_step + ls, "step": ls,
                            "supervised_tokens": tok_now, "manifest_digest": digest(m),
                            "reused_existing": True, "kind": tag}
                    last_ck_box["ck"] = info
                    return info
        except Exception:
            pass
        dest = Path(root) / "checkpoints" / f"{tag}-step-{ls}"
        suffix = 0
        while dest.exists():
            suffix += 1
            dest = Path(root) / "checkpoints" / f"{tag}-step-{ls}-{suffix}"
        info = save_training_checkpoint(
            dest, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            sampler=sampler, local_step=ls, global_step=parent_step + ls,
            supervised_tokens=tok_now, loss_history=hist_now,
            eff_digest=eff.identity, base_digest=base_digest, tokenizer_digest=tok_digest,
            data_digest=data_digest, start_ref_obj=pre["sr"], parent_step=parent_step,
            device=device, namespace=pre["namespace"],
            extra_meta={"run_id": pre["run_id"], "emergency_checkpoint_kind": tag})
        info = {**info, "kind": tag}
        last_ck_box["ck"] = info
        attempt_state["last_ck"] = info
        return info

    attempt_state["emergency_save"] = _emergency_save

    target_local_step = start_local_step if pre["zero_update"] else max_steps
    segment_cap = min(target_local_step, start_local_step + int(pre["stop_after_steps"])) \
        if pre["stop_after_steps"] is not None and not pre["zero_update"] else target_local_step
    snap_set = set(pre["snap_set"])
    snap_every = pre["snapshot_every"]

    def _should_snap(ls):
        if pre["zero_update"]:
            return False
        return (ls in snap_set) or (snap_every is not None and ls % snap_every == 0 and ls < max_steps)

    check_cb = opts.get("check")

    def _should_stop_cb(step_idx):
        if lease_handle is not None and hasattr(lease_handle, "should_stop"):
            try:
                return bool(lease_handle.should_stop(step=step_idx + 1))
            except Exception:
                return False
        return False

    paused_reason = None
    loop_out = None
    progress["stage"] = "train"
    try:
        loop_out = _run_training_loop(
            torch=torch, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            sampler=sampler, params=params, encoded=encoded, fit_rows=fit_rows,
            device_type=device, dtype_actual=dtype_actual, start_local_step=start_local_step,
            target_local_step=segment_cap, tokens_prior=prior_tokens, loss_history=loss_history,
            saved_checkpoints=saved_checkpoints, fault_hook=opts.get("fault_hook"), check=check_cb,
            should_stop_cb=_should_stop_cb, save_checkpoint_cb=_save_ck, should_snapshot_cb=_should_snap,
            on_step_complete=_on_step_done,
            on_boundary_broken=lambda reason: _mark_boundary_broken(attempt_state, reason))
        if not pre["zero_update"] and loop_out["local_step"] < max_steps:
            paused_reason = "stop_after_steps_or_budget"
    except _ControlledStop as stop:
        paused_reason = stop.reason
    except Exception as exc:
        from ...workflow.engine import DagRunPaused
        if isinstance(exc, DagRunPaused):
            paused_reason = "dag_pause_requested"
        else:
            raise

    completed_local_steps = int(emergency["local_step"])
    seg_tokens_done = int(emergency["seg_tokens"])
    cumulative_tokens_done = int(prior_tokens) + seg_tokens_done
    require(len(loss_history) == completed_local_steps,
            "loss_history length must equal completed local steps")
    lease_cursor_ref["value"] = {**lease_cursor_ref["value"], "local_step": completed_local_steps,
                                 "sampler": sampler.summary()}

    is_complete = (completed_local_steps == (0 if pre["zero_update"] else max_steps)) and paused_reason is None
    wall_seconds = max(0.0, time.monotonic() - started)
    train_peak = int(torch.cuda.max_memory_allocated()) if device == "cuda" else None

    if not is_complete:
        progress["stage"] = "pause_checkpoint"
        pause_ck = _emergency_save("pause-checkpoint")
        body = _build_terminal_body(
            pre, status="PAUSED", exit_code=EXIT_PARTIAL, local_step=completed_local_steps,
            segment_updates=max(0, completed_local_steps - start_local_step),
            segment_tokens=seg_tokens_done, cumulative_tokens=cumulative_tokens_done,
            global_step=parent_step + completed_local_steps, receipt_obj=None, adapter_obj=None,
            ck_info=pause_ck, last_ck_info=(last_ck_box["ck"] or pause_ck),
            checkpoints_list=(saved_checkpoints + ([pause_ck] if pause_ck not in saved_checkpoints else [])),
            peak_bytes=train_peak, wall_seconds=wall_seconds, failure_block=None, partial_info=None,
            admission_summary=admission_summary, lease_handle=lease_handle,
            resume_blocked=False, checkpoint_consistent=True)
        nt_handle = _publish_terminal(root, body)
        progress.update({"state": "PAUSED", "stage": "paused", "local_step": completed_local_steps,
                         "supervised_tokens": cumulative_tokens_done})
        if lease_handle is not None and hasattr(lease_handle, "pause"):
            lease_handle.pause(resume_ref=lease_cursor_ref["value"])
        return {
            "exit_code": int(EXIT_PARTIAL), "status": "PAUSED", "native_terminal": nt_handle,
            "result": None, "failure": None, "progress": progress,
            "checkpoint": pause_ck, "partial_checkpoint": pause_ck,
            "root": str(root),
        }

    progress["stage"] = "export_adapter"
    final_train_sd = get_peft_model_state_dict(model)
    require(all(torch.isfinite(v).all().item() for v in final_train_sd.values()), "nonfinite adapter parameter")
    require(_safe_module_digest(model, False) == frozen_digest, "base parameters changed during training")
    moved_diff = _state_max_abs_diff(final_train_sd, initial_trainable)
    adapter_moved = (moved_diff is not None and moved_diff > 0.0)
    if not pre["zero_update"] and (completed_local_steps - start_local_step) > 0:
        require(adapter_moved, "adapter did not change after nonzero optimizer updates")

    model.eval()
    post_logits = _eval_logits(torch, model, probe_prompts, device, dtype_actual, device)
    out_adapter = Path(root) / "adapter"
    require(not out_adapter.exists(), "export adapter path already exists")
    model.save_pretrained(str(out_adapter), safe_serialization=True)
    weights_file = out_adapter / "adapter_model.safetensors"
    config_file = out_adapter / "adapter_config.json"
    require(weights_file.is_file() and config_file.is_file(), "missing saved adapter weights/config")

    local_step_final = completed_local_steps
    global_step_final = parent_step + local_step_final
    binding_body = {
        "base_digest": base_digest, "tokenizer_digest": tok_digest,
        "rank": int(params["rank"]), "alpha": int(params["alpha"]),
        "target_modules": sorted(params["target_modules"]),
        "global_step": global_step_final, "local_step": local_step_final,
        "effective_config_digest": eff.identity,
        "parent_digest": pre["sr"].digest if pre["sr"] is not None else None,
    }
    binding_payload = _make_binding_payload(binding_body)
    _write_new_canon_json(out_adapter / BINDING_FILENAME, binding_payload)

    artifact_digest = digest(_files(out_adapter))
    from safetensors.torch import load_file
    saved_disk = load_file(str(weights_file), device="cpu")
    tensor_count = len(saved_disk)
    trainable_count = int(sum(p.numel() for p in trainable_params))
    require(set(saved_disk.keys()) == set(final_train_sd.keys()) and
            all(torch.equal(v, final_train_sd[k].detach().cpu()) for k, v in saved_disk.items()),
            "saved adapter safetensors differ from in-memory adapter weights")

    progress["stage"] = "reload_verify"
    require(digest(_files(out_adapter)) == artifact_digest, "adapter changed before reload")
    if opts.get("reload_base_loader") is not None:
        fresh_base = opts["reload_base_loader"]()
    elif opts.get("base_loader") is not None:
        fresh_base = opts["base_loader"]()
    else:
        fresh_base = load_native_hf_base(
            pre["model_dir"], dtype=dtype_actual,
            load_quantization="none" if cpu_fixture else params["load_quantization"],
            profile=params["profile"], device=device, check_profile_size=not cpu_fixture)
    fresh_peft = PeftModel.from_pretrained(fresh_base, str(out_adapter), is_trainable=False,
                                           local_files_only=True).eval()
    fresh_peft.config.use_cache = False
    loaded_sd = get_peft_model_state_dict(fresh_peft)
    require(bool(loaded_sd) and set(loaded_sd) == set(saved_disk) and
            all(torch.equal(loaded_sd[k].detach().cpu(), saved_disk[k]) for k in saved_disk),
            "reloaded adapter differs from saved weights")
    reload_logits = _eval_logits(torch, fresh_peft, probe_prompts, device, dtype_actual, device)
    tol = 1e-5 if cpu_fixture else 2e-3
    reload_max_diff = _max_abs_diff(post_logits, reload_logits)
    require(math.isfinite(reload_max_diff) and reload_max_diff <= tol,
            f"reload logits differ from trained model ({reload_max_diff} > {tol})")
    if pre["zero_update"]:
        zero_step_diff = _max_abs_diff(pre_logits, reload_logits)
        require(zero_step_diff <= tol,
                f"zero-update run reload differs from pre-update start ({zero_step_diff} > {tol})")
    else:
        zero_step_diff = None

    base_unchanged = True
    if pre["model_dir"] is not None and pre.get("base_identity_kind") == "LOCAL_MODEL_FILE_MANIFEST_DIGEST":
        from ...workflow.df13_arms import student_ref
        base_unchanged = student_ref(pre["model_dir"]).content_digest == base_digest
        require(base_unchanged, "base model directory changed during training (base replacement refused)")

    del fresh_peft, fresh_base, loaded_sd
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    peak_bytes = int(torch.cuda.max_memory_allocated()) if device == "cuda" else None
    actual_lq = "nf4" if bool(getattr(raw_base_ref, "is_loaded_in_4bit", False)) else "none"
    consumption = _verify_runtime_consumption(
        eff, model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, params=params,
        max_length_used=int(params["max_length"]), clip_used=float(params["max_grad_norm"]),
        loss_weights_used=params["loss_weights"], dtype_actual=dtype_actual, actual_lq=actual_lq,
        cpu_fixture=cpu_fixture)

    seg_updates = int(completed_local_steps - start_local_step)
    tr_budget_digest = digest({
        "effective_config_digest": eff.identity, "max_steps": max_steps,
        "gradient_accumulation_steps": params["gradient_accumulation_steps"],
        "per_direction_per_step": params["per_direction_per_step"],
        "max_length": params["max_length"], "loss_weights": params["loss_weights"],
    })
    tr_obj = TrainingReceipt(
        pre["namespace"], tr_budget_digest, base_digest, data_digest, artifact_digest,
        seg_updates, seg_tokens_done, int(params["seed"]))

    lr_sched_info = {
        "type": params["lr_scheduler_type"], "peak_lr": params["learning_rate"],
        "warmup_steps": params["warmup_steps"], "end_lr": params["end_lr"],
        "first_lr": lr_at(0, max_steps, params["warmup_steps"], params["learning_rate"],
                          params["end_lr"], params["lr_scheduler_type"]),
        "final_lr": float(optimizer.param_groups[0]["lr"]),
        "last_used_lr": (loop_out["last_lr"] if loop_out is not None and completed_local_steps > start_local_step
                         else (lr_at(completed_local_steps - 1, max_steps, params["warmup_steps"],
                                     params["learning_rate"], params["end_lr"], params["lr_scheduler_type"])
                               if completed_local_steps > 0 else params["learning_rate"])),
        "scheduler_last_epoch": int(scheduler.last_epoch),
    }
    sampler_summary = sampler.summary()
    prior_samples = pre["snapshot_data"]["sampler_summary"]["samples_consumed"] if pre["snapshot_data"] else 0
    sampler_receipt = {**sampler_summary,
                       "draws_this_segment": int(sampler_summary["samples_consumed"] - prior_samples),
                       "dataset_digest": data_digest}

    zero_info = {
        "checked": True, "equivalent": True,
        "scope": ("zero_step_run_with_reload" if pre["zero_update"] else
                  ("warm_start_pre_update_matches_J" if pre["start_mode"] == "warm_start" else
                   ("resume_pre_step_matches_snapshot" if pre["start_mode"] == "resume" else
                    "fresh_base_initial_check"))),
        "adapter_tensors_exact_to_start": (True if pre["start_mode"] in ("warm_start", "resume") else None),
        "max_abs_weight_diff_to_start": 0.0,
        "pre_update_probe_logits_sha256": [_state_dict_digest({f"probe{i}": t}) for i, t in enumerate(pre_logits)],
        "post_reload_max_abs_logit_diff_vs_pre_update": zero_step_diff,
        "reloaded_initial_weights_equal": True,
        "adapter_moved_after_updates": adapter_moved if not pre["zero_update"] else False,
    }
    reload_info = {
        "verified": True, "status": "FINITE_REPRODUCED", "finite": True, "reproduced": True,
        "artifact_digest": artifact_digest, "base_digest": base_digest,
        "tensor_exact_match": True, "max_abs_logit_diff": reload_max_diff, "tolerance": tol,
        "fresh_base_reload": True, "logits_shapes": [list(t.shape) for t in reload_logits],
    }

    sr_info = pre.get("start_ref_verification") or {}
    sr_info_clean = {k: v for k, v in sr_info.items() if isinstance(v, (str, bool, int, type(None)))}

    lease_ev = _lease_summary(lease_handle)
    lease_ev["start_ref_verification"] = sr_info_clean
    lease_ev["optimizer_reset"] = optimizer_reset

    receipt_obj = TrainReceipt(
        namespace=pre["namespace"], effective_config_digest=eff.identity,
        base_digest=base_digest, tokenizer_digest=tok_digest, manifest_digest=data_digest,
        artifact_digest=artifact_digest, actual_updates=seg_updates, actual_tokens=seg_tokens_done,
        seed=int(params["seed"]), route=eff.route, start_mode=pre["start_mode"],
        start_ref_digest=pre["sr"].digest if pre["sr"] is not None else None,
        parent_step=int(parent_step), initial_step=int(start_local_step),
        completed_step=int(local_step_final), global_step=int(global_step_final),
        cumulative_supervised_tokens=int(cumulative_tokens_done),
        peak_allocated_bytes=peak_bytes, wall_seconds=wall_seconds,
        projections=list(params["target_modules"]), trainable_parameters=trainable_count,
        trainable_layout_digest=layout_digest, adapter_tensor_count=tensor_count,
        loss_weighting=params["loss_weighting"], loss_weights=params["loss_weights"],
        max_grad_norm=float(params["max_grad_norm"]), lr_schedule=lr_sched_info,
        optimizer_reset=optimizer_reset, restored_components=restored_components,
        sampler=sampler_receipt, reload=reload_info, zero_update=zero_info,
        base_unchanged=base_unchanged, frozen_digest=frozen_digest,
        consumption=consumption, training_receipt=asdict(tr_obj),
        evidence_scope="CPU_FIXTURE" if cpu_fixture else "CUDA_DEVICE_RUN",
        execution_device=device, dtype=dtype_actual, planned_dtype=params["dtype"],
        precision_evidence=("CPU_FP32_ONLY_NOT_FP16_OR_NF4" if cpu_fixture else "CUDA_PLANNED_PRECISION_OBSERVED"),
        package_versions=_package_versions(params["profile"], include_nf4=(params["load_quantization"] == "nf4")),
        checkpoints=saved_checkpoints,
        resume_from_digest=pre["snapshot_data"]["manifest_digest"] if pre["snapshot_data"] else None,
        adapter_path=str(out_adapter), lease_evidence=lease_ev,
    )
    adapter_obj = Adapter(
        path=str(out_adapter), artifact_digest=artifact_digest, base_digest=base_digest,
        tokenizer_digest=tok_digest, rank=int(params["rank"]), alpha=int(params["alpha"]),
        target_modules=sorted(params["target_modules"]), projections=list(params["target_modules"]),
        weights_sha256=_sha256_file(weights_file), config_sha256=_sha256_file(config_file),
        tensor_count=tensor_count, trainable_parameters=trainable_count,
        effective_config_digest=eff.identity, global_step=global_step_final, local_step=local_step_final,
        parent_digest=pre["sr"].digest if pre["sr"] is not None else None,
        binding_digest=binding_payload["digest"])

    write_exclusive_json(Path(root) / RECEIPT_FILENAME, receipt_obj.to_dict())
    body = _build_terminal_body(
        pre, status="COMPLETE", exit_code=0, local_step=local_step_final,
        segment_updates=seg_updates, segment_tokens=seg_tokens_done, cumulative_tokens=cumulative_tokens_done,
        global_step=global_step_final, receipt_obj=receipt_obj, adapter_obj=adapter_obj,
        ck_info=(last_ck_box["ck"] or {}), last_ck_info=last_ck_box["ck"],
        checkpoints_list=saved_checkpoints, peak_bytes=peak_bytes, wall_seconds=wall_seconds,
        failure_block=None, partial_info=None, admission_summary=admission_summary, lease_handle=lease_handle)
    nt_handle = _publish_terminal(root, body)
    progress.update({"state": "COMPLETE", "stage": "done", "local_step": local_step_final,
                     "supervised_tokens": cumulative_tokens_done})

    if lease_handle is not None and hasattr(lease_handle, "finish"):
        verifier = make_native_hf_terminal_verifier(root, expected_config_digest=eff.identity,
                                                   require_complete=True)
        lease_handle.finish("SUCCEEDED", native_terminal=nt_handle, verify_artifact=verifier)

    return {
        "exit_code": 0, "status": "COMPLETE", "native_terminal": nt_handle,
        "result": {"receipt": receipt_obj, "adapter": adapter_obj, "train_receipt": tr_obj,
                   "receipt_dict": receipt_obj.to_dict(), "adapter_dict": adapter_obj.to_dict(),
                   "export": str(out_adapter), "artifact_digest": artifact_digest},
        "failure": None, "progress": progress, "root": str(root),
    }


# ---------------------------------------------------------------------------
# Attempt orchestration, GPU admission + 07B lease, failure/OOM retention
# ---------------------------------------------------------------------------


def _run_admission_gate(pre, *, service, live_admission_fn, queue_idle_probe=None,
                        queue_idle_receipt=None, queue_probe_max_age_seconds=None):
    if pre["cpu_fixture"]:
        return {
            "source": "CPU_FIXTURE_EXPLICIT", "live_observed": False,
            "run_confirmation_allowed": False, "training_authorized": False,
        }
    from ...workflow import df13_cuda
    params = pre["params"]
    probe_arg = queue_idle_probe if queue_idle_probe is not None else pre.get("queue_idle_probe")
    receipt_arg = queue_idle_receipt if queue_idle_receipt is not None else pre.get("queue_idle_receipt")
    if receipt_arg is not None:
        # Worker path holds a verified parent receipt: never call a probe in this process.
        probe_arg = None
    max_age = queue_probe_max_age_seconds if queue_probe_max_age_seconds is not None \
        else pre.get("queue_probe_max_age_seconds", df13_cuda.DEFAULT_QUEUE_PROBE_MAX_AGE_SECONDS)
    adm = df13_cuda.native_hf_gpu_admission(
        "float16", minimum_free_bytes=int(params["minimum_free_gib"]) * 1024 ** 3,
        nf4=params["load_quantization"] == "nf4", queue_idle_probe=probe_arg,
        queue_idle_receipt=receipt_arg, queue_idle_binding=pre.get("queue_idle_binding"),
        queue_probe_max_age_seconds=max_age, queue_id=pre.get("queue_id"),
        live_admission_fn=live_admission_fn)
    live = (adm.get("cuda_preflight") or {}).get("device") or {}
    q_receipt = adm.get("queue_idle_receipt")
    summary = {
        "source": adm.get("source"), "live_observed": True,
        "run_confirmation_allowed": bool(adm.get("run_confirmation_allowed")),
        "device_name": live.get("name"), "device_capability": live.get("capability"),
        "device_uuid": live.get("uuid"),
        "profile_minimum_free_bytes": adm.get("profile_minimum_free_bytes"),
        "nf4": bool(adm.get("nf4")),
        "training_authorized": False,
        "queue_idle_source": adm.get("queue_idle_source"),
        "worker_rechecked_scheduler": adm.get("queue_idle_source") == "probe_callable",
        "queue_idle_receipt": q_receipt,
        "queue_idle": ({
            "idle": q_receipt.get("idle"), "queue_id": q_receipt.get("queue_id"),
            "receipt_digest": q_receipt.get("receipt_digest"),
            "observed_at": q_receipt.get("observed_at"),
        } if isinstance(q_receipt, dict) else None),
    }
    return summary


def _lease_context(pre, *, service, store, lease_manager, device_uuid, job_id, owner,
                   capability_snapshot, lease_context_fn, lease_cursor_ref, admission_summary):
    if lease_context_fn is not None:
        return lease_context_fn(lease_cursor_ref)
    if pre["cpu_fixture"]:
        return nullcontext(None)
    from ...workflow.gpu_slot import gpu_lease
    store_obj = store or lease_manager or (getattr(service, "store", None) if service is not None else None)
    if store_obj is None:
        raise NativeHFContractError("GPU_LEASE_STORE_REQUIRED",
                                    "CUDA training requires a StateStore or DeviceLeaseManager for 07B gpu_lease")
    duuid = device_uuid or admission_summary.get("device_uuid")
    if not isinstance(duuid, str) or not duuid:
        from ...workflow.df13_cuda import observe_cuda_subprocess
        obs = observe_cuda_subprocess()
        devs = obs.get("devices") or []
        duuid = devs[0].get("uuid") if devs and isinstance(devs[0], dict) else None
    if not isinstance(duuid, str) or not duuid:
        raise NativeHFContractError("DEVICE_UUID_REQUIRED",
                                    "physical device UUID required for 07B GPU lease")
    jb = job_id or ("nh" + digest({"run_id": pre["run_id"], "task": "native-hf", "eff": pre["eff"].identity})[:40])
    ow = owner or f"native-hf-worker-{os.getpid()}"
    return gpu_lease(
        store_obj, jb, ow, device_uuid=duuid, project_id=pre["project_id"],
        minimum=int(pre["params"]["minimum_free_gib"]) * 1024 ** 3, ttl=120,
        approve_gpu=True, capability_snapshot=capability_snapshot,
        resume_ref={"local_step": 0, "start_ref_digest": pre["sr"].digest if pre["sr"] else None},
        seal_cursor=lambda: lease_cursor_ref.get("value"),
        workload_pid=os.getpid(), owner_pid=os.getpid(),
        handle_term=True, auto_heartbeat=True)


def execute_native_hf_attempt(
    effective_config, start_ref=None, *,
    model_dir=None, fit_rows=None, fit_credentials=None,
    adapter_dir=None, start_checkpoint=None, resume_from=None,
    output_dir, run_id=None, namespace=None, project_id=None,
    approve_gpu=False, allow_cpu_fixture=False, zero_update=False, adapter_mode=None,
    expected_base_digest=None, service=None, store=None, lease_manager=None,
    device_uuid=None, job_id=None, owner=None, capability_snapshot=None,
    queue_idle_probe=None, queue_idle_receipt=None, queue_probe_max_age_seconds=60.0,
    queue_id=None, live_admission_fn=None, lease_context_fn=None,
    base_model_obj=None, tokenizer=None, base_loader=None, reload_base_loader=None,
    tokenizer_loader=None, snapshot_steps=(), snapshot_every=None, stop_after_steps=None,
    max_repeats_per_row=None, stratum_key=None, gradient_checkpointing=None,
    check=None, fault_hook=None,
):
    """Worker-style bounded Native HF attempt -> structured dict (never raises for in-attempt errors).

    Pre-start contract/identity/admission/snapshot refusals raise before ``output_dir``
    is created and before any base model or GPU is loaded. Once started, all failures
    (OOM, non-finite gradient/loss, reload mismatch, interruption) retain partial
    artifacts and publish ``failure.json`` + non-COMPLETE ``native-terminal.json``.
    """
    pre = _preflight_native_hf(
        effective_config, start_ref, model_dir=model_dir, fit_rows=fit_rows,
        fit_credentials=fit_credentials, adapter_dir=adapter_dir,
        start_checkpoint=start_checkpoint, resume_from=resume_from, output_dir=output_dir,
        run_id=run_id, namespace=namespace, approve_gpu=approve_gpu,
        allow_cpu_fixture=allow_cpu_fixture, zero_update=zero_update, adapter_mode=adapter_mode,
        expected_base_digest=expected_base_digest, project_id=project_id, service=service,
        store=store, base_model_obj=base_model_obj, base_loader=base_loader, tokenizer=tokenizer,
        tokenizer_loader=tokenizer_loader, snapshot_steps=snapshot_steps,
        snapshot_every=snapshot_every, stop_after_steps=stop_after_steps,
        max_repeats_per_row=max_repeats_per_row, stratum_key=stratum_key,
        queue_idle_probe=queue_idle_probe, queue_idle_receipt=queue_idle_receipt,
        queue_probe_max_age_seconds=queue_probe_max_age_seconds, queue_id=queue_id)

    attempt_started = time.monotonic()
    root = Path(pre["output_dir"])
    root.mkdir(parents=True, exist_ok=False)
    pre["base_model_obj"] = base_model_obj
    progress = {"stage": "start", "state": "RUNNING", "local_step": 0, "step": 0,
                "updates": 0, "segment_updates": 0, "supervised_tokens": 0, "segment_tokens": 0}
    lease_cursor_ref = {"value": {"local_step": pre["snapshot_data"]["local_step"] if pre["snapshot_data"] else 0,
                                  "start_ref_digest": pre["sr"].digest if pre["sr"] else None}}
    attempt_state = {"last_ck": None, "checkpoints": [], "checkpoint_consistent": True,
                     "boundary_broken_reason": None}
    admission_summary = {}

    try:
        from .native import write_exclusive_json
        write_exclusive_json(root / "attempt-start.json", {
            "scope": "R6_06C_NATIVE_HF_ATTEMPT_START", "run_id": pre["run_id"],
            "plan_id": pre["eff"].identity, "effective_config_digest": pre["eff"].identity,
            "base_digest": pre["base_digest"] or None, "tokenizer_digest": pre["tok_digest"],
            "data_digest": pre["data_digest"], "start_mode": pre["start_mode"],
            "start_ref_digest": pre["sr"].digest if pre["sr"] else None,
            "resume_from": pre["resume_from"], "zero_update": pre["zero_update"],
            "evidence_scope": "CPU_FIXTURE" if pre["cpu_fixture"] else "CUDA_DEVICE_RUN",
            "device_type": pre["execution_device"],
            "recovery_policy": RECOVERY_POLICY,
            "independent_eval_read": False, "holdout_read": False,
            "training_authorized": False,
            "queue_idle_precheck": pre.get("queue_idle_precheck"),
            "queue_idle_receipt": (pre.get("queue_idle_receipt") if pre.get("queue_idle_receipt") is not None else None),
        })
        admission_summary = _run_admission_gate(
            pre, service=service, live_admission_fn=live_admission_fn)

        cm = _lease_context(
            pre, service=service, store=store, lease_manager=lease_manager,
            device_uuid=device_uuid, job_id=job_id, owner=owner,
            capability_snapshot=capability_snapshot, lease_context_fn=lease_context_fn,
            lease_cursor_ref=lease_cursor_ref, admission_summary=admission_summary)
        opts = {
            "base_loader": base_loader, "reload_base_loader": reload_base_loader,
            "gradient_checkpointing": gradient_checkpointing, "check": check,
            "fault_hook": fault_hook, "service": service, "attempt_started": attempt_started,
        }
        with cm as lease_handle:
            return _execute_body_in_lease(
                pre, root, lease_handle, progress, admission_summary, opts,
                lease_cursor_ref, attempt_state)
    except BaseException as exc:
        if isinstance(exc, SystemExit):
            raise
        from .native import (
            EXIT_CONTRACT, EXIT_INTERRUPTED, EXIT_NONFINITE, EXIT_PARTIAL,
            NativeAttemptError, classify_exception,
            write_exclusive_json, _partial_artifacts_snapshot,
        )
        NF_FAILURE = FAILURE_FILENAME

        if isinstance(exc, _NonFiniteSignal):
            code = "NONFINITE_LOSS" if exc.kind == "LOSS" else "NONFINITE_GRADIENT"
            category, exit_code, status = "NONFINITE", EXIT_NONFINITE, "FAILED"
            err_type = "NonFiniteTrainingError"
            _nonfinite_file(root, exc)
        elif isinstance(exc, NativeAttemptError):
            code, category, exit_code = exc.code, exc.category, exc.exit_code
            status = ("INTERRUPTED" if category == "INTERRUPTED" else
                      "PAUSED" if category == "PARTIAL" else "FAILED")
            err_type = type(exc).__name__
        elif isinstance(exc, NativeHFContractError):
            code, category, exit_code, status = exc.code, "CONTRACT", EXIT_CONTRACT, "FAILED"
            err_type = type(exc).__name__
        elif type(exc).__name__ == "DagRunCancelled" or isinstance(exc, KeyboardInterrupt):
            code, category, exit_code, status = "WORKER_INTERRUPTED", "INTERRUPTED", EXIT_INTERRUPTED, "INTERRUPTED"
            err_type = type(exc).__name__
        elif type(exc).__name__ == "DagRunPaused":
            code, category, exit_code, status = "WORKER_PAUSED", "PARTIAL", EXIT_PARTIAL, "PAUSED"
            err_type = type(exc).__name__
        else:
            code, category, exit_code, err_type = classify_exception(exc)
            status = ("INTERRUPTED" if category == "INTERRUPTED" else
                      "PAUSED" if category == "PARTIAL" else "FAILED")

        ck_consistent = bool(attempt_state.get("checkpoint_consistent", True))
        resume_blocked = not ck_consistent
        wall_seconds_val = round(max(0.0, time.monotonic() - attempt_started), 6)
        boundary_reason = attempt_state.get("boundary_broken_reason")

        saved_partial_ck = None
        if category == "OOM" and ck_consistent and not resume_blocked:
            try:
                fn = attempt_state.get("emergency_save")
                if callable(fn):
                    saved_partial_ck = fn("oom-checkpoint")
            except Exception:
                saved_partial_ck = None
        if resume_blocked:
            saved_partial_ck = None
        elif saved_partial_ck is None and isinstance(attempt_state.get("last_ck"), dict):
            saved_partial_ck = attempt_state.get("last_ck")
        elif (saved_partial_ck is None and isinstance(lease_cursor_ref.get("value"), dict)
              and lease_cursor_ref["value"].get("checkpoint")):
            saved_partial_ck = {
                "directory": lease_cursor_ref["value"]["checkpoint"],
                "manifest_digest": lease_cursor_ref["value"].get("manifest_digest"),
                "local_step": lease_cursor_ref["value"].get("local_step"),
            }

        checkpoints_list = []
        seen_ck_dirs = set()
        extra_items = list(attempt_state.get("checkpoints") or []) + ([saved_partial_ck] if saved_partial_ck else [])
        for item in extra_items:
            if isinstance(item, dict) and item.get("directory") and item["directory"] not in seen_ck_dirs:
                seen_ck_dirs.add(item["directory"])
                checkpoints_list.append(item)

        partial = _partial_artifacts_snapshot(root, root)
        local_step = int(progress.get("local_step", 0))
        seg_tokens = int(progress.get("segment_tokens", 0))
        cumulative_tokens = int(progress.get("supervised_tokens", 0))
        peak_bytes = None
        if pre["execution_device"] == "cuda":
            try:
                import torch
                peak_bytes = int(torch.cuda.max_memory_allocated())
            except Exception:
                peak_bytes = None

        failure_base = {
            "scope": "R6_06C_NATIVE_HF_FAILURE", "code": code, "failure_code": code,
            "category": category, "stage": progress.get("stage"), "error_type": err_type,
            "detail": (str(exc) or err_type)[:400], "exit_code": int(exit_code),
            "status": status, "local_step": local_step, "step": local_step,
            "updates_completed_this_segment": int(progress.get("segment_updates", 0)),
            "segment_supervised_tokens_completed": seg_tokens,
            "supervised_tokens_completed": cumulative_tokens,
            "wall_seconds": wall_seconds_val,
            "negative_result_retained": True, "oom_retained": category == "OOM",
            "partial_state_preserved": True,
            "partial_checkpoint": saved_partial_ck,
            "checkpoint_consistent": ck_consistent, "resume_blocked": resume_blocked,
            "checkpoint_block_reason": (boundary_reason if resume_blocked else None),
            "recovery_policy": RECOVERY_POLICY, "new_attempt_for_resume": True,
            "partial_artifacts": partial,
            "checkpoints_published": len(checkpoints_list),
            "device_type": pre["execution_device"],
            "evidence_scope": "CPU_FIXTURE" if pre["cpu_fixture"] else "CUDA_DEVICE_RUN",
            "training_authorized": False,
        }
        fmeta = write_exclusive_json(root / NF_FAILURE, failure_base)
        failure_block = {**failure_base,
                         "artifact": {"path": NF_FAILURE, "bytes": fmeta["bytes"],
                                      "sha256": fmeta["sha256"]}}
        body = _build_terminal_body(
            pre, status=status, exit_code=exit_code, local_step=local_step,
            segment_updates=int(progress.get("segment_updates", 0)), segment_tokens=seg_tokens,
            cumulative_tokens=cumulative_tokens,
            global_step=int(pre["parent_step"]) + local_step, receipt_obj=None, adapter_obj=None,
            ck_info=(saved_partial_ck or {}),
            last_ck_info=(None if resume_blocked else attempt_state.get("last_ck")),
            checkpoints_list=checkpoints_list, peak_bytes=peak_bytes,
            wall_seconds=wall_seconds_val, failure_block=failure_block, partial_info=partial,
            admission_summary=admission_summary, lease_handle=None,
            resume_blocked=resume_blocked, checkpoint_consistent=ck_consistent)
        handle = _publish_terminal(root, body)
        progress["state"] = status
        return {
            "exit_code": int(exit_code), "status": status, "native_terminal": handle,
            "result": None, "failure": failure_block, "progress": progress,
            "partial_checkpoint": saved_partial_ck, "root": str(root),
        }


def train_native_hf(effective_config, start_ref=None, **kwargs):
    """Contract entrypoint ``EffectiveConfig + StartRef -> TrainReceipt + Adapter``.

    Returns ``NativeHFResult(receipt, adapter)`` (unpacks as ``receipt, adapter``).
    Rejects failures via ``NativeHFRunRejected`` (ValueError subclass) with
    ``.checkpoint`` / ``.partial_checkpoint`` pointing to retained OOM/partial state
    and ``.terminal`` / ``.failure`` describing the failed attempt.
    Use ``execute_native_hf_attempt`` when a non-raising structured terminal dict is
    preferred (e.g. bounded smoke segment producing a PAUSED checkpoint for resume).
    """
    res = execute_native_hf_attempt(effective_config, start_ref, **kwargs)
    if res["exit_code"] == 0 and res["status"] == "COMPLETE" and res.get("result") is not None:
        r = res["result"]
        return NativeHFResult(receipt=r["receipt"], adapter=r["adapter"])
    failure = res.get("failure") or {}
    code = failure.get("code") or ("PAUSED_AT_STEP" if res["status"] == "PAUSED" else "NATIVE_HF_FAILED")
    category = failure.get("category") or ("PARTIAL" if res["status"] == "PAUSED" else "TRAINING")
    message = failure.get("detail") or f"attempt status {res['status']} (see {res['root']})"
    raise NativeHFRunRejected(
        code, category, message, exit_code=res["exit_code"], status=res["status"],
        root=res["root"], terminal=res.get("native_terminal"), failure=failure or None,
        checkpoint=res.get("partial_checkpoint") or res.get("checkpoint"))


def run_native_hf_steps(model, optimizer, scheduler, scaler, sampler, params, encoded, fit_rows, *,
                        start_step=0, target_step=None, tokens_prior=0, loss_history=None,
                        checkpoint_callback=None, check=None, should_stop=None, fault_hook=None,
                        device_type="cuda", dtype_actual="float16", on_boundary_broken=None):
    """Public shared loop wrapper (also used by legacy #97 ``fit_adapter``)."""
    import torch
    loss_hist = list(loss_history or [])
    target = params["max_steps"] if target_step is None else int(target_step)

    def _save_cb(ls, hist, toks):
        if checkpoint_callback is None:
            return {"local_step": ls, "supervised_tokens": toks}
        return checkpoint_callback(ls, model, optimizer, scheduler, scaler, sampler, hist, toks)

    return _run_training_loop(
        torch=torch, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        sampler=sampler, params=params, encoded=encoded, fit_rows=fit_rows,
        device_type=device_type, dtype_actual=dtype_actual, start_local_step=start_step,
        target_local_step=target, tokens_prior=tokens_prior, loss_history=loss_hist,
        saved_checkpoints=[], fault_hook=fault_hook, check=check, should_stop_cb=should_stop,
        save_checkpoint_cb=_save_cb,
        should_snapshot_cb=(lambda ls: True) if checkpoint_callback is not None else (lambda ls: False),
        on_boundary_broken=on_boundary_broken)
