"""R41 D1/D2 server-owned DAG handlers and enriched R41 template/EffectiveConfig mapping.

Scope and safety boundaries:
- Pure synchronous handlers ``handler(ctx) -> dict`` compatible with
  ``workflow.engine.TaskContext`` and plain dict contexts. Factories are server-owned:
  model/adapter paths, registries, reviewers, credentials, probes and model loaders
  come ONLY from ``bindings`` / server ``service`` injection, never from node parameters.
- D1 mines ONLY separately admitted FIT (startup-bound registry credentials or an
  explicit server-authorized CPU fixture), never falling back to C's ``input.fit``
  pool. It verifies StartRef/J pins, requires a frozen CPU student model (weights hashed
  before/after generation), blind 7-field review and SelectionDecision provenance.
- D2 consumes the full mapped preference parameter set through ``PreferenceTrainSpec``
  readback receipts and R41 L2 budget ceilings (64 steps / 512 draws per arm by default).
  CUDA is never silently downgraded to CPU and never fabricated: missing explicit GPU
  approval, queue-idle evidence or live admission fails closed with machine codes; even
  with all admission evidence, CUDA TRL execution remains BLOCKED (``CUDA_NOT_ADMITTED``)
  because this adapter's training/receipt contract is proven CPU-FP32-only.
- Handlers never grant runnable/training_authorized/adoption and never read holdout/Test.
- Stock 06A service wiring is intentionally NOT modified here; coordinator integrates via
  ``handlers()`` / ``register()`` and ``handler_contract()`` / ``handler_bindings()``.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping, MutableMapping
from dataclasses import fields as dc_fields, replace
from pathlib import Path
import re

from ..contracts import ContractError, canonical, digest, loads
from ..contracts.studio import EffectiveConfig, StartRef
from ..contracts.template_graph import (
    TemplateRevision,
    template_from_r41 as _raw_template_from_r41,
)


D1_HANDLER_NAME = "r41.d1.mine_fit_errors"
D2_HANDLER_NAME = "r41.d2.preference_pair"
D1_CAPABILITY = "data.mine_fit_errors"
D2_CAPABILITY = "training.preference_pair"
D1_TASK_ID = "D1"
D2_TASK_ID = "D2"

R41_BUDGET_ENGINEERING = "engineering_preview"
R41_BUDGET_FROZEN_RESEARCH = "frozen_research_preview"
R41_ENGINEERING_MAX_STEPS = 4
R41_ENGINEERING_WARMUP_STEPS = 1

_HANDLER_SCHEMA = "xmodel.r41.preference-handlers.v1"
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_REF_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)\.([A-Za-z][A-Za-z0-9_]*)$")


class R41HandlerError(RuntimeError):
    """Machine-coded fail-closed D1/D2 handler refusal (state='BLOCKED')."""

    def __init__(self, code, message=None, details=None, **kw_details):
        self.code = str(code)
        self.state = "BLOCKED"
        merged = dict(details or {})
        merged.update(kw_details)
        self.details = merged
        self.details.setdefault("state", "BLOCKED")
        super().__init__(message or self.code)

    def to_dict(self):
        return {
            "status": "BLOCKED", "state": "BLOCKED", "code": self.code,
            "message": str(self), "details": copy.deepcopy(self.details),
            "training_authorized": False, "runnable": False,
            "gpu_status": "NOT_RUN",
        }


R41PreferenceHandlerError = R41HandlerError


def handler_bindings():
    return {
        D1_TASK_ID: D1_HANDLER_NAME,
        D2_TASK_ID: D2_HANDLER_NAME,
        D1_CAPABILITY: D1_HANDLER_NAME,
        D2_CAPABILITY: D2_HANDLER_NAME,
    }


HANDLER_CONTRACT = {
    "schema": _HANDLER_SCHEMA,
    "synchronous": True,
    "context": "workflow.engine.TaskContext or mapping with run_id/task_id/attempt/inputs/parameters/upstream/run_dir/check",
    "autostart": False,
    "training_authorized": False,
    "runnable": False,
    "adoption_policy": "HUMAN_DECISION_ONLY",
    "registration": {
        "factory": "xmodel_ext.workflow.r41_preference.handlers",
        "register": "xmodel_ext.workflow.r41_preference.register",
        "default_handler_bindings": handler_bindings(),
        "engine_resolution": (
            "handlers() keys include canonical names and capabilities so engine._resolve_task_handler "
            "resolves by handler_bindings or capability fallback; stock service._06a_validate_handler_bindings "
            "and _run_plan_dag_worker must merge these server handlers before enabling them."
        ),
        "process_boundary": (
            "Handlers close over server-owned Python objects (registry, reviewer, probes, model loaders). "
            "Register them in the process that executes run_dag_graph (or re-create per-process via serializable "
            "server binding config); never serialize callables into plan JSON or ctx.parameters."
        ),
    },
    "handlers": {
        "D1": {
            "name": D1_HANDLER_NAME, "capability": D1_CAPABILITY, "task_id": D1_TASK_ID,
            "input_ports": {"fit": "DatasetManifest (C pool identity only; never mined)", "selection": "SelectionDecision"},
            "output_ports": {"fit": "DatasetManifest", "pairs": "PreferenceView"},
            "extra_outputs": ["preference_view", "view_digest", "status", "provenance", "admission", "mining"],
            "parameters": ["max_fit_per_direction", "target_pairs_per_direction"],
            "max_fit_per_direction_limit": 1000,
            "target_pairs_per_direction_limit": 256,
            "failure_semantics": (
                "Raises machine-coded exception on refusal or INSUFFICIENT_PAIRS so run_dag_graph records "
                "task FAILED (never SUCCEEDED with missing pairs). Return dict implies D1 READY."
            ),
        },
        "D2": {
            "name": D2_HANDLER_NAME, "capability": D2_CAPABILITY, "task_id": D2_TASK_ID,
            "input_ports": {"data": "PreferenceView", "model": "ModelRef student / StartRef J"},
            "output_ports": {"report": "ComparisonReport", "model": "ModelRef"},
            "extra_outputs": ["comparison", "specs", "view_digest", "start_ref_digest", "gpu_status", "execution_device"],
            "budget": {"default_max_steps": 64, "hard_max_steps": 64, "hard_max_draws_per_arm": 512},
            "cuda_execution": "BLOCKED_UNPROVEN_CPU_FP32_RECEIPT_CONTRACT_ONLY",
        },
    },
    "d1": {
        "start_ref": "Full pinned StartRef (content_digest/base_digest/tokenizer_digest/step/label J) verified against local adapter/base/tokenizer and independent adapter_decl",
        "independent_fit": "Server bindings d1_fit_credentials | d1_view_ref + d1_fit_credential | d1_fit spec (registry credentials or explicit server CPU fixture); ctx.inputs.fit (C pool) is never mined",
        "independent_fit_refusal": {"code": "D1_INDEPENDENT_FIT_REQUIRED"},
        "same_c_pool_refusal": {"code": "FIT_POOL_NOT_INDEPENDENT"},
        "frozen_student": "In-memory CPU student_model + tokenizer single greedy pass; requires_grad False, eval(), state digest verified before/after; callbacks/pre-generated candidates refused",
        "blind_review": "Server-injected reviewer receives only 7 anonymized fields; TEACHER_SELF_REVIEW refused; packet_digest echo verified; reversals/ties/equivalents/BOTH_WRONG never flipped or padded",
        "lineage": "PreferenceView binds fit_source/admission digests, selection_digest, start_weights_digest (J dir digest), start_ref_digest, generation/review digests; D2 re-verifies view.digest and J pins",
    },
    "d2": {
        "start_ref": "Same J StartRef verification as D1; view.start_weights_digest and view.start_ref_digest must match verified J adapter and StartRef",
        "parameter_mapping": "map_d2_parameters / compile_d2_specs consume all PreferenceTrainSpec fields plus explicit aliases; beta/cpo_alpha map to CPO arm only; unknown/unconsumed/conflicting values refused pre-model-load",
        "budget_guard": {"code": "LONG_TRAINING_BUDGET_REFUSED", "default_max_steps": 64, "hard_max_draws_per_arm": 512, "sample_repeat": "D2_SAMPLE_REPEAT_REFUSED"},
        "cuda_fail_closed_codes": [
            "EXPLICIT_GPU_APPROVAL_REQUIRED", "QUEUE_IDLE_PROBE_REQUIRED", "GPU_QUEUE_NOT_IDLE",
            "AMBIGUOUS_QUEUE_IDLE_EVIDENCE", "QUEUE_PROBE_STALE", "QUEUE_PROBE_BINDING_MISMATCH",
            "QUEUE_IDLE_EVIDENCE_INVALID", "LIVE_GPU_ADMISSION_REQUIRED", "CUDA_NOT_ADMITTED",
        ],
        "cpu_execution": "CPU FP32 TRL native loss only; receipt consumption_verified and spec_digest checked against precompiled specs; gpu_status NOT_RUN",
    },
}


def handler_contract():
    return copy.deepcopy(HANDLER_CONTRACT)


def cuda_queue_binding(preference_spec_digest, *, project_id=None, start_ref_digest=None,
                       model_dir=None, output_dir=None):
    from ..adapters.training.preference_trl import build_preference_queue_binding
    return build_preference_queue_binding(
        preference_spec_digest, project_id=project_id, start_ref_digest=start_ref_digest,
        model_dir=model_dir, output_dir=output_dir)


def d2_job_queue_binding(mapped_params, *, view_digest, project_id, start_ref_digest,
                         model_dir, output_root):
    """Deterministic per-attempt D2 job binding for queue-idle probe receipts (replay-proof)."""
    from ..adapters.training.preference_trl import build_preference_queue_binding
    req_digest = digest({"d2_request_parameters": dict(mapped_params), "view_digest": view_digest})
    return build_preference_queue_binding(
        req_digest, project_id=project_id, start_ref_digest=start_ref_digest,
        model_dir=model_dir, output_dir=output_root)


# ---------------------------------------------------------------------------
# R41 template and EffectiveConfig mapping (no template_graph.py edits required)
# ---------------------------------------------------------------------------

_C_EXTRA_PARAM_REFS = {
    "rank": "param.rank", "alpha": "param.alpha",
    "learning_rate": "param.learning_rate", "max_steps": "param.max_steps",
    "warmup_steps": "param.warmup_steps", "lr_scheduler_type": "param.lr_scheduler_type",
    "max_grad_norm": "param.max_grad_norm", "dropout": "param.dropout",
    "weight_decay": "param.weight_decay", "max_length": "param.max_length",
    "seed": "param.seed",
}


def _norm_budget_mode(mode):
    aliases = {
        "engineering_preview": R41_BUDGET_ENGINEERING,
        "engineering": R41_BUDGET_ENGINEERING,
        "small_engineering": R41_BUDGET_ENGINEERING,
        "frozen_research_preview": R41_BUDGET_FROZEN_RESEARCH,
        "frozen_research": R41_BUDGET_FROZEN_RESEARCH,
        "research_preview": R41_BUDGET_FROZEN_RESEARCH,
    }
    if not isinstance(mode, str) or mode not in aliases:
        raise ContractError(f"unsupported R41 budget_mode {mode!r}")
    return aliases[mode]


def template_from_r41(r41, *, project_id="default", title=None, method_ref=None,
                      protocol=None, parent=None, budget_mode=R41_BUDGET_ENGINEERING):
    """Enriched R41 TemplateRevision preserving frozen topology, ports and joins.

    ``template_graph.py`` is left untouched. Topology (12 nodes, frozen ``depends_on``,
    ``join`` barriers, C50->C_select and D2->E1 conditional edges, slots and core input
    bindings) comes verbatim from the frozen ``template_graph.template_from_r41``.

    Budget modes:
    - ``engineering_preview`` (default official path): explicit small C ``max_steps``
      (4) and ``warmup_steps`` (1), while D2 keeps L2 D2 ``d2_preference_steps=64`` /
      ``effective_batch_size=8``. Frozen 800/40 settings remain verbatim in
      ``metadata['settings']`` and ``metadata['frozen_research_budget']`` for reference.
    - ``frozen_research_preview``: explicit opt-in preview of frozen 800-step research
      budget (``max_steps=800``), still ``PLANNING_FIXTURE_ONLY``, ``autostart=False``,
      ``runnable=False``, ``training_authorized=False`` and ``auto_execute=False``.
    """
    mode = _norm_budget_mode(budget_mode)
    base = _raw_template_from_r41(
        r41, project_id=project_id, title=title, method_ref=method_ref,
        protocol=protocol, parent=parent)
    settings = dict(r41.get("settings") or {}) if isinstance(r41.get("settings"), dict) else {}
    adapter_val = settings.get("adapter", "continue_J_weights_reset_optimizer")
    snapshots = list(settings.get("snapshots") or [])
    for s in snapshots:
        if type(s) is not int or s <= 0:
            raise ContractError("R41 settings.snapshots must be positive integers")

    params = copy.deepcopy(base.parameters)
    research_steps = settings.get("steps", 800)
    eng_steps = min(R41_ENGINEERING_MAX_STEPS, research_steps)
    max_steps_default = research_steps if mode == R41_BUDGET_FROZEN_RESEARCH else eng_steps
    warmup_default = (settings.get("warmup_steps", 0) if mode == R41_BUDGET_FROZEN_RESEARCH
                      else min(R41_ENGINEERING_WARMUP_STEPS, max(0, max_steps_default - 1)))
    adapter_enums = list(dict.fromkeys([adapter_val, "continue_J_weights_reset_optimizer"]))

    params.update({
        "max_steps": {"type": "integer", "default": max_steps_default,
                      "minimum": 1, "maximum": max(800, research_steps)},
        "rank": {"type": "integer", "default": settings.get("rank", 32), "minimum": 1, "maximum": 64},
        "alpha": {"type": "integer", "default": settings.get("alpha", 64), "minimum": 1, "maximum": 512},
        "learning_rate": {"type": "number", "default": settings.get("peak_lr", 1e-5), "exclusiveMinimum": 0},
        "warmup_steps": {"type": "integer", "default": warmup_default, "minimum": 0},
        "lr_scheduler_type": {"type": "string", "default": settings.get("decay", "cosine"),
                              "enum": ["cosine", "linear", "constant"]},
        "max_grad_norm": {"type": "number", "default": settings.get("clip", 1), "exclusiveMinimum": 0},
        "dropout": {"type": "number", "default": settings.get("dropout", 0), "minimum": 0, "maximum": 0.5},
        "weight_decay": {"type": "number", "default": settings.get("weight_decay", 0), "minimum": 0},
        "max_length": {"type": "integer", "default": settings.get("max_length", 512),
                       "minimum": 8, "maximum": 4096},
        "seed": {"type": "integer", "default": settings.get("seed", 0), "minimum": 0, "maximum": 2**32 - 1},
        "adapter": {"type": "string", "default": adapter_val, "enum": adapter_enums},
        "d1_max_fit_per_direction": {"type": "integer", "default": 1000, "minimum": 1, "maximum": 1000},
        "d1_target_pairs_per_direction": {"type": "integer", "default": 256, "minimum": 1, "maximum": 256},
        "d2_effective_batch_size": {"type": "integer", "default": 8, "minimum": 1, "maximum": 8},
        "d2_preference_steps": {"type": "integer", "default": 64, "minimum": 1, "maximum": 64},
    })

    d2_param_refs = {
        "effective_batch_size": "param.d2_effective_batch_size",
        "preference_steps": "param.d2_preference_steps",
        "learning_rate": "param.learning_rate",
        "warmup_steps": "param.warmup_steps",
        "max_length": "param.max_length",
        "lr_scheduler_type": "param.lr_scheduler_type",
        "max_grad_norm": "param.max_grad_norm",
        "weight_decay": "param.weight_decay",
        "rank": "param.rank",
        "alpha": "param.alpha",
        "dropout": "param.dropout",
        "seed": "param.seed",
    }

    nodes = copy.deepcopy(list(base.nodes))
    for nd in nodes:
        nd["auto_execute"] = False
        nid = nd.get("id")
        nd["metadata"] = dict(nd.get("metadata") or {})
        if nid in ("C0", "C25", "C50"):
            nd["metadata"].update({
                "adapter": adapter_val,
                "snapshots": list(snapshots),
                "parameter_refs": dict(_C_EXTRA_PARAM_REFS),
                "non_training_parameter_refs": {"adapter": "param.adapter"},
            })
        elif nid == "D1":
            nd["metadata"].update({
                "independent_fit_required": True,
                "c_fit_pool_fallback_forbidden": True,
                "blind_review_required": True,
                "frozen_student_required": True,
                "independent_fit_server_binding": "d1_fit_credentials | d1_view_ref+d1_fit_credential | d1_fit",
            })
        elif nid == "D2":
            nd["parameters"] = {**d2_param_refs, "device": "cpu"}
            nd["metadata"].update({
                "preference_parameter_mapping": "map_d2_parameters/compile_d2_specs",
                "budget_ceiling_steps": 64,
                "cuda_policy": "fail_closed_requires_explicit_admission_queue_idle_and_proven_backend",
            })

    metadata = {
        **copy.deepcopy(base.metadata),
        "base": r41.get("base", "J@3200"),
        "adapter": adapter_val,
        "settings": copy.deepcopy(settings),
        "non_training_parameters": {
            "snapshots": list(snapshots), "adapter": adapter_val,
        },
        "parameter_refs": {
            "c_continuation": dict(_C_EXTRA_PARAM_REFS),
            "d2_preference": dict(d2_param_refs),
        },
        "budget_mode": mode,
        "research_budget_preview_only": mode == R41_BUDGET_FROZEN_RESEARCH,
        "auto_execute": False,
        "engineering_budget": {
            "max_steps": params["max_steps"]["default"] if mode == R41_BUDGET_ENGINEERING else eng_steps,
            "warmup_steps": warmup_default if mode == R41_BUDGET_ENGINEERING else min(
                R41_ENGINEERING_WARMUP_STEPS, max(0, eng_steps - 1)),
            "d2_preference_steps": 64, "d2_effective_batch_size": 8,
            "independent_of_research_800": True, "auto_execute": False,
        },
        "frozen_research_budget": {
            "steps": research_steps, "warmup_steps": settings.get("warmup_steps"),
            "per_direction_per_step": settings.get("per_direction_per_step"),
            "snapshots": list(snapshots), "explicit_preview_opt_in_required": True,
            "auto_execute": False,
        },
        "preference_backend": {
            "route": "trl-preference-cpu-fp32-v1", "cpu_execution_supported": True,
            "cuda_execution_status": "BLOCKED_NOT_PROVEN", "gpu_status": "NOT_RUN",
        },
    }

    return TemplateRevision(
        project_id=base.project_id, template_id=base.template_id, revision=base.revision,
        title=base.title, parent=base.parent, slots=base.slots, nodes=nodes, edges=base.edges,
        parameters=params, conditions=base.conditions, protocol=base.protocol,
        eval_method=base.eval_method, selection_policy=base.selection_policy,
        execution=base.execution, status="PLANNING_FIXTURE_ONLY",
        notes=tuple(base.notes) + (
            f"R41 budget_mode={mode}: max_steps default={max_steps_default}; auto_execute/autostart False.",
        ),
        metadata=metadata,
    )


def _normalize_eff_device(device):
    if isinstance(device, str):
        if device == "cpu":
            return {"device_type": "cpu", "index": None, "compute_capability": None}
        if device.startswith("cuda"):
            idx = int(device.split(":", 1)[1]) if ":" in device else 0
            return {"device_type": "cuda", "index": idx, "compute_capability": None}
    if isinstance(device, Mapping):
        dt = device.get("device_type")
        if dt not in ("cpu", "cuda"):
            raise ContractError("device.device_type must be cpu or cuda")
        cc = device.get("compute_capability")
        if cc is not None and (not isinstance(cc, (list, tuple)) or len(cc) != 2):
            raise ContractError("device.compute_capability must be [major, minor] or None")
        return {
            "device_type": dt, "index": device.get("index"),
            "compute_capability": list(cc) if cc is not None else None,
        }
    raise ContractError("device must be 'cpu', 'cuda' or device dict")


def compile_r41_effective_config(settings_or_fixture, device="cpu", *, max_steps=None,
                                 warmup_steps=None, budget_mode=None, project_id=None,
                                 profile="1.8b"):
    """Build a truthful R41 EffectiveConfig accounting all settings and non-training keys.

    ``snapshots`` and ``adapter`` are placed explicitly in ``non_training_parameters``
    (and identity digest) rather than dropped or stuffed into SFTConfig; training knobs
    carry per-parameter native target traces. Result never grants runnable/training
    authority (``runnable=False``, ``training_authorized=False``, ``consumption_verified=False``).
    """
    if isinstance(settings_or_fixture, Mapping) and isinstance(settings_or_fixture.get("settings"), Mapping):
        settings = dict(settings_or_fixture["settings"])
    elif isinstance(settings_or_fixture, Mapping):
        settings = dict(settings_or_fixture)
    else:
        raise ContractError("settings or R41 fixture dict required")

    mode = _norm_budget_mode(budget_mode or R41_BUDGET_ENGINEERING)
    frozen_steps = settings.get("steps", 800)
    if max_steps is None:
        ms = frozen_steps if mode == R41_BUDGET_FROZEN_RESEARCH else min(
            R41_ENGINEERING_MAX_STEPS, frozen_steps)
    else:
        if type(max_steps) is not int or not (1 <= max_steps <= max(800, frozen_steps)):
            raise ContractError("max_steps out of bounds for R41 EffectiveConfig")
        ms = max_steps
    if warmup_steps is None:
        ws = settings.get("warmup_steps", 0) if mode == R41_BUDGET_FROZEN_RESEARCH and max_steps is None else min(
            settings.get("warmup_steps", 0), max(0, ms - 1))
    else:
        if type(warmup_steps) is not int or warmup_steps < 0 or warmup_steps >= ms:
            raise ContractError("warmup_steps must be int in 0..max_steps-1")
        ws = warmup_steps

    snaps = list(settings.get("snapshots") or [])
    if any(type(s) is not int or s <= 0 for s in snaps):
        raise ContractError("snapshots must be positive integers")
    adapter = settings.get("adapter", "continue_J_weights_reset_optimizer")
    if not isinstance(adapter, str) or not adapter:
        raise ContractError("adapter must be non-empty string")

    pdir = settings.get("per_direction_per_step", 8)
    params = {
        "rank": settings.get("rank", 32),
        "alpha": settings.get("alpha", 64),
        "learning_rate": settings.get("peak_lr", 1e-5),
        "max_steps": ms,
        "warmup_steps": ws,
        "lr_scheduler_type": settings.get("decay", "cosine"),
        "max_grad_norm": settings.get("clip", 1),
        "weight_decay": settings.get("weight_decay", 0),
        "dropout": settings.get("dropout", 0),
        "seed": settings.get("seed", 0),
        "max_length": settings.get("max_length", 512),
        "end_lr": settings.get("end_lr", settings.get("peak_lr", 1e-5)),
        "gradient_accumulation_steps": 2 * pdir,
        "per_direction_per_step": pdir,
        "loss_weights": dict(settings.get("loss_weights") or {}),
        # Canonical loop dtype: the native HF loop refuses a parameters.dtype that differs
        # from config.model_loading.dtype (CONFIG_TARGET_MISMATCH); the frozen R41 spelling
        # "fp16" means the same as "float16".
        "dtype": {"fp16": "float16", "float16": "float16"}.get(settings.get("dtype", "fp16"),
                                                               settings.get("dtype", "fp16")),
    }
    trace = {}
    for k, v in params.items():
        target = f"hymt.parameters.{k}"
        trace[k] = {
            "source": "r41_settings_explicit_translation", "actual": v, "value": v,
            "default": None if k in ("max_steps", "warmup_steps") else v,
            "targets": [target], "target_values": {target: v},
            "mapping_verified": True, "runtime_consumed": False,
        }
    non_training = {"snapshots": snaps, "adapter": adapter}
    return EffectiveConfig(
        backend="hymt_hf", route="fp16-lora-r41", device=_normalize_eff_device(device),
        config={
            "model_loading": {"dtype": "float16" if params["dtype"] == "fp16" else params["dtype"],
                              "load_quantization": "none"},
            "budget_mode": mode, "adapter_mode": adapter,
        },
        parameters=params, trace=trace, non_training_parameters=non_training,
        overrides={k: v for k, v in (("max_steps", max_steps), ("warmup_steps", warmup_steps)) if v is not None},
        project_id=project_id, data_role="FIT",
        consumption_contract={
            "backend": "hymt_hf", "parameter_targets": {k: trace[k]["targets"] for k in trace},
            "non_training_parameters": "snapshots_and_adapter_recorded_outside_training_loop_args",
        },
        runnable=False, training_authorized=False, consumption_verified=False,
    )


# ---------------------------------------------------------------------------
# Shared handler helpers (pure preflight before model loads / FS / reviewer calls)
# ---------------------------------------------------------------------------

def _get(obj, name, default=None):
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _call_check(ctx):
    chk = _get(ctx, "check")
    if callable(chk):
        chk()


def _is_hex64(v):
    return isinstance(v, str) and _HEX64_RE.fullmatch(v) is not None


def _canonical_value(v, label):
    try:
        return loads(canonical(v).decode("utf-8"))
    except Exception as exc:
        raise R41HandlerError("NON_CANONICAL_JSON", f"{label} must be finite canonical JSON") from exc


def _params_dict(ctx):
    raw = _get(ctx, "parameters", {}) or {}
    if not isinstance(raw, Mapping) or any(not isinstance(k, str) for k in raw):
        raise R41HandlerError("INVALID_PARAMETER", "ctx.parameters must be a string-keyed dict")
    return {k: _canonical_value(v, f"parameters.{k}") for k, v in raw.items()}


def _check_path_approved(path, service):
    if path is None:
        return None
    rp = Path(path).expanduser().resolve()
    roots = getattr(service, "approved_roots", None) if service is not None else None
    if roots:
        rroots = [Path(r).expanduser().resolve() for r in roots]
        if not any(rp == r or r in rp.parents for r in rroots):
            raise R41HandlerError("PATH_OUTSIDE_APPROVED_ROOTS",
                                  f"path {rp} is outside server approved_roots")
    return str(rp)


def _adapter_dir_from_binding(b):
    sa = b.get("adapter_dir", b.get("start_adapter"))
    if sa is None:
        raise R41HandlerError("START_ADAPTER_BINDING_REQUIRED", "server binding adapter_dir required")
    if hasattr(sa, "path"):
        return str(Path(sa.path).resolve())
    return str(Path(sa).resolve())


def _load_tokenizer(b, model_dir):
    tok = b.get("tokenizer")
    if tok is not None:
        return copy.deepcopy(tok)
    if model_dir is None:
        raise R41HandlerError("TOKENIZER_BINDING_REQUIRED", "tokenizer or model_dir binding required")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)


def _verify_j_start(b, project_id, tok):
    from ..adapters.training import native_hf as nh
    from .df13_arms import student_ref

    raw_sr = b.get("start_ref")
    if raw_sr is None:
        raise R41HandlerError("START_REF_REQUIRED", "pinned J StartRef binding is required")
    try:
        sr = (StartRef.parse(raw_sr, project_id=project_id) if isinstance(raw_sr, str)
              else StartRef.from_dict(raw_sr, project_id=project_id) if not isinstance(raw_sr, StartRef)
              else StartRef.from_dict(raw_sr.to_dict(), project_id=project_id))
    except Exception as exc:
        raise R41HandlerError("INVALID_START_REF", f"StartRef invalid: {exc}") from exc
    if sr.project_id != project_id:
        raise R41HandlerError("CROSS_PROJECT_START_REF", "StartRef project_id differs from project")

    expected_base = b.get("expected_base", b.get("base", "J@3200"))
    exp_label, exp_step = None, None
    if isinstance(expected_base, str):
        m = re.fullmatch(r"([^@\s]+)(?:@(\d+))?", expected_base.strip())
        if m:
            exp_label, exp_step = m.group(1), int(m.group(2)) if m.group(2) is not None else None
    elif isinstance(expected_base, Mapping) or isinstance(expected_base, StartRef):
        exp_label = expected_base.get("label") if isinstance(expected_base, Mapping) else expected_base.label
        exp_step = expected_base.get("step") if isinstance(expected_base, Mapping) else expected_base.step
    if exp_label is not None and sr.label != exp_label:
        raise R41HandlerError("WRONG_START_J", f"StartRef label {sr.label!r} != expected {exp_label!r}")
    if exp_step is not None and sr.step != exp_step:
        raise R41HandlerError("WRONG_START_J", f"StartRef step {sr.step} != expected {exp_step}")
    if sr.content_digest is None or sr.base_digest is None or sr.tokenizer_digest is None:
        raise R41HandlerError("START_REF_UNVERIFIED",
                              "StartRef must pin content_digest, base_digest and tokenizer_digest (no bare label pin)")

    model_dir = b.get("model_dir")
    adapter_dir = _adapter_dir_from_binding(b)
    adapter_decl = b.get("adapter_decl", nh.ADAPTER_MODE_WARM)
    info = nh.inspect_start_adapter(adapter_dir)
    if info["dir_digest"] != sr.content_digest and sr.content_digest not in info["weight_hashes"]:
        raise R41HandlerError("WRONG_START_J", "StartRef content_digest does not match J adapter bytes")
    if model_dir is not None:
        base_digest = student_ref(model_dir).content_digest
        if sr.base_digest != base_digest:
            raise R41HandlerError("WRONG_BASE", "StartRef base_digest differs from actual base model")
        nh._verify_adapter_base_for_warm(info, actual_base_digest=base_digest, base_dir=model_dir)
    else:
        binding_base = (info.get("binding") or {}).get("base_digest")
        if binding_base is None or binding_base != sr.base_digest:
            raise R41HandlerError("START_REF_UNVERIFIED", "cannot verify base_digest without model_dir or adapter binding")
        base_digest = sr.base_digest

    tok_digest = nh._tokenizer_obj_digest(tok)
    nh.verify_start_ref_pins(
        sr, base_digest=base_digest, tokenizer_digest=tok_digest,
        adapter_info=info, adapter_decl=adapter_decl)
    return {
        "sr": sr, "adapter_info": info, "adapter_dir": adapter_dir,
        "base_digest": base_digest, "tokenizer_digest": tok_digest, "adapter_decl": adapter_decl,
    }


def _upstream_outputs(ctx, node_id):
    up = _get(ctx, "upstream", {}) or {}
    if not isinstance(up, Mapping):
        return {}
    entry = up.get(node_id)
    if not isinstance(entry, Mapping):
        return {}
    st = entry.get("status")
    if st is not None and st != "SUCCEEDED":
        return {}
    out = entry.get("outputs")
    return out if isinstance(out, Mapping) else {}


def _resolve_ref_value(ctx, value, default_node=None, default_port=None):
    if isinstance(value, str):
        m = _REF_RE.fullmatch(value)
        if m and (value.startswith(("C_select.", "D1.", "D2.", "B1.", "C0.", "C25.", "C50."))):
            return _upstream_outputs(ctx, m.group(1)).get(m.group(2))
    if value is not None and not isinstance(value, str):
        return value
    if default_node and default_port:
        return _upstream_outputs(ctx, default_node).get(default_port)
    return None


def _fit_source_kwargs(b, inputs, allow_cpu_fixture):
    registry = b.get("registry")
    if registry is None and b.get("_service") is not None:
        registry = getattr(b["_service"], "registry", None) or getattr(b["_service"], "_registry", None)

    def _from_spec(spec):
        if not isinstance(spec, Mapping):
            raise R41HandlerError("D1_FIT_SPEC_INVALID", "independent FIT spec must be a dict")
        spec = dict(spec)
        allowed = {
            "fit_credentials", "view_ref", "credential", "fit_credential", "vid",
            "fit_asset", "fit_rows", "namespace", "mapping", "protected_credentials",
        }
        unknown = sorted(set(spec) - allowed)
        if unknown:
            raise R41HandlerError("UNKNOWN_PARAMETER", "unknown independent FIT spec keys", unknown=unknown)
        if "fit_credentials" in spec and spec["fit_credentials"] is not None:
            return {"fit_credentials": spec["fit_credentials"]}, True
        if spec.get("view_ref") is not None:
            return {"view_ref": spec["view_ref"], "fit_credential": spec.get("credential", spec.get("fit_credential"))}, True
        if spec.get("vid") is not None:
            return {"fit_credentials": [{
                "vid": spec["vid"], "credential": spec.get("credential", spec.get("fit_credential")),
                **({"mapping": spec["mapping"]} if spec.get("mapping") is not None else {}),
            }]}, True
        if spec.get("fit_rows") is not None or spec.get("fit_asset") is not None:
            if not allow_cpu_fixture:
                raise R41HandlerError("FIT_ADMISSION_REQUIRED",
                                      "in-memory D1 FIT rows require verified registry admission or server allow_cpu_fixture=True")
            return {"fit_rows": spec.get("fit_rows"), "fit_asset": spec.get("fit_asset")}, False
        raise R41HandlerError("D1_INDEPENDENT_FIT_REQUIRED", "independent FIT spec has no credentials/ViewRef/FIT rows")

    if b.get("d1_fit_credentials") is not None:
        return {"fit_credentials": b["d1_fit_credentials"]}, True
    if b.get("d1_view_ref") is not None:
        return {"view_ref": b["d1_view_ref"], "fit_credential": b.get("d1_fit_credential", b.get("fit_credential"))}, True
    if isinstance(b.get("d1_fit"), Mapping):
        return _from_spec(b["d1_fit"])
    for key in ("independent_fit", "d1_fit"):
        val = inputs.get(key)
        if val is None:
            continue
        if isinstance(val, Mapping):
            return _from_spec(val)
        if isinstance(val, (list, tuple)) and val and all(isinstance(x, Mapping) and ("view_ref" in x or "vid" in x) for x in val):
            return {"fit_credentials": list(val)}, True
        raise R41HandlerError("D1_FIT_SPEC_INVALID", f"ctx.inputs.{key} must carry FIT credentials or a FIT admission spec")
    if b.get("fit_rows") is not None or b.get("fit_asset") is not None:
        if not allow_cpu_fixture:
            raise R41HandlerError("FIT_ADMISSION_REQUIRED",
                                  "server fit_rows without registry credentials requires allow_cpu_fixture=True")
        return {"fit_rows": b.get("fit_rows"), "fit_asset": b.get("fit_asset")}, False
    # ctx.inputs['fit'] is the C FIT manifest pool: NEVER fall back to mining it.
    raise R41HandlerError(
        "D1_INDEPENDENT_FIT_REQUIRED",
        "D1 requires separately admitted FIT credentials/ViewRef (server binding or independent_fit input); "
        "C FIT input.fit pool is never reused for D1 mining")


def _load_frozen_student_cpu(b, model_dir, adapter_dir):
    import torch
    from peft import PeftModel
    from ..adapters.training import native_hf as nh

    loader = b.get("student_model_loader")
    if loader is not None:
        if not callable(loader):
            raise R41HandlerError("STUDENT_MODEL_INVALID", "student_model_loader must be callable")
        model = loader()
    else:
        base = nh.load_native_hf_base(
            str(model_dir), dtype="float32", load_quantization="none",
            device="cpu", check_profile_size=False)
        model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False, local_files_only=True)
    try:
        model.eval()
    except Exception as exc:
        raise R41HandlerError("STUDENT_MODEL_INVALID", f"student model eval failed: {exc}") from exc
    for p in model.parameters():
        p.requires_grad_(False)
    devices = {p.device.type for p in model.parameters()}
    if devices != {"cpu"}:
        raise R41HandlerError("D1_STUDENT_DEVICE_NOT_CPU",
                              f"D1 frozen student must be CPU-only in this handler, got {sorted(devices)}")
    return model


# ---------------------------------------------------------------------------
# D1 DAG handler: data.mine_fit_errors
# ---------------------------------------------------------------------------

def _execute_d1(b, ctx):
    from ..data.processing import preference as pd

    _call_check(ctx)
    inputs = _get(ctx, "inputs", {}) or {}
    if not isinstance(inputs, Mapping):
        raise R41HandlerError("INVALID_INPUT", "ctx.inputs must be a mapping")
    allow_cpu_fixture = b.get("allow_cpu_fixture", False)
    if type(allow_cpu_fixture) is not bool:
        raise R41HandlerError("INVALID_FLAG_TYPE", "server allow_cpu_fixture must be bool")

    policy = b.get("policy")
    if isinstance(policy, Mapping):
        try:
            policy = pd.BlindReviewPolicy(**dict(policy))
        except TypeError as exc:
            raise R41HandlerError("UNKNOWN_POLICY_PARAMETER", str(exc)) from exc
    policy = policy or pd.BlindReviewPolicy()
    if not isinstance(policy, pd.BlindReviewPolicy):
        raise R41HandlerError("POLICY_REQUIRED", "policy must be BlindReviewPolicy")

    reviewer = b.get("reviewer")
    if not callable(reviewer):
        raise R41HandlerError("REVIEWER_REQUIRED", "server-injected blind reviewer callable is required")

    raw_sel = _resolve_ref_value(ctx, inputs.get("selection"), D1_NODE_SELECT_PARENT, "decision")
    if raw_sel is None and isinstance(inputs.get("selection"), Mapping):
        raw_sel = inputs["selection"]
    if raw_sel is None or isinstance(raw_sel, str):
        raise R41HandlerError("SELECTION_DECISION_REQUIRED",
                              "D1 requires upstream C_select.decision (SelectionReceipt or tagged SelectionDecision)")

    p = _params_dict(ctx)
    d1_allowed = {
        "max_fit_per_direction", "target_pairs_per_direction",
        "d1_max_fit_per_direction", "d1_target_pairs_per_direction",
    }
    unknown = sorted(set(p) - d1_allowed)
    if unknown:
        raise R41HandlerError("UNKNOWN_PARAMETER", "unknown D1 node parameters refused", unknown=unknown)
    if "max_fit_per_direction" in p and "d1_max_fit_per_direction" in p and \
            canonical(p["max_fit_per_direction"]) != canonical(p["d1_max_fit_per_direction"]):
        raise R41HandlerError("AMBIGUOUS_PARAMETER", "max_fit_per_direction aliases disagree")
    if "target_pairs_per_direction" in p and "d1_target_pairs_per_direction" in p and \
            canonical(p["target_pairs_per_direction"]) != canonical(p["d1_target_pairs_per_direction"]):
        raise R41HandlerError("AMBIGUOUS_PARAMETER", "target_pairs_per_direction aliases disagree")
    max_fit = p.get("max_fit_per_direction", p.get("d1_max_fit_per_direction", b.get("max_fit_per_direction", 1000)))
    target_pairs = p.get("target_pairs_per_direction", p.get("d1_target_pairs_per_direction",
                                                            b.get("target_pairs_per_direction", 256)))
    if type(max_fit) is not int or not (1 <= max_fit <= 1000):
        raise R41HandlerError("INVALID_MAX_FIT_BUDGET", "max_fit_per_direction must be int in 1..1000")
    if type(target_pairs) is not int or not (1 <= target_pairs <= 256):
        raise R41HandlerError("D1_BUDGET_EXCEEDS_R41",
                              "target_pairs_per_direction must be int in 1..256 per R41 L2 budget")

    fit_kwargs, uses_registry_credentials = _fit_source_kwargs(b, inputs, allow_cpu_fixture)
    # Fail unadmitted raw in-memory FIT before loading any model weights.
    if not uses_registry_credentials and not allow_cpu_fixture:
        raise R41HandlerError("FIT_ADMISSION_REQUIRED", "D1 FIT lacks verified admission")

    raw_for_sr = b.get("start_ref")
    project_id = b.get("project_id") or (
        raw_for_sr.project_id if isinstance(raw_for_sr, StartRef)
        else raw_for_sr.get("project_id") if isinstance(raw_for_sr, Mapping)
        else inputs.get("project_id") if isinstance(inputs.get("project_id"), str) else None)
    if not isinstance(project_id, str) or not project_id:
        raise R41HandlerError("INVALID_PROJECT", "project_id required from server binding or StartRef")

    model_dir = _check_path_approved(b.get("model_dir"), b.get("_service"))
    tok = _load_tokenizer(b, model_dir)
    start = _verify_j_start(b, project_id, tok)
    sr = start["sr"]

    namespace = b.get("namespace")
    if namespace is None:
        namespace = raw_sel.namespace if hasattr(raw_sel, "namespace") else "d1_independent_fit"

    c_fit_exclusions = list(b.get("c_fit_exclusions") or ())
    if b.get("c_fit_rows") is not None:
        c_fit_exclusions.append(b["c_fit_rows"])
    if b.get("c_fit_asset") is not None:
        c_fit_exclusions.append(b["c_fit_asset"])
    forbid_sources = set(b.get("c_fit_source_digests") or ())
    if b.get("c_fit_source_digest") is not None:
        forbid_sources.add(b["c_fit_source_digest"])
    if b.get("c_fit_asset") is not None and isinstance(getattr(b["c_fit_asset"], "logical_digest", None), str):
        forbid_sources.add(b["c_fit_asset"].logical_digest)
    for d in forbid_sources:
        if not _is_hex64(d):
            raise R41HandlerError("INVALID_DIGEST", "c_fit_source_digests entries must be hex64")

    # If same-pool source digest was already declared, refuse before model load or review.
    # Full check after registry admission in mine_fit_errors also catches logical_digest aliases.
    model = _load_frozen_student_cpu(b, model_dir, start["adapter_dir"])
    max_new_tokens = b.get("max_new_tokens", 32)

    result = pd.mine_fit_errors(
        project_id=project_id, namespace=namespace, reviewer=reviewer, policy=policy,
        directions=("zh-my", "my-zh"), max_fit_per_direction=max_fit,
        target_pairs_per_direction=target_pairs,
        registry=b.get("registry") if uses_registry_credentials else None,
        allow_cpu_fixture=allow_cpu_fixture,
        c_fit_exclusions=c_fit_exclusions,
        other_exclusions=list(b.get("other_exclusions") or ()),
        selection_decision=raw_sel,
        start_adapter=start["adapter_dir"], start_ref=sr,
        student_model=model, tokenizer=tok,
        generation_controls={"do_sample": False, "max_new_tokens": max_new_tokens},
        forbid_fit_source_digests=sorted(forbid_sources),
        require_weights_verified=True,
        **fit_kwargs,
    )

    # Prove frozen in-memory student and untouched on-disk base/J sources.
    if result.provenance.get("weights_verified_during_mining") is not True or \
            result.provenance.get("model_weights_unchanged_verified") is not True:
        raise R41HandlerError("FROZEN_STUDENT_UNVERIFIED", "student weights were not verified frozen")
    from ..adapters.training import native_hf as nh
    from .df13_arms import student_ref
    adapter_after = nh.inspect_start_adapter(start["adapter_dir"])["dir_digest"]
    if adapter_after != start["adapter_info"]["dir_digest"]:
        raise R41HandlerError("D1_START_SOURCE_MUTATED", "J adapter files changed during D1 mining")
    if model_dir is not None and student_ref(model_dir).content_digest != start["base_digest"]:
        raise R41HandlerError("D1_BASE_SOURCE_MUTATED", "base model files changed during D1 mining")

    if result.status != "READY" or result.view is None:
        raise R41HandlerError(
            "INSUFFICIENT_PREFERENCE_PAIRS",
            "D1 blind review did not reach target clear pairs; never padded or forwarded to D2",
            result_status=result.status, reason=result.reason,
            shortfall_by_direction=dict(result.shortfall_by_direction),
            accounting=dict(result.accounting))

    view = result.view
    fit_raw = inputs.get("fit")
    try:
        fit_port = _canonical_value(fit_raw, "inputs.fit") if fit_raw is not None else None
    except R41HandlerError:
        fit_port = None
    if fit_port is None:
        fit_port = {
            "port_type": "DatasetManifest", "role": "FIT", "view": "FIT_SOURCE_MANIFEST",
            "fit_source_digest": view.fit_source_digest,
        }

    provenance = {
        "fit_source_digest": view.fit_source_digest,
        "fit_admission_digest": view.fit_admission_digest,
        "view_digest": view.digest,
        "student_model_digest": view.student_model_digest,
        "student_policy_state_digest": view.student_model_digest,
        "start_weights_digest": view.start_weights_digest,
        "start_ref_digest": view.start_ref_digest,
        "start_step": sr.step, "start_label": sr.label,
        "base_digest": start["base_digest"], "tokenizer_digest": start["tokenizer_digest"],
        "selection_digest": view.selection_digest,
        "selection_binding_kind": view.selection_binding_kind,
        "generation_digest": view.generation_digest,
        "review_policy_digest": view.review_policy_digest,
        "review_bundle_digest": view.review_bundle_digest,
        "weights_verified_during_mining": True,
        "model_weights_unchanged": True,
        "reviewer_authenticity": result.provenance.get("reviewer_authenticity"),
        "independent_human_certification": False,
        "holdout_read": False, "dev_replay_read": False,
    }
    return {
        "status": "READY",
        "fit": fit_port,
        "pairs": view.to_consumer_view(),
        "preference_view": view.to_dict(),
        "view_digest": view.digest,
        "mining": result.to_dict(),
        "admission": _canonical_value(result.admission, "admission"),
        "provenance": provenance,
        "training_authorized": False, "runnable": False, "candidate_only": True,
        "holdout_read": False,
    }


D1_NODE_SELECT_PARENT = "C_select"


def make_d1_handler(bindings=None, *, service=None, store=None):
    b = dict(bindings or {})
    b["_service"] = service
    b["_store"] = store

    def handler(ctx):
        return _execute_d1(b, ctx)

    handler.__name__ = "d1_mine_fit_errors_handler"
    handler.handler_contract = HANDLER_CONTRACT["d1"]
    return handler


# ---------------------------------------------------------------------------
# D2 DAG handler: training.preference_pair
# ---------------------------------------------------------------------------

def _coerce_preference_view(raw, b):
    from ..data.processing.preference import PreferenceView
    field_names = tuple(f.name for f in dc_fields(PreferenceView))
    if isinstance(raw, PreferenceView):
        return PreferenceView.from_dict(raw.to_dict())
    if isinstance(raw, Mapping):
        if isinstance(raw.get("preference_view"), Mapping):
            return _coerce_preference_view(raw["preference_view"], b)
        if set(field_names) <= set(raw):
            payload = {k: raw[k] for k in field_names}
            if "digest" in raw:
                payload["digest"] = raw["digest"]
            return PreferenceView.from_dict(payload)
        vd = raw.get("view_digest", raw.get("digest"))
        loader = b.get("preference_view_loader")
        if isinstance(vd, str) and _is_hex64(vd) and callable(loader):
            loaded = loader(vd)
            view = _coerce_preference_view(loaded, b)
            if view.digest != vd:
                raise R41HandlerError("PREFERENCE_VIEW_DIGEST_MISMATCH", "loaded PreferenceView digest mismatch")
            return view
        raise R41HandlerError(
            "PREFERENCE_VIEW_PAYLOAD_INCOMPLETE",
            "D2 requires full digest-pinned PreferenceView fields (from D1 preference_view output or loader); "
            "refusing to rebuild unverified view metadata from consumer rows alone")
    raise R41HandlerError("PREFERENCE_VIEW_REQUIRED", "D2 requires a PreferenceView input or D1.pairs upstream")


def _execute_d2(b, ctx):
    from ..adapters.training import preference_trl as pt

    _call_check(ctx)
    inputs = _get(ctx, "inputs", {}) or {}
    if not isinstance(inputs, Mapping):
        raise R41HandlerError("INVALID_INPUT", "ctx.inputs must be a mapping")
    p_raw = _params_dict(ctx)
    for k in ("allow_cpu_fixture", "approve_gpu", "model_dir", "adapter_dir", "output_dir", "output_root"):
        if k in p_raw:
            raise R41HandlerError("UNKNOWN_PARAMETER", f"server authority key {k} is forbidden in node parameters")

    # Pure alias/unknown/unconsumed mapping before any device admission or model load.
    sft_ov = p_raw.pop("sft_overrides", b.get("sft_overrides")) or {}
    cpo_ov = p_raw.pop("cpo_overrides", b.get("cpo_overrides")) or {}
    r41_s = p_raw.pop("r41_settings", b.get("d2_r41_settings")) if ("r41_settings" in p_raw or "d2_r41_settings" in b) else None
    mapped = pt.map_d2_parameters(p_raw, r41_settings=r41_s, sft_overrides=sft_ov, cpo_overrides=cpo_ov)

    max_steps_limit = b.get("d2_max_steps", pt.D2_R41_MAX_STEPS)
    max_draws_limit = b.get("d2_max_draws_per_arm", pt.D2_R41_MAX_DRAWS)
    if type(max_steps_limit) is not int or not (1 <= max_steps_limit <= pt.D2_R41_MAX_STEPS):
        raise R41HandlerError("INVALID_PARAMETER", "server d2_max_steps must be int in 1..64")
    if type(max_draws_limit) is not int or not (1 <= max_draws_limit <= pt.D2_R41_MAX_DRAWS):
        raise R41HandlerError("INVALID_PARAMETER", "server d2_max_draws_per_arm must be int in 1..512")
    # Budget guard before spec instantiation and before CUDA/model gates.
    steps_probe = [mapped["params"]["max_steps"]] if "max_steps" in mapped["params"] else [64]
    bs_probe = [mapped["params"]["effective_batch_size"]] if "effective_batch_size" in mapped["params"] else [8]
    for ov in (mapped["sft_overrides"], mapped["cpo_overrides"]):
        if not isinstance(ov, Mapping):
            raise R41HandlerError("INVALID_PARAMETER", "sft_overrides/cpo_overrides must be dicts")
        if "max_steps" in ov:
            steps_probe.append(ov["max_steps"])
        elif "preference_steps" in ov:
            steps_probe.append(ov["preference_steps"])
        if "effective_batch_size" in ov:
            bs_probe.append(ov["effective_batch_size"])
    for ms in steps_probe:
        if type(ms) is int and ms > max_steps_limit:
            raise pt.PreferenceTrainError(
                "LONG_TRAINING_BUDGET_REFUSED", "D2 max_steps exceeds R41 D2 budget ceiling",
                {"max_steps": ms, "limit": max_steps_limit})
    for bs in bs_probe:
        if type(bs) is int and bs >= 1 and max(steps_probe) * bs > max_draws_limit:
            raise pt.PreferenceTrainError(
                "LONG_TRAINING_BUDGET_REFUSED", "D2 draw budget exceeds R41 D2 ceiling",
                {"draws_upper": max(steps_probe) * bs, "limit": max_draws_limit})

    if b.get("run_simpo") or b.get("run_dpo"):
        raise R41HandlerError("D2_SEPARATE_METHOD_NOT_ADMITTED",
                              "SimPO/DPO remain separate non-primary statuses in R41 D2 handler")

    # Resolve server-owned model/adapter bindings and isolated attempt output root.
    service = b.get("_service")
    allow_cpu_fixture = b.get("allow_cpu_fixture", False)
    model_dir = _check_path_approved(b.get("model_dir"), service)
    adapter_dir_b = _check_path_approved(_adapter_dir_from_binding(b), service)
    run_dir = _get(ctx, "run_dir")
    if not isinstance(run_dir, str) or not run_dir:
        raise R41HandlerError("RUN_DIR_REQUIRED", "ctx.run_dir required to derive isolated attempt output_root")
    task_id = str(_get(ctx, "task_id", D2_TASK_ID) or D2_TASK_ID)
    attempt = int(_get(ctx, "attempt", 1) or 1)
    out_root = str(Path(run_dir).resolve() / "r41-preference-d2" / task_id / f"attempt-{attempt}")
    out_root = _check_path_approved(out_root, service)

    tok = _load_tokenizer(b, model_dir)

    raw_view = _resolve_ref_value(ctx, inputs.get("data"), D2_NODE_DATA_PARENT, "pairs")
    up_d1 = _upstream_outputs(ctx, D2_NODE_DATA_PARENT)
    if isinstance(raw_view, Mapping) and "records_json" not in raw_view and up_d1.get("preference_view") is not None:
        raw_view = up_d1["preference_view"]
    if inputs.get("preference_view") is not None:
        raw_view = inputs["preference_view"]
    view = _coerce_preference_view(raw_view, b)
    project_id = view.project_id
    if b.get("project_id") is not None and b["project_id"] != project_id:
        raise R41HandlerError("CROSS_PROJECT_VIEW", "server project_id differs from PreferenceView project_id")

    start = _verify_j_start({**b, "adapter_dir": adapter_dir_b}, project_id, tok)
    sr = start["sr"]
    if view.start_ref_digest is not None and view.start_ref_digest != sr.digest:
        raise R41HandlerError("START_REF_MISMATCH", "PreferenceView start_ref_digest differs from verified J StartRef")
    if view.start_mode == "adapter_warm_start" and view.start_weights_digest != start["adapter_info"]["dir_digest"]:
        raise R41HandlerError("START_WEIGHTS_MISMATCH", "PreferenceView start_weights_digest differs from J adapter dir")

    # Fail-closed device admission BEFORE building CPU specs or touching model loader/FS.
    # Queue binding is always derived from this job's parameters/lineage (never caller-supplied).
    dev_for_gate = mapped["params"].get("device", "cpu")
    job_q_binding = d2_job_queue_binding(
        mapped["params"], view_digest=view.digest, project_id=project_id,
        start_ref_digest=sr.digest, model_dir=model_dir, output_root=out_root)
    pt.check_preference_cuda_admission(
        dev_for_gate, approve_gpu=bool(b.get("approve_gpu", False)),
        queue_idle_probe=b.get("queue_idle_probe"), queue_idle_receipt=b.get("queue_idle_receipt"),
        queue_idle_binding=job_q_binding,
        queue_probe_max_age_seconds=b.get("queue_probe_max_age_seconds", 60.0),
        queue_id=b.get("queue_id"),
        live_admission_fn=b.get("live_admission_fn"), gpu_admission=b.get("gpu_admission"))

    compiled = pt.compile_d2_specs(
        p_raw, r41_settings=r41_s, sft_overrides=sft_ov, cpo_overrides=cpo_ov,
        max_steps_limit=max_steps_limit, max_draws_limit=max_draws_limit)
    if compiled["sft_spec"].device != "cpu" or compiled["cpo_spec"].device != "cpu":
        # Only reachable if admission gate were bypassed; defense in depth.
        raise pt.PreferenceTrainError("CUDA_NOT_ADMITTED", "non-CPU spec refused on unproven CUDA execution")

    train_kwargs = dict(
        model_dir=model_dir, tokenizer=tok,
        start_ref=sr, start_adapter=start["adapter_dir"],
        allow_cpu_fixture=bool(allow_cpu_fixture), approve_gpu=False,
        probe_pairs=b.get("probe_pairs"),
    )
    if b.get("base_loader") is not None:
        train_kwargs["base_loader"] = b["base_loader"]
    report_obj = pt.run_d2_comparison(
        view, output_root=out_root,
        params=compiled["params"], sft_overrides=compiled["sft_overrides"],
        cpo_overrides=compiled["cpo_overrides"], run_simpo=False, run_dpo=False,
        **train_kwargs)

    report = report_obj.to_dict()
    sft_rec = report["arms"]["chosen_only_sft"]["receipt"]
    cpo_rec = report["arms"]["cpo"]["receipt"]
    if sft_rec["spec_digest"] != compiled["sft_spec"].digest or \
            cpo_rec["spec_digest"] != compiled["cpo_spec"].digest:
        raise R41HandlerError("D2_CONSUMPTION_PROOF_MISMATCH",
                              "executed arm spec digests differ from precompiled mapped specs")
    if sft_rec["view_digest"] != view.digest or cpo_rec["view_digest"] != view.digest:
        raise R41HandlerError("D2_VIEW_LINEAGE_MISMATCH", "executed view digest differs from input PreferenceView")

    model_port_raw = inputs.get("model")
    try:
        model_port = _canonical_value(model_port_raw, "inputs.model") if model_port_raw is not None else sr.to_dict()
    except R41HandlerError:
        model_port = sr.to_dict()

    return {
        "report": report, "comparison": report, "model": model_port,
        "specs": {"chosen_only_sft": compiled["sft_spec"].to_dict(), "cpo": compiled["cpo_spec"].to_dict()},
        "view_digest": view.digest, "start_ref_digest": sr.digest,
        "budget": compiled["budget"],
        "gpu_status": "NOT_RUN", "execution_device": "cpu",
        "training_authorized": False, "runnable": False, "candidate_only": True,
        "holdout_read": False, "independent_eval_read": False,
    }


D2_NODE_DATA_PARENT = "D1"


def make_d2_handler(bindings=None, *, service=None, store=None):
    b = dict(bindings or {})
    b["_service"] = service
    b["_store"] = store

    def handler(ctx):
        return _execute_d2(b, ctx)

    handler.__name__ = "d2_preference_pair_handler"
    handler.handler_contract = HANDLER_CONTRACT["d2"]
    return handler


# ---------------------------------------------------------------------------
# Public registration surface for stock service coordinator wiring
# ---------------------------------------------------------------------------

def handlers(bindings=None, *, service=None, store=None):
    """Return sync DAG handler mapping for canonical handler names and capabilities."""
    d1 = make_d1_handler(bindings, service=service, store=store)
    d2 = make_d2_handler(bindings, service=service, store=store)
    return {
        D1_HANDLER_NAME: d1, D1_CAPABILITY: d1,
        D2_HANDLER_NAME: d2, D2_CAPABILITY: d2,
    }


def register(target=None, bindings=None, *, service=None, store=None):
    """Build and optionally register D1/D2 handlers into a server registry/table.

    ``target`` may be:
    - a mutable dict-like handler table (updated in place);
    - an object exposing ``register_handler(name, fn)``;
    - an object exposing a mutable ``.handlers`` / ``.dag_handlers`` mapping;
    - an ApplicationService instance (treated as ``service`` for bindings; any existing
      handler table attributes are populated if present, never monkeypatched globally);
    - ``None`` (pure factory; returns mappings for coordinator to install).

    Returns ``{"handlers", "handler_bindings", "handler_contract"}`` (all canonical-safe
    except the callables inside ``handlers``).
    """
    if service is None and target is not None and not isinstance(target, MutableMapping) and \
            not hasattr(target, "register_handler") and not hasattr(target, "handlers") and \
            not hasattr(target, "dag_handlers") and hasattr(target, "store"):
        service = target
        target = None

    hmap = handlers(bindings, service=service, store=store)
    canonical_names = (D1_HANDLER_NAME, D2_HANDLER_NAME)
    if target is not None:
        if isinstance(target, MutableMapping) or hasattr(target, "__setitem__"):
            for name, fn in hmap.items():
                target[name] = fn
        elif hasattr(target, "register_handler") and callable(target.register_handler):
            for name in canonical_names:
                target.register_handler(name, hmap[name])
        elif hasattr(target, "handlers") and isinstance(getattr(target, "handlers"), MutableMapping):
            for name, fn in hmap.items():
                target.handlers[name] = fn
        else:
            raise R41HandlerError("REGISTRY_TARGET_UNSUPPORTED",
                                  "target must be a mutable mapping or expose register_handler(name, fn)")

    if service is not None:
        for attr in ("dag_handlers", "handlers"):
            table = getattr(service, attr, None)
            if isinstance(table, dict):
                for name, fn in hmap.items():
                    table[name] = fn

    return {
        "handlers": hmap,
        "handler_bindings": handler_bindings(),
        "handler_contract": handler_contract(),
    }


# Backwards/convenience aliases for coordinator discovery.
make_handlers = handlers
make_dag_handlers = handlers
d1_handler = make_d1_handler
d2_handler = make_d2_handler
