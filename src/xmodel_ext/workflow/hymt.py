"""Hy-MT Native HF bilingual SFT, J warm-start and exact checkpoint resume.

R6 06C integrates #97 (``62a2f60``) native chat-template/EOS boundary, FP16 LoRA and
NF4 double-quant QLoRA loaders, reload verification and admission boundaries with
R6 ``EffectiveConfig + StartRef -> TrainReceipt + Adapter`` and 06A/07B durable
execution boundaries. ``EffectiveConfig`` never grants run authority; real GPU runs
require explicit approval, typed-registry FIT admission, live 07A admission, V100
queue idle (read-only probe) and a 07B physical device lease, and execute in a worker
subprocess (never inside the API process).

Importing this module never imports torch or touches CUDA. Legacy #97 server-recipe
entrypoints remain for compatibility; new R6 plans call ``train_native_hf`` (in a
worker subprocess via ``launch_native_hf_worker`` or ``make_dag_handler``).
"""
import argparse
from collections import Counter
import gc
import hashlib
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import unicodedata

from ..contracts import DIRECTIONS, canonical, digest, loads, require
from ..adapters.training.native_hf import (
    ADAPTER_MODE_BASE,
    ADAPTER_MODE_WARM,
    ATTN,
    MLP,
    PROFILES as NH_PROFILES,
    SEVEN_PROJECTIONS,
    TARGET_GROUPS as TARGETS,
    Adapter,
    DirectionalSampler,
    NativeHFContractError,
    NativeHFResult,
    NativeHFRunRejected,
    StartRefVerificationError,
    SnapshotCorruptionError,
    TrainReceipt,
    encode_translation,
    execute_native_hf_attempt,
    load_and_verify_native_hf_terminal,
    load_training_checkpoint,
    lr_at,
    make_native_hf_terminal_verifier,
    make_lr_scheduler,
    normalize_legacy_params,
    resolve_hymt_params,
    run_native_hf_steps,
    sentence_loss,
    train_native_hf,
)
from .service import ApplicationService, _atomic_write_json as write

ROLES = ("FIT", "DEV_SELECTION", "RETENTION")
PROFILES = {"1.8b": ("fp16-lora", 8), "7b": ("nf4-double-fp16-qlora", 12)}
DEFAULTS = dict(rank=16, alpha=32, targets="attention", lr=0.00005, seed=42,
                steps=2, accumulation=4, max_length=512, max_new_tokens=256, attempt=1)
HANDLER_NAME = "native_hf.train"
HANDLER_OUTPUT_SCHEMA = "xmodel.r6.native-hf-task-output.v1"

verify_native_hf_terminal = load_and_verify_native_hf_terminal

__all__ = [
    "ROLES", "ATTN", "MLP", "TARGETS", "PROFILES", "DEFAULTS", "SEVEN_PROJECTIONS",
    "HANDLER_NAME", "HANDLER_OUTPUT_SCHEMA", "ADAPTER_MODE_BASE", "ADAPTER_MODE_WARM",
    "TrainReceipt", "Adapter", "NativeHFResult", "NativeHFRunRejected", "NativeHFContractError",
    "StartRefVerificationError", "SnapshotCorruptionError", "DirectionalSampler",
    "train_native_hf", "execute_native_hf_attempt", "resolve_hymt_params", "sentence_loss",
    "lr_at", "encode", "encode_translation", "load_training_checkpoint",
    "load_and_verify_native_hf_terminal", "verify_native_hf_terminal",
    "make_native_hf_terminal_verifier", "compile_hymt_effective_config",
    "parse_r41_hymt_settings", "make_dag_handler", "launch_native_hf_worker",
    "options", "rows_for", "audit", "prepare", "batches", "base_model", "fit_adapter",
    "evaluate", "compare", "run", "directory", "recipe", "execute", "verify", "install", "main",
]


# ---------------------------------------------------------------------------
# Legacy #97 recipe planning / admission helpers (kept compatible; seed=0 allowed)
# ---------------------------------------------------------------------------


def options(cfg):
    keys = set(cfg) - set(DEFAULTS)
    common = {"project", "model", "profile"}
    require(keys in (common | {"pilot"}, common | set(ROLES)), "invalid recipe fields")
    require(cfg["profile"] in PROFILES, "unsupported profile")
    p = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    for key, upper in dict(rank=128, alpha=512, seed=2**31 - 1, steps=1000000,
                           accumulation=256, max_length=4096, max_new_tokens=1024,
                           attempt=1000000).items():
        require(type(p[key]) is int and (0 <= p[key] if key == "seed" else 1 <= p[key]) <= upper,
                "invalid " + key)
    require(p["accumulation"] % 2 == 0, "even accumulation required for both directions")
    require(isinstance(p["lr"], (int, float)) and not isinstance(p["lr"], bool)
            and math.isfinite(p["lr"]) and 0 < p["lr"] <= 0.01, "invalid lr")
    p["lr"] = float(p["lr"])
    require(p["targets"] in TARGETS, "invalid targets")
    require("pilot" not in cfg or p["steps"] <= 10, "pilot smoke only")
    return p


def rows_for(service, cfg):
    pid = cfg["project"]
    if "pilot" in cfg:
        from .df13_arms import PILOT_FILES, SEALED_FILE
        from ..data._legacy_jsonl import read_rows, check_data
        root = service.asset(cfg["pilot"])
        for name in ["manifest.json", *PILOT_FILES.values()]:
            require(not (root / name).is_symlink(), "pilot symlink")
        require((root / SEALED_FILE).is_file(), "sealed marker missing")
        counts = recipe(root / "manifest.json")["row_counts"]
        rows = {}
        for role, name in PILOT_FILES.items():
            records = read_rows(root / name)
            require(check_data(records)["role_counts"] == {role: len(records)}
                    and len(records) == counts[role], "pilot role/count mismatch")
            rows[role] = records
        return rows
    from ..data.typed_registry import load_startup_training_admission_from_env
    from ..data.processing import check_partitions
    reg = service._dataset_registry(pid)
    load_startup_training_admission_from_env(reg)
    rows, assets = {}, []
    for role in ROLES:
        require(type(cfg[role]) is list and cfg[role], "missing " + role)
        rows[role] = []
        for item in cfg[role]:
            if role == "FIT":
                require(type(item) is dict and set(item) == {"vid", "credential", "mapping"},
                        "FIT version, credential and mapping required")
                asset = reg.load_typed_for_training(pid, **item)
            else:
                with reg._db() as db:
                    manifest = reg._typed_manifest(db, pid, item)
                require(digest(manifest) == item and manifest["asset"]["role"] == role,
                        "evaluation role mismatch")
                asset = reg.load_typed(pid, item)
            require(asset.kind == "translation" and asset.role == role, "translation role mismatch")
            assets.append(asset)
            rows[role].extend(asset.rows)
    check_partitions(assets)
    return rows


def audit(rows):
    known, seen, counts = {}, set(), {}
    for role in ROLES:
        counts[role] = dict(Counter(r["direction"] for r in rows[role]))
        require(set(counts[role]) == DIRECTIONS, "both directions required for " + role)
        for r in rows[role]:
            values = [" ".join(unicodedata.normalize("NFKC", r[k]).casefold().split())
                      for k in ("source", "target")]
            require(all(values), "empty translation")
            key = (r["direction"], values[0])
            require(key not in seen, "duplicate directional source")
            seen.add(key)
            for tag in [("id", r["id"]), *(("text", v) for v in values),
                        *(("family", f) for f in r.get("ancestor_families", []))]:
                require(known.setdefault(tag, role) == role, "cross-role leakage")
            if "group" in r:
                require(known.setdefault(("group", r["group"]), role) == role, "group leakage")
    return counts


def encode(tok, row, limit, train):
    """#97 exact live chat-template prompt/target/EOS encoding (shared implementation)."""
    return encode_translation(tok, row, limit, train)


def prepare(service, cfg):
    from .df13_arms import student_ref
    p = options(cfg)
    service.store.project(cfg["project"])
    model = service.asset(cfg["model"])
    ref = student_ref(model)
    rows = rows_for(service, cfg)
    route, minimum = PROFILES[cfg["profile"]]
    body = dict(schema="hymt.zh-my.v1", project=cfg["project"], profile=cfg["profile"],
                route=route, minimum_free_gib=minimum, parameters=p, counts=audit(rows),
                scope="PILOT_ONLY" if "pilot" in cfg else "ADMITTED_FIT",
                model_digest=ref.content_digest, tokenizer_digest=ref.tokenizer_digest,
                data={k: digest(v) for k, v in rows.items()}, recipe_digest=digest(cfg),
                implementation=digest({str(file.relative_to(Path(__file__).parents[1])):
                    file.read_text(encoding="utf8") for file in sorted(Path(__file__).parents[1].rglob("*.py"))}))
    return {**body, "plan_id": digest(body)}, model, rows


def batches(fit, p):
    """Legacy #97 balanced draw batches (kept for schedule tests / inspection)."""
    rng = random.Random(p["seed"])
    pools = [[i for i, row in enumerate(fit) if row["direction"] == d] for d in sorted(DIRECTIONS)]
    queues = [[], []]
    for _ in range(p["steps"]):
        batch = []
        for j in range(p["accumulation"]):
            i = j % 2
            if not queues[i]:
                queues[i] = pools[i].copy()
                rng.shuffle(queues[i])
            batch.append(queues[i].pop())
        yield batch


def base_model(path, profile):
    """FP16 LoRA / NF4 double-quant QLoRA loader on CUDA device 0 (shared loader)."""
    require(profile in PROFILES, "unsupported profile")
    from ..adapters.training.native_hf import load_native_hf_base
    lq = "nf4" if profile == "7b" else "none"
    return load_native_hf_base(str(path), dtype="float16", load_quantization=lq,
                               profile=profile, device="cuda")


def fit_adapter(base, plan, fit, encoded, out, update):
    """Legacy #97 adapter fit using the shared Native HF loop (no duplicate loop).

    Consumes rank/alpha/targets/lr/steps/accumulation/seed/max_length plus optional
    loss_weights/warmup_steps/end_lr/clip/max_grad_norm via ``normalize_legacy_params``.
    """
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import set_seed
    from ..adapters.training import _files

    out = Path(out)
    require(not out.exists(), "existing adapter output directory")
    p = normalize_legacy_params(plan["parameters"], plan["profile"])
    base.config.use_cache = False
    if plan["profile"] == "7b":
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    set_seed(p["seed"])
    lcfg = LoraConfig(task_type="CAUSAL_LM", r=p["rank"], lora_alpha=p["alpha"],
                      lora_dropout=p["dropout"], target_modules=list(p["target_modules"]), bias="none")
    model = get_peft_model(base, lcfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()
    params = []
    for name, v in model.named_parameters():
        if v.requires_grad:
            if v.dtype != torch.float32:
                v.data = v.data.float()
            require("lora_" in name and v.dtype == torch.float32, "FP32 adapters only")
            params.append(v)
    require(params, "no trainable parameters")
    trainable_names = [n for n, param in model.named_parameters() if param.requires_grad]
    for suffix in p["target_modules"]:
        require(any(f".{suffix}.lora_" in n for n in trainable_names),
                f"missing trainable projection {suffix}")

    optimizer = torch.optim.AdamW(params, lr=p["learning_rate"],
                                  weight_decay=p["weight_decay"], foreach=False)
    scheduler = make_lr_scheduler(optimizer, p, p["max_steps"])
    base_param = next(base.parameters())
    dev_type = base_param.device.type
    dtype_actual = ("float16" if base_param.dtype == torch.float16 else
                    "bfloat16" if base_param.dtype == torch.bfloat16 else "float32")
    scaler_enabled = dev_type == "cuda" and dtype_actual == "float16"
    scaler = torch.amp.GradScaler("cuda" if dev_type == "cuda" else "cpu",
                                  init_scale=256., enabled=scaler_enabled)
    sampler = DirectionalSampler(fit, seed=p["seed"],
                                 per_direction_per_step=p["per_direction_per_step"])

    loop_out = run_native_hf_steps(
        model, optimizer, scheduler, scaler, sampler, p, encoded, fit, device_type=dev_type,
        dtype_actual=dtype_actual)
    cum_sup = 0
    for row in loop_out["loss_history"]:
        cum_sup += int(row["supervised_tokens"])
        update("TRAIN", step=int(row["step"]), loss=float(row["loss"]),
               supervised_tokens=cum_sup)
    require(cum_sup == loop_out["segment_tokens"], "legacy supervised token total mismatch")
    require(all(torch.isfinite(v).all().item() for v in params), "nonfinite adapter")
    require(any(v.detach().count_nonzero().item() for n, v in model.named_parameters()
                if "lora_B." in n), "unchanged adapter")
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    require((out / "adapter_model.safetensors").is_file(), "missing adapter weights")
    artifact_digest = digest(_files(out))
    summary = sampler.summary()
    return dict(steps=p["max_steps"], supervised_tokens=int(loop_out["segment_tokens"]),
                unique_rows=summary["unique_rows"], retries=0,
                trainable=sum(v.numel() for v in params), adapter_digest=artifact_digest,
                loss_weights=p["loss_weights"], loss_weighting=p["loss_weighting"],
                target_modules=list(p["target_modules"]), cursor=summary["cursor"],
                draws_per_direction=summary["draws_per_direction"],
                repeat_draw_rate=summary["repeat_draw_rate"],
                lr_schedule={"type": p["lr_scheduler_type"], "peak_lr": p["learning_rate"],
                             "warmup_steps": p["warmup_steps"], "end_lr": p["end_lr"]})


def evaluate(model, tok, rows, p, update, arm):
    import torch
    from sacrebleu.metrics import CHRF
    scorer = CHRF(word_order=2)
    report = {}
    model.eval()
    with torch.inference_mode():
        for role in ROLES[1:]:
            report[role] = {}
            for direction in sorted(DIRECTIONS):
                refs, preds, cut = [], [], 0
                subset = [r for r in rows[role] if r["direction"] == direction]
                for i, r in enumerate(subset):
                    if i % 16 == 0:
                        update(arm, role=role, direction=direction, completed=i, total=len(subset))
                    x = torch.tensor([encode(tok, r, p["max_length"], False)], device="cuda")
                    y = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                       do_sample=False, num_beams=1, max_new_tokens=p["max_new_tokens"],
                                       eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id,
                                       return_dict_in_generate=False, use_cache=True)[0, x.size(1):].tolist()
                    cut += int(tok.eos_token_id not in y)
                    preds.append(tok.decode(y, skip_special_tokens=True).strip())
                    refs.append(r["target"])
                report[role][direction] = dict(n=len(refs), empty=preds.count(""), truncated=cut,
                                               corpus=scorer.corpus_score(preds, [refs]).score,
                                               output_digest=digest(preds),
                                               sentence=sum(scorer.sentence_score(a, [b]).score
                                                            for a, b in zip(preds, refs)) / len(refs))
    return report


def compare(before, after):
    delta = {}
    for role in ROLES[1:]:
        delta[role] = {}
        for d in sorted(DIRECTIONS):
            a, b = before[role][d], after[role][d]
            require(a["n"] == b["n"] > 0, "unmatched evaluation")
            delta[role][d] = {k: b[k] - a[k] for k in ("corpus", "sentence", "empty", "truncated")}
    return dict(M0=before, M1=after, delta=delta, metric="chrF++",
                semantic="UNVERIFIED", adoption="NOT_DETERMINED", holdout_read=False)


def run(plan, path, rows, out, update):
    """Legacy #97 bounded smoke pipeline (M0 eval, fit, verified reload, M1 eval)."""
    from importlib.metadata import version
    from .gpu_slot import slot
    from .df13_cuda import attach_adapter
    from .df13_arms import student_ref
    from ..adapters.training import _files
    import torch
    from transformers import AutoTokenizer, set_seed

    profile = plan["profile"]
    packages = ["torch", "peft", "transformers", "accelerate", "sacrebleu"]
    if profile == "7b":
        packages.append("bitsandbytes")
    versions = {k: version(k) for k in packages}
    p = plan["parameters"]
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    require(tok.chat_template and type(tok.eos_token_id) is int, "missing model template/EOS")
    encoded = [encode(tok, row, p["max_length"], True) for row in rows["FIT"]]
    with slot(plan["minimum_free_gib"] * 1024**3) as gpu:
        require(tuple(gpu["capability"]) >= (7, 0), "requires SM70 or newer")
        write(out / "environment.json", dict(packages=versions, gpu=gpu))
        torch.cuda.reset_peak_memory_stats()
        set_seed(p["seed"])
        update("LOAD_M0")
        base = base_model(path, profile)
        before = evaluate(base, tok, rows, p, update, "M0")
        write(out / "M0.json", before)
        del base
        gc.collect()
        torch.cuda.empty_cache()
        update("LOAD_FIT")
        set_seed(p["seed"])
        adapter = out / "adapter"
        train = fit_adapter(base_model(path, profile), plan, rows["FIT"], encoded, adapter, update)
        write(out / "training.json", train)
        gc.collect()
        torch.cuda.empty_cache()
        update("RELOAD")
        require(digest(_files(adapter)) == train["adapter_digest"], "adapter changed")
        model = attach_adapter(base_model(path, profile), adapter)
        from peft import get_peft_model_state_dict
        from safetensors.torch import load_file
        saved = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
        loaded = get_peft_model_state_dict(model)
        require(bool(saved) and set(saved) == set(loaded) and
                all(torch.equal(v, loaded[k].detach().cpu()) for k, v in saved.items()),
                "reloaded adapter differs from saved weights")
        del saved, loaded
        after = evaluate(model, tok, rows, p, update, "M1")
        require(student_ref(path).content_digest == plan["model_digest"], "model changed")
        result = dict(plan_id=plan["plan_id"], training=train, peak_bytes=torch.cuda.max_memory_allocated(),
                      **compare(before, after))
        write(out / "ledger.json", result, exclusive=True)
        update("COMPLETE", result=result)


def directory(service, pid):
    service.store.project(pid)
    return service.root / "hymt" / pid


def recipe(path):
    return loads(Path(path).read_text(encoding="utf8"))


def execute(service, cfg, approval=None):
    plan, path, rows = prepare(service, cfg)
    folder = directory(service, plan["project"])
    key = plan["plan_id"]
    if approval is None:
        write(folder / (digest(cfg) + ".json"), plan)
        return plan
    require(approval == key and recipe(folder / (digest(cfg) + ".json")) == plan,
            "plan changed or not approved")
    out = folder / key
    out.mkdir(parents=True, exist_ok=False)
    write(out / "plan.json", plan)

    def update(state, **fields):
        write(out / "status.json", dict(state=state, pid=os.getpid(), plan_id=key, **fields))
    update("PREFLIGHT")
    try:
        run(plan, path, rows, out, update)
    except BaseException as exc:
        update("FAILED", error=type(exc).__name__)
        raise
    return recipe(out / "status.json")


def verify(folder, plan):
    from ..adapters.training import _files
    ledger = recipe(folder / "ledger.json")
    state = recipe(folder / "status.json")
    require(state["state"] == "COMPLETE" and recipe(folder / "plan.json") == plan
            and state["plan_id"] == ledger["plan_id"] == plan["plan_id"]
            and ledger == state["result"] and ledger["training"] == recipe(folder / "training.json")
            and ledger["training"]["steps"] == plan["parameters"]["steps"]
            and ledger["M0"] == recipe(folder / "M0.json")
            and ledger["delta"] == compare(ledger["M0"], ledger["M1"])["delta"]
            and digest(_files(folder / "adapter")) == ledger["training"]["adapter_digest"],
            "ledger or adapter changed")
    return state


# ---------------------------------------------------------------------------
# R6 06C: R41 settings -> EffectiveConfig, admitted FIT, DAG handler, subprocess
# ---------------------------------------------------------------------------


def compile_hymt_effective_config(recipe_dict=None, device="V100", *, profile="1.8b",
                                  overrides=None, project_id=None, backend_options=None,
                                  model=None, environment=None):
    """Compile ``hymt_hf`` EffectiveConfig (runnable/training_authorized remain False)."""
    from ..adapters.training.config import compile_effective_config
    rec = dict(recipe_dict or {})
    rec.setdefault("profile", profile)
    return compile_effective_config(
        rec, device, backend="hymt_hf", overrides=overrides, project_id=project_id,
        model=model, environment=environment,
        backend_options=({"profile": profile} if backend_options is None else backend_options))


def parse_r41_hymt_settings(settings, *, profile="1.8b", device="V100", project_id=None,
                            max_length=None):
    """Translate frozen R41 ``settings`` (r41.json) into EffectiveConfig + run metadata.

    Every R41 settings key is explicitly accounted for; unknown keys are rejected.
    ``projections=7`` maps to all seven QKVO+MLP LoRA targets; ``per_direction_per_step``
    maps to even total draws ``gradient_accumulation_steps = 2 * per_direction``.
    """
    if not isinstance(settings, dict):
        raise NativeHFContractError("R41_SETTINGS_INVALID", "settings must be a dict")
    known = {
        "adapter", "rank", "alpha", "projections", "dtype", "seed", "steps", "snapshots",
        "per_direction_per_step", "loss_weights", "peak_lr", "warmup_steps", "end_lr",
        "decay", "clip", "dropout", "weight_decay", "max_length",
    }
    unknown = sorted(set(settings) - known)
    if unknown:
        raise NativeHFContractError("R41_SETTINGS_UNKNOWN_KEY",
                                    "unsupported R41 settings keys: " + ", ".join(unknown))
    dtype_raw = settings.get("dtype", "fp16")
    dtype = {"fp16": "float16", "float16": "float16"}.get(dtype_raw)
    if dtype is None:
        raise NativeHFContractError("R41_SETTINGS_DTYPE", f"unsupported R41 dtype {dtype_raw!r}")
    proj = settings.get("projections", 7)
    if proj == 7:
        targets_kw = {"targets": "all"}
    elif isinstance(proj, list):
        targets_kw = {"target_modules": list(proj)}
    elif isinstance(proj, str):
        targets_kw = {"targets": proj}
    else:
        raise NativeHFContractError("R41_SETTINGS_PROJECTIONS",
                                    "projections must be 7, a projection list or group name")
    pdir = settings.get("per_direction_per_step", 8)
    if type(pdir) is not int or pdir < 1:
        raise NativeHFContractError("R41_SETTINGS_PDIR", "per_direction_per_step must be positive int")
    schedule = settings.get("decay", "cosine")
    if schedule not in ("cosine", "linear", "constant"):
        raise NativeHFContractError("R41_SETTINGS_DECAY", f"unsupported decay {schedule!r}")
    rec = {
        "profile": profile, "rank": settings.get("rank", 32), "alpha": settings.get("alpha", 64),
        "dtype": dtype, "seed": settings.get("seed", 0), "max_steps": settings.get("steps", 4),
        "learning_rate": settings.get("peak_lr", 1e-5), "warmup_steps": settings.get("warmup_steps", 0),
        "lr_scheduler_type": schedule, "max_grad_norm": float(settings.get("clip", 1)),
        # Floats, not ints: the consumption verifier compares these with the values the
        # PEFT config actually consumed (0.0), and 0 != 0.0 under its exact-type check.
        "dropout": float(settings.get("dropout", 0)), "weight_decay": float(settings.get("weight_decay", 0)),
        "gradient_accumulation_steps": 2 * pdir, "per_direction_per_step": pdir,
        "loss_weights": settings.get("loss_weights", {"zh-my": 0.75, "my-zh": 0.25}),
        "loss_weighting": "mean_of_sentence_means", "max_length": max_length or settings.get("max_length", 512),
        "load_quantization": NH_PROFILES[profile]["load_quantization"],
        **targets_kw,
    }
    if schedule != "constant":
        rec["end_lr"] = settings.get("end_lr", settings.get("peak_lr", 1e-5))
    eff = compile_hymt_effective_config(rec, device, profile=profile, project_id=project_id)
    snaps = settings.get("snapshots", [])
    if type(snaps) not in (list, tuple) or any(type(x) is not int or x <= 0 for x in snaps):
        raise NativeHFContractError("R41_SETTINGS_SNAPSHOTS", "snapshots must be positive int list")
    return {
        "effective_config": eff, "adapter_mode": settings.get("adapter", ADAPTER_MODE_WARM),
        "snapshot_steps": sorted(set(snaps)), "settings_digest": digest(settings),
        "source": "r41_settings_explicit_translation",
    }


def make_dag_handler(bindings=None, *, service=None, store=None, launch_fn=None):
    """Build a server-owned task handler ``handler(ctx) -> canonical outputs dict``.

    Coordinator serially registers the returned callable in server handler tables
    (e.g. name ``native_hf.train``). Never trusts caller-supplied arbitrary paths:
    model_dir/output_dir come from server ``bindings`` or ``service.asset`` under
    ``approved_roots``; attempt output directory is derived from
    ``(run_dir, task_id, attempt)``. CUDA work runs in a child process via
    ``launch_native_hf_worker``; CPU fixtures run locally and are labelled CPU_FIXTURE.
    """
    b = dict(bindings or {})

    def _ctx_get(ctx, name, default=None):
        if isinstance(ctx, dict):
            return ctx.get(name, default)
        return getattr(ctx, name, default)

    def handler(ctx):
        run_id = _ctx_get(ctx, "run_id")
        task_id = _ctx_get(ctx, "task_id")
        attempt = _ctx_get(ctx, "attempt", 1)
        run_dir = Path(_ctx_get(ctx, "run_dir")).resolve()
        ctx_inputs = _ctx_get(ctx, "inputs", {}) or {}
        ctx_params = _ctx_get(ctx, "parameters", {}) or {}
        ctx_check = _ctx_get(ctx, "check")
        if ctx_check is not None:
            ctx_check()

        eff_raw = b.get("effective_config") or ctx_inputs.get("effective_config") or ctx_params.get("effective_config")
        require(eff_raw is not None, "effective_config required for native_hf.train handler")
        from ..contracts.studio import EffectiveConfig, StartRef
        eff = EffectiveConfig.from_dict(eff_raw)
        sr_raw = b.get("start_ref") if "start_ref" in b else (
            ctx_inputs.get("start_ref", ctx_params.get("start_ref")))

        allow_cpu_fixture = bool(b.get("allow_cpu_fixture", False))
        task_parent = run_dir / "native-hf"
        task_parent.mkdir(parents=True, exist_ok=True)
        out_dir = task_parent / f"{task_id}" / f"attempt-{int(attempt)}"

        model_dir = b.get("model_dir")
        if model_dir is None:
            cand = ctx_inputs.get("model_dir")
            if cand is not None and service is not None:
                model_dir = str(service.asset(str(cand)))
        adapter_dir = b.get("adapter_dir")
        if adapter_dir is None and ctx_inputs.get("adapter_dir") is not None and service is not None:
            adapter_dir = str(service.asset(str(ctx_inputs["adapter_dir"])))
        resume_from = b.get("resume_from")
        if resume_from is None and ctx_inputs.get("resume_from") is not None and service is not None:
            resume_from = str(service.asset(str(ctx_inputs["resume_from"])))

        fit_credentials = b.get("fit_credentials")
        fit_rows = b.get("fit_rows")
        common_kwargs = dict(
            model_dir=model_dir, adapter_dir=adapter_dir, resume_from=resume_from,
            output_dir=str(out_dir), run_id=f"{run_id}:{task_id}:{attempt}"[:128],
            approve_gpu=bool(b.get("approve_gpu", False)), allow_cpu_fixture=allow_cpu_fixture,
            zero_update=bool(b.get("zero_update", False)),
            adapter_mode=b.get("adapter_mode"), expected_base_digest=b.get("expected_base_digest"),
            service=service, store=store or (getattr(service, "store", None) if service else None),
            device_uuid=b.get("device_uuid"), job_id=b.get("job_id"), owner=b.get("owner"),
            capability_snapshot=b.get("capability_snapshot"),
            snapshot_steps=tuple(b.get("snapshot_steps", ())),
            snapshot_every=b.get("snapshot_every"), stop_after_steps=b.get("stop_after_steps"),
            max_repeats_per_row=b.get("max_repeats_per_row"), stratum_key=b.get("stratum_key"),
            namespace=b.get("namespace"), check=ctx_check,
        )
        if allow_cpu_fixture:
            res = execute_native_hf_attempt(
                eff, sr_raw, fit_rows=fit_rows, fit_credentials=fit_credentials,
                queue_idle_probe=b.get("queue_idle_probe"), **common_kwargs)
            if res["status"] == "COMPLETE" and res["exit_code"] == 0:
                nt = load_and_verify_native_hf_terminal(
                    out_dir, expected_config_digest=eff.identity, require_complete=True)
            else:
                code = (res.get("failure") or {}).get("code") or res["status"]
                raise RuntimeError(f"native_hf handler attempt failed ({code}); evidence at {out_dir}")
            receipt_d, adapter_d = res["result"]["receipt_dict"], res["result"]["adapter_dict"]
            nt_handle = res["native_terminal"]
        else:
            probe_fn = b.get("queue_idle_probe")
            if probe_fn is None and service is not None:
                svc_p = getattr(service, "queue_idle_probe", None)
                if callable(svc_p):
                    probe_fn = svc_p
            if probe_fn is None or not callable(probe_fn):
                raise ValueError(
                    "QUEUE_IDLE_PROBE_REQUIRED: CUDA make_dag_handler requires an explicit "
                    "queue_idle_probe callable or server-injected service.queue_idle_probe")
            qid = b.get("queue_id")
            from ..contracts.studio import StartRef
            sr_obj = None
            if sr_raw is not None:
                sr_obj = (StartRef.parse(sr_raw, project_id=eff.project_id).to_dict()
                          if isinstance(sr_raw, str) else
                          StartRef.from_dict(sr_raw, project_id=eff.project_id).to_dict())
            job_keys = (
                "model_dir", "adapter_dir", "resume_from", "output_dir", "run_id",
                "approve_gpu", "allow_cpu_fixture", "zero_update", "adapter_mode",
                "expected_base_digest", "device_uuid", "job_id", "owner",
                "capability_snapshot", "snapshot_steps", "snapshot_every",
                "stop_after_steps", "max_repeats_per_row", "stratum_key", "namespace",
            )
            job = {k: common_kwargs[k] for k in job_keys if common_kwargs.get(k) is not None}
            job["effective_config"] = eff.to_dict()
            job["start_ref"] = sr_obj
            # Production FIT credentials never enter the job mapping (job.json): they
            # are handed to the launcher as an in-memory argument.
            if fit_rows is not None:
                job["fit_rows"] = fit_rows
            job["snapshot_steps"] = list(job.get("snapshot_steps", ()))
            job = loads(canonical(job).decode("utf-8"))
            launch_credentials = None if allow_cpu_fixture else fit_credentials
            state_root = Path(service.root if service is not None else b["state_root"]).resolve()
            approved_roots = [str(r) for r in (service.approved_roots if service is not None
                                              else b.get("approved_roots", ()))]
            if b.get("job_dir"):
                job_dir = Path(b["job_dir"]) / f"{task_id}-{int(attempt)}"
            else:
                job_dir = run_dir / "native-hf-jobs" / f"{task_id}-attempt-{int(attempt)}"
            from . import df13_cuda as _dfc
            max_age_val = _dfc.validate_queue_probe_max_age(
                b.get("queue_probe_max_age_seconds", _dfc.DEFAULT_QUEUE_PROBE_MAX_AGE_SECONDS))
            if launch_fn is not None:
                launched = launch_fn(job, state_root=state_root, approved_roots=approved_roots,
                                     work_dir=job_dir, queue_idle_probe=probe_fn, queue_id=qid,
                                     queue_probe_max_age_seconds=max_age_val,
                                     fit_credentials=launch_credentials)
            else:
                launched = launch_native_hf_worker(
                    job, state_root=state_root, approved_roots=approved_roots,
                    work_dir=job_dir, approve_gpu=bool(b.get("approve_gpu", False)),
                    queue_idle_probe=probe_fn, queue_id=qid,
                    queue_probe_max_age_seconds=max_age_val, fit_credentials=launch_credentials)
            if not launched["ok"]:
                raise RuntimeError("native_hf worker subprocess failed: " + launched["status"] +
                                   f"; log={launched['log_path']}")
            # Re-verify child terminal on disk authoritatively (never trust launch_fn/return dict alone).
            child_out = Path(job["output_dir"])
            nt = load_and_verify_native_hf_terminal(
                child_out, expected_config_digest=eff.identity, require_complete=True)
            receipt_d = nt.get("receipt")
            adapter_d = nt.get("adapter")
            if not isinstance(receipt_d, dict) or not isinstance(adapter_d, dict):
                raise RuntimeError("native_hf worker COMPLETE terminal lacks receipt/adapter")
            nt_file = child_out / "native-terminal.json"
            nt_raw = nt_file.read_bytes()
            nt_handle = {"path": nt_file.name, "bytes": len(nt_raw),
                         "sha256": hashlib.sha256(nt_raw).hexdigest()}
            launch_qev = launched.get("queue_idle_evidence")
            launch_qev = dict(launch_qev) if isinstance(launch_qev, dict) else {}

        adm_block = nt.get("admission") if isinstance(nt, dict) and isinstance(nt.get("admission"), dict) else {}
        q_receipt = adm_block.get("queue_idle_receipt") if isinstance(adm_block.get("queue_idle_receipt"), dict) else {}
        q_info = adm_block.get("queue_idle") if isinstance(adm_block.get("queue_idle"), dict) else None
        if allow_cpu_fixture:
            queue_idle_ev_out = None
        elif q_receipt or q_info or launch_qev:
            queue_idle_ev_out = {
                "idle": (q_receipt.get("idle") if q_receipt else (q_info or {}).get("idle")),
                "receipt_digest": (q_receipt.get("receipt_digest") if q_receipt else None),
                "receipt_file_sha256": launch_qev.get("receipt_file_sha256"),
                "queue_idle_source": adm_block.get("queue_idle_source"),
                "executed_in_parent": launch_qev.get("executed_in_parent"),
                "worker_rechecked_scheduler": adm_block.get("worker_rechecked_scheduler"),
                "queue_probe_max_age_seconds": launch_qev.get("queue_probe_max_age_seconds"),
            }
        else:
            queue_idle_ev_out = None

        return {
            "schema": HANDLER_OUTPUT_SCHEMA, "status": "COMPLETE",
            "receipt": receipt_d, "adapter": adapter_d,
            "train_receipt": receipt_d["training_receipt"],
            "artifact_digest": adapter_d["artifact_digest"],
            "receipt_digest": receipt_d["digest"],
            "adapter_record_digest": adapter_d["digest"],
            "effective_config_digest": eff.identity, "base_digest": receipt_d["base_digest"],
            "evidence_scope": receipt_d["evidence_scope"],
            "native_terminal": {"filename": nt_handle["path"], "sha256": nt_handle["sha256"],
                                "bytes": nt_handle["bytes"]} if isinstance(nt_handle, dict) and "path" in nt_handle else None,
            "queue_idle": q_info,
            "queue_idle_evidence": queue_idle_ev_out,
            "training_authorized": False, "candidate_only": True,
        }

    handler.__name__ = HANDLER_NAME
    return handler


FORBIDDEN_JOB_QUEUE_KEYS = frozenset({
    "queue_idle_probe", "queue_idle", "queue_idle_receipt", "queue_idle_receipt_sha256",
    "queue_probe_max_age_seconds",
})

# Production FIT credentials never enter job.json. The launching parent hands them to
# the isolated worker over a parent-owned stdin pipe; the worker reads them once with
# the explicit CLI flag and keeps them in memory only.
FIT_CREDENTIALS_STDIN_SCHEMA = "xmodel.r6.fit-credentials-stdin.v1"
MAX_FIT_CREDENTIALS_STDIN_BYTES = 256 * 1024


def fit_credentials_stdin_payload(fit_credentials):
    """Canonical stdin-pipe payload for production FIT credentials (never written to disk)."""
    if not isinstance(fit_credentials, list) or not fit_credentials or \
            any(type(item) is not dict or not item for item in fit_credentials):
        raise ValueError("FIT_CREDENTIALS_INVALID: fit_credentials must be a non-empty list of objects")
    raw = canonical({"schema": FIT_CREDENTIALS_STDIN_SCHEMA, "fit_credentials": fit_credentials}) + b"\n"
    if len(raw) > MAX_FIT_CREDENTIALS_STDIN_BYTES:
        raise ValueError("FIT_CREDENTIALS_TOO_LARGE: fit_credentials stdin payload exceeds 256 KiB")
    return raw


def read_fit_credentials_stdin(stream):
    """Read and validate the one-shot credential payload from a binary stdin stream."""
    raw = stream.read(MAX_FIT_CREDENTIALS_STDIN_BYTES + 1)
    if len(raw) > MAX_FIT_CREDENTIALS_STDIN_BYTES:
        raise ValueError("FIT_CREDENTIALS_TOO_LARGE: fit_credentials stdin payload exceeds 256 KiB")
    try:
        obj = loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError("FIT_CREDENTIALS_STDIN_INVALID: credential stdin payload is not JSON") from exc
    if type(obj) is not dict or set(obj) != {"schema", "fit_credentials"} or \
            obj.get("schema") != FIT_CREDENTIALS_STDIN_SCHEMA:
        raise ValueError("FIT_CREDENTIALS_STDIN_INVALID: unexpected credential stdin envelope")
    fit_credentials_stdin_payload(obj["fit_credentials"])
    return obj["fit_credentials"]


def _job_start_ref_digest(job_dict, eff_project_id):
    from ..contracts.studio import StartRef
    raw = job_dict.get("start_ref")
    if raw is None:
        return None, None
    pid = eff_project_id or job_dict.get("project_id") or (
        raw.get("project_id") if isinstance(raw, dict) else None)
    sr = StartRef.parse(raw, project_id=pid) if isinstance(raw, str) else StartRef.from_dict(raw, project_id=pid)
    return sr.digest, sr.project_id


def launch_native_hf_worker(job, *, state_root, approved_roots=(), work_dir, approve_gpu=False,
                            python_executable=None, timeout=None, extra_env=None,
                            queue_idle_probe=None, queue_id=None, queue_probe_max_age_seconds=60.0,
                            fit_credentials=None):
    """Spawn a controlled ``python -m xmodel_ext.workflow.hymt --job ...`` child process.

    For CUDA jobs the parent executes ``queue_idle_probe`` ONCE read-only BEFORE
    spawning (never serialized into ``job.json``). The bound probe receipt and job
    evidence are written into ``work_dir`` and the receipt path + exact file sha256
    are passed via controlled parent argv (``--queue-probe-json`` /
    ``--queue-probe-sha256``). The worker verifies the receipt and never re-queries
    the external scheduler. Never modifies any existing V100 queue.

    Production ``fit_credentials`` are never written to ``job.json``: credentials
    supplied through the keyword or found in the job mapping travel to the worker
    over the parent-owned stdin pipe (``--fit-credentials-stdin``) and stay in memory.
    """
    if not isinstance(job, dict):
        raise ValueError("job must be a dict")
    bad_q = sorted(set(job) & FORBIDDEN_JOB_QUEUE_KEYS)
    if bad_q:
        raise ValueError("QUEUE_IDLE_FORBIDDEN_IN_JOB_JSON: forbidden job keys " + ", ".join(bad_q))
    from . import df13_cuda as _dfc_max
    max_age_val = _dfc_max.validate_queue_probe_max_age(queue_probe_max_age_seconds)
    clean_job = loads(canonical(job).decode("utf-8"))
    inline_credentials = clean_job.pop("fit_credentials", None)
    if fit_credentials is None:
        fit_credentials = inline_credentials
    elif inline_credentials is not None and \
            canonical(inline_credentials) != canonical(fit_credentials):
        raise ValueError("AMBIGUOUS_FIT_CREDENTIAL_SOURCE: job fit_credentials disagree with launch argument")
    credential_payload = None
    if fit_credentials is not None:
        credential_payload = fit_credentials_stdin_payload(fit_credentials)
    is_cuda_job = not bool(clean_job.get("allow_cpu_fixture", False))
    receipt = None
    binding = None
    if queue_id is not None:
        if not isinstance(queue_id, str) or not queue_id or len(queue_id) > 128:
            raise ValueError("queue_id must be non-empty string <=128 chars")
        clean_job["queue_id"] = queue_id

    if is_cuda_job:
        from ..workflow import df13_cuda
        from ..contracts.studio import EffectiveConfig
        if queue_idle_probe is None or not callable(queue_idle_probe):
            raise ValueError(
                "QUEUE_IDLE_PROBE_REQUIRED: CUDA launch_native_hf_worker requires an explicit "
                "read-only queue_idle_probe callable executed once in the parent before Popen")
        eff_obj = EffectiveConfig.from_dict(clean_job["effective_config"])
        sr_dig, sr_pid = _job_start_ref_digest(clean_job, eff_obj.project_id)
        pid_eff = eff_obj.project_id or clean_job.get("project_id") or sr_pid
        binding = df13_cuda.queue_idle_probe_binding(
            effective_config_digest=eff_obj.identity, project_id=pid_eff,
            start_ref_digest=sr_dig, model_dir=clean_job.get("model_dir"),
            output_dir=clean_job.get("output_dir"))
        # Executed ONCE here in parent; busy raises before writing job.json or spawning.
        receipt = df13_cuda.run_queue_idle_probe_once(
            queue_idle_probe, binding=binding, queue_id=queue_id)
        if receipt["idle"] is not True:
            raise ValueError("GPU_QUEUE_NOT_IDLE: parent queue probe reported busy before worker launch")

    job_dir = Path(work_dir).resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    job_file = job_dir / "job.json"
    job_raw = canonical(clean_job) + b"\n"
    with job_file.open("xb") as stream:
        stream.write(job_raw)
        stream.flush()
        os.fsync(stream.fileno())

    exe = str(python_executable or sys.executable)
    argv = [exe, "-m", "xmodel_ext.workflow.hymt", "--job", str(job_file),
            "--state", str(Path(state_root).resolve())]
    for r in approved_roots:
        argv.extend(["--approved-root", str(r)])
    if approve_gpu:
        argv.append("--approve-gpu")

    queue_evidence = None
    if is_cuda_job:
        receipt_path = job_dir / "queue-idle-probe-receipt.json"
        receipt_raw = canonical(receipt) + b"\n"
        receipt_sha = hashlib.sha256(receipt_raw).hexdigest()
        with receipt_path.open("xb") as rstream:
            rstream.write(receipt_raw)
            rstream.flush()
            os.fsync(rstream.fileno())
        queue_evidence = {
            "schema": "xmodel.r6.queue-idle-probe-evidence.v1",
            "receipt_path": str(receipt_path), "receipt_file_sha256": receipt_sha,
            "receipt_digest": receipt["receipt_digest"], "receipt": receipt,
            "binding": binding, "executed_in_parent": True, "parent_pid": os.getpid(),
            "worker_rechecked_scheduler": False,
            "queue_probe_max_age_seconds": max_age_val,
            "job_file_sha256": hashlib.sha256(job_raw).hexdigest(),
            "job_path": str(job_file),
            "fit_credentials_channel": ("STDIN_PIPE_NOT_PERSISTED"
                                        if credential_payload is not None else None),
        }
        ev_path = job_dir / "queue-idle-probe-evidence.json"
        ev_raw = canonical(queue_evidence) + b"\n"
        with ev_path.open("xb") as estream:
            estream.write(ev_raw)
            estream.flush()
            os.fsync(estream.fileno())
        argv.extend(["--queue-probe-json", str(receipt_path), "--queue-probe-sha256", receipt_sha,
                     "--queue-probe-max-age", str(max_age_val)])

    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[2])
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_dir + (os.pathsep + prev_pp if prev_pp else "")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if extra_env:
        for k, v in dict(extra_env).items():
            env[str(k)] = str(v)

    log_path = job_dir / "worker.log"
    if credential_payload is not None:
        argv.append("--fit-credentials-stdin")
    with log_path.open("xb") as logf:
        try:
            proc = subprocess.Popen(
                argv, shell=False,
                stdin=(subprocess.PIPE if credential_payload is not None else subprocess.DEVNULL),
                stdout=logf, stderr=subprocess.STDOUT,
                cwd=str(job_dir), env=env, start_new_session=(os.name != "nt"),
                creationflags=(getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0))
        except OSError as exc:
            return {"ok": False, "returncode": -1, "status": "LAUNCH_FAILED",
                    "error": type(exc).__name__, "argv": argv, "job_dir": str(job_dir),
                    "log_path": str(log_path), "terminal": None, "queue_idle_evidence": queue_evidence}
        if credential_payload is not None:
            # One-shot in-memory handoff; a child that exits before reading simply
            # reports its own failure through the log/terminal below.
            try:
                proc.stdin.write(credential_payload)
                proc.stdin.flush()
                proc.stdin.close()
            except OSError:
                pass
            credential_payload = None
            fit_credentials = None
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # Never kill external processes; terminate only our own child worker on timeout.
            proc.terminate()
            try:
                rc = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait(timeout=10)

    out_dir = clean_job.get("output_dir")
    terminal = None
    status = "WORKER_NO_TERMINAL"
    if out_dir and Path(out_dir).is_dir() and (Path(out_dir) / "native-terminal.json").is_file():
        try:
            terminal = load_and_verify_native_hf_terminal(
                out_dir, require_complete=(True if rc == 0 else False))
            status = terminal["status"]
        except Exception as exc:
            status = "TERMINAL_VERIFICATION_FAILED:" + type(exc).__name__
    ok = (rc == 0 and status == "COMPLETE" and terminal is not None)
    return {
        "ok": ok, "returncode": rc, "status": status, "argv": argv,
        "job_dir": str(job_dir), "log_path": str(log_path), "terminal": terminal,
        "queue_idle_evidence": queue_evidence,
        "receipt": (terminal or {}).get("receipt") if ok else None,
        "adapter": (terminal or {}).get("adapter") if ok else None,
    }


# ---------------------------------------------------------------------------
# Opt-in #97 server recipe HTTP route (only when XMODEL_EXT_HYMT_RECIPE configured)
# ---------------------------------------------------------------------------


def install(app, service):
    config = os.getenv("XMODEL_EXT_HYMT_RECIPE")
    if not config:
        return
    config = str(Path(config).resolve(strict=True))
    cfg = recipe(config)
    options(cfg)
    route = "/api/v1/projects/{project_id}/hymt"

    def current(pid):
        from fastapi import HTTPException
        if cfg["project"] != pid:
            raise HTTPException(404)
        root = directory(service, pid)
        file = root / (digest(cfg) + ".json")
        if not file.is_file():
            raise HTTPException(409, "prepare the server recipe first")
        plan = recipe(file)
        key = plan.pop("plan_id")
        require(key == digest(plan) and plan["recipe_digest"] == digest(cfg), "stale plan")
        return {**plan, "plan_id": key}, root / key

    @app.get(route)
    def status(project_id: str):
        from fastapi import HTTPException  # noqa: F401
        plan, folder = current(project_id)
        status_file = folder / "status.json"
        state = recipe(status_file) if status_file.exists() else {
            "state": "SUBMITTED" if folder.with_suffix(".log").exists() else "PLANNED"}
        if state["state"] == "COMPLETE":
            state = verify(folder, plan)
        if state["state"] not in {"PLANNED", "SUBMITTED", "COMPLETE", "FAILED"} and os.name == "posix":
            try:
                os.kill(state["pid"], 0)
            except ProcessLookupError:
                state["state"] = "INTERRUPTED"
        return dict(plan=plan, status=state)

    @app.post(route, status_code=202)
    def start(project_id: str, body: dict):
        from fastapi import HTTPException
        plan, folder = current(project_id)
        require(body == {"approve_gpu": True, "plan_id": plan["plan_id"]}
                and body["approve_gpu"] is True, "explicit approval required")
        require(recipe(config) == cfg and not folder.exists(), "changed or existing run")
        cmd = [sys.executable, "-m", "xmodel_ext.workflow.hymt", "--state", str(service.root),
               "--recipe", config, "--approve-gpu", plan["plan_id"]]
        for root in service.approved_roots:
            cmd.extend(["--approved-root", str(root)])
        log = folder.with_suffix(".log")
        try:
            stream = log.open("xb")
        except FileExistsError:
            raise HTTPException(409, "already submitted")
        try:
            with stream:
                child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            write(folder / "status.json", dict(state="FAILED", error="LAUNCH_FAILED"))
            raise

        def reap():
            if child.wait() and not (folder / "status.json").exists():
                write(folder / "status.json", dict(state="FAILED", error="PLAN_OR_WORKER_FAILED"))
        threading.Thread(target=reap, daemon=True).start()
        return {"plan_id": plan["plan_id"]}


def _cli_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True)
    parser.add_argument("--approved-root", action="append", default=[])
    parser.add_argument("--recipe")
    parser.add_argument("--job", help="canonical JSON Native HF worker job file")
    parser.add_argument("--queue-probe-json", "--queue-probe-receipt", dest="queue_probe_json",
                        help="controlled local queue-idle probe receipt JSON file")
    parser.add_argument("--queue-probe-sha256", default=None,
                        help="expected sha256 of exact probe receipt file bytes (parent-bound)")
    parser.add_argument("--queue-probe-max-age", "--queue-probe-max-age-seconds", dest="queue_probe_max_age",
                        default=None,
                        help="launcher-controlled queue probe receipt max age seconds in (0, 3600]")
    parser.add_argument("--fit-credentials-stdin", action="store_true",
                        help="read production FIT credentials once from the parent-owned stdin pipe "
                             "(never from job.json on disk)")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--approve-gpu", nargs="?", const=True, default=False,
                         metavar="PLAN_ID")
    actions.add_argument("--verify", metavar="PLAN_ID")
    args = parser.parse_args()
    service = ApplicationService(args.state, approved_roots=args.approved_root)

    if args.job:
        if args.queue_probe_json is None and args.queue_probe_sha256 is not None:
            raise ValueError("QUEUE_PROBE_SHA256_REQUIRES_FILE: --queue-probe-sha256 given without --queue-probe-json")
        if args.queue_probe_json is not None and args.queue_probe_sha256 is None:
            raise ValueError("QUEUE_PROBE_SHA256_REQUIRED: --queue-probe-json requires parent-bound --queue-probe-sha256")
        from . import df13_cuda as _dfc_cli
        if args.queue_probe_max_age is not None:
            try:
                raw_m = float(str(args.queue_probe_max_age).strip())
            except Exception as exc:
                raise ValueError("QUEUE_PROBE_TTL_INVALID: --queue-probe-max-age must be numeric seconds") from exc
            max_age_val = _dfc_cli.validate_queue_probe_max_age(raw_m)
        else:
            max_age_val = _dfc_cli.validate_queue_probe_max_age(
                _dfc_cli.DEFAULT_QUEUE_PROBE_MAX_AGE_SECONDS)
        job_path = Path(args.job).resolve(strict=True)
        job = loads(job_path.read_text(encoding="utf-8"))
        if not isinstance(job, dict):
            raise ValueError("job file must contain a JSON object")
        forbidden_q = sorted(set(job) & FORBIDDEN_JOB_QUEUE_KEYS)
        if forbidden_q:
            raise ValueError("QUEUE_IDLE_FORBIDDEN_IN_JOB_JSON: cannot pass queue idle claims in job.json: " +
                             ", ".join(forbidden_q))
        allowed_job = {
            "effective_config", "start_ref", "model_dir", "fit_rows", "fit_credentials",
            "adapter_dir", "start_checkpoint", "resume_from", "output_dir", "run_id",
            "namespace", "project_id", "approve_gpu", "allow_cpu_fixture", "zero_update",
            "adapter_mode", "expected_base_digest", "device_uuid", "job_id", "owner",
            "capability_snapshot", "snapshot_steps", "snapshot_every", "stop_after_steps",
            "max_repeats_per_row", "stratum_key", "gradient_checkpointing", "queue_id",
        }
        unknown = sorted(set(job) - allowed_job)
        if unknown:
            raise ValueError("unknown job fields: " + ", ".join(unknown))

        queue_receipt_obj = None
        if args.queue_probe_json is not None:
            rp = Path(args.queue_probe_json).expanduser().resolve(strict=True)
            if not rp.is_file() or rp.is_symlink() or rp.stat().st_size > 512 * 1024:
                raise ValueError("QUEUE_PROBE_FILE_INVALID: probe receipt must be regular non-symlink file <=512KiB")
            raw_probe = rp.read_bytes()
            actual_sha = hashlib.sha256(raw_probe).hexdigest()
            exp_sha = str(args.queue_probe_sha256).strip().lower()
            if len(exp_sha) != 64 or any(c not in "0123456789abcdef" for c in exp_sha):
                raise ValueError("QUEUE_PROBE_SHA256_INVALID: expected sha256 must be 64 lowercase hex chars")
            if actual_sha != exp_sha:
                raise ValueError("QUEUE_PROBE_SHA256_MISMATCH: receipt file bytes do not match parent sha256")
            try:
                queue_receipt_obj = loads(raw_probe.decode("utf-8"))
            except Exception as exc:
                raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: invalid receipt JSON") from exc
            if not isinstance(queue_receipt_obj, dict):
                raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: receipt JSON must be an object")

        job = dict(job)
        job["service"] = service
        # Explicit CLI flag is required for CUDA approval even if file claims approve_gpu.
        job["approve_gpu"] = bool(args.approve_gpu is True)
        if args.fit_credentials_stdin:
            if job.get("fit_credentials") is not None:
                raise ValueError(
                    "AMBIGUOUS_FIT_CREDENTIAL_SOURCE: job.json already carries fit_credentials; "
                    "use --fit-credentials-stdin or job.json, not both")
            job["fit_credentials"] = read_fit_credentials_stdin(sys.stdin.buffer)
        if queue_receipt_obj is not None:
            # Passed via controlled file transport, never from job.json; engine verifies binding/TTL/idle.
            job["queue_idle_receipt"] = queue_receipt_obj
            job["queue_idle_probe"] = None
        # Controlled CLI TTL (validated (0, 3600]) passed as Python kwarg, never via job.json.
        job["queue_probe_max_age_seconds"] = max_age_val
        result = execute_native_hf_attempt(**job)
        nt_path = Path(job["output_dir"]) / "native-terminal.json"
        nt = load_and_verify_native_hf_terminal(nt_path.parent) if nt_path.is_file() else None
        print(canonical({"status": result["status"], "exit_code": result["exit_code"],
                         "terminal": nt}).decode())
        raise SystemExit(0 if result["exit_code"] == 0 and result["status"] == "COMPLETE" else
                         max(1, min(255, int(result["exit_code"]))))

    if (args.queue_probe_json is not None or args.queue_probe_sha256 is not None or
            args.queue_probe_max_age is not None or args.fit_credentials_stdin):
        raise ValueError("--queue-probe-*/--fit-credentials-stdin require --job worker mode")
    if not args.recipe:
        raise ValueError("either --job or --recipe required")
    cfg = recipe(args.recipe)
    if args.verify:
        plan, _, _ = prepare(service, cfg)
        require(plan["plan_id"] == args.verify, "plan changed")
        result = verify(directory(service, plan["project"]) / args.verify, plan)
    else:
        if args.approve_gpu is True:
            raise ValueError("legacy --approve-gpu requires explicit PLAN_ID value")
        approval = args.approve_gpu if isinstance(args.approve_gpu, str) else None
        result = execute(service, cfg, approval)
    print(canonical(result).decode())


def main():
    _cli_main()


if __name__ == "__main__":
    main()
