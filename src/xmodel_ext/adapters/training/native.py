"""Bounded zero-start native SFT route, terminal/failure receipts and evidence.

Shares the single TRL SFTTrainer + PEFT LoRA engine (no second engine). The DF13
route is explicitly NEW_ATTEMPT_ONLY: fresh attempt root, zero-start training,
atomic+exclusive receipts, mandatory server-side artifact verification and
NEW_ATTEMPT_ONLY recovery (no in-place resume of partial/interrupted attempts).

CPU execution is supported for real local regression evidence and labelled CPU;
nothing here touches a GPU or device at import and CPU runs never claim V100/GPU
validation. Sealed INDEPENDENT_EVAL is never opened by this module.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib.metadata as importlib_metadata
from math import isfinite
import os
from pathlib import Path, PurePosixPath
import platform
import tempfile
import time

from ...contracts import (ExportReceipt, TrainingReceipt, canonical, digest,
                          loads, require, record_identity)
from . import (TrainingSpec, _files, _parameter_digest, prompt_completion_ids,
               seal_checkpoint, trainable_layout_digest, verify_checkpoint)

RECOVERY_POLICY = "NEW_ATTEMPT_ONLY"
TOKEN_MEASURE = "SUPERVISED_NEXT_TOKEN_POSITIONS"
NATIVE_TERMINAL_FILENAME = "native-terminal.json"
NATIVE_FAILURE_FILENAME = "failure.json"
TERMINAL_SCOPE = "DF13_NATIVE_TERMINAL_RECEIPT"

EXIT_OK = 0
EXIT_CONTRACT = 2
EXIT_TRAINING = 3
EXIT_NONFINITE = 4
EXIT_OOM = 5
EXIT_RELOAD_MISMATCH = 6
EXIT_PARTIAL = 10
EXIT_INTERRUPTED = 130

CATEGORY_EXIT_CODES = {
    "CONTRACT": EXIT_CONTRACT,
    "TRAINING_CONTRACT": EXIT_TRAINING,
    "TRAINING": EXIT_TRAINING,
    "NONFINITE": EXIT_NONFINITE,
    "OOM": EXIT_OOM,
    "RELOAD_MISMATCH": EXIT_RELOAD_MISMATCH,
    "PARTIAL": EXIT_PARTIAL,
    "INTERRUPTED": EXIT_INTERRUPTED,
}


class NativeAttemptError(ValueError):
    """Bounded native attempt failure with stable failure code, category and exit code."""

    def __init__(self, code, category, message, *, exit_code=None, partial=None):
        self.code = str(code)
        self.category = str(category)
        self.exit_code = int(exit_code if exit_code is not None
                             else CATEGORY_EXIT_CODES.get(category, EXIT_TRAINING))
        self.partial = dict(partial or {})
        super().__init__(message)


def _sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _valid_sha256(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(ch in "0123456789abcdef" for ch in value))


def _torch_dtype(dtype):
    import torch
    return {"float32": torch.float32, "float16": torch.float16,
            "bfloat16": torch.bfloat16}[dtype]


def write_exclusive_bytes(path, raw):
    """Atomically and exclusively publish bytes via fsync + hard-link create.

    Never overwrites an existing path (raises ValueError); readers never observe a
    partially written target file. Linking fails atomically if a concurrent writer
    won publication.
    """
    path = Path(path)
    require(path.parent.is_dir(), "receipt parent directory required")
    require(type(raw) is bytes and len(raw) > 0, "non-empty receipt bytes required")
    if path.exists() or path.is_symlink():
        raise ValueError("receipt artifact already exists: " + path.name)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-receipt-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp_name, str(path))
        except FileExistsError:
            raise ValueError("exclusive receipt already exists: " + path.name) from None
        if os.name != "nt":
            try:
                dfd = os.open(str(path.parent), os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError:
                pass
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return {"path": path.name, "bytes": len(raw), "sha256": _sha256_bytes(raw)}


def write_exclusive_json(path, payload):
    raw = canonical(payload) + b"\n"
    return write_exclusive_bytes(path, raw)


def check_batch_label_mask(input_ids, labels, expected_batch):
    """Exact per-sample input/label prefix equality and -100 padding guard."""
    ii = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
    ll = labels.tolist() if hasattr(labels, "tolist") else list(labels)
    if not (isinstance(ii, list) and isinstance(ll, list) and
            len(ii) == len(expected_batch) and len(ll) == len(expected_batch)):
        raise NativeAttemptError("LABEL_MASK_MISMATCH", "TRAINING_CONTRACT",
                                 "micro-batch label denominator mismatch", exit_code=EXIT_TRAINING)
    for row_ids, row_labels, (exp_ids, exp_labels) in zip(ii, ll, expected_batch, strict=True):
        ids = list(row_ids)
        lbl = list(row_labels)
        ok = (len(ids) == len(lbl) and len(ids) >= len(exp_ids) and
              ids[:len(exp_ids)] == list(exp_ids) and
              lbl[:len(exp_labels)] == list(exp_labels) and
              all(x == -100 for x in lbl[len(exp_labels):]) and
              all(lbl[k] == -100 or lbl[k] == ids[k] for k in range(len(lbl))))
        if not ok:
            raise NativeAttemptError("LABEL_MASK_MISMATCH", "TRAINING_CONTRACT",
                                     "training micro-batch labels diverge from fixed sample mask",
                                     exit_code=EXIT_TRAINING)
    return True


def label_mask_regression(tokenizer, rows, *, max_length, render_prompt):
    """Fixed-sample prompt/completion/EOS label masking regression (CPU, pure tokenization)."""
    require(isinstance(rows, (list, tuple)) and bool(rows), "label regression rows required")
    sup_counts, lengths = [], []
    for r in rows:
        prompt = render_prompt(r)
        completion = r["target"]
        ids, lbl = prompt_completion_ids(tokenizer, prompt, completion, max_length)
        p_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        require(len(ids) == len(lbl) and p_len == sum(1 for x in lbl if x == -100),
                "prompt mask position count mismatch")
        require(lbl[:p_len] == [-100] * p_len and all(x != -100 for x in lbl[p_len:]),
                "prompt must be masked and completion unmasked")
        require(lbl[p_len:] == ids[p_len:] and lbl[-1] == tokenizer.eos_token_id and
                ids[-1] == tokenizer.eos_token_id, "EOS boundary supervision mismatch")
        sup = sum(1 for x in lbl if x != -100)
        require(sup > 0, "empty supervision row")
        sup_counts.append(sup)
        lengths.append(len(ids))
    return {"scope": "FIXED_SAMPLE_LABEL_MASK_REGRESSION", "passed": True,
            "rows": len(rows), "supervised_per_row": sup_counts,
            "sequence_lengths": lengths, "max_length": max_length,
            "prompt_positions_masked": True, "padded_positions_masked": True,
            "eos_boundary_supervised": True}


def planned_accumulation_schedule(rows, tokenizer, *, max_length, max_steps,
                                  gradient_accumulation_steps=1, render_prompt):
    """Exact sequential-cyclic supervised-token schedule for micro-batch accumulation.

    Micro-batch j (batch size 1) presents row rows[j % N]; one epoch of length
    max_steps*g avoids partial-accumulation epoch flushes, so every optimizer step
    receives exactly g micro-batches.
    """
    require(type(max_steps) is int and max_steps > 0, "invalid max_steps")
    require(type(gradient_accumulation_steps) is int and
            1 <= gradient_accumulation_steps <= 64, "invalid gradient_accumulation_steps")
    g = gradient_accumulation_steps
    counts = []
    for r in rows:
        _, lbl = prompt_completion_ids(tokenizer, render_prompt(r), r["target"], max_length)
        counts.append(sum(1 for x in lbl if x != -100))
    require(bool(counts) and all(counts), "empty supervision row")
    n = len(counts)
    micro = max_steps * g
    indices = [i % n for i in range(micro)]
    per_update = [sum(counts[i] for i in indices[u * g:(u + 1) * g]) for u in range(max_steps)]
    return {"gradient_accumulation_steps": g, "max_steps": max_steps,
            "micro_batches": micro, "schedule_row_indices": indices,
            "per_row_supervised_tokens": counts,
            "per_update_supervised_tokens": per_update,
            "total_supervised_tokens": sum(per_update)}


def _direction_summary(rows, schedule_indices, micro_sup):
    directions = sorted({r["direction"] for r in rows})
    out = {}
    for d in directions:
        ridx = [i for i, r in enumerate(rows) if r["direction"] == d]
        row_set = set(ridx)
        mids = [j for j, ri in enumerate(schedule_indices) if ri in row_set]
        out[d] = {"unique_rows": len(ridx),
                  "row_ids": sorted(rows[i]["id"] for i in ridx),
                  "micro_batches_presented": len(mids),
                  "actual_supervised_tokens": sum(micro_sup[j] for j in mids) if micro_sup else 0}
    return {"unique_rows_total": len(rows),
            "dataset_row_ids_digest": digest([r["id"] for r in rows]),
            "micro_batches_presented": len(schedule_indices),
            "per_direction": out}


def backend_descriptor(*, route, dtype, device_type, renderer="plain-supervision-v1"):
    versions = {}
    for pkg in ("torch", "transformers", "trl", "peft", "accelerate", "datasets"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    body = {"route": route, "dtype": dtype, "device_type": device_type,
            "renderer": renderer, "python_version": platform.python_version(),
            "packages": versions, "engine": "trl-peft-sfttrainer"}
    return {**body, "backend_digest": digest(body)}


def classify_exception(exc):
    if isinstance(exc, NativeAttemptError):
        return exc.code, exc.category, exc.exit_code, type(exc).__name__
    if isinstance(exc, KeyboardInterrupt):
        return "WORKER_INTERRUPTED", "INTERRUPTED", EXIT_INTERRUPTED, type(exc).__name__
    oom = False
    try:
        import torch
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            oom = True
    except Exception:
        pass
    msg = str(exc)
    if not oom and "out of memory" in msg.lower():
        oom = True
    if oom:
        return "CUDA_OOM", "OOM", EXIT_OOM, type(exc).__name__
    if isinstance(exc, ValueError):
        return "CONTRACT_VALIDATION_FAILED", "CONTRACT", EXIT_CONTRACT, type(exc).__name__
    return "NATIVE_ATTEMPT_ERROR", "TRAINING", EXIT_TRAINING, type(exc).__name__


def inspect_nonfinite_metrics(checkpoint):
    """Return nonfinite trainer log_history float entries (empty list when finite)."""
    state = loads((Path(checkpoint) / "trainer_state.json").read_text(encoding="utf-8"))
    bad = []
    for entry in state.get("log_history", []):
        for key, value in entry.items():
            if type(value) is float and not isfinite(value):
                bad.append({"step": entry.get("step"), "metric": key,
                            "value": "NaN" if value != value else "Infinity" if value > 0 else "-Infinity"})
    return bad


def _retain_nonfinite(out_dir, bad, *, kind="METRICS"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "nonfinite-metrics.json"
    if not target.exists():
        payload = {"scope": "DF13_NONFINITE_TRAINING_METRICS", "kind": kind,
                   "metrics": bad, "negative_result_retained": True}
        try:
            write_exclusive_json(target, payload)
        except ValueError:
            pass


def verify_native_reload(spec, fresh_base, tokenizer, export, expected_artifact_digest,
                         probe_prompt, *, reference_logits=None, tolerance=1e-4, device="cpu"):
    """Reload exported adapter on a FRESH base; verify hash, finite logits and reproduction."""
    import torch
    from peft import PeftModel
    export = Path(export)
    if not export.is_dir() or not _valid_sha256(expected_artifact_digest):
        raise NativeAttemptError("RELOAD_ARTIFACT_MISMATCH", "RELOAD_MISMATCH",
                                 "export directory or artifact digest invalid",
                                 exit_code=EXIT_RELOAD_MISMATCH)
    actual_files = _files(export)
    actual_artifact = digest(actual_files)
    if actual_artifact != expected_artifact_digest:
        raise NativeAttemptError("RELOAD_ARTIFACT_MISMATCH", "RELOAD_MISMATCH",
                                 "export identity mismatch on reload", exit_code=EXIT_RELOAD_MISMATCH)
    require(isinstance(probe_prompt, str) and 0 < len(probe_prompt.strip()) <= 4096,
            "bounded reload prompt required")
    try:
        model = PeftModel.from_pretrained(fresh_base, str(export), is_trainable=False,
                                          local_files_only=True).eval()
    except Exception as exc:
        raise NativeAttemptError("RELOAD_LOAD_FAILED", "RELOAD_MISMATCH",
                                 "adapter reload failed: " + type(exc).__name__,
                                 exit_code=EXIT_RELOAD_MISMATCH) from None
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False
    base_device = next(model.parameters()).device
    inputs = tokenizer(probe_prompt, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(base_device) for k, v in inputs.items()}
    with torch.inference_mode():
        logits = model(**inputs).logits
    shape = list(logits.shape)
    lf = logits.detach().float().cpu()
    finite = bool(torch.isfinite(lf).all().item())
    max_abs, same_argmax, positions = None, None, None
    if not finite:
        del model
        raise NativeAttemptError("RELOAD_NONFINITE", "RELOAD_MISMATCH",
                                 "nonfinite reload logits", exit_code=EXIT_RELOAD_MISMATCH)
    reproduced = True
    if reference_logits is not None:
        ref = reference_logits.detach().float().cpu() if hasattr(reference_logits, "detach") else reference_logits
        if list(ref.shape) != shape:
            del model
            raise NativeAttemptError("RELOAD_LOGIT_MISMATCH", "RELOAD_MISMATCH",
                                     "reload logits shape mismatch", exit_code=EXIT_RELOAD_MISMATCH)
        diff = (lf - ref).abs()
        max_abs = float(diff.max().item())
        am = ref.argmax(-1)
        same_argmax = int((lf.argmax(-1) == am).sum().item())
        positions = int(am.numel())
        reproduced = (isfinite(max_abs) and max_abs <= float(tolerance) and same_argmax == positions)
    del model
    if not reproduced:
        raise NativeAttemptError(
            "RELOAD_LOGIT_MISMATCH", "RELOAD_MISMATCH",
            "reload logits mismatch: max_abs=%s argmax=%s/%s" % (max_abs, same_argmax, positions),
            exit_code=EXIT_RELOAD_MISMATCH)
    suffix = spec.route.rsplit("-", 2)[-2].upper() if spec.route.startswith("trl-peft-") else (
        "FP32" if device == "cpu" else "FP16")
    adapter_path = export / "adapter_model.safetensors"
    evidence = {
        "artifact": expected_artifact_digest,
        "adapter_sha256": _sha256_bytes(adapter_path.read_bytes()) if adapter_path.is_file() else None,
        "spec": spec.identity, "shape": shape, "finite": True, "reproduced": bool(reproduced),
        "max_abs_logit_diff": max_abs, "same_argmax": same_argmax, "positions": positions,
        "tolerance": float(tolerance),
        "route": ("CUDA_" if device == "cuda" else "CPU_") + suffix + "_FORWARD",
        "gpu_route": "CUDA" if device == "cuda" else "CPU",
        "dtype": str(next(fresh_base.parameters()).dtype),
        "prompt_sha256": _sha256_bytes(probe_prompt.encode("utf-8")),
        "fresh_base_reload": True,
    }
    receipt = ExportReceipt(spec.data.manifest.namespace, spec.student.content_digest,
                            expected_artifact_digest, digest(evidence))
    return receipt, evidence


def _forward_logits_cpu(model, inputs_by_key, device):
    import torch
    model.eval()
    moved = {k: v.to(device) for k, v in inputs_by_key.items()}
    with torch.inference_mode():
        logits = model(**moved).logits
    return logits.detach().float().cpu()


def _logit_match(a, b):
    import torch
    if a.shape != b.shape or not bool(torch.isfinite(a).all().item()) or not bool(torch.isfinite(b).all().item()):
        return False, None, 0, 0
    diff = (a - b).abs()
    max_abs = float(diff.max().item())
    am = a.argmax(-1)
    positions = int(am.numel())
    same = int((b.argmax(-1) == am).sum().item())
    return True, max_abs, same, positions


def _hash_rng_value(h, value):
    name = type(value).__name__
    h.update(name.encode("utf-8"))
    try:
        if "Storage" in name and value.__class__.__module__.startswith("torch"):
            h.update(bytes(value))
            return
        if type(value).__name__ == "ndarray" or (hasattr(value, "dtype") and hasattr(value, "tobytes")):
            h.update(str(getattr(value, "shape", None)).encode())
            h.update(value.tobytes())
            return
        if isinstance(value, (bytes, bytearray, memoryview)):
            h.update(bytes(value))
            return
        if isinstance(value, dict):
            for k in sorted(value.keys(), key=str):
                key_bytes = repr(k).encode("utf-8")
                h.update(key_bytes)
                _hash_rng_value(h, value[k])
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                _hash_rng_value(h, item)
            return
    except Exception:
        pass
    h.update(repr(value).encode("utf-8", "replace"))


def collect_checkpoint_evidence(checkpoint_dir, spec, *, backend, plan_id, step,
                                supervised_tokens, samples_consumed, cursor,
                                gradient_accumulation_steps, frozen_digest,
                                adapter_param_digest, publish_to=None):
    """Record native checkpoint model/data/backend/optimizer/scheduler/RNG/sampler positions.

    Positions are read from native Trainer checkpoint files where provided; when a
    native file is absent, the component explicitly marks provided_by_native_trainer
    False instead of fabricating a position. Published via workflow.state.save_checkpoint.
    """
    import torch
    ck = Path(checkpoint_dir)
    require(ck.is_dir(), "native checkpoint directory required")
    require(_valid_sha256(plan_id), "checkpoint plan_id must be sha256")
    native_names = ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt",
                    "scheduler.pt", "rng_state.pth", "trainer_state.json")
    files, digests = {}, {}
    for name in native_names:
        p = ck / name
        if p.is_file() and not p.is_symlink():
            raw = p.read_bytes()
            files["native/" + name] = raw
            digests[name] = _sha256_bytes(raw)

    def _load(name, weights_only):
        if "native/" + name not in files:
            return None
        try:
            return torch.load(ck / name, map_location="cpu", weights_only=weights_only)
        except Exception:
            return None

    opt = _load("optimizer.pt", True)
    opt_steps = []
    if isinstance(opt, dict) and isinstance(opt.get("state"), dict):
        try:
            for st in opt["state"].values():
                if isinstance(st, dict) and "step" in st:
                    sv = st["step"]
                    sv = float(sv.item() if hasattr(sv, "item") else sv)
                    if isfinite(sv):
                        opt_steps.append(sv)
        except Exception:
            opt_steps = []
    opt_pos = (int(opt_steps[0]) if opt_steps and len(set(opt_steps)) == 1 and
               float(opt_steps[0]).is_integer() else None)
    optimizer_comp = {
        "provided_by_native_trainer": "native/optimizer.pt" in files,
        "file_sha256": digests.get("optimizer.pt"),
        "position_source": "optimizer.pt param state step" if opt_pos is not None else "native file digest",
        "step": opt_pos if opt_pos is not None else int(step),
        "extracted_step_uniform": opt_pos is not None,
        "param_groups": len(opt.get("param_groups", [])) if isinstance(opt, dict) and isinstance(opt.get("param_groups"), list) else None,
    }

    sch = _load("scheduler.pt", True)
    last_epoch = None
    step_count = None
    if isinstance(sch, dict):
        le = sch.get("last_epoch")
        if type(le) is int and not isinstance(le, bool):
            last_epoch = le
        sc = sch.get("_step_count")
        if type(sc) is int and not isinstance(sc, bool):
            step_count = sc
    scheduler_comp = {
        "provided_by_native_trainer": "native/scheduler.pt" in files,
        "file_sha256": digests.get("scheduler.pt"),
        "position_source": "scheduler.pt last_epoch" if last_epoch is not None else "native file digest",
        "last_epoch": last_epoch, "step_count": step_count,
    }

    rng = _load("rng_state.pth", False)
    streams, rng_digest = [], None
    if isinstance(rng, dict):
        streams = sorted(str(k) for k in rng.keys())
        h = hashlib.sha256()
        for k in sorted(rng.keys(), key=str):
            _hash_rng_value(h, rng[k])
        rng_digest = h.hexdigest()
    rng_comp = {
        "provided_by_native_trainer": "native/rng_state.pth" in files,
        "file_sha256": digests.get("rng_state.pth"),
        "position_source": "rng_state.pth stream state hashes" if streams else "native file digest",
        "streams": streams, "state_digest": rng_digest,
    }

    ts = {}
    if "native/trainer_state.json" in files:
        try:
            ts = loads(files["native/trainer_state.json"].decode("utf-8"))
        except Exception:
            ts = {}
    model_comp = {
        "base_digest": spec.student.content_digest,
        "adapter_sha256": digests.get("adapter_model.safetensors"),
        "adapter_config_sha256": digests.get("adapter_config.json"),
        "adapter_param_digest": adapter_param_digest,
        "frozen_digest": frozen_digest,
        "trainer_state_global_step": ts.get("global_step") if type(ts.get("global_step")) is int else None,
        "step": int(step),
    }
    data_comp = {
        "manifest_digest": spec.data.manifest.manifest_digest,
        "source_digest": spec.data.source_digest,
        "namespace": spec.data.manifest.namespace,
        "role": "FIT", "arm": spec.arm, "view": spec.data.manifest.view,
        "dataset_rows": len(spec.data.rows),
        "row_order_digest": digest([r["id"] for r in spec.data.rows]),
    }
    sampler_comp = {
        "consumed_samples": int(samples_consumed),
        "cursor": int(cursor),
        "dataset_rows": len(spec.data.rows),
        "global_step": int(step),
        "micro_batches_per_update": int(gradient_accumulation_steps),
        "position_source": "measured training micro-batches and native trainer state",
        "row_order_digest": digest([r["id"] for r in spec.data.rows]),
    }
    record = {"plan_id": plan_id, "step": int(step), "supervised_tokens": int(supervised_tokens),
              "components": {"model": model_comp, "data": data_comp, "backend": dict(backend),
                             "optimizer": optimizer_comp, "scheduler": scheduler_comp,
                             "rng": rng_comp, "sampler": sampler_comp}}
    files["sampler-position.json"] = canonical(sampler_comp)
    manifest = None
    directory = None
    if publish_to is not None:
        import shutil
        from ...workflow.state import save_checkpoint
        directory = Path(publish_to)
        last_exc = None
        for attempt in range(6):
            try:
                manifest = save_checkpoint(directory, record, files=files)
                last_exc = None
                break
            except PermissionError as exc:
                # Transient Windows indexer/AV directory handle lock on rename;
                # never overwrite an already published directory.
                last_exc = exc
                parent = directory.parent
                if parent.is_dir():
                    for stale in parent.glob(".staging-" + directory.name + "-*"):
                        shutil.rmtree(stale, ignore_errors=True)
                if directory.exists():
                    raise
                time.sleep(0.05 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
    return {"record": record, "manifest": manifest,
            "manifest_digest": digest(manifest) if manifest is not None else None,
            "directory": str(directory) if directory is not None else None,
            "payload_files": len(files)}


def run_bounded_native(spec, model, tokenizer, output_root, *, render_prompt,
                       device="cpu", dtype="float32", gradient_accumulation_steps=1,
                       stop_at=None, max_grad_norm=1.0, probe_prompt=None, probe_tolerance=None,
                       student_dir=None, base_loader=None, reload_fn=None, plan_id=None,
                       progress=None, extra_callbacks=(), route=None,
                       publish_state_checkpoint=True, resume_from_checkpoint=None):
    """Execute one zero-start bounded native SFT run on TRL SFTTrainer + PEFT LoRA.

    batch size is 1 and dataset presentation length is target*gradient_accumulation_steps
    so HF Trainer runs exactly one epoch with exact accumulation groups per optimizer
    update (no epoch-boundary partial-accumulation flush). Returns result dict with
    state COMPLETE (full max_steps + export + finite reproduced reload) or PAUSED
    (stop_at < max_steps; native checkpoint saved and sealed, never COMPLETE).
    """
    require(isinstance(spec, TrainingSpec), "training spec required")
    if resume_from_checkpoint is not None:
        raise NativeAttemptError("NEW_ATTEMPT_ONLY", "CONTRACT",
                                 "DF13 route is NEW_ATTEMPT_ONLY; resume_from_checkpoint unsupported",
                                 exit_code=EXIT_CONTRACT)
    require(device in ("cpu", "cuda"), "unsupported native device")
    require(dtype in ("float32", "float16", "bfloat16"), "unsupported dtype")
    require(device == "cpu" and dtype == "float32" or device == "cuda",
            "CPU bounded native route uses float32 only")
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    g = gradient_accumulation_steps
    c = spec.controls
    maximum = c["max_steps"]
    require(type(g) is int and 1 <= g <= 64, "invalid gradient_accumulation_steps")
    target = maximum if stop_at is None else stop_at
    require(type(target) is int and 1 <= target <= maximum, "invalid bounded stop")
    complete_run = target == maximum
    require(max_grad_norm is None or (type(max_grad_norm) in (int, float) and
            not isinstance(max_grad_norm, bool) and isfinite(max_grad_norm) and max_grad_norm > 0),
            "invalid max_grad_norm")
    require(all(p.device.type == device for p in model.parameters()), "model device mismatch")
    if device == "cpu":
        require(all(p.dtype == torch.float32 for p in model.parameters()), "CPU FP32 base required")
    out = Path(output_root)
    require(not out.exists() and not out.is_symlink(), "existing training output")
    route = route or (spec.route if device == "cuda" else "trl-peft-cpu-v1")
    plan_id = plan_id or spec.identity
    require(_valid_sha256(plan_id), "plan_id must be sha256")

    if progress is None:
        progress = {}
    progress.setdefault("stage", "init")
    progress.setdefault("updates", 0)
    progress.setdefault("step", 0)
    progress.setdefault("supervised_tokens", 0)
    progress.setdefault("presented_supervised_tokens", 0)
    progress.setdefault("presented_micro_batches", 0)
    progress.setdefault("update_steps", [])

    rows = spec.data.rows
    n_rows = len(rows)
    base_expected = [prompt_completion_ids(tokenizer, render_prompt(r), r["target"], spec.max_length)
                     for r in rows]
    counts = [sum(1 for x in lbl if x != -100) for _, lbl in base_expected]
    require(all(counts), "empty supervision row")
    micro_target = target * g
    schedule_indices = [i % n_rows for i in range(micro_target)]
    schedule_rows = [rows[i] for i in schedule_indices]
    schedule_expected = [base_expected[i] for i in schedule_indices]
    planned_per_update = [sum(counts[i] for i in schedule_indices[u * g:(u + 1) * g]) for u in range(target)]
    planned_tokens_target = sum(planned_per_update)

    probe_text = probe_prompt if probe_prompt is not None else render_prompt(rows[0])
    require(isinstance(probe_text, str) and bool(probe_text.strip()) and
            tokenizer.eos_token not in probe_text, "valid bounded probe prompt required")
    probe_tol = float(probe_tolerance) if probe_tolerance is not None else (1e-4 if dtype == "float32" else 1e-2)
    require(isfinite(probe_tol) and probe_tol >= 0, "invalid probe tolerance")
    backend = backend_descriptor(route=route, dtype=dtype, device_type=device)

    seen, micro_sup, cur_group = [], [], []
    torch_dtype = _torch_dtype(dtype)
    torch.manual_seed(c["seed"])
    probe_inputs = tokenizer(probe_text, return_tensors="pt", add_special_tokens=False)

    class CounterTrainer(SFTTrainer):
        supervised_tokens = 0
        samples_consumed = 0
        def compute_loss(self, model, inputs, *args, **kwargs):
            if model.training:
                idx = len(micro_sup)
                if idx >= len(schedule_expected):
                    raise NativeAttemptError("DATASET_DENOMINATOR_MISMATCH", "TRAINING_CONTRACT",
                                             "micro-batch count exceeded exact schedule")
                exp_ids, exp_lbl = schedule_expected[idx]
                check_batch_label_mask(inputs["input_ids"], inputs["labels"], [(exp_ids, exp_lbl)])
                sup = int((inputs["labels"][..., 1:] != -100).sum().item())
                if sup <= 0:
                    raise NativeAttemptError("EMPTY_SUPERVISION_BATCH", "TRAINING_CONTRACT",
                                             "training micro-batch has no supervised tokens")
                micro_sup.append(sup)
                cur_group.append(sup)
                self.supervised_tokens += sup
                self.samples_consumed += int(inputs["input_ids"].shape[0])
                progress["presented_supervised_tokens"] = int(progress["presented_supervised_tokens"]) + sup
                progress["presented_micro_batches"] = int(progress["presented_micro_batches"]) + 1
            return super().compute_loss(model, inputs, *args, **kwargs)

    class StepProgress(TrainerCallback):
        # Runs before caller extra_callbacks so completed-step counters stay exact
        # even when an injected fault raises later in the same on_step_end event.
        def on_train_begin(self, args, state, control, **kw):
            progress["stage"] = "train"

        def on_step_end(self, args, state, control, **kw):
            step = int(state.global_step)
            seen.append(step)
            progress["stage"] = "train"
            progress["step"] = step
            progress["updates"] = len(seen)
            progress["update_steps"] = list(seen)
            progress["supervised_tokens"] = int(sum(micro_sup))
            return control

    class Witness(TrainerCallback):
        # Runs after extra_callbacks so perturbed logs/weights are checked immediately.
        def on_train_begin(self, args, state, control, **kw):
            if state.global_step != 0:
                raise NativeAttemptError("NONZERO_START_STATE", "CONTRACT",
                                         "DF13 requires zero-start training state", exit_code=EXIT_CONTRACT)

        def on_log(self, args, state, control, logs=None, **kw):
            if isinstance(logs, dict):
                bad = [{"step": state.global_step, "metric": k,
                        "value": "NaN" if v != v else ("Infinity" if v > 0 else "-Infinity")}
                       for k, v in logs.items() if type(v) is float and not isfinite(v)]
                if bad:
                    _retain_nonfinite(out, bad)
                    raise NativeAttemptError("NONFINITE_METRICS", "NONFINITE",
                                             "nonfinite training metrics retained; run is not a valid matched arm")

        def on_step_end(self, args, state, control, model=None, **kw):
            step = int(state.global_step)
            if len(micro_sup) != step * g or len(cur_group) != g:
                raise NativeAttemptError("ACCUMULATION_STEP_MISMATCH", "TRAINING_CONTRACT",
                                         "optimizer step did not accumulate exact micro-batch count")
            cur_group.clear()
            m = model if model is not None else kw.get("model")
            if m is not None:
                for p in m.parameters():
                    if p.requires_grad and not bool(torch.isfinite(p.detach()).all().item()):
                        _retain_nonfinite(out, [{"step": step, "metric": "trainable_parameter", "value": "NONFINITE"}],
                                          kind="PARAMETERS")
                        raise NativeAttemptError("NONFINITE_PARAMETERS", "NONFINITE",
                                                 "nonfinite trainable parameter after update")
            if step == target:
                control.should_save = True
                control.should_training_stop = True
            return control

    cfg = SFTConfig(output_dir=str(out), max_steps=maximum, max_length=spec.max_length,
        packing=False, padding_free=False, completion_only_loss=True, assistant_only_loss=False,
        eos_token=tokenizer.eos_token, shuffle_dataset=False, use_cpu=(device == "cpu"),
        fp16=(device == "cuda" and dtype == "float16"), bf16=(device == "cuda" and dtype == "bfloat16"),
        tf32=False, gradient_checkpointing=False, per_device_train_batch_size=1,
        gradient_accumulation_steps=g, max_grad_norm=max_grad_norm if max_grad_norm is not None else 0.0,
        learning_rate=c["learning_rate"], optim="adamw_torch", save_strategy="no", save_only_model=False,
        logging_steps=1, logging_nan_inf_filter=False, eval_strategy="no", report_to=[],
        seed=c["seed"], data_seed=c["seed"], dataloader_drop_last=False,
        dataloader_num_workers=0, disable_tqdm=True, train_sampling_strategy="sequential")
    schedule_ds = Dataset.from_list([{"prompt": render_prompt(r), "completion": r["target"]}
                                     for r in schedule_rows])
    callbacks = [StepProgress()] + list(extra_callbacks) + [Witness()]
    trainer = CounterTrainer(model=model, args=cfg, train_dataset=schedule_ds,
        processing_class=tokenizer, peft_config=LoraConfig(r=c["rank"], lora_alpha=2 * c["rank"],
        lora_dropout=0.0, bias="none", target_modules=list(spec.target_modules), task_type="CAUSAL_LM"),
        callbacks=callbacks)
    try:
        require(trainable_layout_digest(trainer.model) == c["trainable_parameters_digest"],
                "actual trainable parameter layout mismatch")
        require(len(trainer.train_dataset) == micro_target, "native schedule denominator mismatch")
        for row, (ids, labels) in zip(trainer.train_dataset, schedule_expected, strict=True):
            require(list(row["input_ids"]) == ids and list(row["labels"]) == labels,
                    "native schedule loss mask mismatch")
        unique_positions = []
        for i in schedule_indices:
            if i not in unique_positions:
                unique_positions.append(i)
        batch = trainer.data_collator([trainer.train_dataset[j] for j in range(len(unique_positions))])
        for bi, ri in enumerate(unique_positions):
            ids, labels = base_expected[ri]
            check_batch_label_mask(batch["input_ids"][bi:bi + 1], batch["labels"][bi:bi + 1], [(ids, labels)])
        require(len(trainer.get_train_dataloader()) == micro_target,
                "single-epoch micro-batch schedule length mismatch")
    except ValueError as exc:
        raise NativeAttemptError("LABEL_OR_LAYOUT_PREFLIGHT_FAILED", "CONTRACT",
                                 str(exc)[:300], exit_code=EXIT_CONTRACT) from None

    frozen = _parameter_digest(trainer.model, False)
    trainable_before = _parameter_digest(trainer.model, True)
    off_before = None
    with trainer.model.disable_adapter():
        off_before = _forward_logits_cpu(trainer.model, probe_inputs, device)

    progress["stage"] = "train"
    if device == "cuda":
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    started = time.monotonic()
    try:
        trainer.train(resume_from_checkpoint=None)
    except BaseException as exc:
        code, category, exit_code, err_type = classify_exception(exc)
        raise NativeAttemptError(code, category, str(exc)[:300] or err_type,
                                 exit_code=exit_code) from None
    wall = time.monotonic() - started

    progress["stage"] = "verify"
    if seen != list(range(1, target + 1)) or trainer.state.global_step != target:
        raise NativeAttemptError("UPDATE_MISMATCH", "TRAINING_CONTRACT",
                                 "actual optimizer update sequence mismatch")
    if len(micro_sup) != micro_target:
        raise NativeAttemptError("ACCUMULATION_MICRO_BATCH_MISMATCH", "TRAINING_CONTRACT",
                                 "actual micro-batch count mismatch")
    actual_per_update = [int(sum(micro_sup[u * g:(u + 1) * g])) for u in range(target)]
    if actual_per_update != planned_per_update:
        raise NativeAttemptError("SUPERVISED_TOKEN_SCHEDULE_MISMATCH", "TRAINING_CONTRACT",
                                 "actual per-update supervised tokens differ from exact schedule")
    if _parameter_digest(trainer.model, False) != frozen:
        raise NativeAttemptError("BASE_PARAMETERS_CHANGED", "TRAINING_CONTRACT",
                                 "frozen base parameters changed")
    trainable_after = _parameter_digest(trainer.model, True)
    adapter_moved = trainable_after != trainable_before
    if not all(bool(torch.isfinite(p.detach()).all().item()) for p in trainer.model.parameters()):
        _retain_nonfinite(out, [{"step": target, "metric": "parameter", "value": "NONFINITE"}], kind="PARAMETERS")
        raise NativeAttemptError("NONFINITE_PARAMETERS", "NONFINITE", "nonfinite parameter after training")
    tokens = int(sum(micro_sup))
    if tokens != trainer.supervised_tokens or tokens != planned_tokens_target or tokens <= 0:
        raise NativeAttemptError("SUPERVISED_TOKEN_MISMATCH", "TRAINING_CONTRACT",
                                 "supervised token total mismatch")

    with trainer.model.disable_adapter():
        off_after = _forward_logits_cpu(trainer.model, probe_inputs, device)
    off_finite, off_max_abs, off_same, off_positions = _logit_match(off_after, off_before)
    off_reproduced = bool(off_finite and off_max_abs is not None and off_max_abs <= probe_tol and
                          off_same == off_positions)
    off_probe = {"finite": bool(off_finite), "max_abs_logit_diff": off_max_abs,
                 "same_argmax": off_same, "positions": off_positions,
                 "tolerance": probe_tol, "reproduced_base": off_reproduced,
                 "prompt_sha256": _sha256_bytes(probe_text.encode("utf-8"))}
    del off_before, off_after
    if not off_reproduced:
        raise NativeAttemptError("ADAPTER_DISABLE_MISMATCH", "TRAINING_CONTRACT",
                                 "disabled adapters did not reproduce base probe logits")

    progress["stage"] = "checkpoint"
    checkpoint = out / f"checkpoint-{target}"
    bad_metrics = inspect_nonfinite_metrics(checkpoint)
    if bad_metrics:
        _retain_nonfinite(out, bad_metrics)
        raise NativeAttemptError("NONFINITE_METRICS", "NONFINITE",
                                 "nonfinite training metrics retained; run is not a valid matched arm")
    sealed = seal_checkpoint(checkpoint, spec, target, tokens)
    verify_checkpoint(checkpoint, spec, target)
    samples_consumed = int(trainer.samples_consumed)
    cev = None
    if publish_state_checkpoint:
        cev = collect_checkpoint_evidence(
            checkpoint, spec, backend=backend, plan_id=plan_id, step=target, supervised_tokens=tokens,
            samples_consumed=samples_consumed, cursor=samples_consumed % n_rows,
            gradient_accumulation_steps=g, frozen_digest=frozen, adapter_param_digest=trainable_after,
            publish_to=out / "state-checkpoints" / f"step-{target}")
    progress["supervised_tokens"] = tokens
    data_summary = _direction_summary(rows, schedule_indices, micro_sup)
    peak = None
    if device == "cuda":
        try:
            peak = int(torch.cuda.max_memory_allocated())
        except Exception:
            peak = None

    base_result = {
        "state": "COMPLETE" if complete_run else "PAUSED",
        "step": target, "actual_tokens": tokens, "updates": list(seen),
        "update_count": len(seen), "tokens_per_update": actual_per_update,
        "gradient_accumulation_steps": g, "token_measure": TOKEN_MEASURE,
        "checkpoint": str(checkpoint), "checkpoint_digest": digest(sealed),
        "checkpoint_evidence": cev, "frozen_digest": frozen,
        "adapter_parameters_digest": trainable_after, "adapter_moved": adapter_moved,
        "actual_controls": c, "token_tolerance": c["token_tolerance"],
        "route": route, "device_type": device, "dtype": dtype,
        "gpu_route": "CUDA" if device == "cuda" else "CPU",
        "wall_seconds": round(wall, 6), "peak_allocated_bytes": peak,
        "off_probe": off_probe, "data_summary": data_summary,
        "recovery_policy": RECOVERY_POLICY, "checkpoint_resume_supported": False,
        "independent_eval_read": False, "training_authorized": False,
        "max_grad_norm": cfg.max_grad_norm,
    }
    if not complete_run:
        base_result.update(export=None, artifact_digest=None, adapter_digest=None,
                           adapter_sha256=None, artifact_files=[], finite_reload=False,
                           reload_status="NOT_RUN_PARTIAL")
        return base_result

    progress["stage"] = "export"
    export = out / "export"
    require(not export.exists(), "existing export")
    trainer.model.save_pretrained(export, safe_serialization=True)
    tokenizer.save_pretrained(export)
    artifact_files = _files(export)
    artifact_digest = digest(artifact_files)
    adapter_path = export / "adapter_model.safetensors"
    require(adapter_path.is_file(), "adapter_model.safetensors missing from export")
    adapter_sha256 = _sha256_bytes(adapter_path.read_bytes())
    reference_logits = _forward_logits_cpu(trainer.model, probe_inputs, device)
    if not bool(torch.isfinite(reference_logits).all().item()):
        raise NativeAttemptError("NONFINITE_TRAINED_MODEL_LOGITS", "NONFINITE",
                                 "nonfinite trained model probe logits")

    progress["stage"] = "reload"
    try:
        if reload_fn is not None:
            export_receipt, reload_ev = reload_fn(
                spec, tokenizer, export, artifact_digest, probe_text, reference_logits,
                probe_tol, device)
        else:
            fresh = None
            try:
                if base_loader is not None:
                    fresh = base_loader()
                elif student_dir is not None:
                    from transformers import AutoModelForCausalLM
                    fresh = AutoModelForCausalLM.from_pretrained(
                        str(student_dir), local_files_only=True, trust_remote_code=False,
                        use_safetensors=True, dtype=torch_dtype).to(device).eval()
                    fresh.config.use_cache = False
                else:
                    raise ValueError("fresh base loader or student_dir required for reload verification")
                export_receipt, reload_ev = verify_native_reload(
                    spec, fresh, tokenizer, export, artifact_digest, probe_text,
                    reference_logits=reference_logits, tolerance=probe_tol, device=device)
            finally:
                if fresh is not None:
                    del fresh
                if device == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
        if not isinstance(reload_ev, dict) or reload_ev.get("finite") is not True or \
                reload_ev.get("reproduced") is not True or reload_ev.get("artifact") != artifact_digest:
            raise NativeAttemptError("RELOAD_MISMATCH", "RELOAD_MISMATCH",
                                     "reload evidence incomplete or mismatched")
        ExportReceipt(**asdict(export_receipt))
    except NativeAttemptError:
        raise
    except Exception as exc:
        raise NativeAttemptError("RELOAD_EXECUTION_FAILED", "RELOAD_MISMATCH",
                                 "reload failed: " + type(exc).__name__,
                                 exit_code=EXIT_RELOAD_MISMATCH) from None

    receipt = TrainingReceipt(spec.data.manifest.namespace, record_identity(spec.budget),
        spec.student.content_digest, spec.data.manifest.manifest_digest, artifact_digest,
        target, tokens, c["seed"])
    base_result.update(export=str(export), artifact_digest=artifact_digest,
        adapter_digest=artifact_digest, adapter_sha256=adapter_sha256, artifact_files=artifact_files,
        training_receipt=receipt, export_receipt=export_receipt, reload_evidence=reload_ev,
        reload_status="FINITE_REPRODUCED", finite_reload=True)
    progress["stage"] = "done"
    return base_result


def build_native_terminal_payload(spec, *, run_id, plan_id, status, exit_code, backend,
                                  progress, device, dtype, route, result=None, failure=None,
                                  df13_plan_id=None):
    """Canonical terminal payload written to native-terminal.json."""
    is_complete = status == "COMPLETE"
    if result is not None and is_complete:
        updates = int(result["update_count"])
        step = int(result["step"])
        tokens = int(result["actual_tokens"])
        update_steps = [int(x) for x in result["updates"]]
        tokens_per_update = [int(x) for x in result["tokens_per_update"]]
        checkpoint_ev = ({"directory": result["checkpoint_evidence"]["directory"],
                          "manifest_digest": result["checkpoint_evidence"]["manifest_digest"]}
                         if result.get("checkpoint_evidence") else None)
        tr = result["training_receipt"]
        exr = result["export_receipt"]
        return {
            "scope": TERMINAL_SCOPE, "receipt_version": 1, "kind": "BOUNDED_NATIVE_UPDATE",
            "run_id": run_id, "plan_id": plan_id, "df13_plan_id": df13_plan_id,
            "status": "COMPLETE", "exit_code": int(exit_code),
            "step": step, "updates": updates, "planned_updates": int(spec.controls["max_steps"]),
            "update_steps": update_steps, "supervised_tokens": tokens,
            "tokens_per_update": tokens_per_update,
            "gradient_accumulation_steps": int(result["gradient_accumulation_steps"]),
            "token_measure": TOKEN_MEASURE,
            "token_tolerance": spec.controls["token_tolerance"],
            "update_tolerance": spec.controls["update_tolerance"],
            "model_digest": spec.student.content_digest, "tokenizer_digest": spec.student.tokenizer_digest,
            "data_digest": spec.data.manifest.manifest_digest, "data_source_digest": spec.data.source_digest,
            "data_arm": spec.arm, "spec_identity": spec.identity, "budget_digest": record_identity(spec.budget),
            "backend_digest": backend["backend_digest"], "backend": backend,
            "adapter_digest": result["adapter_digest"], "artifact_digest": result["artifact_digest"],
            "adapter_sha256": result["adapter_sha256"], "artifact_files": result["artifact_files"],
            "training_receipt": asdict(tr), "training_receipt_digest": record_identity(tr),
            "export_receipt": asdict(exr), "export_receipt_digest": record_identity(exr),
            "reload": {"status": result["reload_status"], "finite": True, "reproduced": True,
                       "artifact_digest": result["artifact_digest"],
                       "export_receipt_digest": record_identity(exr)},
            "reload_evidence": result["reload_evidence"],
            "reload_status": result["reload_status"], "finite_reload": True,
            "export": result["export"], "checkpoint": result["checkpoint"],
            "checkpoint_digest": result["checkpoint_digest"], "checkpoint_evidence": checkpoint_ev,
            "frozen_digest": result["frozen_digest"],
            "adapter_parameters_digest": result["adapter_parameters_digest"],
            "adapter_moved": bool(result["adapter_moved"]), "off_probe": result["off_probe"],
            "data_summary": result["data_summary"],
            "wall_seconds": result["wall_seconds"], "peak_allocated_bytes": result["peak_allocated_bytes"],
            "route": route, "gpu_route": "CUDA" if device == "cuda" else "CPU",
            "device_type": device, "dtype": dtype,
            "recovery_policy": RECOVERY_POLICY, "checkpoint_resume_supported": False,
            "independent_eval_read": False, "includes_reference_text": False,
            "training_authorized": False, "failure": None,
        }
    updates = int(progress.get("updates", 0))
    tokens = int(progress.get("supervised_tokens", 0))
    ck = (result or {}).get("checkpoint")
    ck_ev = None
    if result is not None and result.get("checkpoint_evidence"):
        ck_ev = {"directory": result["checkpoint_evidence"]["directory"],
                 "manifest_digest": result["checkpoint_evidence"]["manifest_digest"]}
    return {
        "scope": TERMINAL_SCOPE, "receipt_version": 1, "kind": "BOUNDED_NATIVE_UPDATE",
        "run_id": run_id, "plan_id": plan_id, "df13_plan_id": df13_plan_id,
        "status": status, "exit_code": int(exit_code),
        "step": int(progress.get("step", 0)), "updates": updates,
        "planned_updates": int(spec.controls["max_steps"]),
        "update_steps": [int(x) for x in progress.get("update_steps", [])],
        "supervised_tokens": tokens, "tokens_per_update": (result or {}).get("tokens_per_update", []),
        "gradient_accumulation_steps": int((result or {}).get(
            "gradient_accumulation_steps",
            (failure or {}).get("gradient_accumulation_steps", 1))),
        "token_measure": TOKEN_MEASURE,
        "token_tolerance": spec.controls["token_tolerance"],
        "update_tolerance": spec.controls["update_tolerance"],
        "model_digest": spec.student.content_digest, "tokenizer_digest": spec.student.tokenizer_digest,
        "data_digest": spec.data.manifest.manifest_digest, "data_source_digest": spec.data.source_digest,
        "data_arm": spec.arm, "spec_identity": spec.identity, "budget_digest": record_identity(spec.budget),
        "backend_digest": backend["backend_digest"], "backend": backend,
        "adapter_digest": None, "artifact_digest": None, "adapter_sha256": None, "artifact_files": [],
        "training_receipt": None, "training_receipt_digest": None,
        "export_receipt": None, "export_receipt_digest": None,
        "reload": {"status": "FAILED" if (progress.get("stage") == "reload") else "NOT_RUN",
                   "finite": False, "reproduced": False, "artifact_digest": None,
                   "export_receipt_digest": None},
        "reload_evidence": None,
        "reload_status": "FAILED" if (progress.get("stage") == "reload") else "NOT_RUN",
        "finite_reload": False, "export": (result or {}).get("export"), "checkpoint": ck,
        "checkpoint_digest": (result or {}).get("checkpoint_digest"), "checkpoint_evidence": ck_ev,
        "frozen_digest": (result or {}).get("frozen_digest"),
        "adapter_parameters_digest": (result or {}).get("adapter_parameters_digest"),
        "adapter_moved": (result or {}).get("adapter_moved"),
        "off_probe": (result or {}).get("off_probe"),
        "data_summary": (result or {}).get("data_summary"),
        "wall_seconds": (result or {}).get("wall_seconds"),
        "peak_allocated_bytes": (result or {}).get("peak_allocated_bytes"),
        "route": route, "gpu_route": "CUDA" if device == "cuda" else "CPU",
        "device_type": device, "dtype": dtype,
        "recovery_policy": RECOVERY_POLICY, "checkpoint_resume_supported": False,
        "independent_eval_read": False, "includes_reference_text": False,
        "training_authorized": False, "failure": failure,
    }


def publish_native_terminal(directory, payload, *, filename=NATIVE_TERMINAL_FILENAME):
    """Atomically and exclusively write native-terminal.json; return verifiable handle."""
    directory = Path(directory)
    require(directory.is_dir(), "attempt directory required")
    name = PurePosixPath(filename)
    require(not name.is_absolute() and ".." not in name.parts and "\\" not in filename and
            str(name) == filename and bool(filename), "invalid terminal filename")
    raw = canonical(payload) + b"\n"
    meta = write_exclusive_bytes(directory / filename, raw)
    return {**payload, "path": filename, "bytes": meta["bytes"], "sha256": meta["sha256"]}


def _load_disk_receipt(root, filename=NATIVE_TERMINAL_FILENAME):
    p = Path(root) / filename
    if not p.is_file() or p.is_symlink():
        return None, None, None
    raw = p.read_bytes()
    try:
        body = loads(raw.decode("utf-8"))
    except Exception:
        return raw, None, None
    if type(body) is not dict or canonical(body) + b"\n" != raw:
        return raw, None, None
    handle = {**body, "path": filename, "bytes": len(raw), "sha256": _sha256_bytes(raw)}
    return raw, body, handle


def load_native_terminal_receipt(root, *, filename=NATIVE_TERMINAL_FILENAME):
    _, _, handle = _load_disk_receipt(root, filename)
    return handle


def make_native_terminal_verifier(root, *, expected_run_id=None, expected_plan_id=None,
                                  expected_model_digest=None, expected_data_digest=None,
                                  expected_backend_digest=None, expected_updates=None,
                                  expected_supervised_tokens=None, token_tolerance=0,
                                  expected_artifact_digest=None, spec=None, verify_export=True):
    """Server verify_artifact callback for StateStore.finish / record_worker_exit.

    Returns strict bool (never raises). Checks COMPLETE status, exit_code==0,
    run/plan/model/data/backend/artifact/adapter digests, exact budget/update/token
    bindings (tolerance defaults to 0 and is only relaxed by explicit caller value),
    finite reproduced reload, TrainingReceipt/ExportReceipt self-digests, exact
    canonical file bytes/hash binding, and (by default) on-disk export hashes and
    published StateStore checkpoint integrity inside root.
    """
    root_p = Path(root).resolve()

    def verify(entry):
        try:
            if type(entry) is not dict or type(token_tolerance) is not int or token_tolerance < 0:
                return False
            if entry.get("scope") != TERMINAL_SCOPE or entry.get("status") != "COMPLETE":
                return False
            if type(entry.get("exit_code")) is not int or entry["exit_code"] != 0:
                return False
            if not isinstance(entry.get("run_id"), str) or not entry["run_id"]:
                return False
            if not _valid_sha256(entry.get("plan_id")):
                return False
            for key in ("model_digest", "data_digest", "backend_digest", "artifact_digest",
                        "adapter_digest", "adapter_sha256", "tokenizer_digest"):
                if not _valid_sha256(entry.get(key)):
                    return False
            if entry["adapter_digest"] != entry["artifact_digest"]:
                return False
            for key in ("step", "updates", "planned_updates", "supervised_tokens"):
                if type(entry.get(key)) is not int:
                    return False
            if entry["updates"] <= 0 or entry["step"] != entry["updates"] or \
                    entry["updates"] != entry["planned_updates"] or entry["supervised_tokens"] <= 0:
                return False
            tpu = entry.get("tokens_per_update")
            if not isinstance(tpu, list) or len(tpu) != entry["updates"] or \
                    any(type(x) is not int or x <= 0 for x in tpu) or sum(tpu) != entry["supervised_tokens"]:
                return False
            if entry.get("reload_status") != "FINITE_REPRODUCED" or entry.get("finite_reload") is not True:
                return False
            rel = entry.get("reload")
            if not isinstance(rel, dict) or rel.get("finite") is not True or rel.get("reproduced") is not True or \
                    rel.get("artifact_digest") != entry["artifact_digest"]:
                return False
            rev = entry.get("reload_evidence")
            if not isinstance(rev, dict) or rev.get("finite") is not True or rev.get("reproduced") is not True or \
                    rev.get("artifact") != entry["artifact_digest"]:
                return False
            tr_d, exr_d = entry.get("training_receipt"), entry.get("export_receipt")
            if not isinstance(tr_d, dict) or not isinstance(exr_d, dict):
                return False
            tr = TrainingReceipt(**tr_d)
            exr = ExportReceipt(**exr_d)
            if tr.artifact_digest != entry["artifact_digest"] or \
                    tr.actual_updates != entry["updates"] or tr.actual_tokens != entry["supervised_tokens"] or \
                    tr.base_digest != entry["model_digest"] or tr.manifest_digest != entry["data_digest"]:
                return False
            if exr.artifact_digest != entry["artifact_digest"] or \
                    exr.model_digest != entry["model_digest"] or exr.reload_evidence_digest != digest(rev):
                return False
            if entry.get("training_receipt_digest") != record_identity(tr) or \
                    entry.get("export_receipt_digest") != record_identity(exr) or \
                    rel.get("export_receipt_digest") != entry["export_receipt_digest"]:
                return False
            if entry.get("recovery_policy") != RECOVERY_POLICY or \
                    entry.get("checkpoint_resume_supported") is not False or \
                    entry.get("independent_eval_read") is not False or \
                    entry.get("training_authorized") is not False:
                return False

            for key, exp_val in (("run_id", expected_run_id), ("plan_id", expected_plan_id),
                                 ("model_digest", expected_model_digest),
                                 ("data_digest", expected_data_digest),
                                 ("backend_digest", expected_backend_digest),
                                 ("artifact_digest", expected_artifact_digest)):
                if exp_val is not None and entry.get(key) != exp_val:
                    return False
            if expected_updates is not None and entry["updates"] != expected_updates:
                return False
            if expected_supervised_tokens is not None and \
                    abs(entry["supervised_tokens"] - expected_supervised_tokens) > token_tolerance:
                return False
            if spec is not None and entry.get("spec_identity") != spec.identity:
                return False

            # Exact file byte/hash and exact handle-to-body binding.
            fname = entry.get("path")
            if not isinstance(fname, str) or "\\" in fname or not fname:
                return False
            pure = PurePosixPath(fname)
            if pure.is_absolute() or ".." in pure.parts or str(pure) != fname:
                return False
            link_p = root_p / fname
            if link_p.is_symlink():
                return False
            p = link_p.resolve()
            if not p.is_relative_to(root_p) or not p.is_file():
                return False
            raw = p.read_bytes()
            if type(entry.get("bytes")) is not int or len(raw) != entry["bytes"] or \
                    _sha256_bytes(raw) != entry.get("sha256"):
                return False
            body = loads(raw.decode("utf-8"))
            if type(body) is not dict or canonical(body) + b"\n" != raw:
                return False
            if set(entry.keys()) != (set(body.keys()) | {"path", "bytes", "sha256"}):
                return False
            if any(entry.get(k) != v for k, v in body.items()):
                return False

            if verify_export:
                exp_dir_raw = Path(entry["export"]) if isinstance(entry.get("export"), str) else None
                if exp_dir_raw is None or not exp_dir_raw.is_dir() or exp_dir_raw.is_symlink():
                    return False
                exp_dir = exp_dir_raw.resolve()
                if not exp_dir.is_relative_to(root_p):
                    return False
                fl = _files(exp_dir)
                if fl != entry.get("artifact_files") or digest(fl) != entry["artifact_digest"]:
                    return False
                if _sha256_bytes((exp_dir / "adapter_model.safetensors").read_bytes()) != entry["adapter_sha256"]:
                    return False
                cev = entry.get("checkpoint_evidence")
                if not isinstance(cev, dict) or not isinstance(cev.get("directory"), str):
                    return False
                ck_dir_raw = Path(cev["directory"])
                if not ck_dir_raw.is_dir() or ck_dir_raw.is_symlink():
                    return False
                ck_dir = ck_dir_raw.resolve()
                if not ck_dir.is_relative_to(root_p):
                    return False
                from ...workflow.state import load_checkpoint
                m = load_checkpoint(ck_dir, expected_plan_id=entry["plan_id"])
                if m.get("step") != entry["step"] or m.get("supervised_tokens") != entry["supervised_tokens"] or \
                        digest(m) != cev.get("manifest_digest"):
                    return False
                if spec is not None:
                    verify_checkpoint(Path(entry["checkpoint"]), spec, entry["step"])
            return True
        except Exception:
            return False

    return verify


def _partial_artifacts_snapshot(root, train_root):
    root = Path(root)
    entries, count = [], 0
    if root.is_dir():
        for p in sorted(root.rglob("*")):
            if p.is_symlink() or p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if rel in (NATIVE_TERMINAL_FILENAME, NATIVE_FAILURE_FILENAME) or rel.startswith(".tmp-"):
                continue
            count += 1
            if len(entries) < 200:
                try:
                    entries.append({"path": rel, "bytes": int(p.stat().st_size)})
                except OSError:
                    pass
    export_info = None
    exp = Path(train_root) / "export"
    if exp.is_dir():
        try:
            exp_files = _files(exp)
            export_info = {"present": True, "artifact_digest": digest(exp_files), "files": exp_files}
        except Exception:
            export_info = {"present": True, "artifact_digest": None}
    return {"files": entries, "file_count": count, "listed_files_bounded": count > len(entries),
            "export": export_info}


def execute_native_attempt(spec, model, tokenizer, root, *, run_id, plan_id, render_prompt,
                           device="cpu", dtype="float32", route=None, df13_plan_id=None,
                           gradient_accumulation_steps=1, stop_at=None, max_grad_norm=1.0,
                           probe_prompt=None, probe_tolerance=None, student_dir=None,
                           base_loader=None, reload_fn=None, extra_callbacks=(),
                           publish_state_checkpoint=True):
    """Run one bounded native attempt in a fresh attempt root and publish receipts.

    Never raises for in-attempt training/reload failures: writes failure.json and a
    non-COMPLETE native-terminal.json (status FAILED/INTERRUPTED/PAUSED, exit_code!=0)
    atomically and exclusively, and returns {exit_code, status, native_terminal,
    result, failure, progress, root}. Only refuses to start on a non-fresh root or
    invalid top-level identity before creating anything.
    """
    root = Path(root)
    require(type(run_id) is str and bool(run_id.strip()), "run_id required")
    require(isinstance(plan_id, str) and len(plan_id) == 64 and _valid_sha256(plan_id),
            "plan_id must be sha256")
    require(isinstance(spec, TrainingSpec), "training spec required")
    require(not root.exists() and not root.is_symlink(),
            "attempt root must be fresh (NEW_ATTEMPT_ONLY): " + str(root))
    root.mkdir(parents=True, exist_ok=False)
    route = route or (spec.route if device == "cuda" else "trl-peft-cpu-v1")
    backend = backend_descriptor(route=route, dtype=dtype, device_type=device)
    progress = {"stage": "start", "updates": 0, "step": 0, "supervised_tokens": 0,
                "presented_supervised_tokens": 0, "presented_micro_batches": 0, "update_steps": []}
    write_exclusive_json(root / "attempt-start.json", {
        "scope": "DF13_NATIVE_ATTEMPT_START", "run_id": run_id, "plan_id": plan_id,
        "df13_plan_id": df13_plan_id, "spec_identity": spec.identity,
        "model_digest": spec.student.content_digest, "data_digest": spec.data.manifest.manifest_digest,
        "route": route, "dtype": dtype, "device_type": device,
        "max_steps": int(spec.controls["max_steps"]),
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "recovery_policy": RECOVERY_POLICY, "checkpoint_resume_supported": False,
        "independent_eval_read": False, "training_authorized": False,
        "gpu_allocated": False,
    })
    train_root = root / "native"
    try:
        result = run_bounded_native(
            spec, model, tokenizer, train_root, render_prompt=render_prompt,
            device=device, dtype=dtype, gradient_accumulation_steps=gradient_accumulation_steps,
            stop_at=stop_at, max_grad_norm=max_grad_norm, probe_prompt=probe_prompt,
            probe_tolerance=probe_tolerance, student_dir=student_dir, base_loader=base_loader,
            reload_fn=reload_fn, plan_id=plan_id, progress=progress, extra_callbacks=extra_callbacks,
            route=route, publish_state_checkpoint=publish_state_checkpoint)
        status = result["state"]
        exit_code = EXIT_OK if status == "COMPLETE" else EXIT_PARTIAL
        payload = build_native_terminal_payload(
            spec, run_id=run_id, plan_id=plan_id, status=status, exit_code=exit_code,
            backend=backend, progress=progress, device=device, dtype=dtype, route=route,
            result=result, failure=None, df13_plan_id=df13_plan_id)
        handle = publish_native_terminal(root, payload)
        return {"exit_code": exit_code, "status": status, "native_terminal": handle,
                "result": result, "failure": None, "progress": progress, "root": str(root)}
    except BaseException as exc:
        if isinstance(exc, SystemExit):
            raise
        code, category, exit_code, err_type = classify_exception(exc)
        status = "INTERRUPTED" if category == "INTERRUPTED" else "FAILED"
        partial = _partial_artifacts_snapshot(root, train_root)
        failure_base = {
            "scope": "DF13_NATIVE_ATTEMPT_FAILURE", "code": code, "failure_code": code,
            "category": category, "stage": progress.get("stage"), "error_type": err_type,
            "detail": (str(exc) or err_type)[:400], "exit_code": int(exit_code),
            "updates_completed": int(progress.get("updates", 0)),
            "supervised_tokens_completed": int(progress.get("supervised_tokens", 0)),
            "presented_supervised_tokens": int(progress.get("presented_supervised_tokens", 0)),
            "negative_result_retained": True, "recovery_policy": RECOVERY_POLICY,
            "fresh_attempt_root_required": True, "partial_artifacts": partial,
            "device_type": device, "gpu_route": "CUDA" if device == "cuda" else "CPU",
            "gradient_accumulation_steps": int(gradient_accumulation_steps),
        }
        fmeta = write_exclusive_json(root / NATIVE_FAILURE_FILENAME, failure_base)
        failure_block = {**failure_base,
                         "artifact": {"path": NATIVE_FAILURE_FILENAME, "bytes": fmeta["bytes"],
                                      "sha256": fmeta["sha256"]}}
        payload = build_native_terminal_payload(
            spec, run_id=run_id, plan_id=plan_id, status=status, exit_code=exit_code,
            backend=backend, progress=progress, device=device, dtype=dtype,
            route=route, result=None, failure=failure_block, df13_plan_id=df13_plan_id)
        handle = publish_native_terminal(root, payload)
        return {"exit_code": exit_code, "status": status, "native_terminal": handle,
                "result": None, "failure": failure_block, "progress": progress, "root": str(root)}


def record_native_worker_exit(store, run_id, owner, generation, exit_code, *, root,
                              expected_plan_id=None, spec=None, verify_artifact=None):
    """Supervisor integration with StateStore.record_worker_exit.

    Loads native-terminal.json from disk (if present and canonical) and supplies a
    server verify_artifact bound to root/run_id/plan_id and on-disk artifacts.
    Exit 0 without a verified COMPLETE terminal receipt transitions to INTERRUPTED.
    """
    handle = load_native_terminal_receipt(root)
    verify = verify_artifact if verify_artifact is not None else make_native_terminal_verifier(
        root, expected_run_id=run_id, expected_plan_id=expected_plan_id, spec=spec)
    return store.record_worker_exit(run_id, owner, generation, int(exit_code),
                                    native_terminal=handle, verify_artifact=verify,
                                    expected_plan_id=expected_plan_id)


def inspect_df13_recovery(root, *, expected_plan_id=None, expected_run_id=None, spec=None):
    """Inspect an attempt root without mutating it; classify recovery honestly."""
    root = Path(root)
    if not root.exists():
        return {"state": "NOT_STARTED", "completed_verified": False, "resumable": False,
                "resume_checkpoint_supported": False, "recovery_policy": RECOVERY_POLICY,
                "requires_fresh_attempt_root": True, "fresh_attempt_root_required": True,
                "action": "START_NEW_ATTEMPT",
                "reason": "no attempt output exists; use a fresh attempt root"}
    handle = load_native_terminal_receipt(root)
    verify = make_native_terminal_verifier(root, expected_plan_id=expected_plan_id,
                                           expected_run_id=expected_run_id, spec=spec)
    if handle is not None and handle.get("status") == "COMPLETE" and verify(handle):
        return {"state": "COMPLETE", "completed_verified": True, "resumable": False,
                "resume_checkpoint_supported": False, "recovery_policy": RECOVERY_POLICY,
                "requires_fresh_attempt_root": False, "fresh_attempt_root_required": False,
                "action": "NONE_ALREADY_COMPLETE", "run_id": handle["run_id"],
                "plan_id": handle["plan_id"], "step": handle["step"],
                "updates": handle["updates"], "supervised_tokens": handle["supervised_tokens"],
                "native_terminal_sha256": handle["sha256"],
                "reason": "verified native terminal receipt already COMPLETE; do not repeat"}
    native_dir = root / "native"
    partial_ckpts = []
    for base in (native_dir, root):
        if base.is_dir():
            partial_ckpts.extend(p.name for p in base.glob("checkpoint-*") if p.is_dir())
    partial_ckpts = sorted(set(partial_ckpts))
    has_failure = (root / NATIVE_FAILURE_FILENAME).is_file()
    observed = (handle or {}).get("status") or ("FAILED" if has_failure else "PARTIAL_OR_INTERRUPTED")
    present = sorted(p.name for p in root.iterdir())[:64] if root.is_dir() else []
    return {"state": "PARTIAL_OR_INTERRUPTED", "completed_verified": False, "resumable": False,
            "resume_checkpoint_supported": False, "recovery_policy": RECOVERY_POLICY,
            "requires_fresh_attempt_root": True, "fresh_attempt_root_required": True,
            "action": "NEW_ATTEMPT_ONLY", "observed_terminal_status": observed,
            "terminal_receipt_present": (root / NATIVE_TERMINAL_FILENAME).is_file(),
            "failure_receipt_present": has_failure, "partial_checkpoints": partial_ckpts,
            "present_entries": present,
            "reason": "DF13 native route requires zero start; interrupted or partial output "
                      "cannot be resumed in place or reported COMPLETE; use a fresh attempt root"}


def assert_fresh_attempt_root(path):
    p = Path(path)
    require(not p.exists() and not p.is_symlink(),
            "fresh attempt root required (NEW_ATTEMPT_ONLY): " + str(p))
    return p


def df13_resume_checkpoint_verifier(calls=None):
    """Explicit StateStore.resume verify_checkpoint callback refusing DF13 in-place resume.

    DF13 uses NEW_ATTEMPT_ONLY: even a sealed native checkpoint does not authorize
    in-place resume of an interrupted DF13 run. Callers start a NEW run with a new
    request key and fresh attempt root via StateStore.start(plan_id, new_key).
    """
    def verify(row):
        if calls is not None:
            calls.append(row)
        return False
    return verify


def fresh_attempt_request_key(base_key, attempt_number):
    require(isinstance(base_key, str) and bool(base_key.strip()), "base request key required")
    require(type(attempt_number) is int and attempt_number >= 1, "invalid attempt number")
    suffix = f"#attempt-{attempt_number}"
    return base_key[:128 - len(suffix)] + suffix
