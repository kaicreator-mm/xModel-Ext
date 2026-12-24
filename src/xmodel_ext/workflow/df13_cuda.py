"""DF13 native CUDA execution route (V100 FP16/BF16) for matched arms.

Mirrors the existing CPU SFT lifecycle in adapters.training with an actual GPU
route: identical loss masks, supervised-token counting, checkpoint sealing,
receipts and reload checks. Sequential row presentation keeps the planned
supervised-token totals exact. Nothing here allocates or touches a device at
import; the caller owns admission and explicit approval.
"""
from pathlib import Path
import csv
import importlib.metadata as importlib_metadata
import importlib.util
import json
from math import isfinite
import os
import platform
import re
import shutil
import subprocess
import time

from ..contracts import ExportReceipt, TrainingReceipt, canonical, digest, require, record_identity
from ..adapters.training import (TrainingSpec, _files, prompt_completion_ids,
                                 trainable_layout_digest, _parameter_digest, seal_checkpoint)
from .df13_arms import render_prompt, train_route

CAPABILITY = {"float32": (7, 0), "float16": (7, 0), "bfloat16": (8, 0)}


def peek_cuda():
    """Observe through a short-lived driver probe, without a caller CUDA context."""
    import torch
    require(torch.cuda.is_available(), "CUDA required")
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,compute_cap,memory.total,memory.free",
         "--format=csv,noheader,nounits"], text=True, timeout=10)
    devices = []
    for row in csv.reader(output.splitlines()):
        require(len(row) == 6, "invalid nvidia-smi device row")
        index, uuid, name, capability, total, free = (part.strip() for part in row)
        major, minor = capability.split(".", 1)
        devices.append({"index": int(index), "uuid": uuid, "name": name,
                        "capability": [int(major), int(minor)],
                        "total_memory_bytes": int(total) * 1024**2,
                        "free_memory_bytes": int(free) * 1024**2})
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        selectors = [part.strip() for part in visible.split(",") if part.strip()]
        if all(part.isdigit() for part in selectors):
            indexes = {int(part) for part in selectors}
            devices = [device for device in devices if device["index"] in indexes]
        else:
            uuids = set(selectors)
            devices = [device for device in devices if device["uuid"] in uuids]
    require(devices and len(devices) == torch.cuda.device_count(), "CUDA device observation mismatch")
    first = devices[0]
    return {"name": first["name"], "capability": first["capability"],
            "total_memory_bytes": first["total_memory_bytes"],
            "free_memory_bytes": first["free_memory_bytes"],
            "device_count": len(devices),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda}


def cuda_preflight(peek, *, dtype):
    """Typed hardware/dtype observation; never asserts runnability."""
    train_route(dtype)
    reasons = [] if peek is not None else ["CUDA_UNAVAILABLE"]
    if peek is not None and tuple(peek["capability"]) < CAPABILITY[dtype]:
        reasons.append("DTYPE_CAPABILITY_NOT_MET")
    return {"scope": "DF13_CUDA_PREFLIGHT", "dtype": dtype, "route": train_route(dtype),
            "required_capability": list(CAPABILITY[dtype]), "device": peek,
            "reasons": reasons,
            "state": "READY_FOR_EXPLICIT_GPU_RUN" if not reasons else "HOLD",
            "runnable": False, "training_authorized": False}


def load_base_cuda(student_dir, dtype):
    import torch
    from transformers import AutoModelForCausalLM
    torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(str(student_dir), local_files_only=True,
        trust_remote_code=False, use_safetensors=True, dtype=torch_dtype).to("cuda")
    require(not getattr(model.config, "is_encoder_decoder", False), "causal LM required")
    model.config.use_cache = False
    require(all(p.device.type == "cuda" and p.dtype is torch_dtype for p in model.parameters()),
            "CUDA FP16/BF16 base required")
    return model


def require_finite_training_state(checkpoint):
    """Retain numeric failures explicitly instead of passing them to strict JSON contracts."""
    checkpoint = Path(checkpoint)
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    bad = []
    for entry in state.get("log_history", []):
        for key, value in entry.items():
            if type(value) is float and not isfinite(value):
                bad.append({"step": entry.get("step"), "metric": key,
                            "value": "NaN" if value != value else "Infinity" if value > 0 else "-Infinity"})
    if bad:
        payload = {"scope": "DF13_NONFINITE_TRAINING_METRICS", "metrics": bad,
                   "negative_result_retained": True}
        (checkpoint / "nonfinite-metrics.json").write_text(canonical(payload).decode() + "\n")
        require(False, "nonfinite training metrics retained; run is not a valid matched arm")
    return state


def train_cuda(spec, model, tokenizer, output_root):
    """One matched-arm native LoRA SFT run; caller supplies a fresh verified CUDA base."""
    require(isinstance(spec, TrainingSpec), "training spec required")
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    c = spec.controls
    maximum = c["max_steps"]
    suffix = spec.route.rsplit("-", 2)[-2]
    dtype = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}.get(suffix)
    require(dtype is not None and spec.route == train_route(dtype), "route/dtype mismatch")
    require(all(p.device.type == "cuda" for p in model.parameters()), "CUDA base required")
    out = Path(output_root)
    require(not out.exists(), "existing training output")
    rows = [{"prompt": render_prompt(r), "completion": r["target"]} for r in spec.data.rows]
    expected = [prompt_completion_ids(tokenizer, r["prompt"], r["completion"], spec.max_length)
                for r in rows]
    seen = []

    class CounterTrainer(SFTTrainer):
        # Count the exact supervised next-token positions presented during updates.
        supervised_tokens = 0
        def compute_loss(self, model, inputs, *args, **kwargs):
            if model.training:
                self.supervised_tokens += int((inputs["labels"][..., 1:] != -100).sum().item())
            return super().compute_loss(model, inputs, *args, **kwargs)

    class Witness(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            require(state.global_step == 0, "unexpected resume state")
        def on_step_end(self, args, state, control, **kw):
            seen.append(state.global_step)
            if state.global_step == maximum:
                control.should_save = True
                control.should_training_stop = True
            return control

    cfg = SFTConfig(output_dir=str(out), max_steps=maximum, max_length=spec.max_length,
        packing=False, padding_free=False, completion_only_loss=True, assistant_only_loss=False,
        eos_token=tokenizer.eos_token, shuffle_dataset=False, use_cpu=False,
        fp16=suffix == "fp16", bf16=suffix == "bf16", tf32=False, gradient_checkpointing=False,
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        learning_rate=c["learning_rate"], optim="adamw_torch", save_strategy="no",
        save_only_model=False, logging_steps=1, logging_nan_inf_filter=False,
        eval_strategy="no", report_to=[], seed=c["seed"], data_seed=c["seed"],
        dataloader_num_workers=0, disable_tqdm=True, train_sampling_strategy="sequential")
    require(not cfg.use_cpu and cfg.train_sampling_strategy == "sequential" and
            not cfg.shuffle_dataset, "sequential CUDA route required")
    trainer = CounterTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer, peft_config=LoraConfig(r=c["rank"], lora_alpha=2 * c["rank"],
        lora_dropout=0.0, bias="none", target_modules=list(spec.target_modules),
        task_type="CAUSAL_LM"), callbacks=[Witness()])
    require(trainable_layout_digest(trainer.model) == c["trainable_parameters_digest"],
            "planned trainable layout mismatch")
    require(len(trainer.train_dataset) == len(expected), "native dataset denominator mismatch")
    for row, (ids, labels) in zip(trainer.train_dataset, expected, strict=True):
        require(list(row["input_ids"]) == ids and list(row["labels"]) == labels,
                "native loss mask mismatch")
    batch = trainer.data_collator([trainer.train_dataset[i] for i in range(len(expected))])
    for i, (ids, labels) in enumerate(expected):
        require(batch["input_ids"][i].tolist()[:len(ids)] == ids and
                batch["labels"][i].tolist()[:len(labels)] == labels and
                all(x == -100 for x in batch["labels"][i].tolist()[len(labels):]),
                "collator loss mask mismatch")
    frozen = _parameter_digest(trainer.model, False)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    trainer.train()
    wall = time.monotonic() - started
    require(seen == list(range(1, maximum + 1)) and trainer.state.global_step == maximum,
            "actual update mismatch")
    require(_parameter_digest(trainer.model, False) == frozen, "base parameters changed")
    tokens = trainer.supervised_tokens
    require(tokens > 0, "no supervised tokens")
    require(all(torch.isfinite(p.detach()).all().item() for p in trainer.model.parameters()),
            "nonfinite trained parameter")
    checkpoint = out / ("checkpoint-" + str(maximum))
    require_finite_training_state(checkpoint)
    sealed = seal_checkpoint(checkpoint, spec, maximum, tokens)
    export = out / "export"
    require(not export.exists(), "existing export")
    trainer.model.save_pretrained(export, safe_serialization=True)
    tokenizer.save_pretrained(export)
    artifact = digest(_files(export))
    peak = int(torch.cuda.max_memory_allocated())
    receipt = TrainingReceipt(spec.data.manifest.namespace, record_identity(spec.budget),
        spec.student.content_digest, spec.data.manifest.manifest_digest, artifact,
        maximum, tokens, c["seed"])
    return {"state": "COMPLETE", "step": maximum, "actual_tokens": tokens, "updates": seen,
            "token_measure": "SUPERVISED_NEXT_TOKEN_POSITIONS", "checkpoint": str(checkpoint),
            "checkpoint_digest": digest(sealed), "frozen_digest": frozen,
            "actual_controls": c, "export": str(export), "artifact_digest": artifact,
            "training_receipt": receipt, "route": spec.route, "gpu_route": "CUDA",
            "wall_seconds": wall, "peak_allocated_bytes": peak}


def attach_adapter(base, export):
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, str(export), is_trainable=False,
                                      local_files_only=True).eval()
    model.config.use_cache = True
    return model


def reload_cuda(spec, base, tokenizer, export, expected_artifact_digest, prompt):
    """Actual adapter reload and finite CUDA forward; no acquisition."""
    import torch
    require(digest(_files(Path(export))) == expected_artifact_digest, "export identity mismatch")
    require(isinstance(prompt, str) and 0 < len(prompt.strip()) <= 512,
            "bounded reload prompt required")
    model = attach_adapter(base, export)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        logits = model(**inputs).logits
    require(torch.isfinite(logits).all().item(), "nonfinite reload")
    dtype = str(next(base.parameters()).dtype)
    suffix = spec.route.rsplit("-", 2)[-2]
    evidence = {"artifact": expected_artifact_digest, "spec": spec.identity,
                "shape": list(logits.shape), "finite": True,
                "route": "CUDA_" + suffix.upper() + "_FORWARD", "gpu_route": "CUDA",
                "dtype": dtype}
    return (ExportReceipt(spec.data.manifest.namespace, spec.student.content_digest,
                          expected_artifact_digest, digest(evidence)), evidence)


def generate_outputs(model, tokenizer, rows, *, max_new_tokens):
    """Greedy bounded generation with per-row resource measurement."""
    import torch
    require(type(max_new_tokens) is int and 1 <= max_new_tokens <= 512,
            "bounded generation required")
    eos = tokenizer.eos_token_id
    require(type(eos) is int, "missing EOS id")
    require(all(p.device.type == "cuda" for p in model.parameters()), "CUDA model required")
    model.eval()
    outputs = []
    for r in rows:
        prompt = render_prompt(r)
        require(tokenizer.eos_token not in prompt, "embedded EOS in prompt")
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.inference_mode():
            seq = model.generate(**inputs, do_sample=False, num_beams=1,
                max_new_tokens=max_new_tokens, eos_token_id=eos,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos)
        torch.cuda.synchronize()
        latency = int(round((time.monotonic() - started) * 1000))
        fresh = seq[0][inputs["input_ids"].shape[1]:].tolist()
        require(len(fresh) <= max_new_tokens, "generation bound exceeded")
        outputs.append({"id": r["id"],
                        "text": tokenizer.decode(fresh, skip_special_tokens=True),
                        "status": "EOS" if eos in fresh else "LENGTH",
                        "latency_ms": latency, "generated_tokens": len(fresh),
                        "peak_vram_bytes": int(torch.cuda.max_memory_allocated())})
    return outputs


# ---------------------------------------------------------------------------
# T02B native dependency/version matrix and environment observation.
# Nothing here downloads, installs, allocates a GPU or runs a training backend.
# ---------------------------------------------------------------------------

NATIVE_DEPENDENCIES = {
    "torch": {"minimum_version": "2.1", "required": True},
    "transformers": {"minimum_version": "4.44", "required": True},
    "trl": {"minimum_version": "0.12", "required": True},
    "peft": {"minimum_version": "0.12", "required": True},
    "accelerate": {"minimum_version": "1.0", "required": True},
    "datasets": {"minimum_version": "2.20", "required": True},
    "tokenizers": {"minimum_version": "0.19", "required": True},
    "safetensors": {"minimum_version": "0.4", "required": True},
    # Optional: only QLoRA/4-bit routes need bitsandbytes; lora_sft never requires it.
    "bitsandbytes": {"minimum_version": None, "required": False},
}


def _release_tuple(version_text):
    if not isinstance(version_text, str):
        return None
    m = re.match(r"\s*(\d+(?:\.\d+)*)", version_text)
    if m is None:
        return None
    return tuple(int(x) for x in m.group(1).split("."))


def _version_at_least(version_text, minimum_text):
    v, m = _release_tuple(version_text), _release_tuple(minimum_text)
    if v is None or m is None:
        return None
    width = max(len(v), len(m))
    return v + (0,) * (width - len(v)) >= m + (0,) * (width - len(m))


def native_dependency_matrix(package_overrides=None):
    """Version/presence matrix via metadata without importing packages at module load.

    package_overrides (optional dict name -> version string or None for missing)
    represents a declared environment snapshot and is labelled per entry.
    """
    overrides = package_overrides if isinstance(package_overrides, dict) else {}
    entries = {}
    for name, spec in NATIVE_DEPENDENCIES.items():
        minimum = spec["minimum_version"]
        required = spec["required"]
        reasons = []
        overridden = name in overrides
        if overridden:
            version_text = overrides[name] if isinstance(overrides[name], str) else None
            installed = version_text is not None
            importable = installed
            source = "PACKAGE_OVERRIDE"
        else:
            try:
                version_text = importlib_metadata.version(name)
            except Exception:
                version_text = None
            try:
                importable = importlib.util.find_spec(name) is not None
            except (ImportError, ValueError, AttributeError):
                importable = False
            installed = version_text is not None and importable
            source = "LIVE_METADATA"
        version_ok = None
        if installed and minimum is not None:
            version_ok = _version_at_least(version_text, minimum)
            if version_ok is False:
                reasons.append("NATIVE_DEPENDENCY_VERSION_TOO_OLD")
            elif version_ok is None:
                reasons.append("NATIVE_DEPENDENCY_VERSION_UNPARSEABLE")
        if not installed:
            reasons.append("NATIVE_DEPENDENCY_MISSING" if required else "OPTIONAL_DEPENDENCY_NOT_INSTALLED")
        elif not importable:
            reasons.append("NATIVE_DEPENDENCY_NOT_IMPORTABLE")
        if minimum is not None:
            ok = bool(installed and importable and version_ok is True)
        else:
            ok = bool(installed and importable)
        state = "PASS" if ok else ("HOLD" if required else "OPTIONAL_UNAVAILABLE")
        entries[name] = {
            "package": name, "required": required, "installed": bool(installed),
            "importable": bool(importable), "version": version_text,
            "minimum_version": minimum, "version_ok": version_ok,
            "state": state, "ok": ok if required else True,
            "reasons": reasons, "observation": source,
        }
    missing = sorted(n for n, e in entries.items() if e["required"] and not e["installed"])
    too_old = sorted(n for n, e in entries.items() if e["required"] and e["installed"]
                     and e["version_ok"] is False)
    unparseable = sorted(n for n, e in entries.items() if e["required"] and e["installed"]
                         and "NATIVE_DEPENDENCY_VERSION_UNPARSEABLE" in e["reasons"])
    all_required_ok = not missing and not too_old and not unparseable and all(
        e["ok"] for e in entries.values() if e["required"])
    return {"scope": "NATIVE_DEPENDENCY_MATRIX", "packages": entries,
            "required_missing": missing, "version_mismatches": too_old,
            "version_unparseable": unparseable,
            "all_required_ok": all_required_ok, "auto_install": False}


def _clean_device_identity(peek):
    if not isinstance(peek, dict):
        return None
    capability = peek.get("capability")
    cap = None
    if isinstance(capability, (list, tuple)) and len(capability) == 2 and \
            all(type(x) is int for x in capability):
        cap = [int(capability[0]), int(capability[1])]
    total = peek.get("total_memory_bytes")
    return {"name": peek.get("name") if isinstance(peek.get("name"), str) else None,
            "capability": cap,
            "total_memory_bytes": int(total) if type(total) is int and not isinstance(total, bool) else None,
            "device_count": peek.get("device_count") if type(peek.get("device_count")) is int else None}


def observe_preflight_environment(*, environment=None, route=None, dtype=None, renderer=None,
                                  disk_path=None):
    """Observe native deps, Python/CUDA/device and instantaneous resource readings.

    Transient free-memory/disk readings are kept in measured_readings and never
    enter environment_identity, so ordinary memory fluctuation is not mistaken
    for an environment identity change.
    """
    env = environment if isinstance(environment, dict) else {}
    matrix = native_dependency_matrix(env.get("packages"))
    torch_version = matrix["packages"]["torch"]["version"]
    cuda_runtime_version = env.get("torch_cuda_version", "__LIVE__")

    gpu_live_observed = False
    if "cuda" in env:
        peek = env["cuda"] if isinstance(env["cuda"], dict) else None
        cuda_runtime_version = env.get("torch_cuda_version",
                                       (peek or {}).get("cuda_version")) if cuda_runtime_version == "__LIVE__" else cuda_runtime_version
    elif env.get("cuda_available") is False:
        peek = None
    else:
        peek = None
        if matrix["packages"]["torch"]["installed"]:
            try:
                peek = peek_cuda()
                gpu_live_observed = True
            except Exception:
                peek = None
    if cuda_runtime_version == "__LIVE__":
        cuda_runtime_version = (peek or {}).get("cuda_version")
        if cuda_runtime_version is None and matrix["packages"]["torch"]["installed"] and not env:
            try:
                import torch
                cuda_runtime_version = torch.version.cuda
            except Exception:
                cuda_runtime_version = None

    measured_ram = None
    if "available_ram_bytes" in env:
        measured_ram = env["available_ram_bytes"]
    else:
        try:
            from ..models.selection.local_runtime import available_cpu_bytes
            measured_ram = available_cpu_bytes()
        except Exception:
            measured_ram = None

    free_vram = None
    if "free_vram_bytes" in env:
        free_vram = env["free_vram_bytes"]
    elif "available_vram_bytes" in env:
        free_vram = env["available_vram_bytes"]
    elif isinstance(peek, dict):
        free_vram = peek.get("free_memory_bytes")

    total_vram = env.get("total_vram_bytes",
                         peek.get("total_memory_bytes") if isinstance(peek, dict) else None)

    free_disk = env.get("free_disk_bytes")
    total_disk = None
    if free_disk is None and disk_path is not None:
        try:
            usage = shutil.disk_usage(str(disk_path))
            free_disk, total_disk = int(usage.free), int(usage.total)
        except OSError:
            free_disk = None

    measured = {"kind": "MEASURED_OBSERVATION", "measured": True,
                "available_ram_bytes": measured_ram,
                "free_vram_bytes": free_vram, "total_vram_bytes": total_vram,
                "free_disk_bytes": free_disk, "total_disk_bytes": total_disk,
                "device_capability": list(peek["capability"]) if isinstance(peek, dict) and
                                     isinstance(peek.get("capability"), (list, tuple)) else None,
                "device_name": peek.get("name") if isinstance(peek, dict) else None,
                "measured_peak_bytes": None, "measured_peak_vram_bytes": None,
                "gpu_allocated": False}

    identity_body = {
        "python_version": platform.python_version(),
        "package_versions": {name: matrix["packages"][name]["version"] for name in sorted(NATIVE_DEPENDENCIES)},
        "torch_version": torch_version,
        "torch_cuda_version": cuda_runtime_version,
        "device": _clean_device_identity(peek),
        "route": route, "dtype": dtype, "renderer": renderer,
    }
    environment_block = {
        "source": "LIVE_OBSERVED" if not env else "CALLER_SUPPLIED_SNAPSHOT",
        "gpu_live_observed": gpu_live_observed,
        "python_version": identity_body["python_version"],
        "torch_version": torch_version, "torch_cuda_version": cuda_runtime_version,
        "cuda_available": peek is not None,
        "device": peek,
        "dependency_matrix": matrix,
        "identity": identity_body,
        "environment_digest": digest(identity_body),
    }
    crosscheck, blockers = _snapshot_crosscheck(env, environment_block, matrix, peek)
    environment_block["live_crosscheck"] = crosscheck
    environment_block["confirmation_policy"] = "LIVE_OBSERVED_ONLY_NO_SNAPSHOT_AUTHORITY"
    environment_block["confirmation_blockers"] = blockers
    environment_block["run_confirmation_allowed"] = (not blockers)
    environment_block["training_authorized"] = False
    return environment_block, measured


def _snapshot_crosscheck(env, environment_block, matrix, peek):
    """Cross-check caller snapshots against live package metadata / device where available.

    Diagnostics never turn a snapshot into live evidence: any CALLER_SUPPLIED_SNAPSHOT
    is non-confirming for actual runs and may be stale or replayed.
    """
    source = environment_block["source"]
    live_matrix = native_dependency_matrix(None) if env else matrix
    pkg_checks, pkg_mismatches = {}, []
    for name, entry in matrix["packages"].items():
        live_v = live_matrix["packages"][name]["version"]
        used_v = entry["version"]
        overridden = entry.get("observation") == "PACKAGE_OVERRIDE"
        if overridden:
            if live_v is not None:
                match = (used_v == live_v)
                if not match:
                    pkg_mismatches.append(name)
                pkg_checks[name] = {"snapshot_version": used_v, "live_metadata_version": live_v,
                                    "live_metadata_available": True, "match": match}
            else:
                pkg_checks[name] = {"snapshot_version": used_v, "live_metadata_version": None,
                                    "live_metadata_available": False, "match": None}
        else:
            pkg_checks[name] = {"snapshot_version": used_v, "live_metadata_version": live_v,
                                "live_metadata_available": live_v is not None,
                                "match": (used_v == live_v)}

    live_peek = None
    if env:
        try:
            import sys
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                live_peek = peek_cuda()
        except Exception:
            live_peek = None
    dev_mm = []
    compared = False
    dev_match = None
    if isinstance(peek, dict) and live_peek is not None:
        compared = True
        s_cap, l_cap = peek.get("capability"), live_peek.get("capability")
        if s_cap is not None and list(s_cap) != list(l_cap):
            dev_mm.append("DEVICE_CAPABILITY_SNAPSHOT_MISMATCH")
        s_name, l_name = peek.get("name"), live_peek.get("name")
        if isinstance(s_name, str) and s_name != l_name:
            dev_mm.append("DEVICE_NAME_SNAPSHOT_MISMATCH")
        s_cnt, l_cnt = peek.get("device_count"), live_peek.get("device_count")
        if type(s_cnt) is int and s_cnt != l_cnt:
            dev_mm.append("DEVICE_COUNT_SNAPSHOT_MISMATCH")
        dev_match = not dev_mm
    device_cross = {"snapshot_device_supplied": isinstance(peek, dict) and bool(env),
                    "live_device_observed": live_peek is not None,
                    "compared": compared, "match": dev_match, "mismatches": dev_mm,
                    "snapshot_cuda_none_but_live_gpu_present": (bool(env) and peek is None and live_peek is not None)}

    cross = {"live_package_metadata_checked": True, "package_checks": pkg_checks,
             "package_mismatches": sorted(pkg_mismatches),
             "device": device_cross, "live_gpu_observed_for_crosscheck": live_peek is not None}
    blockers = []
    if source != "LIVE_OBSERVED":
        blockers.extend(["CALLER_SUPPLIED_SNAPSHOT_NOT_CONFIRMATION_AUTHORITY",
                         "SNAPSHOT_MAY_BE_REPLAYED_OR_STALE"])
    if pkg_mismatches:
        blockers.append("PACKAGE_VERSION_SNAPSHOT_MISMATCH")
    if dev_mm:
        blockers.append("DEVICE_SNAPSHOT_MISMATCH")
    if not environment_block["gpu_live_observed"]:
        blockers.append("LIVE_GPU_NOT_OBSERVED")
    if source == "LIVE_OBSERVED" and not matrix["all_required_ok"]:
        blockers.append("LIVE_DEPENDENCY_MATRIX_NOT_OK")
    return cross, list(dict.fromkeys(blockers))


def require_live_gpu_admission(dtype):
    """Admission gate for actual T03B GPU runs: live observation only, never snapshots.

    Rejects any non-live/supplied-snapshot environment and any live/snapshot
    mismatch before touching training. Passing admission still requires explicit
    --approve-gpu from the caller and never sets training_authorized.
    """
    train_route(dtype)
    env_block, measured = observe_preflight_environment(route=train_route(dtype), dtype=dtype)
    cross = env_block.get("live_crosscheck") or {}
    if env_block.get("source") != "LIVE_OBSERVED" or not env_block.get("gpu_live_observed") or \
            not env_block.get("run_confirmation_allowed") or cross.get("package_mismatches"):
        raise ValueError("LIVE_OBSERVED GPU environment required; caller snapshots cannot confirm a run: " +
                         "|".join(env_block.get("confirmation_blockers") or ["SNAPSHOT_REJECTED"]))
    from .gpu_slot import pressure
    live = peek_cuda()
    pressure(live, 2 * 1024**3)
    check = cuda_preflight(live, dtype=dtype)
    require(check["state"] == "READY_FOR_EXPLICIT_GPU_RUN",
            "cuda preflight blocked: " + "|".join(check["reasons"]))
    return {"environment": env_block, "measured": measured, "cuda_preflight": check,
            "source": "LIVE_OBSERVED", "run_confirmation_allowed": True,
            "training_authorized": False, "requires_explicit_approval": True}


def train_cuda_bounded(spec, model, tokenizer, output_root, *, student_dir, run_id, plan_id,
                       df13_plan_id=None, dtype=None, gradient_accumulation_steps=1, **kwargs):
    """Bounded zero-start CUDA arm via the shared native runner (writes native-terminal.json).

    Preserves DF13 routes trl-peft-cuda-{fp32,fp16,bf16}-v1. Checkpoints, export and
    state checkpoints live under <output_root>/native; receipts live directly in
    <output_root>. Caller must supply explicit approval and a fresh CUDA base.
    """
    suffix = spec.route.rsplit("-", 2)[-2]
    route_dtype = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}.get(suffix)
    dtype = dtype or route_dtype
    require(dtype == route_dtype and spec.route == train_route(dtype), "route/dtype mismatch")
    from ..adapters.training.native import execute_native_attempt
    extra_cb = kwargs.pop("extra_callbacks", ())
    base_loader = kwargs.pop("base_loader", None) or (lambda: load_base_cuda(student_dir, dtype))
    return execute_native_attempt(
        spec, model, tokenizer, output_root, run_id=run_id, plan_id=plan_id,
        df13_plan_id=df13_plan_id, render_prompt=render_prompt, device="cuda", dtype=dtype,
        route=spec.route, gradient_accumulation_steps=gradient_accumulation_steps,
        student_dir=str(student_dir), base_loader=base_loader, extra_callbacks=extra_cb, **kwargs)
