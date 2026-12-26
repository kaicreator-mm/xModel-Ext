"""DF13 native CUDA execution route (V100 FP16/BF16) for matched arms.

Mirrors the existing CPU SFT lifecycle in adapters.training with an actual GPU
route: identical loss masks, supervised-token counting, checkpoint sealing,
receipts and reload checks. Sequential row presentation keeps the planned
supervised-token totals exact. Nothing here allocates or touches a device at
import; the caller owns admission and explicit approval.
"""
from pathlib import Path
import csv
import hashlib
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

from ..contracts import ExportReceipt, TrainingReceipt, canonical, digest, loads, require, record_identity
from ..adapters.training import (TrainingSpec, _files, prompt_completion_ids,
                                 trainable_layout_digest, _parameter_digest, seal_checkpoint)
from .df13_arms import render_prompt, train_route

CAPABILITY = {"float32": (7, 0), "float16": (7, 0), "bfloat16": (8, 0)}


def peek_cuda():
    """Observe through a short-lived driver probe, without a caller CUDA context.

    Integrates #97 (#95): nvidia-smi supplies index/uuid/name/compute_cap/memory so
    preflight in the API process never initializes a CUDA context via
    torch.cuda.get_device_properties / mem_get_info. Respects CUDA_VISIBLE_DEVICES
    and cross-checks visible count with torch.cuda.device_count() (driver query only).
    """
    import torch
    require(torch.cuda.is_available(), "CUDA required")
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,compute_cap,memory.total,memory.free",
         "--format=csv,noheader,nounits"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=10, check=True, shell=False)
    devices = []
    for row in csv.reader(proc.stdout.splitlines()):
        if not row:
            continue
        require(len(row) == 6, "invalid nvidia-smi device row")
        index, uuid, name, capability, total, free = (part.strip() for part in row)
        major, minor = capability.split(".", 1)
        devices.append({"index": int(index), "uuid": uuid, "name": name,
                        "capability": [int(major), int(minor)],
                        "total_memory_bytes": int(total) * 1024**2,
                        "free_memory_bytes": int(free) * 1024**2})
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and visible != "-1":
        selectors = [part.strip() for part in visible.split(",") if part.strip()]
        if all(part.isdigit() for part in selectors):
            indexes = {int(part) for part in selectors}
            devices = [device for device in devices if device["index"] in indexes]
        else:
            uuids = set(selectors)
            devices = [device for device in devices if device["uuid"] in uuids]
    require(devices and len(devices) == torch.cuda.device_count(), "CUDA device observation mismatch")
    first = devices[0]
    return {"name": first["name"], "capability": first["capability"], "uuid": first["uuid"],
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


# ---------------------------------------------------------------------------
# R6 07A isolated CUDA / nvidia-smi observation helpers.
# These build controlled argv lists (shell=False, never string commands) and run
# torch only inside a short-lived child interpreter. Importing this module or
# calling these helpers never imports torch into the API process.
# ---------------------------------------------------------------------------

NVIDIA_SMI_QUERY_FIELDS = ("index", "uuid", "name", "driver_version", "memory.total", "memory.free", "compute_cap")


def _valid_tool_reference(tool, label):
    if not isinstance(tool, str) or re.fullmatch(r"[A-Za-z0-9_./\\:-]+", tool) is None or tool.startswith("-"):
        raise ValueError("invalid " + label + " reference")
    return tool


def nvidia_smi_query_argv(nvidia_smi="nvidia-smi", *, with_compute_cap=True):
    """Controlled nvidia-smi query argv (list form, no shell, no free-text flags)."""
    import re as _re
    if not isinstance(nvidia_smi, str) or _re.fullmatch(r"[A-Za-z0-9_./\\:-]+", nvidia_smi) is None or nvidia_smi.startswith("-"):
        raise ValueError("invalid nvidia-smi executable reference")
    fields = ["index", "uuid", "name", "driver_version", "memory.total", "memory.free"]
    if with_compute_cap:
        fields.append("compute_cap")
    return [nvidia_smi, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]


def parse_nvidia_smi_csv(text):
    """Parse controlled nvidia-smi CSV output into typed GPU rows (None, never 0, when unknown).

    nvidia-smi `--format=csv,noheader` emits unquoted comma-separated columns.
    """
    import re as _re
    rows = []
    if not isinstance(text, str):
        return rows
    for line in text.splitlines():
        if not line.strip():
            continue
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) < 6:
            continue
        idx_match = _re.fullmatch(r"\d+", cells[0])
        index = int(cells[0]) if idx_match else None
        if index is None:
            continue
        uuid = cells[1] if cells[1] and not cells[1].startswith("[") and cells[1].upper() != "N/A" else None
        name = cells[2] if cells[2] and cells[2].upper() != "N/A" else None
        driver_version = cells[3] if cells[3] and cells[3].upper() != "N/A" and not cells[3].startswith("[") else None

        def _mib_to_bytes(raw):
            if _re.fullmatch(r"\d+(?:\.\d+)?", raw):
                return int(float(raw) * 1024 * 1024)
            return None

        total_bytes = _mib_to_bytes(cells[4])
        free_bytes = _mib_to_bytes(cells[5])
        compute_cap = cells[6] if len(cells) >= 7 else None
        cap_pair = None
        if compute_cap:
            cap_match = _re.fullmatch(r"(\d+)\.(\d+)", compute_cap)
            if cap_match:
                cap_pair = [int(cap_match.group(1)), int(cap_match.group(2))]
            else:
                compute_cap = None
        rows.append({
            "index": index, "uuid": uuid, "name": name, "driver_version": driver_version,
            "total_memory_bytes": total_bytes, "free_memory_bytes": free_bytes,
            "compute_capability": compute_cap, "capability": cap_pair,
        })
    rows.sort(key=lambda row: row["index"])
    return rows


def parse_nvidia_smi_header(text):
    """Extract Driver Version and max CUDA Version from the plain nvidia-smi banner."""
    import re as _re
    driver_version = None
    cuda_version = None
    if isinstance(text, str):
        m = _re.search(r"Driver Version:\s*([0-9A-Za-z.\-]+)", text)
        if m:
            driver_version = m.group(1)
        c = _re.search(r"CUDA Version:\s*([0-9.]+)", text)
        if c:
            cuda_version = c.group(1)
    return {"driver_version": driver_version, "cuda_version": cuda_version}


def _cuda_child_collect(config):
    """Runs inside the short child process only; never called in the API process."""
    import importlib
    import json
    import subprocess
    import sys

    nvidia_smi_argv = list(config["nvidia_smi_header_argv"])
    smi_available = False
    header = {"driver_version": None, "cuda_version": None}
    smi_rows = []
    try:
        proc = subprocess.run(nvidia_smi_argv, shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=6)
        if proc.returncode == 0:
            smi_available = True
            header = parse_nvidia_smi_header(proc.stdout.decode("utf-8", errors="replace"))
    except Exception:
        smi_available = False
    query_argv = list(config["nvidia_smi_query_cap_argv"])
    try:
        q = subprocess.run(query_argv, shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=6)
        if q.returncode != 0:
            q = subprocess.run(list(config["nvidia_smi_query_plain_argv"]), shell=False,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=6)
        if q.returncode == 0:
            smi_available = True
            smi_rows = parse_nvidia_smi_csv(q.stdout.decode("utf-8", errors="replace"))
    except Exception:
        pass

    torch_installed = False
    torch_version = None
    torch_cuda_version = None
    torch_cuda_available = False
    torch_devices = []
    torch_error = None
    try:
        torch_mod = importlib.import_module("torch")
        torch_installed = True
        torch_version = getattr(torch_mod, "__version__", None)
        torch_cuda_version = getattr(getattr(torch_mod, "version", None), "cuda", None)
        torch_cuda_available = bool(torch_mod.cuda.is_available())
        if torch_cuda_available:
            count = int(torch_mod.cuda.device_count())
            for i in range(count):
                props = torch_mod.cuda.get_device_properties(i)
                free_b = None
                try:
                    free_b = int(torch_mod.cuda.mem_get_info(i)[0])
                except Exception:
                    free_b = None
                torch_devices.append({
                    "index": i, "name": getattr(props, "name", None),
                    "capability": [int(props.major), int(props.minor)],
                    "total_memory_bytes": int(props.total_memory), "torch_free_memory_bytes": free_b,
                })
    except Exception as exc:
        torch_error = type(exc).__name__
        torch_cuda_available = False

    by_index = {}
    for row in smi_rows:
        entry = dict(by_index.get(row["index"], {}))
        entry.update({"index": row["index"], "uuid": row["uuid"], "name": row["name"] or entry.get("name"),
                      "driver_version": row["driver_version"],
                      "total_memory_bytes": row["total_memory_bytes"] if row["total_memory_bytes"] is not None else entry.get("total_memory_bytes"),
                      "free_memory_bytes": row["free_memory_bytes"],
                      "capability": entry.get("capability") or row["capability"],
                      "compute_capability": row["compute_capability"]})
        by_index[row["index"]] = entry
    for row in torch_devices:
        entry = dict(by_index.get(row["index"], {}))
        entry.update({"index": row["index"], "name": entry.get("name") or row["name"],
                      "capability": row["capability"],
                      "total_memory_bytes": entry.get("total_memory_bytes") or row["total_memory_bytes"],
                      "torch_free_memory_bytes": row["torch_free_memory_bytes"]})
        entry.setdefault("uuid", None)
        entry.setdefault("free_memory_bytes", row["torch_free_memory_bytes"])
        entry.setdefault("driver_version", header.get("driver_version"))
        by_index[row["index"]] = entry

    devices = [by_index[k] for k in sorted(by_index)]
    return {
        "nvidia_smi_available": smi_available,
        "driver_version": header.get("driver_version") or (devices[0]["driver_version"] if devices else None),
        "cuda_driver_version": header.get("cuda_version"),
        "torch_installed": torch_installed, "torch_version": torch_version,
        "cuda_version": torch_cuda_version, "torch_cuda_available": bool(torch_cuda_available),
        "cuda_available": bool(torch_cuda_available), "device_count": len(devices),
        "devices": devices, "torch_error": torch_error,
        "python_version": sys.version.split()[0],
    }


def build_cuda_probe_script(nvidia_smi="nvidia-smi"):
    """Self-contained short-child script string for CUDA observation via stdin."""
    import inspect
    config = {
        "nvidia_smi_header_argv": [nvidia_smi_query_argv(nvidia_smi)[0]],
        "nvidia_smi_query_cap_argv": nvidia_smi_query_argv(nvidia_smi, with_compute_cap=True),
        "nvidia_smi_query_plain_argv": nvidia_smi_query_argv(nvidia_smi, with_compute_cap=False),
    }
    parts = [
        "import json, subprocess, sys\n",
        inspect.getsource(nvidia_smi_query_argv),
        inspect.getsource(parse_nvidia_smi_csv),
        inspect.getsource(parse_nvidia_smi_header),
        inspect.getsource(_cuda_child_collect),
        "\n_CONFIG = json.loads(" + repr(json.dumps(config, ensure_ascii=False, allow_nan=False)) + ")\n",
        "_RESULT = _cuda_child_collect(_CONFIG)\n",
        "sys.stdout.write(json.dumps(_RESULT, ensure_ascii=False, allow_nan=False))\n",
    ]
    return "".join(parts)


def observe_cuda_subprocess(*, python_executable=None, timeout=20.0, runner=None, nvidia_smi="nvidia-smi"):
    """Observe CUDA in a short isolated subprocess; API process never imports torch.

    runner (optional) follows (argv, *, input, timeout) -> CompletedProcess-like and
    defaults to subprocess.run with shell=False. Observation is never admission.
    """
    import subprocess
    import sys
    exe = python_executable if python_executable is not None else sys.executable
    if not isinstance(exe, str) or re.fullmatch(r"[A-Za-z0-9_./\\:+][A-Za-z0-9_ ./\\:+-]{0,4094}", exe) is None or " -" in exe:
        raise ValueError("invalid local python executable reference")
    nvidia_smi = _valid_tool_reference(nvidia_smi, "nvidia-smi executable")
    timeout_value = float(timeout)
    if not isfinite(timeout_value) or timeout_value <= 0:
        raise ValueError("timeout must be a positive finite number")
    argv = [exe, "-I", "-"]
    script = build_cuda_probe_script(nvidia_smi).encode("utf-8")
    started = time.monotonic()
    returncode, timed_out, stderr_tail, parsed = None, False, None, None
    try:
        if runner is None:
            proc = subprocess.run(argv, input=script, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  timeout=timeout_value, shell=False, check=False)
        else:
            proc = runner(list(argv), input=script, timeout=timeout_value)
        returncode = proc.get("returncode") if isinstance(proc, dict) else proc.returncode
        out = (proc.get("stdout") if isinstance(proc, dict) else proc.stdout) or b""
        err = (proc.get("stderr") if isinstance(proc, dict) else proc.stderr) or b""
        if isinstance(out, bytes):
            out_text = out.decode("utf-8", errors="replace")
        else:
            out_text = str(out)
        if isinstance(err, bytes):
            stderr_tail = err.decode("utf-8", errors="replace")[-300:].replace("\n", " ")
        elif err:
            stderr_tail = str(err)[-300:].replace("\n", " ")
        if returncode == 0:
            try:
                candidate = json.loads(out_text)
                if isinstance(candidate, dict):
                    parsed = candidate
            except ValueError:
                parsed = None
    except (subprocess.TimeoutExpired, TimeoutError):
        timed_out = True
    except Exception as exc:
        stderr_tail = type(exc).__name__
    duration_ms = max(0, int(round((time.monotonic() - started) * 1000)))
    ok = parsed is not None and returncode == 0 and not timed_out
    payload = dict(parsed) if ok else {}
    cuda_available = payload.get("cuda_available") if ok and type(payload.get("cuda_available")) is bool else None
    devices = payload.get("devices") if isinstance(payload.get("devices"), list) else []
    return {
        "scope": "CUDA_SUBPROCESS_OBSERVATION", "transport": "local",
        "cuda_available": cuda_available, "gpu_live_observed": bool(ok and cuda_available),
        "torch_installed": payload.get("torch_installed"), "torch_version": payload.get("torch_version"),
        "cuda_version": payload.get("cuda_version"), "nvidia_smi_available": payload.get("nvidia_smi_available"),
        "driver_version": payload.get("driver_version"), "cuda_driver_version": payload.get("cuda_driver_version"),
        "device_count": payload.get("device_count", len(devices)), "devices": devices,
        "state": "READY" if (ok and cuda_available is True) else "HOLD",
        "runnable": False, "training_authorized": False,
        "returncode": returncode, "timed_out": timed_out, "duration_ms": duration_ms,
        "stderr_tail": stderr_tail, "error": None if ok else (payload or {}).get("torch_error"),
        "raw": payload if ok else None, "argv": list(argv),
    }


def probe_capability_snapshot(ref, registry, **kwargs):
    """Lazy delegate to workflow.environments (keeps df13_cuda free of import cycles)."""
    from .environments import probe_environment
    return probe_environment(ref, registry, **kwargs)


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


QUEUE_PROBE_RECEIPT_SCHEMA = "xmodel.r6.queue-idle-probe-receipt.v1"
DEFAULT_QUEUE_PROBE_MAX_AGE_SECONDS = 60.0


def queue_idle_probe_binding(*, effective_config_digest, project_id=None, start_ref_digest=None,
                             model_dir=None, output_dir=None):
    """Canonical job binding for one queue-idle probe receipt (prevents cross-job replay)."""
    return {
        "effective_config_digest": str(effective_config_digest),
        "project_id": project_id if project_id is not None else None,
        "start_ref_digest": start_ref_digest if start_ref_digest is not None else None,
        "model_dir": (str(Path(model_dir).expanduser().resolve()) if model_dir is not None else None),
        "output_dir": (str(Path(output_dir).expanduser().resolve()) if output_dir is not None else None),
    }


def run_queue_idle_probe_once(probe_fn, *, binding, queue_id=None, observed_at=None):
    """Execute a read-only queue_idle_probe callable exactly ONCE and build a bound receipt.

    Records busy or idle outcomes faithfully (self-digested); admission requires
    ``receipt["idle"] is True`` (enforced separately via verify/idle gate).
    """
    require(callable(probe_fn), "queue_idle_probe must be a read-only callable")
    raw_q = probe_fn()
    require(isinstance(raw_q, dict) and type(raw_q.get("idle")) is bool,
            "queue_idle_probe must return a dict with a boolean idle field")
    try:
        raw_bytes = canonical(raw_q)
    except Exception as exc:
        raise ValueError("queue_idle_probe result must be finite canonical JSON") from exc
    require(len(raw_bytes) <= 256 * 1024, "queue_idle_probe result too large")
    probe_result = loads(raw_bytes.decode("utf-8"))
    obs_ts = float(time.time() if observed_at is None else observed_at)
    require(isfinite(obs_ts) and obs_ts >= 0, "queue probe observed_at must be finite timestamp")
    qid = str(queue_id or raw_q.get("queue_id") or raw_q.get("queue") or "external-v100-queue")
    require(0 < len(qid) <= 128, "queue_id must be non-empty string <=128 chars")
    b_copy = loads(canonical(dict(binding or {})).decode("utf-8"))
    body = {
        "schema": QUEUE_PROBE_RECEIPT_SCHEMA,
        "queue_id": qid,
        "idle": bool(raw_q["idle"]),
        "observed_at": obs_ts,
        "probe_result": probe_result,
        "probe_result_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "binding": b_copy,
    }
    return {**body, "receipt_digest": digest(body)}


def validate_queue_probe_max_age(value):
    """Validate launcher-controlled max-age TTL: finite int/float in (0, 3600] (bool refused)."""
    if type(value) not in (int, float) or not isfinite(float(value)) or \
            not (0.0 < float(value) <= 3600.0):
        raise ValueError(
            f"QUEUE_PROBE_TTL_INVALID: max_age_seconds must be finite int/float in (0, 3600], got {value!r}")
    return float(value)


def verify_queue_idle_receipt(receipt, *, expected_binding=None, expected_receipt_digest=None,
                              max_age_seconds=DEFAULT_QUEUE_PROBE_MAX_AGE_SECONDS,
                              now=None, require_idle=True):
    """Strictly verify a queue-idle receipt (never queries scheduler; always raises ValueError)."""
    if not isinstance(receipt, dict) or receipt.get("schema") != QUEUE_PROBE_RECEIPT_SCHEMA:
        raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: missing or unsupported receipt schema")
    rd = receipt.get("receipt_digest")
    if not isinstance(rd, str) or len(rd) != 64 or any(c not in "0123456789abcdef" for c in rd):
        raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: invalid receipt_digest")
    try:
        body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        self_digest_ok = (digest(body) == rd)
    except Exception as exc:
        raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: non-canonical receipt body") from exc
    if not self_digest_ok:
        raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: receipt_digest self-hash mismatch")

    obs = receipt.get("observed_at")
    if type(obs) not in (int, float) or not isfinite(float(obs)):
        raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: observed_at must be finite int/float number")
    if type(receipt.get("idle")) is not bool:
        raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: idle must be a bool")
    if not isinstance(receipt.get("queue_id"), str) or not receipt["queue_id"] or len(receipt["queue_id"]) > 128:
        raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: queue_id must be non-empty string <=128")
    if not isinstance(receipt.get("binding"), dict):
        raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: binding must be a JSON object")
    if not isinstance(receipt.get("probe_result"), dict):
        raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: probe_result must be a JSON object")
    try:
        pr_raw = canonical(receipt["probe_result"])
    except Exception as exc:
        raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: probe_result not canonical JSON") from exc
    if hashlib.sha256(pr_raw).hexdigest() != receipt.get("probe_result_sha256"):
        raise ValueError("QUEUE_PROBE_RECEIPT_INVALID: probe_result_sha256 mismatch")

    max_age = validate_queue_probe_max_age(max_age_seconds)
    if expected_receipt_digest is not None and rd != expected_receipt_digest:
        raise ValueError("QUEUE_PROBE_BINDING_MISMATCH: receipt_digest differs from expected")
    if expected_binding is not None:
        if canonical(receipt["binding"]) != canonical(expected_binding):
            raise ValueError("QUEUE_PROBE_BINDING_MISMATCH: receipt binding differs from current job/config/base/output")
    try:
        now_ts = float(time.time() if now is None else now)
    except Exception as exc:
        raise ValueError("QUEUE_PROBE_STALE: invalid clock value for receipt verification") from exc
    if not isfinite(now_ts):
        raise ValueError("QUEUE_PROBE_STALE: non-finite clock value for receipt verification")
    age = now_ts - float(obs)
    if age < -5.0 or age > max_age:
        raise ValueError(f"QUEUE_PROBE_STALE: queue probe receipt age {age:.3f}s outside allowed TTL {max_age:.1f}s")
    if require_idle and receipt["idle"] is not True:
        raise ValueError("GPU_QUEUE_NOT_IDLE: queue probe receipt records busy/not-idle state")
    return receipt


def native_hf_gpu_admission(dtype, *, minimum_free_bytes=None, nf4=False, queue_idle_probe=None,
                            queue_idle_receipt=None, queue_idle_binding=None,
                            queue_probe_max_age_seconds=DEFAULT_QUEUE_PROBE_MAX_AGE_SECONDS,
                            queue_id=None, live_admission_fn=None):
    """LIVE_OBSERVED admission + profile VRAM floor + NF4 dependency + mandatory queue idle.

    CUDA production NEVER skips external queue idle: exactly one of ``queue_idle_probe``
    (read-only callable, executed once in the current process) or ``queue_idle_receipt``
    (pre-verified parent probe receipt, never re-queried here) must be supplied. Neither
    modifies the external queue or grants ``training_authorized`` by itself.
    """
    admit = live_admission_fn if live_admission_fn is not None else require_live_gpu_admission
    adm = admit(dtype)
    if adm.get("source") != "LIVE_OBSERVED" or adm.get("run_confirmation_allowed") is not True:
        raise ValueError("LIVE_OBSERVED admission required for Native HF CUDA run")
    live = (adm.get("cuda_preflight") or {}).get("device") or peek_cuda()
    if minimum_free_bytes is not None:
        from .gpu_slot import pressure
        pressure(live, minimum_free_bytes)
    if nf4:
        require(tuple(live.get("capability") or (0, 0)) >= (6, 0), "NF4_HARDWARE_BASELINE_NOT_MET")
        require(importlib.util.find_spec("bitsandbytes") is not None,
                "BITSANDBYTES_NOT_INSTALLED: NF4 QLoRA requires bitsandbytes")

    if queue_idle_probe is not None and queue_idle_receipt is not None:
        raise ValueError("AMBIGUOUS_QUEUE_IDLE_EVIDENCE: pass either queue_idle_probe or queue_idle_receipt, not both")
    if queue_idle_probe is not None:
        if not callable(queue_idle_probe):
            raise ValueError("QUEUE_IDLE_PROBE_REQUIRED: queue_idle_probe must be a callable")
        receipt = run_queue_idle_probe_once(
            queue_idle_probe, binding=queue_idle_binding or {}, queue_id=queue_id)
        verify_queue_idle_receipt(
            receipt, expected_binding=(queue_idle_binding if queue_idle_binding is not None else receipt["binding"]),
            max_age_seconds=queue_probe_max_age_seconds, require_idle=True)
        queue_source = "probe_callable"
    elif queue_idle_receipt is not None:
        verify_queue_idle_receipt(
            queue_idle_receipt, expected_binding=queue_idle_binding,
            max_age_seconds=queue_probe_max_age_seconds, require_idle=True)
        receipt = queue_idle_receipt
        queue_source = "verified_parent_receipt"
    else:
        raise ValueError("QUEUE_IDLE_PROBE_REQUIRED: CUDA production requires explicit queue_idle_probe or verified parent receipt")

    return {**adm, "profile_minimum_free_bytes": minimum_free_bytes,
            "nf4": bool(nf4), "queue_idle": receipt, "queue_idle_receipt": receipt,
            "queue_idle_source": queue_source,
            "queue_observation_read_only": True,
            "training_authorized": False}


def load_native_hf_base(student_dir, dtype="float16", load_quantization="none"):
    """Lazy delegate to the shared Native HF FP16 LoRA / NF4 QLoRA base loader."""
    from ..adapters.training.native_hf import load_native_hf_base as _load
    return _load(student_dir, dtype=dtype, load_quantization=load_quantization)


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
