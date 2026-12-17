"""DF13 native CUDA execution route (V100 FP16/BF16) for matched arms.

Mirrors the existing CPU SFT lifecycle in adapters.training with an actual GPU
route: identical loss masks, supervised-token counting, checkpoint sealing,
receipts and reload checks. Sequential row presentation keeps the planned
supervised-token totals exact. Nothing here allocates or touches a device at
import; the caller owns admission and explicit approval.
"""
from pathlib import Path
import json
from math import isfinite
import time

from ..contracts import ExportReceipt, TrainingReceipt, canonical, digest, require, record_identity
from ..adapters.training import (TrainingSpec, _files, prompt_completion_ids,
                                 trainable_layout_digest, _parameter_digest, seal_checkpoint)
from .df13_arms import render_prompt, train_route

CAPABILITY = {"float32": (7, 0), "float16": (7, 0), "bfloat16": (8, 0)}


def peek_cuda():
    """Observe the actual device; observation is not admission."""
    import torch
    require(torch.cuda.is_available(), "CUDA required")
    props = torch.cuda.get_device_properties(0)
    return {"name": props.name, "capability": [props.major, props.minor],
            "total_memory_bytes": int(props.total_memory),
            "device_count": torch.cuda.device_count(),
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
