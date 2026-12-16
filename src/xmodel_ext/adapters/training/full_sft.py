"""ST02.1 general FIT registry -> native full SFT adapter.

Reuse TRL, existing prompt/completion mask and artifact helpers; no scheduler,
second training engine, acquisition, or implicit data/model admission.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path

from ...contracts import ModelRef, canonical, digest, loads, require, record_identity
from ...data.registry import DatasetRegistry
from ...data.intake import MAX_BYTES, MAX_ROWS
from . import prompt_completion_ids, trainable_layout_digest, _parameter_digest, _files

RENDERER = "plain-supervision-v1"
ROUTE = "trl-full-sft-cpu-fp32-v1"


@dataclass(frozen=True, slots=True)
class SupervisionInput:
    project: str
    version_id: str
    export_sha256: str
    schema: str
    rows_json: tuple[str, ...]

    def __post_init__(self):
        require(isinstance(self.project, str) and bool(self.project.strip()), "project required")
        for value in (self.version_id, self.export_sha256):
            require(isinstance(value, str) and len(value) == 64
                    and all(c in "0123456789abcdef" for c in value), "invalid asset digest")
        require(self.schema in {"translation", "instruction"}, "unsupported supervision schema")
        require(type(self.rows_json) is tuple and 0 < len(self.rows_json) <= MAX_ROWS, "invalid row count")
        raw = b"".join(x.encode("utf-8") + b"\n" for x in self.rows_json)
        require(len(raw) <= MAX_BYTES and sha256(raw).hexdigest() == self.export_sha256,
                "supervision export changed")
        ids = set()
        for value in self.rows_json:
            r = loads(value)
            require(type(r) is dict and canonical(r).decode() == value and r.get("role") == "FIT",
                    "canonical FIT row required")
            for key in ("id", "group"):
                require(isinstance(r.get(key), str) and bool(r[key].strip()), "row identity required")
            require(r["id"] not in ids, "duplicate supervision id")
            ids.add(r["id"])
            if self.schema == "translation":
                require(set(r) == {"id", "group", "role", "direction", "source", "target"}
                        and r["direction"] in {"zh-my", "my-zh"}, "translation schema mismatch")
                fields = ("source", "target")
            else:
                require(set(r) == {"id", "group", "role", "instruction", "input", "output"},
                        "instruction schema mismatch")
                fields = ("instruction", "input", "output")
            require(all(isinstance(r[k], str) and len(r[k]) <= 4096
                        and (k == "input" or bool(r[k].strip())) for k in fields),
                    "invalid supervision text")

    @property
    def identity(self):
        return digest({"project": self.project, "version": self.version_id, "schema": self.schema,
                       "export_sha256": self.export_sha256, "renderer": RENDERER})

    def pairs(self):
        result = []
        for value in self.rows_json:
            row = loads(value)
            if self.schema == "translation":
                prompt = "[" + row["direction"] + "] " + row["source"] + "\n"
                completion = row["target"]
            else:
                prompt = row["instruction"] + ("\n" + row["input"] if row["input"] else "") + "\n"
                completion = row["output"]
            result.append({"prompt": prompt, "completion": completion})
        return result


def supervision_from_registry(registry, project, version_id):
    """Read exact immutable training export; preserve FIT-only provenance."""
    require(isinstance(registry, DatasetRegistry), "dataset registry required")
    result = registry.export(project, version_id, "training")
    require(result["scope"] == "FIT_DATASET_EXPORT" and result["view"] == "training"
            and result["version_id"] == version_id, "registry export identity mismatch")
    rows = tuple(result["jsonl"].splitlines())
    require(len(rows) == result["rows"], "registry export denominator mismatch")
    return SupervisionInput(project, version_id, result["sha256"], result["schema"], rows)


@dataclass(frozen=True, slots=True)
class FullSFTSpec:
    student: ModelRef
    data: SupervisionInput
    learning_rate: float = 0.0001
    max_steps: int = 100
    max_length: int = 128
    seed: int = 42

    def __post_init__(self):
        require(isinstance(self.student, ModelRef) and self.student.role == "student", "student required")
        require(isinstance(self.data, SupervisionInput), "supervision input required")
        require(type(self.learning_rate) in (int, float) and isfinite(self.learning_rate)
                and 0 < self.learning_rate <= 1, "invalid learning rate")
        require(type(self.max_steps) is int and 1 <= self.max_steps <= 1000000, "invalid steps")
        require(type(self.max_length) is int and 8 <= self.max_length <= 4096, "invalid max length")
        require(type(self.seed) is int and 0 <= self.seed < 2**32, "invalid seed")

    @property
    def identity(self):
        return digest({"student": record_identity(self.student), "data": self.data.identity,
                       "learning_rate": self.learning_rate, "max_steps": self.max_steps,
                       "max_length": self.max_length, "seed": self.seed, "route": ROUTE})


def full_sft_preflight(spec, model, *, available_bytes):
    """Conservative CPU memory screening, not measured peak or execution admission."""
    import torch
    require(isinstance(spec, FullSFTSpec), "full SFT spec required")
    require(available_bytes is None or type(available_bytes) is int and available_bytes >= 0,
            "invalid available memory")
    params = list(model.parameters())
    count = sum(p.numel() for p in params)
    config = getattr(model, "config", None)
    causal = config is not None and not getattr(config, "is_encoder_decoder", False)
    fp32 = bool(params) and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in params)
    full = bool(params) and all(p.requires_grad for p in params)
    # Parameters, grads, Adam states, temporary copy; activation reserve is a
    # heuristic, not an upper bound. Service owns actual runtime monitoring.
    required = 24 * count + 512 * 1024**2
    reasons = []
    if not causal:
        reasons.append("CAUSAL_MODEL_REQUIRED")
    if not fp32:
        reasons.append("CPU_FP32_REQUIRED")
    if not full:
        reasons.append("ALL_PARAMETERS_MUST_BE_TRAINABLE")
    if available_bytes is None or available_bytes < required:
        reasons.append("MEMORY_UNKNOWN_OR_INSUFFICIENT")
    return {"scope": "FULL_SFT_PREFLIGHT_ONLY", "state": "READY_FOR_EXPLICIT_PROBE" if not reasons else "HOLD",
            "reasons": reasons, "parameters": count, "estimated_minimum_bytes": required,
            "available_bytes": available_bytes, "estimate_not_peak_bound": True,
            "runnable": False, "training_authorized": False}


def train_full_cpu(spec, model, tokenizer, output_root, *, available_bytes):
    """Run native one-shot full SFT; caller owns authenticated inputs and resources.

    Existing matched LoRA route remains unchanged. Full-SFT resume is not yet
    supported; a complete native checkpoint is retained for future integration.
    """
    check = full_sft_preflight(spec, model, available_bytes=available_bytes)
    require(check["state"] == "READY_FOR_EXPLICIT_PROBE", "full SFT preflight blocked")
    return _train_prepared_sft_cpu(spec, model, tokenizer, output_root,
                                  route=ROUTE, identity=spec.identity, artifact_kind="MODEL")


def _train_prepared_sft_cpu(spec, model, tokenizer, output_root, *, route, identity, artifact_kind):
    """Shared native SFT lifecycle; callers validate preparation and resources."""
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    require(artifact_kind in {"MODEL", "PEFT_ADAPTER"}, "unknown artifact kind")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(trainable > 0, "empty trainable layout")
    frozen_before = _parameter_digest(model, False)
    out = Path(output_root)
    require(not out.exists(), "existing training output")
    pairs = spec.data.pairs()
    expected = [prompt_completion_ids(tokenizer, x["prompt"], x["completion"], spec.max_length)
                for x in pairs]
    layout = trainable_layout_digest(model)
    before = _parameter_digest(model, True)
    cfg = SFTConfig(output_dir=str(out), max_steps=spec.max_steps, max_length=spec.max_length,
        packing=False, padding_free=False, completion_only_loss=True, assistant_only_loss=False,
        eos_token=tokenizer.eos_token, shuffle_dataset=False, use_cpu=True,
        fp16=False, bf16=False, tf32=False, gradient_checkpointing=False,
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        learning_rate=spec.learning_rate, optim="adamw_torch", save_strategy="steps",
        save_steps=spec.max_steps, save_only_model=False, logging_steps=1,
        logging_nan_inf_filter=False, eval_strategy="no", report_to=[], seed=spec.seed,
        data_seed=spec.seed, dataloader_num_workers=0, disable_tqdm=True)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(pairs),
                         processing_class=tokenizer)
    require(trainable_layout_digest(trainer.model) == layout, "native trainable layout changed")
    require(len(trainer.train_dataset) == len(expected), "native dataset denominator mismatch")
    for row, (ids, labels) in zip(trainer.train_dataset, expected, strict=True):
        require(list(row["input_ids"]) == ids and list(row["labels"]) == labels,
                "native supervision mask mismatch")
    batch = trainer.data_collator([trainer.train_dataset[0]])
    require(batch["labels"][0].tolist()[:len(expected[0][1])] == expected[0][1],
            "native collator loss mask mismatch")
    result = trainer.train()
    require(trainer.state.global_step == spec.max_steps and isfinite(result.training_loss),
            "native training incomplete or nonfinite")
    after = _parameter_digest(trainer.model, True)
    require(after != before, "no actual parameter update")
    require(_parameter_digest(trainer.model, False) == frozen_before, "frozen parameters changed")
    require(trainable_layout_digest(trainer.model) == layout, "trainable layout changed during training")
    require(all(torch.isfinite(p).all().item() for p in trainer.model.parameters()),
            "nonfinite trained parameter")
    checkpoint = out / f"checkpoint-{spec.max_steps}"
    require(loads((checkpoint / "trainer_state.json").read_text())["global_step"] == spec.max_steps,
            "checkpoint step mismatch")
    weights = ("adapter_model.safetensors", "adapter_config.json") if artifact_kind == "PEFT_ADAPTER" else ("model.safetensors", "config.json")
    for name in (*weights, "optimizer.pt", "scheduler.pt"):
        require((checkpoint / name).is_file(), "incomplete native checkpoint: " + name)
    checkpoint_digest = digest(_files(checkpoint))
    export = out / "export"
    require(not export.exists(), "existing model export")
    trainer.model.save_pretrained(export, safe_serialization=True)
    tokenizer.save_pretrained(export)
    artifact = digest(_files(export))
    body = {"scope": "FULL_SFT_NATIVE_RESULT", "state": "COMPLETE", "spec_digest": identity,
            "dataset_version": spec.data.version_id, "dataset_export_sha256": spec.data.export_sha256,
            "base_subject_digest": record_identity(spec.student), "route": route, "artifact_kind": artifact_kind,
            "actual_steps": trainer.state.global_step, "training_loss": result.training_loss,
            "trainable_parameters": trainable, "total_parameters": total, "frozen_unchanged": True,
            "layout_digest": layout,
            "before_parameters": before, "after_parameters": after, "checkpoint": str(checkpoint),
            "checkpoint_digest": checkpoint_digest, "export": str(export), "artifact_digest": artifact,
            "resume_supported": False, "selected_model_qualified": False, "data_admission": "UNKNOWN"}
    return {**body, "receipt_digest": digest(body)}


def reload_full_cpu(export, expected_artifact_digest, prompt):
    """Verify native local artifact identity and execute an actual finite CPU forward."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    export = Path(export)
    require(digest(_files(export)) == expected_artifact_digest, "export artifact changed")
    require(isinstance(prompt, str) and 0 < len(prompt.strip()) <= 512, "bounded reload prompt required")
    model = AutoModelForCausalLM.from_pretrained(export, local_files_only=True,
                trust_remote_code=False, use_safetensors=True, dtype=torch.float32).cpu().eval()
    tokenizer = AutoTokenizer.from_pretrained(export, local_files_only=True, trust_remote_code=False)
    with torch.inference_mode():
        logits = model(**tokenizer(prompt, return_tensors="pt")).logits
    require(torch.isfinite(logits).all().item(), "nonfinite reload")
    return {"scope": "FULL_SFT_RELOAD_PROBE", "artifact_digest": expected_artifact_digest,
            "finite": True, "logits_shape": list(logits.shape), "selected_model_qualified": False}
