"""Advanced KD extension metadata and representative native TRL on-policy route."""
from math import isfinite
from pathlib import Path
from importlib.metadata import version
from ...contracts import digest, require
from ...contracts.method_pool import METHODS
from ...data.inventory import fit_prompts
from ..training import _parameter_digest, _files
from .token_kd import token_kd_preflight

EXTENSIONS = {
    "gkd": ("STUDENT_ON_POLICY_COMPLETIONS", "TRL DistillationTrainer", "NATIVE_PROBE"),
    "feature_kd": ("ALIGNED_HIDDEN_STATES_AND_PROJECTION", "ModelOpt / native trainer", "CANDIDATE_ONLY"),
    "progressive_kd": ("ORDERED_STAGE_ARTIFACTS", "Recipe composition", "CANDIDATE_ONLY"),
    "multi_teacher_kd": ("DISTINCT_TEACHER_IDENTITIES_AND_AGGREGATION", "G01 composition", "CANDIDATE_ONLY"),
    "self_kd": ("FROZEN_PRIOR_STUDENT_SNAPSHOT", "native trainer", "CANDIDATE_ONLY"),
}


def extension_catalog():
    entries = []
    for name, (contract, backend, status) in EXTENSIONS.items():
        require(METHODS[name].owner == "ST01.4", "method pool mismatch")
        entries.append({"method": METHODS[name].public(), "required_extension_contract": contract,
                        "backend": backend, "implementation": status, "runnable": False})
    body = {"scope": "ADVANCED_KD_EXTENSION_CATALOG", "execution_contract": "RecipeDefinition",
            "methods": entries, "training_authorized": False}
    return {**body, "catalog_digest": digest(body)}


def train_gkd_cpu(spec, teacher, student, teacher_tokenizer, student_tokenizer,
                  output_root, *, available_bytes, beta=0.0, max_completion_length=4):
    """Native TRL on-policy divergence only, no hard-label CE or hosted teacher.

    Reuse TokenKDSpec identities and resource guard, but require pure KD weight;
    TRL beta denotes forward KL (0), reverse KL (1), or generalized JSD.
    The caller authenticates model and prompt provenance. One-shot CPU probe.
    """
    import torch
    from datasets import Dataset
    from trl import DistillationConfig, DistillationTrainer
    require(spec.kd_weight == 1.0, "on-policy route requires pure divergence objective")
    require(type(beta) in (int, float) and isfinite(beta) and 0 <= beta <= 1, "invalid divergence beta")
    require(type(max_completion_length) is int and 1 <= max_completion_length <= spec.max_length,
            "invalid completion bound")
    check = token_kd_preflight(spec, teacher, student, available_bytes=available_bytes)
    require(check["state"] == "READY_FOR_EXPLICIT_PROBE", "GKD preflight blocked")
    require(spec.data.manifest.view == "FIT_SOURCE_MANIFEST", "FIT source required")
    prompts = fit_prompts(spec.data)
    require(teacher_tokenizer.get_vocab() == student_tokenizer.get_vocab()
            and teacher_tokenizer.special_tokens_map == student_tokenizer.special_tokens_map,
            "actual tokenizer mismatch")
    require(teacher_tokenizer.pad_token_id is not None and teacher_tokenizer.eos_token_id is not None,
            "padding and EOS required")
    rows = []
    for row in prompts.rows:
        text = "[" + row["direction"] + "] " + row["source"] + "\n"
        t = teacher_tokenizer(text, add_special_tokens=False)["input_ids"]
        s = student_tokenizer(text, add_special_tokens=False)["input_ids"]
        require(t == s and bool(t) and min(t) >= 0 and max(t) < student.config.vocab_size
                and len(s) + max_completion_length <= spec.max_length, "prompt alignment or length failed")
        rows.append({"prompt": text})
    out = Path(output_root)
    require(not out.exists(), "existing output")
    teacher.eval()
    teacher.requires_grad_(False)
    before_t = _parameter_digest(teacher, False)
    before_s = _parameter_digest(student, True)
    cfg = DistillationConfig(output_dir=str(out), max_steps=spec.max_steps, per_device_train_batch_size=1,
        gradient_accumulation_steps=1, max_completion_length=max_completion_length, beta=beta,
        temperature=spec.temperature, top_p=1.0, top_k=0, learning_rate=spec.learning_rate,
        use_cpu=True, fp16=False, bf16=False, tf32=False, gradient_checkpointing=False,
        activation_checkpointing=False, use_vllm=False, optim="adamw_torch", report_to=[],
        logging_steps=1, logging_nan_inf_filter=False, save_strategy="no", eval_strategy="no",
        seed=spec.seed, data_seed=spec.seed, dataloader_num_workers=0, disable_tqdm=True)
    trainer = DistillationTrainer(model=student, teacher_model=teacher, args=cfg,
                train_dataset=Dataset.from_list(rows), processing_class=student_tokenizer)
    result = trainer.train()
    require(trainer.state.global_step == spec.max_steps and isfinite(result.training_loss),
            "native GKD incomplete")
    require(_parameter_digest(teacher, False) == before_t and all(p.grad is None for p in teacher.parameters()),
            "teacher changed")
    after_s = _parameter_digest(student, True)
    require(after_s != before_s and all(torch.isfinite(p).all().item() for p in student.parameters()),
            "student update not observed")
    export = out / "export"
    trainer.model.save_pretrained(export, safe_serialization=True)
    student_tokenizer.save_pretrained(export)
    body = {"scope": "GKD_NATIVE_PROBE", "route": "trl-on-policy-cpu-v1",
            "backend_version": version("trl"), "spec_digest": spec.identity,
            "fit_prompt_digest": prompts.manifest.manifest_digest, "beta": beta,
            "temperature": spec.temperature, "max_completion_length": max_completion_length,
            "actual_steps": trainer.state.global_step, "training_loss": result.training_loss,
            "teacher_unchanged": True, "student_before": before_s, "student_after": after_s,
            "artifact_digest": digest(_files(export)), "export": str(export),
            "selected_model_qualified": False, "data_admission": "UNKNOWN"}
    return {**body, "receipt_digest": digest(body)}
