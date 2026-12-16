"""ST01.3 offline fixed-sequence token KD, using the native Transformers Trainer.

Unlike on-policy TRL DistillationTrainer this route consumes an immutable FIT
supervision sequence. It reuses the existing completion mask and upstream
optimizer/checkpoint lifecycle. No hosted logits, tokenizer mapping, or GPU
qualification; caller owns verified loaded asset identities and runtime admission.
"""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from ...contracts import ModelRef, digest, record_identity, require
from ...data.inventory import DataView
from ..training import prompt_completion_ids, _parameter_digest, _files
from ..teacher_probe import hosted_teacher_capabilities

ROUTE = "transformers-offline-token-kd-cpu-v1"


@dataclass(frozen=True, slots=True)
class TokenKDSpec:
    teacher: ModelRef
    student: ModelRef
    data: DataView
    temperature: float = 2.0
    kd_weight: float = 0.5
    learning_rate: float = 0.0001
    max_steps: int = 2
    max_length: int = 128
    seed: int = 42

    def __post_init__(self):
        require(isinstance(self.teacher, ModelRef) and self.teacher.role == "teacher"
                and isinstance(self.student, ModelRef) and self.student.role == "student",
                "local teacher/student required")
        require(self.teacher.tokenizer_digest == self.student.tokenizer_digest,
                "exact tokenizer identity required; mapping unsupported")
        require(isinstance(self.data, DataView) and self.data.manifest.role == "FIT"
                and self.data.manifest.view in {"FIT_SOURCE_MANIFEST", "FIT_MATCHED_TEACHER",
                                               "FIT_MATCHED_REFERENCE"}, "FIT supervision required")
        require(bool(self.data.rows), "nonempty FIT supervision required")
        for value, lo, hi in ((self.temperature, .1, 20.), (self.kd_weight, 0., 1.),
                              (self.learning_rate, 1e-8, 1.)):
            require(type(value) in (int, float) and isfinite(value) and lo <= value <= hi,
                    "invalid KD numeric parameter")
        require(type(self.max_steps) is int and 1 <= self.max_steps <= 1000000, "invalid steps")
        require(type(self.max_length) is int and 8 <= self.max_length <= 4096, "invalid length")
        require(type(self.seed) is int and 0 <= self.seed < 2**32, "invalid seed")

    @property
    def identity(self):
        return digest({"teacher": record_identity(self.teacher), "student": record_identity(self.student),
                       "data": self.data.manifest.manifest_digest, "source": self.data.source_digest,
                       "temperature": self.temperature, "kd_weight": self.kd_weight,
                       "learning_rate": self.learning_rate, "max_steps": self.max_steps,
                       "max_length": self.max_length, "seed": self.seed, "route": ROUTE})


def hosted_kd_preflight(route="deepseek-chat-v1"):
    capability = hosted_teacher_capabilities(route)
    return {"state": "HOLD", "reason": "LOCAL_ALIGNED_LOGITS_REQUIRED",
            "hosted_logits": capability["logits"], "runnable": False}


def masked_kd_loss(student_logits, teacher_logits, labels, *, temperature, kd_weight):
    """Causal shift, completion-only mask, forward KL + hard CE, T² scaling."""
    import torch
    import torch.nn.functional as F
    require(type(temperature) in (int, float) and isfinite(temperature) and .1 <= temperature <= 20
            and type(kd_weight) in (int, float) and isfinite(kd_weight) and 0 <= kd_weight <= 1,
            "invalid KD parameters")
    require(student_logits.ndim == 3 and student_logits.shape == teacher_logits.shape
            and labels.shape == student_logits.shape[:2] and labels.dtype == torch.long,
            "unaligned logits/labels")
    require(student_logits.device == teacher_logits.device == labels.device,
            "device mismatch")
    valid = labels[:, 1:] != -100
    require(valid.any().item(), "no supervised token")
    target = labels[:, 1:][valid]
    s = student_logits[:, :-1][valid].float()
    t = teacher_logits[:, :-1][valid].detach().float()
    require(torch.isfinite(s).all().item() and torch.isfinite(t).all().item(), "nonfinite logits")
    require(target.min().item() >= 0 and target.max().item() < s.shape[-1], "invalid target token")
    ce = F.cross_entropy(s, target)
    kl = F.kl_div(F.log_softmax(s / temperature, dim=-1),
                  F.softmax(t / temperature, dim=-1), reduction="batchmean") * temperature**2
    return (1 - kd_weight) * ce + kd_weight * kl, {
        "ce": ce.detach(), "scaled_kl": kl.detach(), "supervised_tokens": int(valid.sum().item())}


def token_kd_preflight(spec, teacher, student, *, available_bytes):
    import torch
    require(isinstance(spec, TokenKDSpec), "KD spec required")
    require(available_bytes is None or type(available_bytes) is int and available_bytes >= 0,
            "invalid memory value")
    tp, sp = list(teacher.parameters()), list(student.parameters())
    tc, sc = getattr(teacher, "config", None), getattr(student, "config", None)
    reasons = []
    if teacher is student or {p.data_ptr() for p in tp} & {p.data_ptr() for p in sp}:
        reasons.append("SHARED_MODEL_STORAGE")
    if not tp or not sp or any(p.device.type != "cpu" or p.dtype != torch.float32 for p in tp + sp):
        reasons.append("CPU_FP32_REQUIRED")
    if tc is None or sc is None or getattr(tc, "is_encoder_decoder", False) or getattr(sc, "is_encoder_decoder", False):
        reasons.append("CAUSAL_MODEL_REQUIRED")
    vocab = getattr(sc, "vocab_size", None)
    if type(vocab) is not int or vocab <= 0 or vocab != getattr(tc, "vocab_size", None):
        reasons.append("VOCABULARY_MISMATCH")
    if not any(p.requires_grad for p in sp):
        reasons.append("NO_TRAINABLE_STUDENT_PARAMETERS")
    estimate = 4 * sum(p.numel() for p in tp) + 24 * sum(p.numel() for p in sp)
    estimate += 16 * spec.max_length * (vocab if type(vocab) is int and vocab > 0 else 0) + 512 * 1024**2
    if available_bytes is None or available_bytes < estimate:
        reasons.append("MEMORY_UNKNOWN_OR_INSUFFICIENT")
    return {"state": "HOLD" if reasons else "READY_FOR_EXPLICIT_PROBE", "reasons": reasons,
            "estimated_minimum_bytes": estimate, "estimate_not_peak_bound": True,
            "runnable": False, "training_authorized": False}


def train_token_kd_cpu(spec, teacher, student, teacher_tokenizer, student_tokenizer,
                       output_root, *, available_bytes):
    """Native bounded proof route; caller binds ModelRefs to loaded models."""
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments, default_data_collator
    check = token_kd_preflight(spec, teacher, student, available_bytes=available_bytes)
    require(check["state"] == "READY_FOR_EXPLICIT_PROBE", "token KD preflight blocked")
    require(teacher_tokenizer.get_vocab() == student_tokenizer.get_vocab()
            and teacher_tokenizer.special_tokens_map == student_tokenizer.special_tokens_map,
            "actual tokenizer vocab/special tokens differ")
    out = Path(output_root)
    require(not out.exists(), "existing training output")
    rows = []
    for row in spec.data.rows:
        prompt = "[" + row["direction"] + "] " + row["source"] + "\n"
        a = prompt_completion_ids(teacher_tokenizer, prompt, row["target"], spec.max_length)
        b = prompt_completion_ids(student_tokenizer, prompt, row["target"], spec.max_length)
        require(a == b, "actual tokenization mismatch")
        ids, labels = a
        require(max(ids) < student.config.vocab_size and min(ids) >= 0, "token id outside vocabulary")
        rows.append({"input_ids": ids, "attention_mask": [1]*len(ids), "labels": labels})
    teacher.eval()
    teacher.requires_grad_(False)
    # Hash all teacher weights after freezing. No teacher optimizer or gradient path.
    frozen = _parameter_digest(teacher, False)
    before = _parameter_digest(student, True)
    witness = []

    class KDTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            args = {k: inputs[k] for k in ("input_ids", "attention_mask")}
            with torch.no_grad():
                t = teacher(**args).logits
            result = model(**args)
            loss, report = masked_kd_loss(result.logits, t, inputs["labels"],
                         temperature=spec.temperature, kd_weight=spec.kd_weight)
            require(torch.isfinite(loss).item(), "nonfinite KD loss")
            witness.append({"loss": float(loss.detach()), "ce": float(report["ce"]),
                            "scaled_kl": float(report["scaled_kl"]),
                            "tokens": report["supervised_tokens"]})
            return (loss, result) if return_outputs else loss

    args = TrainingArguments(output_dir=str(out), max_steps=spec.max_steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        learning_rate=spec.learning_rate, optim="adamw_torch", use_cpu=True, fp16=False, bf16=False,
        tf32=False, activation_checkpointing=False, save_strategy="steps", save_steps=spec.max_steps,
        logging_steps=1, logging_nan_inf_filter=False, eval_strategy="no", report_to=[],
        seed=spec.seed, data_seed=spec.seed, dataloader_num_workers=0, disable_tqdm=True,
        remove_unused_columns=False)
    trainer = KDTrainer(model=student, args=args, train_dataset=Dataset.from_list(rows),
                        data_collator=default_data_collator, processing_class=student_tokenizer)
    # Custom loss is already normalized per valid completion token.
    trainer.model_accepts_loss_kwargs = False
    result = trainer.train()
    require(trainer.state.global_step == spec.max_steps and len(witness) == spec.max_steps
            and isfinite(result.training_loss), "native KD incomplete")
    require(_parameter_digest(teacher, False) == frozen and all(p.grad is None for p in teacher.parameters()),
            "teacher changed")
    after = _parameter_digest(student, True)
    require(after != before and all(torch.isfinite(p).all().item() for p in student.parameters()),
            "student did not update or became nonfinite")
    export = out / "export"
    trainer.model.save_pretrained(export, safe_serialization=True)
    student_tokenizer.save_pretrained(export)
    body = {"scope": "TOKEN_KD_NATIVE_RESULT", "state": "COMPLETE", "spec_digest": spec.identity,
            "route": ROUTE, "actual_steps": trainer.state.global_step, "losses": witness,
            "teacher_frozen_digest": frozen, "teacher_unchanged": True,
            "student_before": before, "student_after": after, "export": str(export),
            "artifact_digest": digest(_files(export)), "training_loss": result.training_loss,
            "tokenizer_mapping_supported": False, "data_admission": "UNKNOWN",
            "selected_model_qualified": False}
    return {**body, "receipt_digest": digest(body)}
