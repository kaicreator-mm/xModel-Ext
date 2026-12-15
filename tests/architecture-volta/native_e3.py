"""Bounded native E3 runner, research only. Explicitly dispatch each stage under
the real shared GPU resource admission; this file does not acquire a lease.
No network/model download, no automatic GPU dispatch, no quality claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from e3_contract import (check_native_labels, prompt_completion_ids, require,
                         seal_checkpoint, sha256, verify_assets, verify_checkpoint)

HERE = Path(__file__).resolve().parent
TOTAL_STEPS = 4
SEED = 20261215
FIXTURES = [
    {"group": "toy-zh-my-1", "direction": "zh-my",
     "prompt": "Translate Chinese to Burmese.\nChinese: 你好\nBurmese:",
     "teacher_instruction": "Translate Chinese to Burmese. Return only the translation: 你好"},
    {"group": "toy-my-zh-1", "direction": "my-zh",
     "prompt": "Translate Burmese to Chinese.\nBurmese: မင်္ဂလာပါ\nChinese:",
     "teacher_instruction": "Translate Burmese to Chinese. Return only the translation: မင်္ဂလာပါ"},
]


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def write_new_json(path: Path, value):
    require(not path.exists(), f"receipt already exists: {path}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_spec(role):
    return next(m for m in read_json(HERE / "model-assets.json")["models"] if m["role"] == role)


def require_runtime():
    import torch
    import trl, transformers, peft, accelerate
    require((torch.__version__, trl.__version__, transformers.__version__, peft.__version__,
             accelerate.__version__) == ("2.10.0+cu126", "1.18.0", "5.24.1", "0.21.2", "1.13.0"),
            "unexpected native runtime versions")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one admitted GPU required")
    require(torch.cuda.get_device_capability() == (7, 0), "expected Volta sm70")
    require("sm_70" in torch.cuda.get_arch_list(), "wheel does not advertise sm70")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.reset_peak_memory_stats()
    return torch


def load_model(root, role):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    identity = verify_assets(root, model_spec(role))
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        root, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float16, attn_implementation="eager")
    return model, tok, identity


def parameter_digest(model, trainable):
    import torch
    h = hashlib.sha256()
    count = 0
    for name, p in sorted(model.named_parameters(), key=lambda x: x[0]):
        if p.requires_grad != trainable:
            continue
        h.update(name.encode() + b"\0")
        h.update(str(p.dtype).encode() + b"\0")
        h.update(str(tuple(p.shape)).encode() + b"\0")
        cpu = p.detach().to("cpu").contiguous()
        h.update(cpu.view(torch.uint8).numpy().tobytes())
        count += p.numel()
    require(count > 0, "no parameters in selected set")
    return {"sha256": h.hexdigest(), "count": count}


def peak(torch):
    return {"allocated_bytes": torch.cuda.max_memory_allocated(),
            "reserved_bytes": torch.cuda.max_memory_reserved()}


def generate_teacher(args, torch):
    model, tok, assets = load_model(args.teacher, "teacher")
    model = model.to("cuda").eval()
    rows = []
    with torch.inference_mode():
        for fixture in FIXTURES:
            text = tok.apply_chat_template([{"role": "user", "content": fixture["teacher_instruction"]}],
                                           tokenize=False, add_generation_prompt=True)
            x = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
            y = model.generate(**x, max_new_tokens=64, do_sample=False, num_beams=1)
            output_ids = y[0, x["input_ids"].shape[1]:].tolist()
            eos = model.generation_config.eos_token_id
            eos_ids = set(eos if isinstance(eos, list) else [eos])
            require(bool(output_ids) and output_ids[-1] in eos_ids, "teacher generation incomplete")
            answer = tok.decode(output_ids, skip_special_tokens=True).strip()
            require(bool(answer), "empty teacher completion")
            rows.append({"group": fixture["group"], "direction": fixture["direction"],
                         "prompt": fixture["prompt"], "completion": " " + answer,
                         "teacher_output_ids": output_ids})
    write_new_json(args.run / "teacher.json",
                   {"assets": assets, "fixture_hash": canonical_hash(FIXTURES),
                    "rows": rows, "peak": peak(torch), "scope": "ENGINEERING_ONLY"})


def run_identity(args):
    return canonical_hash({"teacher_receipt": sha256(args.run / "teacher.json"),
                           "assets": sha256(HERE / "model-assets.json"),
                           "lock": sha256(HERE / "requirements.lock"),
                           "runner": sha256(Path(__file__)),
                           "contract": sha256(HERE / "e3_contract.py"),
                           "seed": SEED, "total_steps": TOTAL_STEPS})


def identity_and_rows(args, tok):
    teacher = read_json(args.run / "teacher.json")
    require(teacher["fixture_hash"] == canonical_hash(FIXTURES), "fixture identity mismatch")
    rows = teacher["rows"]
    require(len(rows) == len(FIXTURES), "teacher row count mismatch")
    expected = []
    for f, row in zip(FIXTURES, rows, strict=True):
        require(all(row[k] == f[k] for k in ("group", "direction", "prompt")),
                "teacher group or prompt mismatch")
        expected.append(prompt_completion_ids(tok, row["prompt"], row["completion"], 128))
    return run_identity(args), rows, expected


def train(args, torch, resume):
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from peft import LoraConfig
    model, tok, assets = load_model(args.student, "student")
    run_id, rows, expected = identity_and_rows(args, tok)
    checkpoint = args.run / "training" / "checkpoint-2"
    prior = None
    if resume:
        verify_checkpoint(checkpoint, run_id, 2, True)
        prior = read_json(args.run / "phase-1.json")
        require(prior["run_identity"] == run_id and prior["assets"] == assets,
                "phase-1 receipt mismatch")
    else:
        require(not (args.run / "training").exists(), "training directory already exists")
    model.config.use_cache = False
    cfg = SFTConfig(
        output_dir=str(args.run / "training"), max_steps=TOTAL_STEPS,
        max_length=128, packing=False, padding_free=False, completion_only_loss=True,
        assistant_only_loss=False, eos_token=tok.eos_token, shuffle_dataset=False,
        fp16=True, bf16=False, tf32=False, gradient_checkpointing=True,
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        learning_rate=1e-4, optim="adamw_torch", max_grad_norm=1.0,
        save_strategy="steps", save_steps=2, save_only_model=False,
        logging_steps=1, logging_nan_inf_filter=False, eval_strategy="no", report_to=[], seed=SEED,
        data_seed=SEED, ignore_data_skip=False, dataloader_num_workers=0)
    lora = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
                      target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    dataset = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]}
                                 for r in rows])
    events = []
    class Witness(TrainerCallback):
        def on_train_begin(self, args_, state, control, model=None, **kw):
            require(state.global_step == (2 if resume else 0), "resume counter mismatch")
            if resume:
                require(parameter_digest(model, True) == prior["adapter_after"],
                        "resume adapter digest mismatch")
        def on_step_begin(self, args_, state, control, model=None, **kw):
            self.before = parameter_digest(model, True)
            self.grad = False
        def on_pre_optimizer_step(self, args_, state, control, model=None, **kw):
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            require(bool(grads) and all(torch.isfinite(g).all().item() for g in grads),
                    "missing or nonfinite adapter gradients")
            require(any(torch.count_nonzero(g).item() > 0 for g in grads), "zero gradients")
            self.grad = True
        def on_step_end(self, args_, state, control, model=None, **kw):
            after = parameter_digest(model, True)
            require(self.grad and after != self.before, "optimizer update not evidenced")
            events.append({"step": state.global_step, "adapter_after": after})
            if not resume and state.global_step == 2:
                control.should_save = True
                control.should_training_stop = True
            return control
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=dataset,
                         processing_class=tok, peft_config=lora, callbacks=[Witness()])
    require(trainer.accelerator.scaler is not None, "expected native FP16 scaler")
    require(len(trainer.train_dataset) == len(expected), "native dataset dropped rows")
    for row, (ids, labels) in zip(trainer.train_dataset, expected, strict=True):
        check_native_labels(row, ids, labels)
    batch = trainer.data_collator([trainer.train_dataset[i] for i in range(len(expected))])
    for row_i, (ids, labels) in enumerate(expected):
        actual_ids = batch["input_ids"][row_i].tolist()
        actual_labels = batch["labels"][row_i].tolist()
        require(actual_ids[:len(ids)] == ids and actual_labels[:len(labels)] == labels
                and all(x == -100 for x in actual_labels[len(labels):]),
                "actual collator labels/padding mismatch")
    frozen_before = parameter_digest(trainer.model, False)
    if resume:
        require(frozen_before == prior["frozen_before"], "base parameters mismatch")
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if resume else None)
    step = 4 if resume else 2
    require(trainer.state.global_step == step and
            [x["step"] for x in events] == ([3, 4] if resume else [1, 2]),
            "actual step witness mismatch")
    losses = [x for x in trainer.state.log_history if "loss" in x and
              x.get("step") in ([3, 4] if resume else [1, 2])]
    require({x["step"] for x in losses} == set([3, 4] if resume else [1, 2]) and
            all(torch.isfinite(torch.tensor(float(x["loss"]))).item() for x in losses),
            "missing or nonfinite loss witness")
    frozen_after = parameter_digest(trainer.model, False)
    require(frozen_after == frozen_before, "frozen parameter mutation")
    ck = args.run / "training" / f"checkpoint-{step}"
    seal_checkpoint(ck, run_id, step, True)
    receipt = {"run_identity": run_id, "assets": assets, "step": step, "events": events,
               "frozen_before": frozen_before, "frozen_after": frozen_after,
               "adapter_after": parameter_digest(trainer.model, True),
               "metrics": result.metrics, "peak": peak(torch)}
    if resume:
        export = args.run / "export"
        require(not export.exists(), "export already exists")
        trainer.model.save_pretrained(export, safe_serialization=True)
        tok.save_pretrained(export)
        receipt["export_files"] = {p.name: sha256(p) for p in export.iterdir() if p.is_file()}
    write_new_json(args.run / ("phase-2.json" if resume else "phase-1.json"), receipt)


def reload_export(args, torch):
    from peft import PeftModel
    model, tok, assets = load_model(args.student, "student")
    run_id, rows, expected = identity_and_rows(args, tok)
    p = read_json(args.run / "phase-2.json")
    require(p["run_identity"] == run_id and p["assets"] == assets, "export identity mismatch")
    verify_checkpoint(args.run / "training" / "checkpoint-4", run_id, 4, True)
    export = args.run / "export"
    require({f.name: sha256(f) for f in export.iterdir() if f.is_file()} == p["export_files"],
            "export file mismatch")
    model = PeftModel.from_pretrained(model, export, is_trainable=False).to("cuda").eval()
    x = tok(FIXTURES[0]["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        output = model.generate(**x, do_sample=False, max_new_tokens=8)
    ids = output[0, x["input_ids"].shape[1]:].tolist()
    require(bool(ids), "no inference tokens")
    write_new_json(args.run / "reload.json", {"run_identity": run_id, "output_ids": ids,
                   "peak": peak(torch), "scope": "ENGINEERING_ONLY",
                   "base_bytes": assets["total_bytes"],
                   "export_bytes": sum(f.stat().st_size for f in export.iterdir() if f.is_file())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["teacher", "train", "resume", "reload"])
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    require(args.run.is_dir(), "pre-created isolated run directory required")
    # Check checkpoint/receipt before acquiring CUDA context or loading weights.
    # Actual exclusive resource admission is external to this research runner.
    if args.stage in {"resume", "reload"}:
        step = 2 if args.stage == "resume" else 4
        verify_checkpoint(args.run / "training" / f"checkpoint-{step}",
                          run_identity(args), step, True)
    verify_assets(args.teacher if args.stage == "teacher" else args.student,
                  model_spec("teacher" if args.stage == "teacher" else "student"))
    if args.stage != "teacher":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.student, local_files_only=True,
                                             trust_remote_code=False)
        identity_and_rows(args, tok)
    torch = require_runtime()
    if args.stage == "teacher":
        generate_teacher(args, torch)
    elif args.stage in {"train", "resume"}:
        train(args, torch, args.stage == "resume")
    else:
        reload_export(args, torch)


if __name__ == "__main__":
    main()
