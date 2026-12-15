"""Native CPU API probe using a tiny random Qwen3, not pretrained model evidence."""
import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, TrainerCallback
from trl import SFTConfig, SFTTrainer

from e3_contract import check_native_labels, prompt_completion_ids, require, seal_checkpoint, verify_checkpoint
from native_e3 import parameter_digest

SEED = 20261215
IDENTITY = "c" * 64
ROWS = [{"prompt": "Translate hello :", "completion": " welcome"},
        {"prompt": "Translate goodbye :", "completion": " farewell"}]


def model_and_tokenizer():
    torch.manual_seed(SEED)
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "Translate": 3, "hello": 4,
             "goodbye": 5, ":": 6, "welcome": 7, "farewell": 8}
    t = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    t.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]",
                                 pad_token="[PAD]", eos_token="[EOS]")
    config = Qwen3Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, max_position_embeddings=128, pad_token_id=1,
                         eos_token_id=2, use_cache=False)
    return Qwen3ForCausalLM(config), tok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["train", "resume", "reload"])
    p.add_argument("root", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    model, tok = model_and_tokenizer()
    out = a.root / "training"
    if a.stage == "reload":
        model = PeftModel.from_pretrained(model, a.root / "export", is_trainable=False).eval()
        inputs = tok("Translate hello :", return_tensors="pt")
        with torch.inference_mode():
            result = model(**inputs).logits
        require(torch.isfinite(result).all().item(), "nonfinite reload output")
        print("CPU_NATIVE_RELOAD_PASS", list(result.shape), flush=True)
        return
    resume = a.stage == "resume"
    if resume:
        verify_checkpoint(out / "checkpoint-2", IDENTITY, 2, False)
        prior = json.loads((a.root / "phase1.json").read_text())
    else:
        require(not out.exists(), "existing training")
        prior = None
    events = []
    class Witness(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kw):
            require(state.global_step == (2 if resume else 0), "resume step mismatch")
            if resume:
                require(parameter_digest(model, True) == prior["adapter_after"], "resume adapter mismatch")
        def on_step_begin(self, args, state, control, model=None, **kw):
            self.before = parameter_digest(model, True)
            self.grad = False
        def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
            g = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            require(bool(g) and all(torch.isfinite(x).all().item() for x in g), "invalid grads")
            require(any(torch.count_nonzero(x).item() for x in g), "zero grads")
            self.grad = True
        def on_step_end(self, args, state, control, model=None, **kw):
            after = parameter_digest(model, True)
            require(self.grad and after != self.before, "missing update")
            events.append(state.global_step)
            if not resume and state.global_step == 2:
                control.should_save = True
                control.should_training_stop = True
            return control
    cfg = SFTConfig(output_dir=str(out), max_steps=4, max_length=32, packing=False,
                    padding_free=False, completion_only_loss=True, assistant_only_loss=False,
                    eos_token=tok.eos_token, shuffle_dataset=False,
                    use_cpu=True, fp16=False, bf16=False, tf32=False,
                    gradient_checkpointing=True, per_device_train_batch_size=1,
                    gradient_accumulation_steps=1, learning_rate=1e-4,
                    optim="adamw_torch", save_strategy="steps", save_steps=2,
                    save_only_model=False, logging_steps=1, logging_nan_inf_filter=False,
                    eval_strategy="no", report_to=[], seed=SEED, data_seed=SEED,
                    ignore_data_skip=False, dataloader_num_workers=0, disable_tqdm=True)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(ROWS),
                         processing_class=tok, peft_config=LoraConfig(
                             r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
                             target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM"),
                         callbacks=[Witness()])
    expected = [prompt_completion_ids(tok, r["prompt"], r["completion"], 32) for r in ROWS]
    require(len(trainer.train_dataset) == len(expected), "native dataset rows mismatch")
    for row, (ids, labels) in zip(trainer.train_dataset, expected, strict=True):
        check_native_labels(row, ids, labels)
    batch = trainer.data_collator([trainer.train_dataset[i] for i in range(len(expected))])
    for i, (ids, labels) in enumerate(expected):
        require(batch["input_ids"][i].tolist()[:len(ids)] == ids
                and batch["labels"][i].tolist()[:len(labels)] == labels
                and all(v == -100 for v in batch["labels"][i].tolist()[len(labels):]),
                "native collator mismatch")
    frozen = parameter_digest(trainer.model, False)
    if resume:
        require(frozen == prior["frozen"], "frozen base mismatch")
    trainer.train(resume_from_checkpoint=str(out / "checkpoint-2") if resume else None)
    step = 4 if resume else 2
    require(events == ([3, 4] if resume else [1, 2]), "unexpected actual steps")
    require(parameter_digest(trainer.model, False) == frozen, "base mutated")
    seal_checkpoint(out / f"checkpoint-{step}", IDENTITY, step, False)
    receipt = {"events": events, "frozen": frozen, "adapter_after": parameter_digest(trainer.model, True)}
    if resume:
        trainer.model.save_pretrained(a.root / "export", safe_serialization=True)
    else:
        (a.root / "phase1.json").write_text(json.dumps(receipt))
    print("CPU_NATIVE_STAGE_PASS", a.stage, json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
