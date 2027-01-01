#!/usr/bin/env python3
"""Model loading, batched greedy generation and COMET/chrF++ scoring for R48/R49.

Runs on the V100 host with ~/venvs/mt-r39-dense-r1/bin/python (torch 2.10 /
transformers 5.24 / peft 0.21 / sacrebleu 2.6 / bitsandbytes 0.46).
COMET is executed in the dedicated ~/venvs/mt-comet-eval-v1 environment.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

ROOT_CACHE = Path.home() / ".cache/mt-pruning"
BASE18 = ROOT_CACHE / "r39-r1-hf/hy-mt3-1.8b"
MODEL7B = ROOT_CACHE / "r39-r1-hf/hy-mt3-7b"
DEV900_PATH = ROOT_CACHE / "r468-v1/dev900.jsonl"
BUDGETS_PATH = ROOT_CACHE / "r468-v1/budgets.json"
R469 = ROOT_CACHE / "r469-v1"
Q07_DIR = R469 / "Q07"
Q04_DIR = R469 / "Q04"
Q05_DIR = R469 / "Q05"
M64_ADAPTER = ROOT_CACHE / "r42-queue-v2/jobs/m64clip2/output/adapter"
FIT_TOKENS_Q07 = Q07_DIR / "fit_tokens.jsonl"
FIT_TOKENS_Q04 = Q04_DIR / "fit_tokens.jsonl"
MERGES_1024 = ROOT_CACHE / "r465-v1/merges-1024.json"
COMET_VENV_PY = Path.home() / "venvs/mt-comet-eval-v1/bin/python"
COMET_SCRIPT = ROOT_CACHE / "comet-eval-v1/evaluate.py"
COMET_HF = ROOT_CACHE / "comet-eval-v1/hf"

ORIG_VOCAB = 120818
PROMPT_ZH = "将以下文本翻译为 `{target}`，注意**只需要输出翻译后的结果，不要额外解释**：\n\n`{source}`"
PROMPT_EN = ("Translate the following text into `{target}`. Note that you should **only output the translated "
             "result without any additional explanation**:\n\n`{source}`")
TARGET_ZH = {"zh": "中文", "en": "英语", "my": "缅甸语"}
TARGET_EN = {"zh": "Chinese", "en": "English", "my": "Burmese"}


def build_prompt_text(direction: str, source: str) -> str:
    src, tgt = direction.split("-")
    if src == "zh":
        return PROMPT_ZH.format(target=TARGET_ZH[tgt], source=source)
    return PROMPT_EN.format(target=TARGET_EN[tgt], source=source)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_dev900():
    rows = read_jsonl(DEV900_PATH)
    budgets = json.loads(Path(BUDGETS_PATH).read_text())
    assert len(rows) == len(budgets) == 900
    assert sum(r["direction"] == "my-zh" for r in rows) == 450
    assert sum(r["direction"] == "zh-my" for r in rows) == 450
    for r, b in zip(rows, budgets):
        r["budget"] = int(b)
    return rows


def prepare_prompt_ids(tok, base_tok, row):
    """Render the frozen official Default-Translation prompt via chat template, then
    encode with the arm tokenizer. For expanded tokenizers the rendered string is
    re-encoded (eval46 protocol); the round-trip must decode to the same string."""
    messages = [{"role": "user", "content": build_prompt_text(row["direction"], row["source"])}]
    rendered = base_tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = tok.encode(rendered, add_special_tokens=False)
    if tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != rendered:
        raise RuntimeError("prompt roundtrip mismatch")
    return ids


# --------------------------------------------------------------------------- model arms
def load_arm(arm: str, device: str = "cuda", trainable: bool = False):
    """Return (tokenizer, model, meta). arm in base18,q07,q04,q05,m64clip2,7b."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    meta = {"arm": arm, "device": device}
    if arm == "7b":
        from transformers import BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(str(MODEL7B), local_files_only=True)
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL7B), local_files_only=True, quantization_config=bnb,
            device_map={"": 0}).eval()
        meta.update({"quantization": "nf4_double_quant", "model_path": str(MODEL7B)})
        return tok, model, meta
    base_tok = AutoTokenizer.from_pretrained(str(BASE18), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(BASE18), local_files_only=True,
                                                 dtype=torch.float16, device_map={"": 0})
    if arm == "base18":
        return base_tok, model.eval(), meta
    dirs = {"q07": Q07_DIR, "q04": Q04_DIR, "q05": Q05_DIR}
    if arm in dirs:
        qd = dirs[arm]
        adapter = qd / "pilot/out/adapter"
        rows_file = qd / "pilot/out/rows.safetensors"
        tok = base_tok
        if arm in ("q04", "q05"):
            tok = AutoTokenizer.from_pretrained(str(qd), local_files_only=True)
            assert len(tok) == ORIG_VOCAB + 1024, len(tok)
            model.resize_token_embeddings(len(tok), mean_resizing=False)
            from safetensors.torch import load_file
            rows = load_file(str(rows_file))["rows"]
            assert rows.shape == (1024, model.config.hidden_size), rows.shape
            emb = model.get_input_embeddings().weight
            with torch.no_grad():
                emb[ORIG_VOCAB:].copy_(rows.to(emb.dtype))
            if model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr():
                raise RuntimeError("tied embeddings not shared after resize")
        meta.update({"tokenizer_dir": str(qd), "adapter": str(adapter), "rows": str(rows_file)})
    elif arm == "m64clip2":
        tok = base_tok
        adapter = M64_ADAPTER
        meta.update({"adapter": str(adapter)})
    else:
        raise ValueError("unknown arm " + arm)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    return tok, model.eval() if not trainable else model, meta


# --------------------------------------------------------------------------- generation
def generate_rows(arm, tok, model, rows, batch_size=8, log=None, max_batch_tokens=None):
    """Batched greedy generation on dev900-like rows with per-row budgets (R46.8 protocol:
    do_sample=False, num_beams=1, repetition_penalty=1.0). Returns list of dicts keeping
    the input row fields plus translation, generated tokens, capped flag, seconds, arm."""
    import torch
    base_tok = tok
    if arm in ("q04", "q05"):
        from transformers import AutoTokenizer
        base_tok = AutoTokenizer.from_pretrained(str(BASE18), local_files_only=True)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    pad = model.generation_config.pad_token_id
    if pad is None:
        pad = tok.pad_token_id or next(iter(eos_ids))
    prepared = []
    for i, r in enumerate(rows):
        ids = prepare_prompt_ids(tok, base_tok, r)
        prepared.append((i, r, ids))
    # group by direction, sort by budget so every batch has similar max_new_tokens, chunk by batch_size
    groups = {"my-zh": [], "zh-my": []}
    for i, r, ids in prepared:
        groups.setdefault(r["direction"], []).append((int(r["budget"]), len(ids), i, r, ids, int(r["budget"])))
    work = []
    for direction in sorted(groups):
        items = sorted(groups[direction], key=lambda x: (x[0], x[1]))
        for k in range(0, len(items), batch_size):
            work.append((direction, items[k:k + batch_size]))
    out = [None] * len(rows)
    t0 = time.time()
    n_done = 0
    with torch.inference_mode():
        for direction, batch in work:
            maxlen = max(x[1] for x in batch)
            B = len(batch)
            budget = max(x[5] for x in batch)
            inp = torch.full((B, maxlen), pad, dtype=torch.long, device="cuda")
            am = torch.zeros((B, maxlen), dtype=torch.long, device="cuda")
            for j, (_, _, _, _, ids, _) in enumerate(batch):
                L = len(ids)
                inp[j, maxlen - L:] = torch.tensor(ids, dtype=torch.long, device="cuda")
                am[j, maxlen - L:] = 1
            start = time.time()
            gen = model.generate(inp, attention_mask=am, max_new_tokens=budget, do_sample=False,
                                 num_beams=1, repetition_penalty=1.0, pad_token_id=pad,
                                 eos_token_id=sorted(eos_ids))
            dt = time.time() - start
            new = gen[:, maxlen:]
            for j, (_, _, i, r, ids, b) in enumerate(batch):
                toks = [int(x) for x in new[j].tolist()]
                # stop at first eos / pad
                kept = []
                ended = False
                for x in toks:
                    if x in eos_ids:
                        ended = True
                        break
                    if x == pad:
                        continue
                    kept.append(x)
                capped = (not ended) and len(kept) >= b
                kept = kept[:b]
                text = tok.decode(kept, skip_special_tokens=True)
                out[i] = {**{k: r[k] for k in r if k not in ("budget",)},
                          "translation": text, "generated": len(kept), "capped": bool(capped),
                          "ended": bool(ended), "arm": arm, "seconds": round(dt / B, 3),
                          "new_ids": sum(1 for x in kept if x >= ORIG_VOCAB),
                          "new_token_ids": [x for x in kept if x >= ORIG_VOCAB][:64]}
                n_done += 1
            if log and (n_done % 64 < B or n_done == len(rows)):
                el = time.time() - t0
                log(f"{arm}: {n_done}/{len(rows)} generated in {el:.1f}s (last batch {dt:.2f}s for {B})")
    return out


def comet_chrf(records, work_dir, device="gpu", batch_size=8):
    """Run frozen COMET evaluator (mt-comet-eval-v1) + sacrebleu chrF++ via its venv."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    inp = work / "comet_input.jsonl"
    with open(inp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({"id": r["id"], "direction": r["direction"], "source": r["source"],
                                "translation": r.get("translation", ""),
                                "reference": r["reference"]}, ensure_ascii=False) + "\n")
    outdir = work / ("comet_" + uuid.uuid4().hex[:8])
    env = os.environ.copy()
    env.update({"HF_HOME": str(COMET_HF), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2"})
    cmd = [str(COMET_VENV_PY), str(COMET_SCRIPT), "--input", str(inp), "--output", str(outdir),
           "--device", device, "--batch-size", str(batch_size)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("COMET scoring failed: " + (r.stderr or r.stdout)[-2000:])
    scores = {}
    with open(outdir / "scores.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            scores[d["id"]] = d
    summary = json.loads((outdir / "summary.json").read_text())
    return scores, summary, str(outdir)
