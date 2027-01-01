#!/usr/bin/env python3
"""Proven V100 short-training library for R48/R49 (V100-only import path).

Follows the frozen Q07 recipe mechanics (fp16 base + autocast fp16, fp32 trainable
weights, GradScaler init_scale=1024, sentence-mean loss with direction weights
zh-my 0.75 / my-zh 0.25, microbatch 8 base or OOM-reduced halving ladder 4/2/1 on retries with
partition-invariant weighted accumulation over one optimizer step per schedule batch).
Supports:
  * LoRA schemes with per-layer ranks and an equal trainable-parameter budget
    (Q07 module ratio attn rank r, MLP rank 2r; 1 attn-rank unit per layer = 62464 params)
  * trainable new embedding rows attached via SplitEmbedding/SplitOutput so old
    rows and the body stay exactly frozen (R02/R49 contract)
  * optional token-distillation MSE on cached teacher hidden states
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

import common as C
import modeling

ORIG_VOCAB = modeling.ORIG_VOCAB
HIDDEN = 2048
ATTN_RANK_COST = 13312      # q(4096)+k(2560)+v(2560)+o(4096) params per rank per layer
MLP_RANK_COST = 24576       # gate(8192)+up(8192)+down(8192) params per rank per layer
UNIT_COST = ATTN_RANK_COST + 2 * MLP_RANK_COST  # 62464 params per attn-rank unit (mlp rank = 2*attn)
MODULES_ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MODULES_MLP = ["gate_proj", "up_proj", "down_proj"]
ALL_MODULES = MODULES_ATTN + MODULES_MLP
ACCUMULATION_RULE = 'sum_of_part_row_means_weighted_by_part_rows_over_group_rows; direction_weights_applied_per_direction; partition_invariant_equivalent_accumulation; single_optimizer_step_per_schedule_batch'


class SplitEmbedding(nn.Module):
    """Frozen old rows + trainable new rows (copied from r465-v1/extra.py)."""
    def __init__(self, old, rows):
        super().__init__()
        self.old = old
        self.rows = rows

    def forward(self, ids):
        k = self.old.weight.shape[0]
        return torch.where((ids >= k).unsqueeze(-1),
                           F.embedding((ids - k).clamp_min(0), self.rows).to(self.old.weight.dtype),
                           self.old(ids.clamp_max(k - 1)))


class SplitOutput(nn.Module):
    def __init__(self, old, rows):
        super().__init__()
        self.old = old
        self.rows = rows

    def forward(self, x):
        return torch.cat([self.old(x), F.linear(x, self.rows.to(x.dtype))], dim=-1)


def attach_rows(base_model, rows_tensor):
    e = base_model.get_input_embeddings()
    o = base_model.get_output_embeddings()
    assert e.weight.data_ptr() == o.weight.data_ptr() and not e.weight.requires_grad, "old embedding must be frozen"
    r = nn.Parameter(rows_tensor.float().to(e.weight.device))
    base_model.set_input_embeddings(SplitEmbedding(e, r))
    base_model.set_output_embeddings(SplitOutput(o, r))
    return r


def sentence_loss(logits, labels):
    shifted = labels[:, 1:]
    mask = shifted.ne(-100)
    counts = mask.sum(dim=1)
    if not bool(torch.all(counts > 0)):
        raise RuntimeError("empty supervised sentence")
    selected = logits[:, :-1, :][mask].float()
    losses = F.cross_entropy(selected, shifted[mask], reduction="none")
    inv = counts.float().reciprocal().unsqueeze(1).expand_as(mask)[mask]
    return (losses * inv).sum() / logits.shape[0]


def rate(step, steps, warmup_share, lr):
    warm = max(1, round(steps * warmup_share))
    if step < warm:
        return lr * (step + 1) / warm
    progress = (step - warm) / max(1, steps - warm - 1)
    return lr * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def collate(rows, pad):
    width = max(len(r["prompt_ids"]) + len(r["response_ids"]) for r in rows)
    xs, masks, ys = [], [], []
    for r in rows:
        prompt, response = r["prompt_ids"], r["response_ids"]
        if not prompt or not response or len(prompt) + len(response) > 1024:
            raise ValueError(f"invalid token lengths: {len(prompt)}+{len(response)}")
        n = len(prompt) + len(response)
        xs.append(prompt + response + [pad] * (width - n))
        masks.append([1] * n + [0] * (width - n))
        ys.append([-100] * len(prompt) + response + [-100] * (width - n))
    return {"input_ids": xs, "attention_mask": masks, "labels": ys}


def allocate_rank_units(n_layers_or_k: int, total_units: int = 256):
    """Distribute equal rank units across k selected layers (attn rank = u, mlp rank = 2u)."""
    k = int(n_layers_or_k)
    if k <= 0:
        return []
    base = total_units // k
    rem = total_units % k
    return [base + (1 if i < rem else 0) for i in range(k)]


def teacher_forcing_rows(rows):
    return rows


def build_schedule(rows, steps=200, seed=47, per_direction=8):
    """Frozen row-id schedule: deterministic shuffle of my-zh / zh-my pools, 16 rows/step."""
    import random
    dirs = ("my-zh", "zh-my")
    pools = {d: sorted(r["id"] for r in rows if r["direction"] == d) for d in dirs}
    rngs = {d: random.Random(f"r48r49-schedule|{seed}|{d}") for d in dirs}
    for d in dirs:
        rngs[d].shuffle(pools[d])
    cursor = {d: 0 for d in dirs}
    schedule = []
    for step in range(steps):
        batch = []
        for d in dirs:
            for _ in range(per_direction):
                if cursor[d] >= len(pools[d]):
                    cursor[d] = 0
                batch.append(pools[d][cursor[d]])
                cursor[d] += 1
        schedule.append(batch)
    return schedule


def load_rows_by_id(path, tokenizer=None, text_rows=None):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def tokenize_for_vocab(rows_q07, tok_old, tok_new, rows_text=None):
    """Retokenize decoded (prompt_text, response_text) under tok_new preserving ids.

    rows_q07: list of Q07 fit rows (prompt_ids, response_ids under Q07 tokenizer).
    Returns list of rows with prompt_ids/response_ids under tok_new.
    """
    out = []
    for r in rows_q07:
        p_text = tok_old.decode(r["prompt_ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        resp = list(r["response_ids"])
        if resp and resp[-1] == tok_old.eos_token_id:
            resp_no_eos = resp[:-1]
        else:
            resp_no_eos = resp
        r_text = tok_old.decode(resp_no_eos, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        p_ids = tok_new.encode(p_text, add_special_tokens=False)
        r_ids = tok_new.encode(r_text, add_special_tokens=False) + [tok_new.eos_token_id]
        out.append({**r, "prompt_ids": p_ids, "response_ids": r_ids,
                    "prompt_text": p_text, "response_text": r_text})
    return out


def decoder_layers(model):
    inner = model
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
    return inner.model.layers


def inner_and_head(model):
    """Return (causal_lm, decoder_with_lora, output_head) for response-position lm_head fast path."""
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = causal.model if hasattr(causal, "model") else causal
    head = causal.get_output_embeddings()
    return causal, inner, head


def seed_before_lora(seed):
    """Seed every RNG that can influence PEFT LoRA parameter initialization.

    Must be called immediately BEFORE `get_peft_model` creates the LoRA tensors.
    train_loop() seeds again later for dropout/order, but that is too late for
    parameter initialization.
    """
    import random
    seed = int(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    return seed


def _tensor_raw_bytes(p):
    data = p.detach() if hasattr(p, "detach") else p
    try:
        data = data.float().cpu().contiguous()
    except Exception:
        pass
    try:
        return data.numpy().tobytes()
    except Exception:
        pass
    try:
        tobytes = getattr(data, "tobytes", None)
        if callable(tobytes):
            return tobytes()
    except Exception:
        pass
    return b""


def lora_init_identity(model, seed, spec, trainable=None):
    """Digest the freshly initialized LoRA weights for reproducibility/identity checks."""
    trainable_ids = {id(p) for p in (trainable or [])} if trainable is not None else None
    items = []
    total = 0
    for name, p in model.named_parameters():
        if "lora_" not in name:
            continue
        if trainable_ids is not None and id(p) not in trainable_ids:
            continue
        raw = _tensor_raw_bytes(p)
        shape = tuple(getattr(p, "shape", ())) or tuple(getattr(getattr(p, "data", None), "shape", ()))
        dtype = str(getattr(p, "dtype", getattr(getattr(p, "data", None), "dtype", "")))
        items.append((name, shape, dtype, raw))
        try:
            total += int(p.numel())
        except Exception:
            total += len(raw) // 2
    return C.make_init_identity(seed, spec, items, total_params=total)


def build_lora_model(spec, retry_level=0, seed=None):
    """Build base fp16 + LoRA scheme.

    spec: {name, layers: [int] or 'all', total_units: 256, mode: 'lora'|'uniform'}
    seed: when provided, RNGs are seeded immediately before get_peft_model so the
          initial LoRA tensors have a reproducible identity recorded in meta.
    returns (model, tok, trainable, meta) where meta has trainable params/ranks.
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(str(modeling.BASE18), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(modeling.BASE18), local_files_only=True,
                                                 dtype=torch.float16, device_map={"": 0})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.requires_grad_(False)
    explicit_units = spec.get("units_by_layer")
    if explicit_units is not None:
        umap = {}
        for k, v in explicit_units.items():
            lay, u = int(k), int(v)
            if lay < 0 or lay >= 32 or u <= 0:
                continue
            umap[lay] = u
        layers = sorted(umap)
        units = [umap[L] for L in layers]
        if "total_units" in spec and int(spec["total_units"]) != sum(units):
            raise ValueError(f"total_units {spec['total_units']} != units_by_layer sum {sum(units)}")
    else:
        layers = list(range(32)) if spec.get("layers") == "all" else list(spec["layers"])
        units = allocate_rank_units(len(layers), int(spec.get("total_units", 256)))
    rank_map = {}
    for lay, u in zip(layers, units):
        for m in MODULES_ATTN:
            rank_map[f"model.layers.{lay}.self_attn.{m}"] = int(u)
        for m in MODULES_MLP:
            rank_map[f"model.layers.{lay}.mlp.{m}"] = int(2 * u)
    # all 224 modules must appear in rank_pattern for PEFT; non-selected get rank 1 and are frozen
    full_rank = {}
    for lay in range(32):
        for m in MODULES_ATTN:
            full_rank.setdefault(f"model.layers.{lay}.self_attn.{m}", rank_map.get(f"model.layers.{lay}.self_attn.{m}", 1))
        for m in MODULES_MLP:
            full_rank.setdefault(f"model.layers.{lay}.mlp.{m}", rank_map.get(f"model.layers.{lay}.mlp.{m}", 1))
    lconf = LoraConfig(r=1, lora_alpha=2, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                       target_modules=ALL_MODULES, rank_pattern=full_rank,
                       alpha_pattern={k: 2 * v for k, v in full_rank.items()})
    if seed is not None:
        seed_before_lora(seed)
    model = get_peft_model(model, lconf)
    # freeze LoRA params in non-selected layers; keep selected trainable
    selected_prefixes = tuple(f"layers.{lay}." for lay in layers)
    trainable = []
    for name, p in model.named_parameters():
        if "lora_" in name:
            in_selected = any(sel in name for sel in selected_prefixes)
            p.requires_grad_(in_selected)
            if in_selected:
                trainable.append(p)
    for p in trainable:
        p.data = p.data.float()
    init_identity = lora_init_identity(model, seed, spec, trainable) if seed is not None else None
    meta = {"spec": spec, "layers": layers, "units": units, "total_units": sum(units),
            "units_by_layer": {str(L): int(u) for L, u in zip(layers, units)},
            "trainable_lora_params": sum(p.numel() for p in trainable),
            "retry_level": retry_level, "rows": None,
            "init_seed": seed, "init_identity": init_identity}
    return model, tok, trainable, meta


def build_rows_base_model(n_new, init_rows, tok_dir=None, retry_level=0):
    """Base fp16 (old embedding frozen) with trainable new embedding rows (no LoRA)."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(str(tok_dir or modeling.Q04_DIR), local_files_only=True)
    if len(tok) != ORIG_VOCAB + n_new:
        raise ValueError(f"tokenizer size {len(tok)} != {ORIG_VOCAB}+{n_new}")
    model = AutoModelForCausalLM.from_pretrained(str(modeling.BASE18), local_files_only=True,
                                                 dtype=torch.float16, device_map={"": 0})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.requires_grad_(False)
    rows_param = attach_rows(model, init_rows)
    rows_param.requires_grad_(True)
    model.config.vocab_size = ORIG_VOCAB + n_new
    meta = {"n_new": n_new, "rows_params": rows_param.numel(), "retry_level": retry_level}
    return model, tok, rows_param, meta


def build_rows_plus_lora(n_new, init_rows, lora_spec, tok_dir=None, retry_level=0, seed=None):
    from transformers import AutoTokenizer
    model, _base_tok, trainable, meta = build_lora_model(lora_spec, retry_level, seed=seed)
    tok_dir_used = str(tok_dir or modeling.Q04_DIR)
    tok = AutoTokenizer.from_pretrained(tok_dir_used, local_files_only=True)
    if len(tok) != ORIG_VOCAB + n_new:
        raise ValueError(f"tokenizer size {len(tok)} != {ORIG_VOCAB}+{n_new}")
    base = model.get_base_model()
    # base old embedding is frozen; attach rows on the base model
    assert not base.get_input_embeddings().weight.requires_grad
    rows_param = attach_rows(base, init_rows)
    rows_param.requires_grad_(True)
    model.config.vocab_size = ORIG_VOCAB + n_new
    meta.update({"n_new": n_new, "rows_params": rows_param.numel()})
    return model, tok, trainable, rows_param, meta


def train_loop(model, tok, trainable_params, rows_list, schedule, out_dir, seed=47,
               steps=200, lr=1e-4, warmup_share=0.05, clip=1.0, microbatch=4,
               max_sup_tokens=512, direction_weights=None, rows_param=None,
               td_cache=None, td_layer=16, td_mode=None, td_dynamic=False,
               nt_weight_fixed=1.0, save_adapter=True, log_fn=print, combined=True,
               row_lr=None, schedule_steps=None, init_identity=None):
    """Train LoRA and/or new rows for `steps` steps on frozen schedule.

    td_cache: optional dict row_id -> dict(positions=list[int], vectors=Tensor[n,2048])
    td_mode: None | 'pure_td' | 'td_plus_ntp'
    td_dynamic: if True, NTP weight decays 1.0 -> 0.1 linearly (contract dynamic arm)
    schedule_steps: optional full LR-schedule horizon when running a pilot segment (`steps` < schedule_steps)
    so the pilot-to-full transition never restarts or re-decays the learning-rate schedule.
    """
    import random
    torch.manual_seed(seed)
    model.train()
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if init_identity is not None:
        C.write_json_atomic(out_dir / "init_identity.json", init_identity)
    rows_by_id = {r["id"]: r for r in rows_list}
    direction_weights = direction_weights or {"zh-my": 0.75, "my-zh": 0.25}
    params = list(trainable_params) + ([rows_param] if rows_param is not None else [])
    if not params:
        raise RuntimeError("no trainable parameters")
    if row_lr is not None and rows_param is not None:
        groups = []
        if trainable_params:
            groups.append({"params": list(trainable_params), "lr": lr, "base_lr": lr})
        groups.append({"params": [rows_param], "lr": float(row_lr), "base_lr": float(row_lr)})
        opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        for pg in opt.param_groups:
            pg["base_lr"] = lr
    base_lrs = [float(pg.get("base_lr", lr)) for pg in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    pad = tok.eos_token_id
    started = time.monotonic()
    last_loss = None
    ckpt = out_dir / "checkpoint.pt"
    start_step = 0
    prior_seconds = 0.0
    sched_steps = int(schedule_steps or steps)
    history = []
    log_path = out_dir / "steps.jsonl"
    # resume support
    if ckpt.is_file():
        state = torch.load(ckpt, map_location="cpu")
        if init_identity is not None and state.get("init_identity") != init_identity:
            raise RuntimeError("checkpoint init_identity differs from seeded initialization; start a new attempt")
        model.load_state_dict(state["model"], strict=False)
        if rows_param is not None and state.get("rows") is not None:
            rows_param.data.copy_(state["rows"].to(rows_param.device))
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        start_step = int(state["step"])
        if state.get("history") is not None:
            # Authoritative state embedded in the checkpoint itself (survives missing/stale sidecar).
            history = list(state["history"])
            prior_seconds = float(state.get("seconds", 0.0) or 0.0)
        elif (out_dir / "history.json").exists():
            hdata = json.loads((out_dir / "history.json").read_text())
            if isinstance(hdata, dict):
                history = list(hdata.get("history", []))
                prior_seconds = float(hdata.get("seconds", 0.0) or 0.0)
            else:
                history = list(hdata)
        else:
            history = []
        base_lrs = [float(pg.get("base_lr", b_lr)) for pg, b_lr in zip(opt.param_groups, base_lrs)]
        log_fn(f"resume from step {start_step}")
    td_mse_total = 0.0
    for step in range(start_step, steps):
        batch_ids = schedule[step]
        by_direction = {}
        for rid in batch_ids:
            r = rows_by_id[rid]
            by_direction.setdefault(r["direction"], []).append(r)
        for d in by_direction:
            by_direction[d].sort(key=lambda r: len(r["prompt_ids"]) + len(r["response_ids"]))
        # dynamic NTP weight: linearly 1.0 -> 0.1 over training
        if td_dynamic:
            nt_w = 1.0 - 0.9 * (step / max(1, sched_steps - 1))
        else:
            nt_w = float(nt_weight_fixed)
        opt.zero_grad(set_to_none=True)
        cur_lr = rate(step, sched_steps, warmup_share, lr)
        for pg, b_lr in zip(opt.param_groups, base_lrs):
            pg["lr"] = rate(step, sched_steps, warmup_share, b_lr)
        loss_value = 0.0
        td_value = 0.0
        comb_mode = bool(combined and microbatch >= 8)
        if comb_mode:
            comb_rows = sorted([rows_by_id[rid] for rid in batch_ids],
                               key=lambda r: len(r["prompt_ids"]) + len(r["response_ids"]))
            group_iter = [("__combined__", comb_rows)]
            mb_limit = 16
            tok_limit = 2048
        else:
            group_iter = list(by_direction.items())
            mb_limit = microbatch
            tok_limit = max_sup_tokens
        for direction, group in group_iter:
            if not group:
                continue
            # split into microbatch parts respecting max supervised tokens
            parts, part, tok_c = [], [], 0
            for row in group:
                n = len(row["response_ids"])
                if part and (len(part) >= mb_limit or tok_c + n > tok_limit):
                    parts.append(part)
                    part, tok_c = [], 0
                part.append(row)
                tok_c += n
            if part:
                parts.append(part)
            weight = direction_weights.get(direction, 1.0) if direction in direction_weights else 1.0
            for part in parts:
                vals = collate(part, pad)
                tensors = {k: torch.tensor(v, dtype=torch.long, device="cuda") for k, v in vals.items()}
                cached_td = None
                if td_cache is not None and td_mode in ("pure_td", "td_plus_ntp"):
                    cached_td = [td_cache.get(r["id"]) for r in part]
                captured = []
                hook = None
                if cached_td is not None:
                    def _hook(mod, args, out, _cap=captured):
                        h = out[0] if isinstance(out, tuple) else out
                        _cap.append(h)
                    hook = decoder_layers(model)[td_layer - 1].register_forward_hook(_hook)
                try:
                    with torch.autocast("cuda", dtype=torch.float16):
                        causal, inner_model, head = inner_and_head(model)
                        out_in = inner_model(input_ids=tensors["input_ids"],
                                             attention_mask=tensors["attention_mask"], use_cache=False)
                        hidden_all = out_in.last_hidden_state if hasattr(out_in, "last_hidden_state") else out_in[0]
                        labels_ = tensors["labels"]
                        shifted = labels_[:, 1:]
                        mask_ = shifted.ne(-100)
                        counts = mask_.sum(dim=1).float()
                        sel_h = hidden_all[:, :-1, :][mask_]
                        logits_sel = head(sel_h)
                        ce = F.cross_entropy(logits_sel.float(), shifted[mask_], reduction="none")
                        row_ids = mask_.nonzero()[:, 0]
                        sums = hidden_all.new_zeros((hidden_all.shape[0],), dtype=torch.float32).index_add_(0, row_ids, ce)
                        sent = sums / counts.clamp(min=1)
                        if comb_mode:
                            dcnt = {}
                            for rr in part:
                                dcnt[rr["direction"]] = dcnt.get(rr["direction"], 0) + 1
                            w_rows = torch.tensor([direction_weights[rr["direction"]] / max(1, dcnt[rr["direction"]]) for rr in part],
                                                  dtype=torch.float32, device="cuda")
                            ntp_loss = (sent * w_rows).sum()
                        else:
                            ntp_loss = sent.mean() * (weight * len(part) / len(group))
                        loss = torch.zeros((), device="cuda", dtype=torch.float32)
                        if td_mode is None or td_mode == "ntp":
                            loss = ntp_loss * nt_w
                        elif td_mode == "pure_td":
                            loss = torch.zeros_like(ntp_loss)
                        elif td_mode == "td_plus_ntp":
                            loss = ntp_loss * nt_w
                        if cached_td is not None:
                            hidden = captured[0]  # [B, T, H] at layer td_layer output
                            # student response token positions in the padded sequence:
                            # collate left alignment? no: prompt+response right-padded at end.
                            td_terms = []
                            for b, (r, cd) in enumerate(zip(part, cached_td)):
                                if not cd or not cd.get("positions"):
                                    continue
                                prompt_len = len(r["prompt_ids"])
                                pos = [p for p in cd["positions"] if p < hidden.shape[1]]
                                if not pos:
                                    continue
                                hp = hidden[b, pos, :].float()
                                tgt = cd["vectors"].to(hp.device, dtype=torch.float32)
                                if tgt.shape[0] != hp.shape[0]:
                                    m = min(tgt.shape[0], hp.shape[0])
                                    hp, tgt = hp[:m], tgt[:m]
                                td_terms.append(((hp - tgt) ** 2).mean())
                            if td_terms:
                                td_loss = torch.stack(td_terms).mean()
                                td_value += float(td_loss.detach())
                                if comb_mode:
                                    scale_td = (len(part) / max(1, len(group)))
                                else:
                                    scale_td = (len(part) / len(group)) * (1.0 / max(1, len(by_direction)))
                                if td_mode == "pure_td":
                                    loss = td_loss * scale_td
                                else:
                                    loss = loss + td_loss * scale_td
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite loss")
                    loss_value += float(loss.detach())
                    scaler.scale(loss).backward()
                    del out_in, hidden_all, shifted, mask_, sel_h, logits_sel, ce, sums, sent, loss, tensors, cached_td, captured
                finally:
                    if hook is not None:
                        hook.remove()
        scaler.unscale_(opt)
        # clip using all trainable params; rows_param is in params if present
        norm = torch.nn.utils.clip_grad_norm_(params, clip)
        if not torch.isfinite(norm):
            raise RuntimeError("non-finite gradient")
        scaler.step(opt)
        scaler.update()
        rec = {"step": step + 1, "loss": loss_value, "td_loss": td_value, "lr": cur_lr,
               "grad_norm": float(norm), "ntp_weight": nt_w}
        history.append(rec)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        last_loss = loss_value
        if (step + 1) % 50 == 0:
            ckpt_elapsed = time.monotonic() - started
            ckpt_total_s = prior_seconds + ckpt_elapsed
            _save_checkpoint(ckpt, model, opt, scaler, step + 1, rows_param,
                             history=history, seconds=ckpt_total_s, session_seconds=ckpt_elapsed,
                             schedule_steps=sched_steps, seed=seed, start_step=start_step,
                             peak_mib=torch.cuda.max_memory_allocated() / 1048576, last_loss=last_loss,
                             init_identity=init_identity)
            log_fn(f"step {step+1}/{steps} loss {loss_value:.4f} lr {cur_lr:.2e} grad {float(norm):.2f} td {td_value:.4f}")
    session_seconds = time.monotonic() - started
    total_seconds = prior_seconds + session_seconds
    seconds = total_seconds
    _save_checkpoint(ckpt, model, opt, scaler, steps, rows_param,
                     history=history, seconds=total_seconds, session_seconds=session_seconds,
                     schedule_steps=sched_steps, seed=seed, start_step=start_step,
                     peak_mib=torch.cuda.max_memory_allocated() / 1048576, last_loss=last_loss,
                     init_identity=init_identity)
    # save adapter + rows
    adapter_dir = out_dir / "adapter"
    if save_adapter and hasattr(model, "save_pretrained"):
        try:
            model.save_pretrained(adapter_dir, safe_serialization=True, save_embedding_layers=False)
        except TypeError:
            model.save_pretrained(adapter_dir, safe_serialization=True)
        if init_identity is not None:
            C.write_json_atomic(adapter_dir / "init_identity.json", init_identity)
    rows_path = None
    if rows_param is not None:
        from safetensors.torch import save_file
        rows_path = out_dir / "rows.safetensors"
        save_file({"rows": rows_param.detach().float().cpu()}, str(rows_path))
    # history.json was already atomically synced by _save_checkpoint with embedded checkpoint state.
    return {"seconds": round(total_seconds, 1), "session_seconds": round(session_seconds, 1),
            "prior_seconds": round(prior_seconds, 1), "schedule_steps": sched_steps,
            "microbatch": int(microbatch), "effective_batch": (len(schedule[0]) if schedule else 0),
            "accumulation_rule": ACCUMULATION_RULE,
            "accumulation_mode": ("combined_weighted" if (combined and microbatch >= 8) else "per_direction_partitioned_weighted"),
            "steps": steps, "history": history, "init_identity": init_identity,
            "adapter_dir": str(adapter_dir), "rows_path": str(rows_path) if rows_path else None,
            "peak_mib": torch.cuda.max_memory_allocated() / 1048576}


def _write_history_file(hist_path, payload):
    import os
    tmp = Path(str(hist_path) + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(payload, indent=1))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(hist_path)


def _save_checkpoint(path, model, opt, scaler, step, rows_param=None, *,
                     history=None, seconds=0.0, session_seconds=0.0, schedule_steps=None,
                     seed=None, start_step=None, peak_mib=None, last_loss=None,
                     init_identity=None):
    path = Path(path)
    tmp = Path(str(path) + ".tmp")
    # Save only trainable tensors (adapter LoRA params) plus optional new rows; base weights are immutable.
    model_state = {}
    for k, v in model.named_parameters():
        if v.requires_grad or "lora_" in k:
            model_state[k] = v.detach().cpu()
    state = {"step": step, "model": model_state,
             "opt": opt.state_dict(), "scaler": scaler.state_dict()}
    if rows_param is not None:
        state["rows"] = rows_param.detach().cpu()
    if init_identity is not None:
        state["init_identity"] = init_identity
    hist_payload = None
    if history is not None:
        hist_payload = {"history": list(history), "steps": int(step), "seed": seed,
                        "seconds": round(float(seconds or 0.0), 3),
                        "session_seconds": round(float(session_seconds or 0.0), 3),
                        "schedule_steps": schedule_steps, "start_step": start_step,
                        "peak_mib": peak_mib, "last_loss": last_loss,
                        "init_identity": init_identity}
        state["history"] = list(history)
        state["seconds"] = float(seconds or 0.0)
        state["session_seconds"] = float(session_seconds or 0.0)
        state["schedule_steps"] = schedule_steps
        state["seed"] = seed
        state["start_step"] = start_step
    if hist_payload is not None:
        # Sync sidecar BEFORE publishing checkpoint so checkpoint is never older than its sidecar.
        _write_history_file(path.parent / "history.json", hist_payload)
    torch.save(state, tmp)
    tmp.replace(path)


def eval_trained_model(adapter_dir=None, rows_path=None, n_new=0, tok_dir=None, device="cuda"):
    """Load a trained checkpoint for generation/evaluation.

    Supports LoRA adapter + optional SplitEmbedding rows and plain base model.
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from safetensors.torch import load_file
    if n_new and tok_dir is None:
        tok_dir = modeling.Q04_DIR
    tok = AutoTokenizer.from_pretrained(str(tok_dir or modeling.BASE18), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(modeling.BASE18), local_files_only=True,
                                                 dtype=torch.float16, device_map={"": 0})
    if adapter_dir:
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    if rows_path:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        base.get_input_embeddings().weight.requires_grad_(False)
        base.get_output_embeddings().weight.requires_grad_(False)
        rows = load_file(str(rows_path))["rows"]
        attach_rows(base, rows)
        model.config.vocab_size = ORIG_VOCAB + rows.shape[0]
    return tok, model.eval()
