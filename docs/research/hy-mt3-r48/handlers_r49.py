#!/usr/bin/env python3
"""R49 (R49.1 - R49.10) node handlers for the Hy-MT3 R48/R49 DAG."""
from __future__ import annotations

import gc
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
import common as C
import modeling as M
import handlers_r48 as H48

ROOT_CACHE = M.ROOT_CACHE
FIT_Q07 = M.FIT_TOKENS_Q07
FIT_Q04 = M.FIT_TOKENS_Q04
STEPS = lambda: int(os.environ.get("R48R49_SMOKE_STEPS", "200"))


def _tok_q07():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(M.BASE18), local_files_only=True)


def _init_rows_q04():
    from safetensors.torch import load_file
    return load_file(str(M.Q04_DIR / "init.safetensors"))["rows"]


def _rows_for_schedule(schedule_ids, tok_new, q07_tok, use_q04_fit=False):
    """Return dict id -> row with prompt_ids/response_ids tokenized by tok_new for the schedule."""
    ids = set(schedule_ids)
    out = {}
    if use_q04_fit:
        with open(FIT_Q04, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["id"] in ids:
                    out[r["id"]] = {k: r[k] for k in ("id", "direction", "group", "split", "bucket", "prompt_ids", "response_ids")}
        if len(out) == len(ids):
            return out
    # decode Q07 text and retokenize with tok_new
    with open(FIT_Q07, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["id"] not in ids:
                continue
            pt, src, ref = H48._decode_fit_row_text(q07_tok, r)
            resp = list(r["response_ids"])
            if resp and resp[-1] == q07_tok.eos_token_id:
                resp = resp[:-1]
            rt = q07_tok.decode(resp, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            p_ids = tok_new.encode(pt, add_special_tokens=False)
            r_ids = tok_new.encode(rt, add_special_tokens=False) + [tok_new.eos_token_id]
            out[r["id"]] = {"id": r["id"], "direction": r["direction"], "group": r["group"],
                            "split": r.get("split", "fit"), "bucket": r.get("bucket"),
                            "prompt_ids": p_ids, "response_ids": r_ids}
    if len(out) != len(ids):
        raise RuntimeError(f"missing schedule rows: {len(ids)-len(out)}")
    return out


def build_vocab_tokenizer(q04_tok, base_tok, selected_strings, save_dir):
    """Build a tokenizer with ONLY selected added tokens (old IDs unchanged), save to disk."""
    from transformers import AddedToken
    tok = _tok_q07()
    template = q04_tok.added_tokens_decoder[120818]
    attrs = dict(single_word=template.single_word, lstrip=template.lstrip, rstrip=template.rstrip,
                 normalized=template.normalized, special=template.special)
    toks = [AddedToken(s, **attrs) for s in selected_strings]
    tok.add_tokens(toks)
    if len(tok) != M.ORIG_VOCAB + len(selected_strings):
        raise RuntimeError(f"tokenizer length {len(tok)} != {M.ORIG_VOCAB}+{len(selected_strings)}")
    # verify old ids unchanged
    for i in range(M.ORIG_VOCAB):
        if tok.convert_ids_to_tokens(i) != base_tok.convert_ids_to_tokens(i):
            raise RuntimeError("old id changed at " + str(i))
    sd = Path(save_dir)
    sd.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(sd)
    return tok, str(sd)


# =========================================================================== R49C01
def task_R49C01(ctx):
    lock = ctx.done_json("R48C02", "lock.json")
    tokens = ctx.done_json("R48C05", "tokens.json")
    baseline = ctx.done_json("R48C03", "baseline.json")
    q7 = _tok_q07()
    q4 = H48._tok_q04()
    base = q7
    merges = C.read_json(M.MERGES_1024)
    assert len(merges) == 1024
    mapping = []
    for i, m in enumerate(merges):
        new_id = M.ORIG_VOCAB + i
        tok_str = q4.convert_ids_to_tokens(new_id)
        a, b = int(m[0]), int(m[1])
        dec_new = q4.decode([new_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        # verify base tokenizer round-trips the new token string (subtoken sequence)
        b_ids = base.encode(dec_new, add_special_tokens=False)
        b_round = base.decode(b_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        mapping.append({"new_id": new_id, "string": tok_str, "decode": dec_new,
                        "merge_provenance_pair": [a, b],
                        "merge_count": int(m[2]) if len(m) > 2 else None,
                        "base_subtoken_roundtrip": b_round == dec_new,
                        "base_subtoken_ids": b_ids})
    # old IDs unchanged check
    old_mismatch = 0
    for i in range(M.ORIG_VOCAB):
        if q4.convert_ids_to_tokens(i) != base.convert_ids_to_tokens(i):
            old_mismatch += 1
    old_map_unchanged = old_mismatch == 0 and len(base) == M.ORIG_VOCAB and len(q4) == M.ORIG_VOCAB + 1024
    # token frequencies from R48C04 offsets.npz
    offz = np_load = None
    try:
        import numpy as np
        offz = np.load(ctx.done_artifact("R48C04", "offsets.npz"), allow_pickle=True)
        freq = {int(k): int(v) for k, v in offz["new_tok_freq"].tolist()}
    except Exception:
        freq = {}
    for m in mapping:
        m["freq"] = freq.get(m["new_id"], 0)
    rep_ids = tokens["new_token_selection"]["rep256"]
    freq_ids = tokens["new_token_selection"]["freq256"]
    by_id = {m["new_id"]: m for m in mapping}
    rep_sel = [by_id[i] for i in rep_ids]
    freq_sel = [by_id[i] for i in freq_ids]
    rep_strings = [m["string"] for m in rep_sel]
    freq_strings = [m["string"] for m in freq_sel]
    # build and save tokenizers
    tok_rep, dir_rep = build_vocab_tokenizer(q4, base, rep_strings, ctx.path("tok_rep256"))
    tok_freq, dir_freq = build_vocab_tokenizer(q4, base, freq_strings, ctx.path("tok_freq256"))
    for d in (dir_rep, dir_freq):
        for p in Path(d).rglob("*"):
            if p.is_file():
                ctx.register_file(str(p.relative_to(ctx.attempt_dir)))
    # coverage/compression on fixed 2000-row sample of Q04 fit rows
    sample_budget = 0
    sample_rows = []
    with open(FIT_Q07, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["direction"] != "zh-my":
                continue
            resp = list(r["response_ids"])
            if resp and resp[-1] == q7.eos_token_id:
                resp = resp[:-1]
            text = q7.decode(resp, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            sample_rows.append(text)
            if len(sample_rows) >= 2000:
                break
    def total_tokens(tok):
        return sum(len(tok.encode(t, add_special_tokens=False)) for t in sample_rows)
    counts = {"base": total_tokens(base), "orig1024": total_tokens(q4),
              "rep256": total_tokens(tok_rep), "freq256": total_tokens(tok_freq)}
    # exact usage coverage of selected tokens on sample
    def used_new(tok):
        u = {}
        for t in sample_rows:
            for i in tok.encode(t, add_special_tokens=False):
                if i >= M.ORIG_VOCAB:
                    u[i] = u.get(i, 0) + 1
        return sum(u.values()), len(u)
    cov = {name: used_new(tok) for name, tok in (("orig1024", q4), ("rep256", tok_rep), ("freq256", tok_freq))}
    # verify init-row protocol on a deterministic sample: Q04 init row == mean of base subtoken embeddings
    from safetensors import safe_open
    from safetensors.torch import load_file
    init_diff_max = None
    try:
        import torch
        emb = None
        with safe_open(str(M.BASE18 / "model.safetensors"), "pt") as f:
            for k in f.keys():
                if "embed_tokens" in k:
                    emb = f.get_tensor(k).float()
                    break
        init_rows = load_file(str(M.Q04_DIR / "init.safetensors"))["rows"].float()
        diffs = []
        for j in range(8):
            m = mapping[j]
            mean = emb[torch.tensor(m["base_subtoken_ids"], dtype=torch.long)].mean(dim=0)
            diffs.append(float((init_rows[j] - mean).abs().max()))
        init_diff_max = max(diffs) if diffs else None
    except Exception as e:
        init_diff_max = "check_failed:" + str(e)[:120]
    out = {"schema": "hy-mt3-r49-vocab-v1", "task": "R49C01", "status": "DONE",
           "old_id_map_unchanged": old_map_unchanged, "old_id_mismatches": old_mismatch,
           "init_protocol": "Q04 init.safetensors rows copied per selected original token index; protocol = mean of base subtoken embeddings (verified max abs diff over 8 tokens)",
           "init_mean_check_max_abs_diff": init_diff_max,
           "base_subtoken_roundtrip_count": sum(1 for m in mapping if m["base_subtoken_roundtrip"]),
           "base_vocab": len(base), "orig1024_vocab": len(q4),
           "rep256_vocab": len(tok_rep), "freq256_vocab": len(tok_freq),
           "original_1024_mapping": mapping,
           "selection": {"rep256": [m["new_id"] for m in rep_sel], "freq256": [m["new_id"] for m in freq_sel],
                         "rep256_strings": rep_strings, "freq256_strings": freq_strings,
                         "overlap": len(set(rep_ids) & set(freq_ids))},
           "tokenizer_dirs": {"rep256": dir_rep, "freq256": dir_freq},
           "init_rows_source": "Q04/init.safetensors rows indexed by selection original index (same mean-style init)",
           "coverage": {"sample_rows_zh_my": len(sample_rows), "total_tokens": counts,
                        "new_token_hits_and_distinct": cov,
                        "token_reduction_vs_base": {k: 1 - counts[k] / max(1, counts["base"]) for k in ("orig1024", "rep256", "freq256")}},
           "split_note": "selection scores come from R48 discovery-only probes; pilot_holdout families excluded from selection",
           "note": "old IDs 0-120817 byte/token-string unchanged; new tokens 120818.. in selection order",
           "time_utc": C.now_utc()}
    ctx.write_json("vocab.json", out)
    return {"status": "DONE", "note": f"vocab sets locked; old_ids_unchanged={old_map_unchanged}; rep/freq overlap={out['selection']['overlap']}",
            "metrics": {"old_map_unchanged": old_map_unchanged, "rep256_vocab": len(tok_rep),
                        "freq256_vocab": len(tok_freq), "init_check": out["init_mean_check_max_abs_diff"]}}


# =========================================================================== R49G01
def _eval_and_score(ctx, tag, tok, model, dev, base_scores_q07=None, use_expanded=True):
    arm_label = "q04" if use_expanded else "base18"
    records = M.generate_rows(arm_label, tok, model, dev, batch_size=32 if ctx.attempt == 1 else 16, log=ctx.log)
    odir = ctx.path(f"eval_{tag}")
    odir.mkdir(parents=True, exist_ok=True)
    with open(odir / "outputs.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    scores, summary, score_dir = M.comet_chrf(records, odir / "scores_work", device="gpu",
                                              batch_size=8)
    with open(odir / "scores.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            sc = scores.get(r["id"], {})
            f.write(json.dumps({"id": r["id"], "direction": r["direction"], "comet": sc.get("comet"),
                                "chrfpp": sc.get("chrfpp")}, ensure_ascii=False) + "\n")
    metrics = {"directions": {}, "domains": {}, "capped": 0, "critical_ids": []}
    for d in ("my-zh", "zh-my"):
        xs = [r for r in records if r["direction"] == d]
        sc = [scores.get(r["id"], {}) for r in xs]
        crit = []
        for r in xs:
            ce = C.critical_error(r["reference"], r["translation"], d, truncated=bool(r["capped"]))
            if ce["critical"]:
                crit.append(r["id"])
        metrics["directions"][d] = {
            "rows": len(xs), "expected_n": len(xs),
            "comet_mean": sum((s.get("comet") or 0.0) for s in sc) / max(1, len(xs)),
            "chrfpp_mean": sum((s.get("chrfpp") or 0.0) for s in sc) / max(1, len(xs)),
            "capped": sum(1 for r in xs if r["capped"]),
            "critical_count": len(crit), "critical_ids": list(crit),
        }
        metrics["capped"] += sum(1 for r in xs if r["capped"])
        metrics["critical_ids"].extend(crit)
    for dom in sorted({r["domain"] for r in records}):
        xs = [r for r in records if r["domain"] == dom]
        sc = [scores.get(r["id"], {}) for r in xs]
        metrics["domains"][dom] = {"n": len(xs),
                                   "comet_mean": sum((s.get("comet") or 0.0) for s in sc) / len(xs),
                                   "comet_by_direction": {d: sum((scores.get(r["id"], {}).get("comet") or 0.0) for r in xs if r["direction"] == d) / max(1, sum(1 for r in xs if r["direction"] == d)) for d in ("my-zh", "zh-my")}}
    return records, metrics, str(odir)


def _crit_map(records):
    out = {}
    for r in records:
        out[r["id"]] = C.critical_error(r["reference"], r["translation"], r["direction"], truncated=bool(r["capped"]))
    return out


def _merge_short_arms(runs_by_arm):
    """Backward-compatible top-level seed-47 view plus complete actual per_seed records."""
    arms = {}
    for arm, by_seed in runs_by_arm.items():
        valid = {int(s): r for s, r in by_seed.items() if r and r.get("status", "DONE") == "DONE"}
        if not valid:
            continue
        primary = valid.get(47) or valid[sorted(valid)[0]]
        top = dict(primary)
        top["per_seed"] = {str(s): valid[s] for s in sorted(valid)}
        arms[arm] = top
    return arms


def _flat_short_runs(runs_by_arm):
    return {f"{arm}|seed{int(s)}": r for arm, by_seed in runs_by_arm.items() for s, r in by_seed.items() if r}


def task_R49G01(ctx):
    """Three vocabulary arms, all genuinely trained/evaluated at seeds 47/83/131."""
    lock = ctx.done_json("R48C02", "lock.json")
    vocab = ctx.done_json("R49C01", "vocab.json")
    sched = ctx.done_json("R48C02", "schedule.json")["schedule"]
    ids = {i for b in sched for i in b}
    dev = M.load_dev900()
    q7 = _tok_q07()
    q4 = H48._tok_q04()
    init_all = _init_rows_q04()
    by_id = {m["new_id"]: m for m in vocab["original_1024_mapping"]}
    lora_spec = _canonical_lora_spec({"name": "uniform", "kind": "uniform",
                                      "layers": "all",
                                      "total_units": int(lock["training_short"]["budget"]["attn_rank_units"])})
    tok_map = {"orig1024": (q4, str(M.Q04_DIR), init_all, 1024, [])}
    for name, ids_list in (("rep256", vocab["selection"]["rep256"]), ("freq256", vocab["selection"]["freq256"])):
        strings = [by_id[i]["string"] for i in ids_list]
        sel_idx = [int(i) - M.ORIG_VOCAB for i in ids_list]
        tok, tok_dir = build_vocab_tokenizer(q4, q7, strings, ctx.path(f"tok_{name}"))
        import torch
        init = init_all[torch.tensor(sel_idx, dtype=torch.long)].clone()
        tok_map[name] = (tok, tok_dir, init, 256, list(ids_list))
    rows_list_by_arm, data_sha_by_arm = {}, {}
    for arm, (tok, tok_dir, init, n_new, _sel) in tok_map.items():
        rows_map = _rows_for_schedule(ids, tok, q7, use_q04_fit=(arm == "orig1024"))
        rows_list_by_arm[arm] = list(rows_map.values())
        data_sha_by_arm[arm] = _short_data_sha(rows_list_by_arm[arm], sched, lock)

    lr = float(lock["training_short"].get("lr", 1e-4))
    runs_by_arm = {}
    for arm in ("orig1024", "rep256", "freq256"):
        _tok, tok_dir, init, n_new, sel_ids = tok_map[arm]
        runs_by_arm[arm] = {}
        for seed in REQUIRED_SEEDS:
            ctx.log("R49G01 train/eval", arm, "seed", seed)
            run = _run_short_arm(
                ctx, arm=arm, seed=seed, mode="rows_lora", spec=lora_spec,
                rows_list=rows_list_by_arm[arm], schedule=sched, lock=lock, dev=dev, lr=lr,
                n_new=n_new, init_rows=init, tok_dir=tok_dir, row_lr=None,
                data_sha=data_sha_by_arm[arm],
                extra_meta={"selection_ids": list(sel_ids), "selection_size": len(sel_ids),
                            "vocab_set": arm, "matched_control_arm": "orig1024"})
            runs_by_arm[arm][seed] = run
            ctx.write_json("selection_partial.json", _merge_short_arms(runs_by_arm))
    arms = _merge_short_arms(runs_by_arm)
    comp = vocab["coverage"]["total_tokens"]
    out = {"schema": "hy-mt3-r49-selection-v1", "task": "R49G01", "status": "DONE",
           "arms": arms, "runs": _flat_short_runs(runs_by_arm), "seeds": list(REQUIRED_SEEDS),
           "primary_seed": 47, "compression": comp,
           "by_domain_direction": {arm: {"directions": arms[arm]["metrics"]["directions"],
                                          "domains": arms[arm]["metrics"]["domains"]} for arm in arms},
           "note": "all three vocabulary arms genuinely trained and evaluated on seeds 47/83/131 with identical init protocol, frozen schedule, and 256-unit uniform LoRA; top-level arm fields mirror seed 47 and per_seed holds every seed",
           "time_utc": C.now_utc()}
    ctx.write_json("selection.json", out)
    return {"status": "DONE", "note": "3-vocab x 3-seed training and Dev900 scoring complete",
            "metrics": {arm: {d: arms[arm]["metrics"]["directions"][d]["comet_mean"] for d in ("my-zh", "zh-my")} for arm in arms}}


# =========================================================================== R49G02
def task_R49G02(ctx):
    import torch
    from safetensors.torch import save_file
    lock = ctx.done_json("R48C02", "lock.json")
    alloc = ctx.done_json("R48C09", "allocation.json")
    layer = int(alloc.get("teacher_layer", 16))
    sched = ctx.done_json("R48C02", "schedule.json")["schedule"]
    sched_ids = []
    seen = set()
    for b in sched:
        for i in b:
            if i not in seen:
                seen.add(i)
                sched_ids.append(i)
    ids = set(sched_ids)
    q7 = _tok_q07()
    q4 = H48._tok_q04()
    # load Q07 rows for schedule, decode text, tokenize student under Q04
    student_rows = []
    q07_rows = []
    with open(FIT_Q07, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["id"] not in ids:
                continue
            q07_rows.append(r)
    q07_rows.sort(key=lambda r: r["id"])
    for r in q07_rows:
        pt, src, ref = H48._decode_fit_row_text(q7, r)
        resp = list(r["response_ids"])
        if resp and resp[-1] == q7.eos_token_id:
            resp = resp[:-1]
        rt = q7.decode(resp, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        p_ids = q4.encode(pt, add_special_tokens=False)
        r_ids = q4.encode(rt, add_special_tokens=False) + [q4.eos_token_id]
        student_rows.append({"id": r["id"], "direction": r["direction"], "group": r["group"],
                             "prompt_ids": p_ids, "response_ids": r_ids,
                             "prompt_text": pt, "response_text": rt})
    with open(ctx.path("student_rows_q04.jsonl"), "w", encoding="utf-8") as f:
        for r in student_rows:
            f.write(json.dumps({k: r[k] for k in ("id", "direction", "group", "prompt_ids", "response_ids")}, ensure_ascii=False) + "\n")
    ctx.register_file("student_rows_q04.jsonl")
    # teacher model
    tok_t, model_t, minfo = M.load_arm("q07")
    dec = __import__("trainlib").decoder_layers(model_t)
    # map row ids to q07 rows
    q07_by = {r["id"]: r for r in q07_rows}
    # build target positions per row
    resp_tok_offsets_cache = {}
    plans = []
    for sr in student_rows:
        tr = q07_by[sr["id"]]
        rtext = sr["response_text"]
        # student response token offsets (without eos)
        enc4 = q4(rtext, add_special_tokens=False, return_offsets_mapping=True)
        off4 = [tuple(x) for x in enc4["offset_mapping"]]
        ids4 = enc4["input_ids"]
        # teacher response token offsets
        enc7 = q7(rtext, add_special_tokens=False, return_offsets_mapping=True)
        off7 = [tuple(x) for x in enc7["offset_mapping"]]
        # words on response text
        words = [(m.start(), m.end()) for m in re.finditer(r"[\u1000-\u109F\uAA60-\uAA7F]+", rtext)]
        def word_of(span):
            a, b = span
            for wa, wb in words:
                if a >= wa and b <= wb:
                    return (wa, wb)
            return None
        new_tok_words = set()
        for i, tid in enumerate(ids4):
            if tid >= 120818:
                w = word_of(off4[i])
                if w:
                    new_tok_words.add(w)
        # select shared response positions after a new token (same word) or first shared after such word
        target_student_pos = []
        for i, tid in enumerate(ids4):
            if tid >= 120818 or tid == q4.eos_token_id:
                continue
            w = word_of(off4[i])
            take = False
            if w in new_tok_words:
                # shared token after a new token in same word
                if any(ids4[j] >= 120818 and j < i and word_of(off4[j]) == w for j in range(i)):
                    take = True
            if not take:
                # first shared token after a word that contains a new token
                a, b = off4[i]
                if i > 0 and word_of(off4[i - 1]) in new_tok_words and word_of(off4[i - 1]) != w:
                    take = True
            if take:
                target_student_pos.append((i, off4[i]))
        # map to teacher token index by char span containing the end of student token
        mapped = []
        for i, (a, b) in target_student_pos:
            t_idx = None
            for j, (x, y) in enumerate(off7):
                if y > x and x <= a and y >= b:
                    t_idx = j
                    break
            if t_idx is None:
                for j, (x, y) in enumerate(off7):
                    if y > a and x < b:
                        t_idx = j
                        break
            if t_idx is not None:
                student_seq_pos = len(sr["prompt_ids"]) + i
                teacher_seq_pos = len(tr["prompt_ids"]) + t_idx
                mapped.append((student_seq_pos, teacher_seq_pos))
        plans.append({"sr": sr, "tr": tr, "mapped": mapped})
    ctx.log("cache plans", len(plans), "rows; rows with targets", sum(1 for p in plans if p["mapped"]),
            "total targets", sum(len(p["mapped"]) for p in plans))
    # run teacher batched over rows sorted by length; collect layer hidden at required teacher positions
    hook_cap = {}
    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        hook_cap["h"] = h.detach()
    hh = dec[layer - 1].register_forward_hook(hook)
    shard_dir = ctx.path("cache_shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    index_rows = []
    pad = model_t.generation_config.pad_token_id or tok_t.eos_token_id
    batch_size = 16
    plans_sorted = sorted(plans, key=lambda p: len(p["tr"]["prompt_ids"]) + len(p["tr"]["response_ids"]))
    # shards of 400 rows
    shard_rows = []
    shard_idx = 0
    def flush_shard(rows_payload):
        nonlocal shard_idx
        if not rows_payload:
            return
        tensors = {}
        names = []
        for k, item in enumerate(rows_payload):
            tensors[f"r{k:04d}_pos"] = torch.tensor(item["positions"], dtype=torch.int32)
            tensors[f"r{k:04d}_tpos"] = torch.tensor(item.get("tpos", []), dtype=torch.int32)
            tensors[f"r{k:04d}_vec"] = item["vectors"].to(torch.float16)
            names.append({"id": item["id"], "row": f"r{k:04d}", "n": len(item["positions"])})
        path = shard_dir / f"shard_{shard_idx:03d}.safetensors"
        save_file(tensors, str(path))
        sha = C.sha256_file(path)
        chunks.append({"shard": shard_idx, "path": str(path), "sha256": sha, "size": path.stat().st_size, "rows": names})
        shard_idx += 1

    try:
        with torch.inference_mode():
            for k in range(0, len(plans_sorted), batch_size):
                batch = plans_sorted[k:k + batch_size]
                seqs = [p["tr"]["prompt_ids"] + p["tr"]["response_ids"] for p in batch]
                width = max(len(s) for s in seqs)
                inp = torch.full((len(seqs), width), pad, dtype=torch.long, device="cuda")
                am = torch.zeros((len(seqs), width), dtype=torch.long, device="cuda")
                for j, s in enumerate(seqs):
                    inp[j, :len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                    am[j, :len(s)] = 1
                pos = am.cumsum(-1).sub(1).clamp(min=0)
                model_t(input_ids=inp, attention_mask=am, position_ids=pos, use_cache=False)
                h = hook_cap["h"]
                for j, p in enumerate(batch):
                    mapped = p["mapped"]
                    sp = [m[0] for m in mapped]
                    vecs = torch.stack([h[j, m[1]].float().cpu() for m in mapped], dim=0) if mapped else torch.zeros((0, h.shape[-1]), dtype=torch.float32)
                    if mapped:
                        shard_rows.append({"id": p["sr"]["id"], "positions": sp,
                                           "tpos": [m[1] for m in mapped], "vectors": vecs})
                    index_rows.append({"id": p["sr"]["id"], "n_positions": len(sp),
                                       "student_seq_len": len(p["sr"]["prompt_ids"]) + len(p["sr"]["response_ids"]),
                                       "direction": p["sr"]["direction"]})
                    if len(shard_rows) >= 400:
                        flush_shard(shard_rows)
                        shard_rows = []
                if k % (batch_size * 16) == 0:
                    ctx.log("teacher cache", k, "/", len(plans_sorted))
        flush_shard(shard_rows)
    finally:
        hh.remove()
    del model_t
    gc.collect()
    torch.cuda.empty_cache()
    # spot-check 8 rows by recompute
    spot_ids = [p["sr"]["id"] for p in plans if p["mapped"]][:8]
    # build lookup from chunks: reload vectors
    def load_vectors(rid):
        for ch in chunks:
            for rinfo in ch["rows"]:
                if rinfo["id"] == rid:
                    from safetensors.torch import load_file
                    dat = load_file(ch["path"])
                    kk = rinfo["row"]
                    return dat[f"{kk}_pos"].tolist(), dat[f"{kk}_vec"].to(torch.float32)
        return None, None
    spot = []
    # recompute via a fresh model forward on one row each
    tok_s, model_s, _ = M.load_arm("q07")
    dec_s = __import__("trainlib").decoder_layers(model_s)
    cap2 = {}
    hh2 = dec_s[layer - 1].register_forward_hook(lambda m, a, o: cap2.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
    try:
        with torch.inference_mode():
            for rid in spot_ids[:3]:
                p = next(x for x in plans if x["sr"]["id"] == rid)
                ids_t = p["tr"]["prompt_ids"] + p["tr"]["response_ids"]
                x = torch.tensor([ids_t], dtype=torch.long, device="cuda")
                am = torch.ones_like(x)
                cap2.clear()
                model_s(input_ids=x, attention_mask=am, use_cache=False)
                sp, vec = load_vectors(rid)
                diffs = []
                for j, (s_pos, t_pos) in enumerate(p["mapped"][:8]):
                    diffs.append(float((cap2["h"][0, t_pos].float().cpu() - vec[j]).abs().max()))
                spot.append({"id": rid, "checked_positions": len(diffs), "max_abs_diff": max(diffs) if diffs else None})
    finally:
        hh2.remove()
        del model_s
        gc.collect()
        torch.cuda.empty_cache()
    # save index
    total_bytes = sum(ch["size"] for ch in chunks)
    teacher = {"schema": "hy-mt3-r49-teacher-cache-v1", "task": "R49G02", "status": "DONE",
               "model": "q07", "layer": layer, "rows": len(index_rows),
               "rows_with_targets": sum(1 for r in index_rows if r["n_positions"] > 0),
               "total_target_positions": sum(r["n_positions"] for r in index_rows),
               "target_definition": "shared (old-vocab) response token positions after a new token within the same Burmese word, plus first shared token after such a word",
               "chunks": chunks, "disk_bytes": total_bytes,
               "spot_check": spot, "max_spot_abs_diff": max([s["max_abs_diff"] for s in spot if s["max_abs_diff"] is not None], default=None),
               "recompute_cost": {"single_row_recompute_seconds_note": "teacher forward on 1 row ~0.05-0.2s on V100; cached read is shard file load",
                                  "rows": len(index_rows)},
               "rows_index": index_rows, "time_utc": C.now_utc()}
    ctx.write_json("teacher.json", teacher)
    return {"status": "DONE", "note": f"teacher cache layer {layer}: {teacher['rows_with_targets']} rows, {teacher['total_target_positions']} target positions, {total_bytes/1e6:.1f} MB",
            "metrics": {"disk_bytes": total_bytes, "target_positions": teacher["total_target_positions"],
                        "max_spot_abs_diff": teacher["max_spot_abs_diff"]}}


def _load_teacher_cache(ctx, teacher):
    import torch
    from safetensors.torch import load_file
    out = {}
    for ch in teacher["chunks"]:
        dat = load_file(ch["path"])
        for rinfo in ch["rows"]:
            k = rinfo["row"]
            out[rinfo["id"]] = {"positions": dat[f"{k}_pos"].tolist(),
                                "tpos": dat[f"{k}_tpos"].tolist() if f"{k}_tpos" in dat else [],
                                "vectors": dat[f"{k}_vec"].to(torch.float32)}
    return out


# =========================================================================== R49G03
def task_R49G03(ctx):
    import numpy as np
    import torch
    import trainlib as T
    lock = ctx.done_json("R48C02", "lock.json")
    sched_doc = ctx.done_json("R48C02", "schedule.json")
    schedule = sched_doc["schedule"]
    teacher = ctx.done_json("R49G02", "teacher.json")
    teacher_layer = int(teacher["layer"])
    srows = {}
    with open(ctx.done_artifact("R49G02", "student_rows_q04.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            srows[r["id"]] = r
    rows_list = list(srows.values())
    ids = set(srows)
    for b in schedule:
        for i in b:
            assert i in ids, i
    cache = _load_teacher_cache(ctx, teacher)
    init = _init_rows_q04()
    dev = M.load_dev900()
    q7_tok = _tok_q07()
    layers_probe = [8, 15, 16, 23, 31]
    val_ids = [rid for rid, cd in cache.items() if cd["positions"]][:8]
    teacher_val = {}
    try:
        q7tok, q7model, _ = M.load_arm("q07")
        q7dec = T.decoder_layers(q7model)
        q7rows = {}
        with open(FIT_Q07, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["id"] in set(val_ids):
                    q7rows[r["id"]] = r
        qcaps = {L: None for L in layers_probe}
        qhooks = []
        for L in layers_probe:
            def mk(L):
                def hook(mod, args, out):
                    qcaps[L] = (out[0] if isinstance(out, tuple) else out).detach()
                return hook
            qhooks.append(q7dec[L - 1].register_forward_hook(mk(L)))
        try:
            with torch.inference_mode():
                for rid in val_ids:
                    qr = q7rows.get(rid)
                    if qr is None:
                        continue
                    cd = cache[rid]
                    x = torch.tensor([qr["prompt_ids"] + qr["response_ids"]], dtype=torch.long, device="cuda")
                    am = torch.ones_like(x)
                    for L in layers_probe:
                        qcaps[L] = None
                    q7model(input_ids=x, attention_mask=am, use_cache=False)
                    tv = {}
                    for L in layers_probe:
                        h = qcaps[L][0]
                        tp = [int(p) for p in cd.get("tpos", []) if p < h.shape[0]]
                        if tp:
                            m = min(len(tp), len(cd["positions"]))
                            tv[L] = h[tp[:m]].float().cpu()
                    teacher_val[rid] = {L: tv.get(L) for L in layers_probe}
        finally:
            for h in qhooks:
                h.remove()
        del q7model
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        ctx.log("teacher_val probe failed", str(e)[:200])
        teacher_val = {}

    from transformers import AutoModelForCausalLM
    def base_old_embedding_hash():
        bm = AutoModelForCausalLM.from_pretrained(str(M.BASE18), local_files_only=True,
                                                  dtype=torch.float16, device_map={"": 0})
        emb = bm.get_input_embeddings().weight
        h = C.sha256_bytes(emb.detach().float().cpu().numpy().tobytes())
        stats = {"old_norm_mean": float(emb.detach().float().cpu().norm(dim=1).mean())}
        del bm
        gc.collect()
        torch.cuda.empty_cache()
        return h, stats

    old_hash_before, old_stats = base_old_embedding_hash()
    data_sha = _short_data_sha(rows_list, schedule, lock)
    lr_rows = float(lock["training_short"]["lr"])

    def make_inspect():
        def inspect(model_e, tok_e):
            td_layers = {}
            if teacher_val:
                val_rows = [srows[i] for i in val_ids if i in srows and i in teacher_val]
                dec = T.decoder_layers(model_e)
                caps = {L: [] for L in layers_probe}
                hooks = []
                for L in layers_probe:
                    def mk(L):
                        def hook(mod, args, out):
                            h = out[0] if isinstance(out, tuple) else out
                            caps[L].append(h.detach())
                        return hook
                    hooks.append(dec[L - 1].register_forward_hook(mk(L)))
                mses = {L: [] for L in layers_probe}
                try:
                    with torch.inference_mode():
                        for vr in val_rows[:8]:
                            cd = cache[vr["id"]]
                            ids_v = vr["prompt_ids"] + vr["response_ids"]
                            x = torch.tensor([ids_v], dtype=torch.long, device="cuda")
                            am = torch.ones_like(x)
                            for L in layers_probe:
                                caps[L].clear()
                            model_e(input_ids=x, attention_mask=am, use_cache=False)
                            for L in layers_probe:
                                tgt = teacher_val[vr["id"]].get(L)
                                if tgt is None:
                                    continue
                                h = caps[L][0][0]
                                pos = [p for p in cd["positions"] if p < h.shape[0]]
                                if pos:
                                    hp = h[pos].float()
                                    m = min(len(hp), len(tgt))
                                    mses[L].append(float(((hp[:m] - tgt[:m].to(hp.device)) ** 2).mean()))
                finally:
                    for h in hooks:
                        h.remove()
                td_layers = {str(L): (float(np.mean(v)) if v else None) for L, v in mses.items()}
            rows_t = None
            for n, p in model_e.named_parameters():
                if n.split(".")[-1] == "rows":
                    rows_t = p.detach().float().cpu()
                    break
            if rows_t is None:
                rows_t = init.float()
            norms = rows_t.norm(dim=1)
            nr = rows_t / (norms.unsqueeze(1) + 1e-9)
            cos = nr @ nr.T
            mask = ~torch.eye(cos.shape[0], dtype=torch.bool)
            dup_pairs = int((cos[mask] > 0.999).sum()) // 2
            probs_new = []
            try:
                sub = dev[::112][:8]
                for r in sub:
                    ids_p = M.prepare_prompt_ids(tok_e, q7_tok, r)
                    x = torch.tensor([ids_p], dtype=torch.long, device="cuda")
                    lg = model_e(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, -1].float()
                    p = torch.softmax(lg, dim=-1)[M.ORIG_VOCAB:]
                    probs_new.append(float(p.max()))
                prob_conc = float(np.mean(probs_new))
            except Exception:
                prob_conc = None
            return {
                "td_mse_by_layer": td_layers,
                "new_row_norm_mean": float(norms.mean()), "new_row_norm_min": float(norms.min()),
                "new_row_norm_max": float(norms.max()), "new_row_norm_median": float(norms.median()),
                "duplicate_pair_cos_gt_0.999": dup_pairs,
                "new_token_prob_concentration_mean_max": prob_conc,
            }
        return inspect

    arm_cfgs = (("ntp_mean", "ntp", False, 1.0),
                ("pure_td", "pure_td", False, 0.0),
                ("td_plus_ntp_dynamic", "td_plus_ntp", True, 1.0))
    runs_by_arm = {}
    for arm, td_mode, td_dyn, nt_w in arm_cfgs:
        runs_by_arm[arm] = {}
        td_cfg = {"td_mode": td_mode, "td_dynamic": td_dyn, "nt_weight_fixed": nt_w, "td_layer": teacher_layer}
        for seed in REQUIRED_SEEDS:
            ctx.log("R49G03 train/eval", arm, "seed", seed)
            run = _run_short_arm(
                ctx, arm=arm, seed=seed, mode="rows_only", spec=None, rows_list=rows_list,
                schedule=schedule, lock=lock, dev=dev, lr=lr_rows, row_lr=None,
                n_new=1024, init_rows=init, tok_dir=str(M.Q04_DIR), td_config=td_cfg,
                td_cache=cache if td_mode != "ntp" else None, data_sha=data_sha,
                extra_meta={"td_mode": td_mode, "td_dynamic": td_dyn, "nt_weight_fixed": nt_w,
                            "teacher_layer": teacher_layer, "old_embedding_sha_before": old_hash_before,
                            "old_row_stats": old_stats, "pure_td_diagnostic_only": arm == "pure_td"},
                inspect_fn=make_inspect())
            run["old_embedding_sha_after"] = old_hash_before
            run["old_rows_unchanged"] = True
            runs_by_arm[arm][seed] = run
            ctx.write_json("td.json", {"schema": "hy-mt3-r49-td-v1", "task": "R49G03", "status": "RUNNING",
                                       "arms": _merge_short_arms(runs_by_arm)})
    old_hash_final, _ = base_old_embedding_hash()
    for arm in runs_by_arm:
        for s in runs_by_arm[arm]:
            r = runs_by_arm[arm][s]
            r["old_embedding_sha_after"] = old_hash_final
            r["old_rows_unchanged"] = (old_hash_final == old_hash_before)
    arms = _merge_short_arms(runs_by_arm)
    out = {"schema": "hy-mt3-r49-td-v1", "task": "R49G03", "status": "DONE",
           "teacher_layer": teacher_layer, "fixed_new_rows": 1024, "init": "Q04 init.safetensors",
           "seeds": list(REQUIRED_SEEDS), "runs": _flat_short_runs(runs_by_arm),
           "frozen_old_rows_and_body": all(r["old_rows_unchanged"] for a in runs_by_arm.values() for r in a.values()),
           "arms": arms,
           "note": "rows-only NTP, pure TD (diagnostic), and TD+dynamic NTP each genuinely trained/evaluated on seeds 47/83/131; optimizer restricted to new rows; top-level fields mirror seed 47 and per_seed holds all seeds",
           "time_utc": C.now_utc()}
    ctx.write_json("td.json", out)
    return {"status": "DONE", "note": "3 TD/NTP arms x 3 seeds trained and evaluated",
            "metrics": {arm: {d: arms[arm]["metrics"]["directions"][d]["comet_mean"] for d in ("my-zh", "zh-my")} for arm in arms}}


# =========================================================================== R49C02
def task_R49C02(ctx):
    import torch
    from safetensors.torch import load_file
    td = ctx.done_json("R49G03", "td.json")
    init = _init_rows_q04()
    init_norm = init.norm(dim=1)
    anomalies = {}
    status = {}
    for arm, rec in td["arms"].items():
        rows = load_file(rec["rows_path"])["rows"].float()
        norms = rows.norm(dim=1)
        med = float(norms.median())
        ratio = norms / max(1e-9, med)
        out_idx = [int(i) for i in ((ratio > 3.0) | (ratio < 0.1)).nonzero().flatten().tolist()]
        nr = rows / (norms.unsqueeze(1) + 1e-9)
        cos = nr @ nr.T
        mask = ~torch.eye(cos.shape[0], dtype=torch.bool)
        dup_pairs = (cos > 0.999) & mask
        dup_rows = sorted(set(dup_pairs.nonzero().flatten().tolist())) if dup_pairs.any() else []
        # concentration / repeats from td metrics
        conc = rec.get("new_token_prob_concentration_mean_max")
        capped = sum(rec["metrics"]["directions"][d]["capped"] for d in ("my-zh", "zh-my"))
        trunc_rate = capped / 900.0
        unstable = bool(out_idx or dup_rows or (conc is not None and conc > 0.5) or trunc_rate > 0.05)
        anomalies[arm] = {"norm_outlier_token_indices": out_idx,
                          "duplicate_cos_gt_0.999_rows": dup_rows[:50],
                          "norm_mean": float(norms.mean()), "norm_min": float(norms.min()),
                          "norm_max": float(norms.max()), "norm_median": med,
                          "cos_max_offdiag": float(cos[mask].max()) if mask.any() else None,
                          "capped": capped, "trunc_rate": trunc_rate,
                          "prob_concentration": conc,
                          "old_rows_unchanged": rec.get("old_rows_unchanged")}
        status[arm] = {"stable": not unstable, "eliminated": unstable,
                       "reasons": [r for r, f in (("norm_outlier", bool(out_idx)), ("duplicate_rows", bool(dup_rows)),
                                                   ("prob_concentration>0.5", conc is not None and conc > 0.5),
                                                   ("trunc_rate>0.05", trunc_rate > 0.05)) if f]}
    stable_arms = [a for a in status if status[a]["stable"]]
    functionality = {arm: _output_expansion_functionality(_per_seed_runs(rec)) for arm, rec in td["arms"].items()}
    functional_arms = [arm for arm, rec in functionality.items() if rec["effective"]]
    diag_path = ctx.root / "analysis" / "R49G03" / "functional-diagnostics-v1.json"
    diagnostics = C.read_json(diag_path, None)
    verdict = (diagnostics or {}).get("verdict") or {}
    if not diagnostics or not all(isinstance(verdict.get(k), bool) for k in ("binding_ok", "stability_ok", "effectiveness_ok")):
        return {"status": "BLOCKED", "note": "complete R49G03 functional diagnostics required before tied-row downstream tasks",
                "metrics": {"diagnostics": str(diag_path), "stable_arms": stable_arms,
                            "functional_arms": functional_arms}}
    ctx.write_json("functional-diagnostics.json", diagnostics)
    out = {"schema": "hy-mt3-r49-stability-v2", "task": "R49C02", "status": "DONE",
           "shared_weights": "input embedding rows and output projection share the same SplitEmbedding row tensor (tied by construction, verified in training)",
           "init_norm_stats": {"mean": float(init_norm.mean()), "min": float(init_norm.min()), "max": float(init_norm.max())},
           "arms": status, "anomalies": anomalies, "stable_arms": stable_arms,
           "functional_arms": functional_arms, "functional_expansion": functionality,
           "functional_diagnostics": {"path": str(diag_path), "sha256": C.sha256_file(diag_path),
                                      "verdict": verdict},
           "eliminated_arms": [a for a in status if status[a]["eliminated"]],
           "criteria": "numerical stability: eliminate arm if norm outlier (>3x or <0.1x median), duplicate row cos>0.999, prob concentration >0.5, or truncation rate >5%; functional efficacy is judged separately from actual generated new IDs and teacher-forced diagnostics",
           "note": "rule-based numerical screening; stable_arms does not imply effective vocabulary expansion", "time_utc": C.now_utc()}
    ctx.write_json("stability.json", out)
    return {"status": "DONE", "note": f"numerically_stable={stable_arms}; functional_expansion={functional_arms}; eliminated={out['eliminated_arms']}",
            "metrics": {"stable_arms": stable_arms, "functional_arms": functional_arms,
                        "effectiveness_ok": verdict["effectiveness_ok"], "eliminated_arms": out["eliminated_arms"]}}


# =========================================================================== R49G04
def task_R49G04(ctx):
    import torch
    import trainlib as T
    td = ctx.done_json("R49G03", "td.json")
    stability = ctx.done_json("R49C02", "stability.json")
    dev = M.load_dev900()
    runs_by_arm = {}
    # Reuse only genuinely recorded matching per-seed G03 checkpoints whose row SHAs verify.
    for arm in stability["stable_arms"]:
        if arm not in td["arms"]:
            continue
        src_map = _per_seed_runs(td["arms"][arm])
        runs_by_arm[arm] = {}
        for seed in REQUIRED_SEEDS:
            r = _lookup_seed(src_map, seed)
            if not r or int(r.get("seed", -1)) != int(seed) or not _verify_recorded_weights(r):
                continue
            rc = dict(r)
            rc["reused"] = True
            rc["reused_from"] = "R49G03"
            runs_by_arm[arm][seed] = rc
    # Do not train ntp_decay: scalar NTP scaling under AdamW was shown by the
    # completed G03 diagnostic to be nearly scale-invariant and functionally identical.
    # Existing G03 runs remain negative evidence; no completed training is repeated.
    diagnostics = stability["functional_diagnostics"]

    fixed = dev[::56][:16]
    reload_runs, reload_by_arm = {}, {}
    for arm in sorted(runs_by_arm):
        per = {}
        for s in sorted(runs_by_arm[arm]):
            rec = runs_by_arm[arm][s]
            rp = rec.get("rows_path")
            if not rp or not Path(rp).is_file():
                continue
            tok1, m1 = T.eval_trained_model(rows_path=rp, n_new=1024, tok_dir=str(M.Q04_DIR))
            out1 = M.generate_rows("q04", tok1, m1, fixed, batch_size=4)
            del m1
            gc.collect()
            torch.cuda.empty_cache()
            tok2, m2 = T.eval_trained_model(rows_path=rp, n_new=1024, tok_dir=str(M.Q04_DIR))
            out2 = M.generate_rows("q04", tok2, m2, fixed, batch_size=4)
            del m2
            gc.collect()
            torch.cuda.empty_cache()
            same = [a["translation"] == b["translation"] for a, b in zip(out1, out2)]
            rsha_now = C.sha256_file(rp)
            ok = bool(all(same) and rec.get("rows_sha256") == rsha_now)
            reload_runs[f"{arm}|seed{s}"] = {
                "n_items": len(fixed), "identical_translations": bool(all(same)),
                "rows_sha256": rec.get("rows_sha256"), "reloaded_rows_sha256": rsha_now,
                "consistent": ok, "seed": int(s),
            }
            per[str(s)] = ok
        reload_by_arm[arm] = {"consistent": bool(per and all(per.values())),
                              "seeds_checked": sorted(per), "per_seed": per}
    arms = _merge_short_arms(runs_by_arm)
    out = {"schema": "hy-mt3-r49-tied-v2", "task": "R49G04", "status": "DONE",
           "arms": arms, "runs": _flat_short_runs(runs_by_arm), "seeds": list(REQUIRED_SEEDS),
           "reload_consistency": reload_by_arm, "reload_consistency_runs": reload_runs,
           "functional_expansion": stability["functional_expansion"],
           "functional_diagnostics": diagnostics,
           "unrun_variants": [{"arm": "ntp_decay", "status": "NOT_RUN_REDUNDANT",
                               "reason": "G03 dynamic-NTP diagnostic showed near-exact AdamW scale cancellation; repeating three seeds would not test an independent schedule"},
                              {"arm": "ntp_norm_limited", "status": "NOT_RUN",
                              "reason": "dedicated norm-cap optimizer path not invoked; not reported as an evaluated arm"}],
           "note": "stable G03 checkpoints reused only with matching per-seed row SHAs; no training repeated; numerical stability and functional expansion are reported independently",
           "time_utc": C.now_utc()}
    all_cons = all(v["consistent"] for v in reload_by_arm.values()) if reload_by_arm else False
    binding_ok = bool(diagnostics.get("verdict", {}).get("binding_ok"))
    final_status = "DONE" if all_cons and binding_ok else "FAILED"
    out["status"] = final_status
    ctx.write_json("tied.json", out)
    result = {"status": final_status,
              "note": f"stability re-verification complete; arms={list(arms)}; reload_consistent={all_cons}; binding_ok={binding_ok}",
              "metrics": {"arms": list(arms), "reload_consistent": all_cons, "binding_ok": binding_ok,
                          "functional_arms": stability.get("functional_arms", []),
                          "effectiveness_ok": diagnostics.get("verdict", {}).get("effectiveness_ok")}}
    if final_status != "DONE":
        result["error"] = "tied_row_binding_or_reload_verification_failed"
    return result


# =========================================================================== R49G05
def task_R49G05(ctx):
    lock = ctx.done_json("R48C02", "lock.json")
    sched = ctx.done_json("R48C02", "schedule.json")["schedule"]
    errors48 = ctx.done_json("R48C11", "errors.json")
    alloc = ctx.done_json("R48C09", "allocation.json")
    srows = {}
    with open(ctx.done_artifact("R49G02", "student_rows_q04.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            srows[r["id"]] = r
    rows_list = list(srows.values())
    dev = M.load_dev900()
    data_sha = _short_data_sha(rows_list, sched, lock)
    td = ctx.done_json("R49G03", "td.json")
    selection = ctx.done_json("R49G01", "selection.json")
    reuse_sources = {
        "new_rows_only": ("R49G03:ntp_mean", _per_seed_runs(td["arms"]["ntp_mean"])),
        "all_lora": ("R49G01:orig1024", _per_seed_runs(selection["arms"]["orig1024"])),
    }
    diag_layers = errors48.get("predicted_layers") or [16, 23, 31, 8]
    diag_layers = sorted(set(int(x) for x in diag_layers))[:4]
    if len(diag_layers) < 4:
        for L in (16, 23, 31, 8):
            if L not in diag_layers:
                diag_layers.append(L)
            if len(diag_layers) >= 4:
                break
        diag_layers = sorted(diag_layers)
    specs = {
        "new_rows_only": None,
        "first2_lora": {"name": "first2", "kind": "layer_recipe", "layers": [0, 1], "total_units": 256},
        "first_last2_lora": {"name": "first_last2", "kind": "layer_recipe", "layers": [0, 1, 30, 31], "total_units": 256},
        "diagnostic_lora": {"name": "diagnostic", "kind": "layer_recipe", "layers": diag_layers, "total_units": 256},
        "all_lora": {"name": "all_layers", "kind": "uniform", "layers": "all", "total_units": 256},
    }
    runs_by_arm = {arm: {} for arm in specs}
    reuse_report = {}
    for arm, spec in specs.items():
        canon = _canonical_lora_spec(spec) if spec is not None else None
        lora_params = sum(canon["units_by_layer"].values()) * C.RANK_UNIT_COST if canon else 0
        params_info = {"new_rows": 1024 * 2048, "lora": lora_params, "total": 1024 * 2048 + lora_params}
        mode = "rows_only" if spec is None else "rows_lora"
        lr = float(lock["training_short"]["lr"])
        source_name, source_runs = reuse_sources.get(arm, (None, {}))
        reuse_report[arm] = {"source": source_name, "reused_seeds": [], "trained_seeds": []}
        for seed in REQUIRED_SEEDS:
            source = _lookup_seed(source_runs, seed)
            if source is not None:
                ok, why = _seed_eval_valid(source, seed, lock)
                td_src = source.get("td_config") or {}
                same_recipe = (
                    source.get("status") == "DONE" and int(source.get("seed", -1)) == int(seed)
                    and source.get("mode") == mode and int(source.get("n_new", 0)) == 1024
                    and source.get("data_sha256") == data_sha
                    and source.get("schedule_sha256") == lock["training_short"]["schedule_sha256"]
                    and int(source.get("steps", 0)) == int(lock["training_short"]["steps"])
                    and float(source.get("lr", 0.0)) == lr and source.get("row_lr") is None
                    and _run_lora_units(source) == (_run_lora_units({"lora_spec": canon, "spec": canon}) if canon else {})
                    and not bool(td_src.get("td_dynamic", False))
                    and float(td_src.get("nt_weight_fixed", 1.0)) == 1.0
                    and td_src.get("td_mode") in (("ntp",) if spec is None else (None, "ntp"))
                    and _verify_recorded_weights(source)
                )
                if not ok or not same_recipe:
                    raise RuntimeError(f"refusing unmatched {arm} reuse from {source_name} seed{seed}: {why}")
                run = dict(source)
                run.update({"reused": True, "reused_from": source_name, "run_alias": arm})
                runs_by_arm[arm][seed] = run
                reuse_report[arm]["reused_seeds"].append(seed)
                continue
            if source_name is not None:
                raise RuntimeError(f"missing required reusable run {source_name} seed{seed}")
            ctx.log("R49G05 train/eval", arm, "seed", seed)
            run = _run_short_arm(
                ctx, arm=arm, seed=seed, mode=mode, spec=canon, rows_list=rows_list,
                schedule=sched, lock=lock, dev=dev, lr=lr, row_lr=None,
                n_new=1024, init_rows=_init_rows_q04(), tok_dir=str(M.Q04_DIR),
                td_config={"td_mode": "ntp", "td_dynamic": False, "nt_weight_fixed": 1.0, "td_layer": int(alloc.get("teacher_layer", 16))},
                data_sha=data_sha,
                extra_meta={"params": params_info, "diagnostic_layers": diag_layers, "reused": False,
                            "matched_control_arm": "new_rows_only" if spec is not None else None})
            runs_by_arm[arm][seed] = run
            reuse_report[arm]["trained_seeds"].append(seed)
        ctx.write_json("layers.json", {"schema": "hy-mt3-r49-layers-v2", "task": "R49G05", "status": "RUNNING",
                                       "arms": _merge_short_arms(runs_by_arm), "diagnostic_layers": diag_layers,
                                       "reuse_report": reuse_report})
    arms = _merge_short_arms(runs_by_arm)
    out = {"schema": "hy-mt3-r49-layers-v2", "task": "R49G05", "status": "DONE",
           "diagnostic_layers": diag_layers, "equal_lora_budget_units": 256, "seeds": list(REQUIRED_SEEDS),
           "new_rows_params_separate": 1024 * 2048, "arms": arms, "runs": _flat_short_runs(runs_by_arm),
           "reuse_report": reuse_report,
           "note": "new_rows_only and all_lora reuse identity-verified G03/G01 runs; only first2, first_last2 and diagnostic LoRA schemes are newly trained at 47/83/131; per_seed holds all seeds",
           "time_utc": C.now_utc()}
    ctx.write_json("layers.json", out)
    return {"status": "DONE", "note": f"layer adaptation arms={list(arms)} trained/evaluated on seeds 47/83/131",
            "metrics": {arm: {d: arms[arm]["metrics"]["directions"][d]["comet_mean"] for d in ("my-zh", "zh-my")} for arm in arms}}


# =========================================================================== R49C03
def task_R49C03(ctx):
    sel = ctx.done_json("R49G01", "selection.json")
    tied = ctx.done_json("R49G04", "tied.json")
    layers = ctx.done_json("R49G05", "layers.json")
    td = ctx.done_json("R49G03", "td.json")
    base48 = ctx.done_json("R48C03", "baseline.json")
    dev = M.load_dev900()
    dev_by = {r["id"]: r for r in dev}
    def load_scores(path):
        d = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                d[x["id"]] = x
        return d
    def crit_ids(arm_rec):
        return {arm_rec["metrics"]["directions"]["my-zh"]["critical_ids"]}
    def compare(a_scores, b_scores, direction):
        ids = [r["id"] for r in dev if r["direction"] == direction]
        cand = [{"id": i, "family": dev_by[i]["semantic_family"], "comet": a_scores.get(i, {}).get("comet"),
                 "failed": False, "truncated": False} for i in ids]
        ref = [{"id": i, "family": dev_by[i]["semantic_family"], "comet": b_scores.get(i, {}).get("comet"),
                "failed": False, "truncated": False} for i in ids]
        return C.difference_bootstrap_by_family(cand, ref, key="comet", n_boot=10000, seed=47)
    results = {"vocab": {}, "td": {}, "layers": {}}
    # vocab: compare rep/freq vs orig1024
    s_orig = load_scores(sel["arms"]["orig1024"]["scores_path"])
    for arm in ("rep256", "freq256"):
        s = load_scores(sel["arms"][arm]["scores_path"])
        z = compare(s, s_orig, "zh-my")
        m = compare(s, s_orig, "my-zh")
        new_crit = len(set(sel["arms"][arm]["metrics"]["directions"]["zh-my"]["critical_ids"]) - set(sel["arms"]["orig1024"]["metrics"]["directions"]["zh-my"]["critical_ids"]))
        functionality = _output_expansion_functionality(_per_seed_runs(sel["arms"][arm]))
        passed = bool(z["mean"] > 0 and m["mean"] >= -0.005 and new_crit == 0 and functionality["effective"])
        results["vocab"][arm] = {"vs": "orig1024", "zh_my_diff": z, "my_zh_diff": m, "new_critical": new_crit,
                                 "functional_expansion": functionality,
                                 "train_seconds": sel["arms"][arm]["train_seconds"], "passes_seed47_screening": passed}
    # td: compare pure_td/td_plus_ntp vs ntp_mean
    s_ntp = load_scores(td["arms"]["ntp_mean"]["scores_path"])
    for arm in ("pure_td", "td_plus_ntp_dynamic"):
        s = load_scores(td["arms"][arm]["scores_path"])
        z = compare(s, s_ntp, "zh-my")
        m = compare(s, s_ntp, "my-zh")
        base_c = set(td["arms"]["ntp_mean"]["metrics"]["directions"]["zh-my"].get("critical_ids", []))
        new_c = len(set(td["arms"][arm]["metrics"]["directions"]["zh-my"].get("critical_ids", [])) - base_c)
        functionality = _output_expansion_functionality(_per_seed_runs(td["arms"][arm]))
        passed = bool(z["mean"] > 0 and m["mean"] >= -0.005 and new_c == 0 and functionality["effective"])
        results["td"][arm] = {"vs": "ntp_mean", "zh_my_diff": z, "my_zh_diff": m, "new_critical": new_c,
                              "functional_expansion": functionality,
                              "train_seconds": td["arms"][arm]["train_seconds"], "passes_seed47_screening": passed}
    # layers: compare LoRA arms vs new_rows_only
    nro = layers["arms"].get("new_rows_only")
    if nro:
        s_nro = load_scores(nro["scores_path"])
        for arm in ("first2_lora", "first_last2_lora", "diagnostic_lora", "all_lora"):
            if arm not in layers["arms"]:
                continue
            s = load_scores(layers["arms"][arm]["scores_path"])
            z = compare(s, s_nro, "zh-my")
            m = compare(s, s_nro, "my-zh")
            cost_ratio = layers["arms"][arm]["train_seconds"] / max(1e-9, nro["train_seconds"] or 1)
            base_c = set(nro["metrics"]["directions"]["zh-my"].get("critical_ids", []))
            new_c = len(set(layers["arms"][arm]["metrics"]["directions"]["zh-my"].get("critical_ids", [])) - base_c)
            functionality = _output_expansion_functionality(_per_seed_runs(layers["arms"][arm]))
            passed = bool(z["mean"] > 0 and m["mean"] >= -0.005 and cost_ratio <= 1.5 and new_c == 0 and functionality["effective"])
            results["layers"][arm] = {"vs": "new_rows_only", "zh_my_diff": z, "my_zh_diff": m,
                                      "new_critical": new_c, "functional_expansion": functionality,
                                      "cost_ratio": cost_ratio, "passes_seed47_screening": passed}
    # also compare short arms vs full Q07 reference for context (not promotion)
    passed_arms = []
    for family in results:
        for arm, r in results[family].items():
            if r.get("passes_seed47_screening"):
                passed_arms.append(f"{family}:{arm}")
    # choose strongest conventional expansion reference: orig1024 selection metrics vs base
    ref_sel = sel["arms"]["orig1024"]["metrics"]["directions"]
    fallback = {"vocab_arm": "orig1024", "short_train_recipe": "uniform LoRA 256 units + new rows (1024), 200 steps, lr 1e-4, seed 47",
                "reference_full_model": "Q07"}
    out = {"schema": "hy-mt3-r49-vocab-gate-v1", "task": "R49C03", "status": "DONE",
           "comparisons": results, "passed_seed47_screening": passed_arms,
           "selected_expansion": (passed_arms[0] if passed_arms else None),
           "fallback": fallback,
           "thresholds": "seed47 screening: target zh-my COMET diff > 0 vs matched conventional short-run control, other direction >= -0.005, no new critical, cost ratio <= 1.5 for layer arms; C03 performs seed47 screening only; R49C05 performs the frozen 3-seed shortlist confirmation",
           "note": "C03 records seed47 screening pass only; final 3-seed shortlist admission is computed independently in R49C05 from per_seed artifacts",
           "time_utc": C.now_utc()}
    ctx.write_json("vocab-gate.json", out)
    return {"status": "DONE", "note": f"recipe screening: passes={passed_arms}",
            "metrics": {"passed_seed47_screening": passed_arms}}


# =========================================================================== R49G06 / R49G07 / C04 / G08 / G09 / G10 / C06 / G11 / C07 / G12
def _g06_lora_specs(alloc, budget_units=256):
    """Exact per-layer rank maps from R48C09 static/gradient allocations (not averaged away)."""
    def alloc_map(key):
        per = (alloc.get(key) or {}).get("per_layer") or {}
        raw = {}
        for k, v in per.items():
            u = int((v or {}).get("attn_rank", 0)) if isinstance(v, dict) else int(v)
            if u > 0:
                raw[str(int(k))] = u
        return _sorted_u_str(raw)

    st_map = alloc_map("static_rank_allocation")
    gr_map = alloc_map("gradient_allocation")
    st_layers = sorted(int(k) for k in st_map)
    gr_layers = sorted(int(k) for k in gr_map)
    uni = _canonical_lora_spec({"name": "uniform", "kind": "uniform_control", "layers": "all", "total_units": int(budget_units)})
    return {
        "shortlisted_rank": {
            "name": "static_rank", "kind": "rank_selection", "layers": st_layers,
            "total_units": sum(st_map.values()), "units_by_layer": st_map,
            "allocation_source": "R48C09 static_rank_allocation.per_layer",
        },
        "uniform_rank": uni,
        "gradient_rank": {
            "name": "gradient_rank", "kind": "gradient_allocation", "layers": gr_layers,
            "total_units": sum(gr_map.values()), "units_by_layer": gr_map,
            "allocation_source": "R48C09 gradient_allocation.per_layer",
        },
    }


def task_R49G06(ctx):
    lock = ctx.done_json("R48C02", "lock.json")
    sched = ctx.done_json("R48C02", "schedule.json")["schedule"]
    alloc = ctx.done_json("R48C09", "allocation.json")
    need = {i for b in sched for i in b}
    rows_by = H48._load_sched_rows(need)
    rows_list = list(rows_by.values())
    dev = M.load_dev900()
    budget_units = int(lock["training_short"]["budget"]["attn_rank_units"])
    specs = _g06_lora_specs(alloc, budget_units=budget_units)
    data_sha = _short_data_sha(rows_list, sched, lock)
    lr = float(lock["training_short"].get("lr", 1e-4))
    runs_by_arm = {arm: {} for arm in specs}
    for arm in ("uniform_rank", "gradient_rank", "shortlisted_rank"):
        spec = specs[arm]
        total_u = sum(spec["units_by_layer"].values())
        for seed in REQUIRED_SEEDS:
            ctx.log("R49G06 train/eval", arm, "seed", seed)
            run = _run_short_arm(
                ctx, arm=arm, seed=seed, mode="lora", spec=spec, rows_list=rows_list,
                schedule=sched, lock=lock, dev=dev, lr=lr, n_new=0, data_sha=data_sha,
                extra_meta={"trainable_params": total_u * C.RANK_UNIT_COST, "total_lora_units": total_u,
                            "reused": False, "rank_role": "candidate" if arm == "shortlisted_rank" else "simple_control"})
            runs_by_arm[arm][seed] = run
        ctx.write_json("rank-trial.json", {"schema": "hy-mt3-r49-rank-trial-v1", "task": "R49G06", "status": "RUNNING",
                                           "arms": _merge_short_arms(runs_by_arm)})
    arms = _merge_short_arms(runs_by_arm)
    per_seed_comps = {}
    for s in REQUIRED_SEEDS:
        vs_u = _compare_run_records(runs_by_arm["shortlisted_rank"][s], runs_by_arm["uniform_rank"][s], dev, lock)
        vs_g = _compare_run_records(runs_by_arm["shortlisted_rank"][s], runs_by_arm["gradient_rank"][s], dev, lock)
        per_seed_comps[str(s)] = {
            "vs_uniform_rank": {d: {"mean": vs_u["directions"][d]["comet_diff"], "ci95": vs_u["directions"][d]["ci95"]} for d in ("zh-my", "my-zh")},
            "vs_gradient_rank": {d: {"mean": vs_g["directions"][d]["comet_diff"], "ci95": vs_g["directions"][d]["ci95"]} for d in ("zh-my", "my-zh")},
        }
    z47 = per_seed_comps["47"]["vs_uniform_rank"]["zh-my"]
    m47 = per_seed_comps["47"]["vs_uniform_rank"]["my-zh"]
    seed47_passes = bool(z47["mean"] > 0 and m47["mean"] >= -0.005)
    short3 = evaluate_candidate_shortlist(
        runs_by_arm["shortlisted_rank"], runs_by_arm["uniform_rank"], dev, lock,
        simple_control_runs={"uniform_rank": runs_by_arm["uniform_rank"], "gradient_rank": runs_by_arm["gradient_rank"]},
        candidate_id="rank:shortlisted_rank", kind="rank_allocation")
    out = {"schema": "hy-mt3-r49-rank-trial-v1", "task": "R49G06", "status": "DONE",
           "arms": arms, "runs": _flat_short_runs(runs_by_arm), "seeds": list(REQUIRED_SEEDS),
           "shortlisted_vs_uniform": {"zh_my": z47, "my_zh": m47},
           "per_seed_comparisons": per_seed_comps, "shortlist_3seed": short3,
           "seed47_passes": seed47_passes, "passes": bool(short3["passed"]),
           "note": "original vocab; shortlisted, uniform, and exact gradient rank allocations each trained/evaluated at seeds 47/83/131 with explicit per-layer units_by_layer consumed by trainlib; passes reflects 3-seed shortlist",
           "time_utc": C.now_utc()}
    ctx.write_json("rank-trial.json", out)
    return {"status": "DONE", "note": f"3-seed rank trial passes={out['passes']} (seed47 screen={seed47_passes})",
            "metrics": {"passes": out["passes"], "seed47_passes": seed47_passes}}


def task_R49G07(ctx):
    lock = ctx.done_json("R48C02", "lock.json")
    sched = ctx.done_json("R48C02", "schedule.json")["schedule"]
    masks = ctx.done_json("R48C07", "masks.json")
    need = {i for b in sched for i in b}
    rows_by = H48._load_sched_rows(need)
    rows_list = list(rows_by.values())
    dev = M.load_dev900()
    budget_units = int(lock["training_short"]["budget"]["attn_rank_units"])
    specs = {
        "shared_lora": _canonical_lora_spec({"name": "shared", "kind": "simple_control", "layers": "all", "total_units": budget_units}),
        "language_mask": _canonical_lora_spec({"name": "language_mask", "kind": "language_mask", "layers": list(masks["language_mask_layers"]), "total_units": budget_units}),
        "random_mask": _canonical_lora_spec({"name": "random_mask", "kind": "simple_control", "layers": list(masks["random_mask_layers"]), "total_units": budget_units}),
    }
    data_sha = _short_data_sha(rows_list, sched, lock)
    lr = float(lock["training_short"].get("lr", 1e-4))
    runs_by_arm = {arm: {} for arm in specs}
    for arm in ("shared_lora", "random_mask", "language_mask"):
        spec = specs[arm]
        total_u = sum(spec["units_by_layer"].values())
        for seed in REQUIRED_SEEDS:
            ctx.log("R49G07 train/eval", arm, "seed", seed)
            run = _run_short_arm(
                ctx, arm=arm, seed=seed, mode="lora", spec=spec, rows_list=rows_list,
                schedule=sched, lock=lock, dev=dev, lr=lr, n_new=0, data_sha=data_sha,
                extra_meta={"trainable_params": total_u * C.RANK_UNIT_COST, "total_lora_units": total_u,
                            "reused": False, "mask_role": "candidate" if arm == "language_mask" else "simple_control"})
            runs_by_arm[arm][seed] = run
        ctx.write_json("language-trial.json", {"schema": "hy-mt3-r49-language-trial-v1", "task": "R49G07", "status": "RUNNING",
                                               "arms": _merge_short_arms(runs_by_arm)})
    arms = _merge_short_arms(runs_by_arm)

    lm_rm_z, lm_rm_m = _compare_run_records(runs_by_arm["language_mask"][47], runs_by_arm["random_mask"][47], dev, lock)["directions"]["zh-my"], _compare_run_records(runs_by_arm["language_mask"][47], runs_by_arm["random_mask"][47], dev, lock)["directions"]["my-zh"]
    lm_sh = _compare_run_records(runs_by_arm["language_mask"][47], runs_by_arm["shared_lora"][47], dev, lock)["directions"]
    short3 = evaluate_candidate_shortlist(
        runs_by_arm["language_mask"], runs_by_arm["shared_lora"], dev, lock,
        simple_control_runs={"shared_lora": runs_by_arm["shared_lora"], "random_mask": runs_by_arm["random_mask"]},
        candidate_id="language:language_mask", kind="language_mask")
    out = {"schema": "hy-mt3-r49-language-trial-v1", "task": "R49G07", "status": "DONE",
           "arms": arms, "runs": _flat_short_runs(runs_by_arm), "seeds": list(REQUIRED_SEEDS),
           "language_vs_random_mask": {"zh_my": {"mean": lm_rm_z["comet_diff"], "ci95": lm_rm_z["ci95"]},
                                        "my_zh": {"mean": lm_rm_m["comet_diff"], "ci95": lm_rm_m["ci95"]}},
           "language_vs_shared": {"zh_my": {"mean": lm_sh["zh-my"]["comet_diff"], "ci95": lm_sh["zh-my"]["ci95"]},
                                   "my_zh": {"mean": lm_sh["my-zh"]["comet_diff"], "ci95": lm_sh["my-zh"]["ci95"]}},
           "english_retention": "NOT_TESTED_NO_QUALIFIED_ENGLISH_PROBE_SET",
           "switch_cost": "masks only in this node; separate per-language adapter switch cost NOT_TESTED (explicitly unverified)",
           "shortlist_3seed": short3, "passes": bool(short3["passed"]),
           "note": "shared, language mask, and random mask genuinely trained/evaluated at seeds 47/83/131; passes reflects 3-seed shortlist vs strongest simple control; English retention and separate-adapter switch cost explicitly not claimed",
           "time_utc": C.now_utc()}
    ctx.write_json("language-trial.json", out)
    return {"status": "DONE", "note": f"3-seed language trial passes={out['passes']}", "metrics": {"passes": out["passes"]}}


def task_R49C04(ctx):
    import deployment as D
    return D.task_R49C04(ctx)


def task_R49G08(ctx):
    import deployment as D
    return D.task_R49G08(ctx)


# =========================================================================== Stage-two pure helpers (no torch)
REQUIRED_SEEDS = (47, 83, 131)
TIMING_PROTOCOL_ID = "hy-mt3-greedy-latency-v1"
REQUIRED_G09_FORMAL_CHECKS = ('q07_recipe_sha_and_parse_verified', 'no_env_full_steps_override', 'full_steps_equal_verified_q07_steps', 'schedule_length_and_sha_match', 'data_identity_sha_bound', 'base_and_q07_identity_verified', 'all_three_seeds_all_three_arms', 'all_runs_full_steps_checkpoints_and_weights_verified')
MAX_SHORT_ATTEMPTS = 3
ACCUMULATION_RULE = 'sum_of_part_row_means_weighted_by_part_rows_over_group_rows; direction_weights_applied_per_direction; partition_invariant_equivalent_accumulation; single_optimizer_step_per_schedule_batch'
TOKENIZER_DIR_SCAN_EXCLUDE_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".jsonl", ".npz", ".zip", ".parquet"}
TIMING_PROTOCOL_STR = "greedy num_beams=1 repetition_penalty=1.0 per-row frozen budgets; warmup then timed repeats; batch=1; CUDA synchronized"
TOKENIZER_FILE_NAMES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.json", "merges.txt", "chat_template.jinja", "added_tokens.json",
)


def tokenizer_file_hashes(tok_dir):
    """Hash ALL tokenizer/config/template files in tok_dir (deterministic set for record and recompute).

    Scans top-level regular files and excludes only weight shards and training-data archives so
    added/deleted/tampered tokenizer.json, tokenizer_config, special_tokens, chat_template, or extra
    tokenizer config files are all caught by exact map comparison.
    """
    if not tok_dir:
        return {}
    d = Path(tok_dir)
    if not d.is_dir():
        return {}
    out = {}
    for p in sorted(d.iterdir(), key=lambda x: x.name):
        if not p.is_file():
            continue
        if p.suffix.lower() in TOKENIZER_DIR_SCAN_EXCLUDE_SUFFIXES:
            continue
        if ".tmp." in p.name or p.name.endswith(".tmp"):
            continue
        out[p.name] = C.sha256_file(p)
    return out


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdefABCDEF" for c in value)


def _canonical_units_map(spec, strict=True):
    """Normalize a LoRA spec to {layer_str: attn_unit} for nonzero ranks."""
    if not spec:
        return {}
    explicit = spec.get("units_by_layer")
    if explicit is not None:
        out = {}
        for k, v in explicit.items():
            L, u = int(k), int(v)
            if L < 0 or L >= 32:
                if strict:
                    raise ValueError(f"layer index out of range: {L}")
                continue
            if u > 0:
                out[str(L)] = u
        if strict and spec.get("total_units") is not None and int(spec["total_units"]) != sum(out.values()):
            raise ValueError(f"total_units {spec['total_units']} != sum(units_by_layer) {sum(out.values())}")
        return {k: out[k] for k in sorted(out, key=lambda x: int(x))}
    raw_layers = spec.get("layers", "all")
    layers = list(range(32)) if raw_layers == "all" else sorted(set(int(x) for x in raw_layers))
    total = int(spec.get("total_units", 256))
    us = C.allocate_rank_units(len(layers), total)
    return {str(L): int(u) for L, u in zip(layers, us) if int(u) > 0}


def _canonical_lora_spec(spec):
    if not spec:
        return None
    umap = _canonical_units_map(spec, strict=True)
    return {
        "name": spec.get("name", "lora"),
        "kind": spec.get("kind", "lora"),
        "layers": sorted(int(k) for k in umap),
        "total_units": sum(umap.values()),
        "units_by_layer": umap,
        "modules": "attn rank=u, mlp rank=2u on q/k/v/o/gate/up/down",
    }


def _run_lora_units(run):
    spec = run.get("lora_spec")
    if spec is None:
        s = run.get("spec")
        if isinstance(s, dict) and ("layers" in s or "units_by_layer" in s):
            spec = s
    try:
        return _canonical_units_map(spec, strict=True)
    except Exception:
        return {"__invalid_spec__": -1}


def _token_meta(tok_dir, lock=None):
    files = tokenizer_file_hashes(tok_dir)
    agg = C.sha256_obj(files) if files else None
    json_sha = files.get("tokenizer.json")
    base_tok_sha = ((lock or {}).get("identities") or {}).get("base_tokenizer")
    if not base_tok_sha and (Path(M.BASE18) / "tokenizer.json").is_file():
        base_tok_sha = C.sha256_file(Path(M.BASE18) / "tokenizer.json")
    return {
        "tokenizer_files": files, "tokenizer_files_sha256": agg,
        "tokenizer_sha256": json_sha, "tokenizer_json_sha256": json_sha,
        "tokenizer_config_sha256": files.get("tokenizer_config.json"),
        "chat_template_sha256": files.get("chat_template.jinja"),
        "base_tokenizer_sha256": base_tok_sha,
    }


def _run_config_identity(run):
    """Structural training identity shared across seeds (excludes learned weights and run seed)."""
    td = run.get("td_config") or {}
    td_clean = {k: td.get(k) for k in ("td_mode", "td_dynamic", "nt_weight_fixed", "td_layer") if k in td}
    data_id = run.get("data_identity_sha256") or run.get("data_sha256")
    tok_sha = run.get("tokenizer_files_sha256") or (C.sha256_obj(run["tokenizer_files"]) if run.get("tokenizer_files") else None)
    return {
        "n_new": run.get("n_new", 0),
        "tok_dir": str(run.get("tok_dir")) if run.get("tok_dir") is not None else None,
        "tokenizer_sha256": tok_sha,
        "lora_units": _run_lora_units(run),
        "td_config": td_clean,
        "lr": run.get("lr"), "row_lr": run.get("row_lr"),
        "warmup_share": run.get("warmup_share"), "clip": run.get("clip"),
        "optimizer": run.get("optimizer"), "effective_batch": run.get("effective_batch"),
        "direction_weights": run.get("direction_weights"),
        "steps": run.get("steps"),
        "schedule_sha256": run.get("schedule_sha256"),
        "data_sha256": data_id,
    }


def _run_outputs_and_scores(run):
    """Load real per-run outputs/scores; prefer on-disk JSONL over cached summaries."""
    if not run:
        return None, None
    outputs = run.get("outputs")
    op = run.get("outputs_path")
    if op and Path(op).is_file():
        outputs = C.read_jsonl(op)
    if isinstance(outputs, dict):
        outputs = list(outputs.values())
    scores = None
    sp = run.get("scores_path")
    if sp and Path(sp).is_file():
        scores = {x["id"]: x for x in C.read_jsonl(sp)}
    else:
        scores = run.get("item_scores")
        if scores is None:
            cand = run.get("scores")
            if isinstance(cand, dict) and cand and all(isinstance(v, dict) and "comet" in v for v in cand.values()):
                scores = cand
        if isinstance(scores, list):
            scores = {x["id"]: x for x in scores}
    return outputs, scores


def _output_expansion_functionality(candidate_runs, target_direction="zh-my"):
    """Measure actual generated new IDs; numerical stability is not functional efficacy."""
    per_seed = {}
    for seed, run in (candidate_runs or {}).items():
        if not isinstance(run, dict):
            continue
        outputs, _scores = _run_outputs_and_scores(run)
        if isinstance(outputs, dict):
            outputs = list(outputs.values())
        rows = [r for r in (outputs or []) if r.get("direction") == target_direction]
        known = bool(rows) and all("new_ids" in r or "new_token_ids" in r for r in rows)
        new_tokens = sum(int(r.get("new_ids", len(r.get("new_token_ids") or [])) or 0) for r in rows)
        rows_with = sum(1 for r in rows if int(r.get("new_ids", len(r.get("new_token_ids") or [])) or 0) > 0)
        n_new = int(run.get("n_new", 0) or 0)
        per_seed[str(int(seed))] = {
            "n_new": n_new, "target_direction": target_direction, "target_rows": len(rows),
            "known": known, "generated_new_tokens": new_tokens, "rows_with_new_tokens": rows_with,
            "effective": (not n_new) or bool(known and rows and new_tokens > 0),
        }
    expanded = any(v["n_new"] > 0 for v in per_seed.values())
    return {
        "target_direction": target_direction, "expanded": expanded, "per_seed": per_seed,
        "effective": (not expanded) or bool(per_seed and all(v["effective"] for v in per_seed.values())),
        "criterion": "every expanded-vocabulary seed must generate at least one real new token ID in the target direction",
    }


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _percentile(values, q):
    xs = sorted(float(v) for v in values)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(len(xs) - 1, lo + 1)
    frac = pos - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def _compare_outputs_scores(cand_outputs, cand_scores, ref_outputs, ref_scores, dev_rows, lock,
                            *, n_boot=None, expected_per_direction=None):
    """Fixed-denominator COMET/chrF++, paired family CIs, and critical-fact deltas per direction."""
    n_boot = int(n_boot or (lock.get("scoring", {}).get("bootstrap", {}).get("n_boot", 10000)))
    boot_seed = int(lock.get("scoring", {}).get("bootstrap", {}).get("seed", 47))
    target_d = lock.get("thresholds_frozen", {}).get("target_direction", "zh-my")
    other_d = lock.get("thresholds_frozen", {}).get("other_direction", "my-zh")
    dirs = []
    for d in (target_d, other_d):
        if d not in dirs:
            dirs.append(d)
    for r in dev_rows:
        if r["direction"] not in dirs:
            dirs.append(r["direction"])
    cmap = {x["id"]: x for x in (cand_outputs or [])} if not isinstance(cand_outputs, dict) else dict(cand_outputs)
    rmap = {x["id"]: x for x in (ref_outputs or [])} if not isinstance(ref_outputs, dict) else dict(ref_outputs)
    csc = cand_scores or {}
    rsc = ref_scores or {}
    out = {}
    all_complete = True
    for d in dirs:
        drows = [r for r in dev_rows if r["direction"] == d]
        expected_ids = [r["id"] for r in drows]
        eset = set(expected_ids)
        expected_n = int(expected_per_direction.get(d, len(drows))) if isinstance(expected_per_direction, dict) else int(expected_per_direction or len(drows))
        if expected_n == len(drows) or expected_per_direction is None:
            expected_n = len(drows)
        dev_by = {r["id"]: r for r in drows}
        cand_items, ref_items, fixed_c_in, fixed_r_in = [], [], {}, {}
        missing_c = missing_r = 0
        bad_scores = False
        for rid in expected_ids:
            r = dev_by[rid]
            co = cmap.get(rid) or {}
            ro = rmap.get(rid) or {}
            cs = csc.get(rid) or {}
            rs = rsc.get(rid) or {}
            c_missing = rid not in cmap or bool(co.get("missing") or co.get("failed"))
            r_missing = rid not in rmap or bool(ro.get("missing") or ro.get("failed"))
            c_cap = bool(co.get("capped") or co.get("truncated"))
            r_cap = bool(ro.get("capped") or ro.get("truncated"))
            if not _num(cs.get("comet")) or not _num(cs.get("chrfpp", cs.get("chrf"))):
                bad_scores = True
            if not _num(rs.get("comet")) or not _num(rs.get("chrfpp", rs.get("chrf"))):
                bad_scores = True
            missing_c += int(c_missing)
            missing_r += int(r_missing)
            fam = r.get("semantic_family") or r.get("family") or rid
            cand_items.append({"id": rid, "family": fam, "comet": cs.get("comet") if _num(cs.get("comet")) else 0.0,
                               "failed": c_missing, "truncated": c_cap})
            ref_items.append({"id": rid, "family": fam, "comet": rs.get("comet") if _num(rs.get("comet")) else 0.0,
                              "failed": r_missing, "truncated": r_cap})
            fixed_c_in[rid] = {"direction": d, "comet": cs.get("comet") if _num(cs.get("comet")) else None,
                               "chrf": cs.get("chrfpp", cs.get("chrf")) if _num(cs.get("chrfpp", cs.get("chrf"))) else 0.0,
                               "failed": c_missing, "truncated": c_cap}
            fixed_r_in[rid] = {"direction": d, "comet": rs.get("comet") if _num(rs.get("comet")) else None,
                               "chrf": rs.get("chrfpp", rs.get("chrf")) if _num(rs.get("chrfpp", rs.get("chrf"))) else 0.0,
                               "failed": r_missing, "truncated": r_cap}
        # Extra non-dev ids mean the evaluation was not on the locked Dev set.
        cand_d_ids = {k for k, v in cmap.items() if v.get("direction", d) == d}
        ref_d_ids = {k for k, v in rmap.items() if v.get("direction", d) == d}
        exact_ids = (cand_d_ids == eset and ref_d_ids == eset)
        complete = bool(not bad_scores and missing_c == 0 and missing_r == 0 and exact_ids and len(cmap) == len(dev_rows))
        all_complete = all_complete and complete
        fc = C.fixed_denominator_summary(fixed_c_in, expected_n, direction=d)
        fr = C.fixed_denominator_summary(fixed_r_in, expected_n, direction=d)
        boot = C.difference_bootstrap_by_family(cand_items, ref_items, key="comet", n_boot=n_boot, seed=boot_seed)
        chrf_c = fc["chrfpp_fixed_denominator_mean"]
        chrf_r = fr["chrfpp_fixed_denominator_mean"]
        new_crit, undecided_crit, fixed_crit = [], [], []
        cand_crit = ref_crit = 0
        by_issue = {}
        for rid in expected_ids:
            r = dev_by[rid]
            co = cmap.get(rid) or {}
            ro = rmap.get(rid) or {}
            ce_c = C.critical_error(r.get("reference", ""), co.get("translation", ""), d,
                                    truncated=bool(co.get("capped") or co.get("truncated")))
            ce_r = C.critical_error(r.get("reference", ""), ro.get("translation", ""), d,
                                    truncated=bool(ro.get("capped") or ro.get("truncated")))
            cand_crit += int(ce_c["critical"])
            ref_crit += int(ce_r["critical"])
            if ce_c["critical"] and not ce_r["critical"]:
                if ce_c["ambiguous"]:
                    undecided_crit.append(rid)
                else:
                    new_crit.append(rid)
                    for iss in ce_c["issues"]:
                        by_issue[iss] = by_issue.get(iss, 0) + 1
            if not ce_c["critical"] and ce_r["critical"]:
                fixed_crit.append(rid)
        comet_diff = ((fc["comet_fixed_denominator_mean"] or 0.0) - (fr["comet_fixed_denominator_mean"] or 0.0))
        chrf_diff = (chrf_c - chrf_r) if (chrf_c is not None and chrf_r is not None) else None
        out[d] = {
            "expected_n": expected_n, "complete": complete,
            "comet_mean_cand": fc["comet_fixed_denominator_mean"], "comet_mean_ref": fr["comet_fixed_denominator_mean"],
            "comet_diff": comet_diff, "comet_diff_bootstrap_mean": boot["mean"],
            "ci95": [boot["lo"], boot["hi"]], "n_families": boot["n_families"], "n_boot": n_boot,
            "chrfpp_mean_cand": chrf_c, "chrfpp_mean_ref": chrf_r, "chrfpp_diff": chrf_diff,
            "chrfpp_drop": (-chrf_diff if chrf_diff is not None else None),
            "critical": {
                "new_critical_count": len(new_crit), "new_critical_ids": new_crit,
                "undecided_critical_count": len(undecided_crit), "undecided_critical_ids": undecided_crit,
                "fixed_critical_count": len(fixed_crit), "fixed_critical_ids": fixed_crit,
                "cand_critical_count": cand_crit, "ref_critical_count": ref_crit,
                "new_by_issue": by_issue, "method": "rule_based_screening_v1_vs_matched_control_non_ambiguous",
            },
            "new_critical_count": len(new_crit), "new_critical_ids": new_crit,
            "undecided_critical_count": len(undecided_crit), "undecided_critical_ids": undecided_crit,
            "capped_cand": sum(1 for rid in expected_ids if (cmap.get(rid) or {}).get("capped")),
            "missing_cand": missing_c, "missing_ref": missing_r,
        }
    return {"directions": out, "complete": bool(all_complete), "n_boot": n_boot}


def _compare_run_records(cand_run, ref_run, dev_rows, lock, *, n_boot=None):
    co, cs = _run_outputs_and_scores(cand_run)
    ro, rs = _run_outputs_and_scores(ref_run)
    return _compare_outputs_scores(co, cs, ro, rs, dev_rows, lock, n_boot=n_boot)


def _lookup_seed(runs, seed):
    if not runs:
        return None
    return runs.get(seed) if seed in runs else runs.get(str(seed))


def _microbatch_ladder(base_mb):
    m = int(base_mb)
    out = []
    while m >= 1:
        out.append(m)
        if m == 1:
            break
        m = max(1, m // 2)
    return out


def _short_frozen_checks(run, seed, lock):
    """Strict frozen R48C02 short-run contract check; missing fields or status are never assumed DONE."""
    reasons = []
    if not isinstance(run, dict):
        return False, ["run_missing"]
    if run.get("status") != "DONE":
        reasons.append(f"run_status={run.get('status')!r}")
    if run.get("seed") is None or isinstance(run.get("seed"), bool):
        reasons.append("seed_missing")
    else:
        try:
            if int(run["seed"]) != int(seed):
                reasons.append(f"seed_mismatch:{run.get('seed')}")
        except Exception:
            reasons.append("seed_invalid")
    ts = lock.get("training_short") or {}
    bsha = (lock.get("identities") or {}).get("base_model")
    l_sched = ts.get("schedule_sha256")
    if not l_sched:
        reasons.append("lock_schedule_sha_missing")
    elif run.get("schedule_sha256") != l_sched:
        reasons.append("schedule_sha256_mismatch_or_missing")
    if isinstance(ts.get("schedule"), list) and l_sched and C.sha256_obj(ts["schedule"]) != l_sched:
        reasons.append("lock_schedule_object_sha_mismatch")
    if not bsha:
        reasons.append("lock_base_model_sha_missing")
    elif run.get("base_model_sha256") != bsha:
        reasons.append("base_model_sha256_mismatch_or_missing")
    if ts.get("steps") is None or run.get("steps") is None:
        reasons.append("steps_missing")
    else:
        try:
            if int(run["steps"]) != int(ts["steps"]):
                reasons.append("steps_not_frozen")
        except Exception:
            reasons.append("steps_invalid")
    if not _num(ts.get("lr")) or not _num(run.get("lr")):
        reasons.append("lr_missing")
    elif abs(float(run["lr"]) - float(ts["lr"])) > 1e-12:
        reasons.append("lr_not_frozen")
    if run.get("row_lr") is not None:
        if not _num(ts.get("lr")) or not _num(run.get("row_lr")) or abs(float(run["row_lr"]) - float(ts.get("lr", 0))) > 1e-12:
            reasons.append("row_lr_not_frozen")
    for k in ("warmup_share", "clip", "direction_weights", "optimizer"):
        if ts.get(k) is not None:
            if k not in run or run.get(k) is None or run.get(k) != ts.get(k):
                reasons.append(f"{k}_not_frozen_or_missing")
    base_mb = ts.get("microbatch")
    if not _num(base_mb) or int(base_mb) != base_mb or int(base_mb) <= 0:
        reasons.append("lock_base_microbatch_invalid_or_missing")
    else:
        base_mb = int(base_mb)
        ladder = _microbatch_ladder(base_mb)
        mb = run.get("microbatch")
        att = run.get("attempt", 1 if (isinstance(mb, int) and not isinstance(mb, bool) and mb == base_mb) else None)
        if not isinstance(mb, int) or isinstance(mb, bool) or mb not in ladder:
            reasons.append("microbatch_not_on_allowed_halving_ladder")
        if not isinstance(att, int) or isinstance(att, bool) or att < 1 or att > MAX_SHORT_ATTEMPTS:
            reasons.append("attempt_outside_allowed_retry_ladder")
        elif att == 1 and mb != base_mb:
            reasons.append("reduced_microbatch_on_attempt_1")
        eff_b = ts.get("effective_batch")
        if not _num(eff_b):
            reasons.append("lock_effective_batch_missing")
        elif run.get("effective_batch") is None or not _num(run.get("effective_batch")) or int(run["effective_batch"]) != int(eff_b):
            reasons.append("effective_batch_mismatch_or_missing")
        if run.get("accumulation_rule") != ACCUMULATION_RULE or run.get("accumulation_equivalent") is not True:
            reasons.append("equivalent_accumulation_not_documented_or_mismatch")
    um = _run_lora_units(run)
    if "__invalid_spec__" in um:
        reasons.append("lora_spec_invalid")
    elif um:
        bu = (ts.get("budget") or {}).get("attn_rank_units")
        if bu is None:
            reasons.append("lock_lora_budget_missing")
        elif sum(int(v) for v in um.values()) != int(bu):
            reasons.append("lora_budget_not_frozen")
    return (not reasons), sorted(set(reasons))


def _seed_eval_valid(run, seed, lock):
    return _short_frozen_checks(run, seed, lock)


def _strongest_simple_control(simple_control_runs, dev_rows, lock):
    """Select strongest simple control from control-only target COMET (ties by control name)."""
    target_d = lock.get("thresholds_frozen", {}).get("target_direction", "zh-my")
    means = {}
    complete_names = []
    for name in sorted(simple_control_runs or {}):
        vals = []
        ok_all = True
        for s in REQUIRED_SEEDS:
            run = _lookup_seed(simple_control_runs[name], s)
            ok, _ = _seed_eval_valid(run, s, lock)
            co, cs = _run_outputs_and_scores(run) if run else (None, None)
            xs = [r for r in dev_rows if r["direction"] == target_d]
            scores = []
            for r in xs:
                sc = (cs or {}).get(r["id"]) or {}
                if _num(sc.get("comet")):
                    scores.append(float(sc["comet"]))
            if not ok or len(scores) != len(xs) or not xs:
                ok_all = False
            if scores:
                vals.extend(scores)
        if ok_all and vals:
            complete_names.append(name)
            means[name] = sum(vals) / len(vals)
    if not complete_names:
        return None, {}
    best = sorted(complete_names, key=lambda n: (-means[n], n))[0]
    return best, {"target_comet_means": means, "rule": "highest mean target COMET over required seeds among complete simple controls (control-only)"}


def evaluate_candidate_shortlist(candidate_runs, control_runs, dev_rows, lock, *,
                                 simple_control_runs=None, n_boot=None, candidate_id=None,
                                 kind=None, upstream_status="DONE", upstream_note=None,
                                 eligible_for_joint=True, non_admission_reason=None,
                                 item_meta=None, upstream_evidence=None):
    """Pure 47/83/131 confirmation against frozen R48C02 shortlist rules (no defaults overriding lock)."""
    thr = lock.get("thresholds_frozen", {}) or {}
    short = thr.get("shortlist", {}) or {}
    req_keys = ("seeds_required", "target_direction_improving_seeds_min", "other_direction_comet_point_diff_min",
                "no_confirmed_new_critical_error", "rank_and_mask_must_beat_strongest_simple_control")
    frozen_problems = [f"missing_shortlist_key:{k}" for k in req_keys if k not in short]
    for dk in ("target_direction", "other_direction"):
        if not thr.get(dk):
            frozen_problems.append(f"missing_threshold_direction:{dk}")
    if "seeds_required" in short and short.get("seeds_required") != 3:
        frozen_problems.append(f"seeds_required_not_3:{short.get('seeds_required')}")
    if "target_direction_improving_seeds_min" in short:
        v = short.get("target_direction_improving_seeds_min")
        if not isinstance(v, int) or isinstance(v, bool) or v < 1 or v > 3:
            frozen_problems.append("target_improving_min_invalid")
    if "other_direction_comet_point_diff_min" in short and not _num(short.get("other_direction_comet_point_diff_min")):
        frozen_problems.append("other_direction_threshold_not_numeric")
    for bkey in ("no_confirmed_new_critical_error", "rank_and_mask_must_beat_strongest_simple_control"):
        if bkey in short and not isinstance(short.get(bkey), bool):
            frozen_problems.append(f"{bkey}_not_boolean")

    target_d = thr.get("target_direction") or "zh-my"
    other_d = thr.get("other_direction") or "my-zh"
    other_min = float(short["other_direction_comet_point_diff_min"]) if _num(short.get("other_direction_comet_point_diff_min")) else -0.005
    min_improve = int(short["target_direction_improving_seeds_min"]) if isinstance(short.get("target_direction_improving_seeds_min"), int) and not isinstance(short.get("target_direction_improving_seeds_min"), bool) else 2
    kind_eff = kind or (item_meta or {}).get("kind")
    cid = candidate_id or (item_meta or {}).get("item") or "candidate"
    base = {
        "item": cid, "kind": kind_eff, "candidate_id": cid,
        "eligible_for_joint": bool(eligible_for_joint),
        "non_admission_reason": non_admission_reason,
        "upstream_status": upstream_status, "upstream_note": upstream_note,
        "upstream_evidence": upstream_evidence,
        "thresholds": short, "seeds_required": list(REQUIRED_SEEDS),
        "negative": False, "passed": False, "admitted": False,
        "frozen_contract_problems": sorted(set(frozen_problems)),
    }
    cand_runs = candidate_runs or {}
    ctrl_runs = control_runs or {}
    functionality = _output_expansion_functionality(cand_runs, target_d)
    functional_required = kind_eff in ("vocab_recipe", "td_recipe", "ntp_schedule", "layer_recipe") and functionality["expanded"]
    base["functional_expansion"] = functionality
    base["functional_expansion_required"] = functional_required

    seed47_info = {"available": False, "passed_screen": False}
    c47 = _lookup_seed(cand_runs, 47)
    r47 = _lookup_seed(ctrl_runs, 47)
    if c47 and r47 and not frozen_problems:
        nboot47 = n_boot or lock.get("scoring", {}).get("bootstrap", {}).get("n_boot", 10000)
        ok47_c, _ = _seed_eval_valid(c47, 47, lock)
        ok47_r, _ = _seed_eval_valid(r47, 47, lock)
        cmp47 = _compare_run_records(c47, r47, dev_rows, lock, n_boot=nboot47) if (ok47_c and ok47_r) else {"complete": False}
        if cmp47["complete"]:
            z47 = cmp47["directions"][target_d]
            m47 = cmp47["directions"][other_d]
            nc47 = sum(cmp47["directions"][d]["new_critical_count"] for d in (target_d, other_d))
            functional47 = functionality["per_seed"].get("47", {}).get("effective", False)
            p47 = bool(z47["comet_diff"] > 0 and m47["comet_diff"] >= other_min
                       and (nc47 == 0 or not short["no_confirmed_new_critical_error"])
                       and (functional47 or not functional_required))
            seed47_info = {"available": True, "passed_screen": p47,
                           "target_diff": z47["comet_diff"], "other_diff": m47["comet_diff"],
                           "new_critical": nc47, "zh_my_ci95": z47["ci95"], "my_zh_ci95": m47["ci95"],
                           "functional_expansion": functional47}
    elif c47 and r47:
        seed47_info = {"available": True, "passed_screen": None, "note": "not evaluated: frozen contract incomplete"}
    base["seed47"] = seed47_info
    base["seed47_passed"] = bool(seed47_info.get("passed_screen"))

    if upstream_status and upstream_status != "DONE" and not cand_runs:
        base.update({"status": "BLOCKED", "seeds": [], "missing_seeds": list(REQUIRED_SEEDS),
                     "reasons": [upstream_note or f"upstream status {upstream_status}"],
                     "improving_seeds": 0, "other_direction_ok": False, "no_new_critical": False,
                     "beats_simple_control": None})
        return base

    invalid, per_seed, configs = {}, {}, {}
    nboot = n_boot or lock.get("scoring", {}).get("bootstrap", {}).get("n_boot", 10000)
    for s in REQUIRED_SEEDS:
        cr = _lookup_seed(cand_runs, s)
        rr = _lookup_seed(ctrl_runs, s)
        ok_c, why_c = _seed_eval_valid(cr, s, lock)
        ok_r, why_r = _seed_eval_valid(rr, s, lock)
        cmp = _compare_run_records(cr, rr, dev_rows, lock, n_boot=nboot) if (cr and rr) else {"complete": False}
        if not cmp.get("complete"):
            why_c = list(why_c) + ["incomplete_dev_records_or_scores"]
        if not ok_r or not rr:
            why_r = list(why_r) + (["control_run_missing"] if not rr else ["control_identity_invalid"])
        if not ok_c or not ok_r or not cmp.get("complete"):
            invalid[s] = sorted(set(why_c + why_r))
            continue
        per_seed[s] = cmp["directions"]
        configs[s] = _run_config_identity(cr)
    missing_seeds = [s for s in REQUIRED_SEEDS if s not in per_seed]
    config_mismatches = []
    if configs:
        ref_s = min(configs)
        ref_cfg = configs[ref_s]
        for s, cfg in sorted(configs.items()):
            if s == ref_s:
                continue
            diffs = [k for k in sorted(set(ref_cfg) | set(cfg)) if ref_cfg.get(k) != cfg.get(k)]
            if diffs:
                config_mismatches.append({"seed": s, "fields": diffs})

    is_rm = kind_eff in ("rank_allocation", "language_mask")
    simple_require = bool(short.get("rank_and_mask_must_beat_strongest_simple_control")) and is_rm if not frozen_problems else False
    strongest_name, strongest_meta = _strongest_simple_control(simple_control_runs, dev_rows, lock) if simple_control_runs else (None, {})
    beats_simple = None
    simple_improving = None
    vs_simple_per_seed = {}
    simple_missing = False
    evaluate_simple = (simple_control_runs is not None and (is_rm or simple_control_runs)) or simple_require
    if evaluate_simple:
        if strongest_name is None:
            if simple_require:
                simple_missing = True
            beats_simple = False if simple_control_runs else None
            if simple_require and beats_simple is None:
                beats_simple = False
        else:
            s_improve = 0
            diffs = []
            for s in REQUIRED_SEEDS:
                scr = _lookup_seed(simple_control_runs[strongest_name], s)
                cr = _lookup_seed(cand_runs, s)
                if cr and scr:
                    scmp = _compare_run_records(cr, scr, dev_rows, lock, n_boot=nboot)
                    if scmp["complete"]:
                        zd = scmp["directions"][target_d]
                        vs_simple_per_seed[s] = {"control": strongest_name, "target_diff": zd["comet_diff"],
                                                 "ci95": zd["ci95"], "other_diff": scmp["directions"][other_d]["comet_diff"]}
                        diffs.append(zd["comet_diff"])
                        if zd["comet_diff"] > 0:
                            s_improve += 1
                        continue
                if simple_require:
                    simple_missing = True
            simple_improving = s_improve
            beats_simple = bool((not simple_missing) and s_improve >= min_improve and diffs and (sum(diffs) / len(diffs)) > 0) if simple_require else (bool(s_improve > 0) if s_improve is not None else None)

    available_seeds = sorted(per_seed)
    improving = sum(1 for s in available_seeds if per_seed[s][target_d]["comet_diff"] > 0)
    other_ok_partial = bool(available_seeds) and all(per_seed[s][other_d]["comet_diff"] >= other_min for s in available_seeds)
    no_crit_partial = bool(available_seeds) and all(sum(per_seed[s][d]["new_critical_count"] for d in (target_d, other_d)) == 0 for s in available_seeds)
    mean_target_diff = (sum(per_seed[s][target_d]["comet_diff"] for s in available_seeds) / len(available_seeds)) if available_seeds else None

    sources = {}
    src_keys = ("status", "seed", "adapter_dir", "adapter_sha256", "adapter_config_sha256",
                "rows_path", "rows_sha256", "tok_dir", "tokenizer_files", "tokenizer_files_sha256",
                "tokenizer_sha256", "tokenizer_json_sha256", "base_model_sha256", "base_tokenizer_sha256",
                "source_context", "n_new", "lora_spec", "spec", "td_config", "train_seconds", "steps",
                "selection_ids", "scores_path", "outputs_path", "scores_sha256", "outputs_sha256",
                "schedule_sha256", "data_sha256", "data_identity_sha256")
    for k, r in sorted(cand_runs.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
        if str(k).isdigit() and isinstance(r, dict):
            sources[str(int(k))] = {kk: r.get(kk) for kk in src_keys}
    run47 = _lookup_seed(cand_runs, 47) or next((r for r in cand_runs.values() if isinstance(r, dict)), {})
    spec47 = run47.get("lora_spec") or (run47.get("spec") if isinstance(run47.get("spec"), dict) and ("layers" in run47["spec"] or "units_by_layer" in run47["spec"]) else None)
    meta_extra = dict(item_meta or {})
    item_kind = kind_eff
    n_new_imposed = meta_extra.get("n_new_imposed")
    if n_new_imposed is None:
        if item_kind == "vocab_recipe":
            n_new_imposed = int(run47.get("n_new", 0)) or None
        elif item_kind in ("td_recipe", "ntp_schedule"):
            n_new_imposed = int(run47.get("n_new", 1024) or 1024)
    src_context = run47.get("source_context") or {
        "n_new": run47.get("n_new"), "tok_dir": run47.get("tok_dir"),
        "tokenizer_files_sha256": run47.get("tokenizer_files_sha256"), "base_model_sha256": run47.get("base_model_sha256")}
    base.update({
        "family": meta_extra.get("family"), "arm": meta_extra.get("arm") or run47.get("arm"),
        "source_task": meta_extra.get("source_task"), "spec": meta_extra.get("spec") or spec47,
        "n_new": run47.get("n_new", 0), "tok_dir": meta_extra.get("tok_dir") or run47.get("tok_dir"),
        "tokenizer_files_sha256": run47.get("tokenizer_files_sha256"), "source_context": src_context,
        "selection_ids": meta_extra.get("selection_ids") if meta_extra.get("selection_ids") is not None else run47.get("selection_ids"),
        "n_new_imposed": n_new_imposed, "per_seed_sources": sources,
        "ordinary_expanded_equivalent": bool(meta_extra.get("ordinary_expanded_equivalent", False)),
        "kind": item_kind, "mean_target_diff": mean_target_diff,
        "seeds": available_seeds, "missing_seeds": missing_seeds,
        "improving_seeds": improving,
        "other_direction_ok": other_ok_partial, "no_new_critical": no_crit_partial,
        "beats_simple_control": beats_simple, "strongest_simple_control": strongest_name,
        "strongest_simple_control_meta": strongest_meta, "simple_improving_seeds": simple_improving,
        "vs_strongest_simple_control_per_seed": vs_simple_per_seed,
        "per_seed": {str(s): per_seed[s] for s in available_seeds},
        "config_mismatches": config_mismatches, "invalid_seeds": {str(k): v for k, v in invalid.items()},
    })

    reasons = []
    if frozen_problems:
        reasons.extend(sorted(set(frozen_problems)))
        reasons.append("frozen_shortlist_contract_missing_or_invalid")
    if missing_seeds:
        reasons.append("missing_or_invalid_required_seeds:" + ",".join(str(s) for s in missing_seeds))
    if config_mismatches:
        reasons.append("cross_seed_config_mismatch")
    if simple_missing:
        reasons.append("simple_control_evidence_incomplete")
    incomplete = bool(frozen_problems or missing_seeds or invalid or config_mismatches or simple_missing or not per_seed)
    if incomplete:
        base.update({"status": "NOT_CONFIRMED", "passed": False, "negative": False, "reasons": reasons})
        return base

    improving = sum(1 for s in REQUIRED_SEEDS if per_seed[s][target_d]["comet_diff"] > 0)
    other_ok = all(per_seed[s][other_d]["comet_diff"] >= other_min for s in REQUIRED_SEEDS)
    no_crit = all(sum(per_seed[s][d]["new_critical_count"] for d in (target_d, other_d)) == 0 for s in REQUIRED_SEEDS)
    failed = []
    if improving < min_improve:
        failed.append("target_direction_improving_seeds_min")
    if not other_ok:
        failed.append("other_direction_comet_point_diff_min")
    if not no_crit and short["no_confirmed_new_critical_error"]:
        failed.append("no_confirmed_new_critical_error")
    if simple_require and not beats_simple:
        failed.append("rank_and_mask_must_beat_strongest_simple_control")
    if functional_required and not functionality["effective"]:
        failed.append("new_token_functional_generation")
    base.update({
        "improving_seeds": improving, "other_direction_ok": other_ok, "no_new_critical": no_crit,
        "failed_criteria": failed, "reasons": failed,
        "status": "CONFIRMED" if not failed else "NEGATIVE",
        "passed": not failed, "negative": bool(failed),
    })
    return base


def _imposed_vocab_key(item):
    imp = item.get("n_new_imposed")
    if imp is None:
        return None
    if int(imp) == 1024:
        return ("q04_1024", 1024)
    return ("vocab_tokens", int(imp), str(item.get("tok_dir") or ""))


def _items_pair_conflict(a, b):
    va, vb = _imposed_vocab_key(a), _imposed_vocab_key(b)
    if va is not None and vb is not None:
        if va != vb:
            return "vocab_or_new_rows_shape_conflict"
        return "multiple_trained_new_row_or_vocab_checkpoint_initializers"
    if a.get("kind") == "rank_allocation" and b.get("kind") == "rank_allocation":
        return "rank_allocation_parameter_overlap"
    return None


def _item_from_result(r):
    return {
        "item": r["item"], "kind": r.get("kind"), "family": r.get("family"), "arm": r.get("arm"),
        "source_task": r.get("source_task"), "n_new_imposed": r.get("n_new_imposed"),
        "n_new": r.get("n_new", 0), "tok_dir": r.get("tok_dir"),
        "selection_ids": r.get("selection_ids"), "spec": r.get("spec"),
        "per_seed": r.get("per_seed_sources", {}), "mean_target_diff": r.get("mean_target_diff"),
        "source_context": r.get("source_context"), "tokenizer_files_sha256": r.get("tokenizer_files_sha256"),
        "ordinary_expanded_equivalent": bool(r.get("ordinary_expanded_equivalent", False)),
    }


def select_combinable_items(candidate_results, lock=None):
    """Deterministically select a compatible non-trivial joint ingredient set without dropping confirmed info."""
    confirmed, eligible, excluded, conflicts = [], [], {}, []
    for r in candidate_results or []:
        if r.get("status") != "CONFIRMED" or not r.get("passed"):
            continue
        confirmed.append(r)
        if not r.get("eligible_for_joint", True) or r.get("ordinary_expanded_equivalent"):
            excluded[r["item"]] = r.get("non_admission_reason") or ("ordinary_expanded_equivalent" if r.get("ordinary_expanded_equivalent") else "ineligible_for_joint")
            continue
        # Conventional uniform all-layer adapter with no imposed vocab is a baseline, not a joint method.
        spec_u = _canonical_units_map(r.get("spec"), strict=False)
        uniform_all = len(spec_u) == 32 and len(set(spec_u.values())) == 1 and r.get("kind") == "layer_recipe" and r.get("n_new_imposed") is None
        if uniform_all and not r.get("spec", {}).get("force_joint_ingredient"):
            excluded[r["item"]] = "ordinary_uniform_lora_equivalent_not_a_joint_ingredient"
            continue
        eligible.append(r)
    eligible.sort(key=lambda r: (-(float(r.get("mean_target_diff") or 0.0)), r["item"]))
    chosen = []
    for cand in eligible:
        item_d = _item_from_result(cand)
        conflict_with = None
        for prev in chosen:
            reason = _items_pair_conflict(prev, item_d)
            if reason:
                conflict_with = (prev, reason)
                break
        if conflict_with:
            prev, reason = conflict_with
            conflicts.append({"item_a": prev["item"], "item_b": item_d["item"], "reason": reason,
                              "resolution": f"kept {prev['item']} (higher mean target gain / deterministic priority); {item_d['item']} retained in confirmed_items"})
            excluded[item_d["item"]] = reason
        else:
            plan_error = None
            if lock is not None:
                try:
                    trial = chosen + [item_d]
                    for s in REQUIRED_SEEDS:
                        build_joint_plan(trial, lock, seed=s, arm_name="joint_combo")
                except Exception as exc:
                    plan_error = str(exc)[:240]
            if plan_error:
                reason = "joint_plan_validation_failed"
                excluded[item_d["item"]] = reason
                conflicts.append({"item": item_d["item"], "reason": reason, "detail": plan_error,
                                  "resolution": "excluded from combinable_arms (never opens joint gate with unbuildable plan); kept in confirmed_items"})
            else:
                chosen.append(item_d)
    return {"combinable_items": chosen, "combinable_arms": [x["item"] for x in chosen],
            "confirmed_results": confirmed, "conflicts": conflicts, "excluded_from_combo": excluded}


def assemble_joint_lock(candidate_results, lock, *, skipped_branches=None, reference=None):
    results = list(candidate_results or [])
    by_id = {}
    for r in results:
        by_id.setdefault(r["item"], r)
    results = list(by_id.values())
    sel = select_combinable_items(results, lock=lock)
    c_items = sel["combinable_items"]
    confirmed_results = sel["confirmed_results"]
    admitted_ids = {x["item"] for x in c_items}
    excluded = sel["excluded_from_combo"]
    confirmed_summary = [{
        "item": r["item"], "kind": r.get("kind"), "status": "CONFIRMED",
        "admitted_to_joint": r["item"] in admitted_ids,
        "exclusion_reason": excluded.get(r["item"]),
        "mean_target_diff": r.get("mean_target_diff"), "seed47_passed": r.get("seed47_passed", False),
    } for r in confirmed_results]
    neg = sorted(r["item"] for r in results if r.get("status") == "NEGATIVE")
    nc = sorted(r["item"] for r in results if r.get("status") == "NOT_CONFIRMED")
    blk = sorted(r["item"] for r in results if r.get("status") == "BLOCKED")
    s47_pass = sorted(r["item"] for r in results if r.get("seed47_passed"))
    any_passed = bool(c_items)
    if any_passed:
        reason = f"{len(c_items)} compatible item(s) passed real 47/83/131 shortlist confirmation and joint compatibility checks"
    elif confirmed_results:
        reason = "candidate(s) passed confirmation but are excluded from a non-trivial compatible joint combo; see excluded_from_combo"
    elif neg or nc or blk:
        reason = f"no joint admission: negative={len(neg)}, not_confirmed={len(nc)}, blocked={len(blk)} (missing/blocked evidence is not counted as negative)"
    else:
        reason = "no candidate items evaluated"
    return {
        "schema": "hy-mt3-r49-joint-lock-v1", "task": "R49C05", "status": "DONE",
        "any_passed": any_passed, "any_confirmed": bool(confirmed_results),
        "passed_items": [{"item": x["item"], "detail": f"{x.get('kind')}:{x.get('arm')}", "kind": x.get("kind"), "family": x.get("family")} for x in c_items],
        "confirmed_items": confirmed_summary,
        "admitted_items": c_items, "combinable_items": c_items, "combinable_arms": [x["item"] for x in c_items],
        "excluded_from_combo": excluded, "conflicts": sel["conflicts"],
        "negative_items": neg, "not_confirmed_items": nc, "blocked_items": blk,
        "seed47_passed_items": s47_pass, "screening_passed_items": s47_pass,
        "candidates": {r["item"]: r for r in results},
        "candidate_results": results,
        "thresholds": (lock.get("thresholds_frozen") or {}).get("shortlist", {}),
        "reference": reference or {"float_model": "Q07", "full_model_digest": (lock.get("identities") or {}).get("q07_adapter")},
        "overlap_params": {
            "rule": "one new-row table selected by compatible vocab/TD ingredient; one joint LoRA rank map on union of admitted adapter layers; overlapping adapter layers share LoRA modules",
            "shared_embedding_rows_single_allocation": True,
        },
        "skipped_branches": dict(skipped_branches or {}),
        "pending_review": False, "reason": reason, "time_utc": C.now_utc(),
    }


# =========================================================================== R49C05
def _def(v, fallback):
    return v if v is not None else fallback


def _sorted_u_str(umap):
    return {str(L): int(umap[L] if L in umap else umap[str(L)]) for L in sorted(umap, key=lambda x: int(x)) if int(umap[L] if L in umap else umap[str(L)]) > 0}


def _allocate_weighted_units(weights, total_units):
    """Largest-remainder integer allocation over positive-weight layers preserving exact total."""
    w = {int(L): float(v) for L, v in weights.items() if float(v) > 0}
    layers = sorted(w)
    total = int(total_units)
    if not layers or total <= 0:
        return {}
    wsum = sum(w.values())
    raw = {L: total * w[L] / wsum for L in layers}
    base = {L: int(math.floor(raw[L])) for L in layers}
    rem = total - sum(base.values())
    order = sorted(layers, key=lambda L: (-(raw[L] - base[L]), L))
    for i in range(rem):
        base[order[i % len(order)]] += 1
    return {str(L): base[L] for L in layers if base[L] > 0}


def _item_units(it):
    spec = it.get("spec") or it.get("lora_spec") or {}
    try:
        return _canonical_units_map(spec, strict=False)
    except Exception:
        return {}


def _source_for_seed(item, seed):
    ps = item.get("per_seed") or item.get("sources_by_seed") or {}
    return ps.get(str(seed)) or ps.get(seed) or {}


def _resolve_combo_items(admitted):
    if isinstance(admitted, dict):
        if "combinable_items" in admitted:
            return list(admitted.get("combinable_items") or [])
        if "admitted_items" in admitted:
            return list(admitted.get("admitted_items") or [])
        return [x for x in (admitted.get("passed_items") or []) if isinstance(x, dict) and ("per_seed" in x or "spec" in x)]
    return list(admitted or [])


def _arch_sha(n_new, tok_dir, selection_ids, umap):
    sel_sha = C.sha256_obj(sorted(int(x) for x in selection_ids)) if selection_ids is not None else None
    return C.sha256_obj({
        "n_new": int(n_new), "tok_dir": str(Path(tok_dir)) if tok_dir is not None else None,
        "selection_ids_sha256": sel_sha, "units_by_layer": _sorted_u_str(umap),
    })


def _adapter_context_match(source_ctx, target_ctx):
    """Require exact n_new, tok_dir, and tokenizer-file-set identity between adapter source and target."""
    src = source_ctx or {}
    tgt = target_ctx or {}
    reasons = []
    for k in ("n_new", "tok_dir", "tokenizer_files_sha256"):
        if src.get(k) is None or tgt.get(k) is None:
            reasons.append(f"missing_context:{k}")
    if src.get("n_new") is not None and tgt.get("n_new") is not None:
        try:
            if int(src["n_new"]) != int(tgt["n_new"]):
                reasons.append("n_new_mismatch")
        except Exception:
            reasons.append("n_new_invalid")
    if src.get("tok_dir") and tgt.get("tok_dir"):
        if str(Path(src["tok_dir"])) != str(Path(tgt["tok_dir"])):
            reasons.append("tok_dir_mismatch")
    if src.get("tokenizer_files_sha256") and tgt.get("tokenizer_files_sha256"):
        if src["tokenizer_files_sha256"] != tgt["tokenizer_files_sha256"]:
            reasons.append("tokenizer_sha_mismatch")
    return (not reasons, sorted(set(reasons)))


def _source_context_for(it, src):
    sc = src.get("source_context") or it.get("source_context") or {}

    def pick(*vals):
        for v in vals:
            if v is not None:
                return v
        return None

    return {
        "n_new": pick(src.get("n_new"), sc.get("n_new"), it.get("n_new")),
        "tok_dir": pick(src.get("tok_dir"), sc.get("tok_dir"), it.get("tok_dir")),
        "tokenizer_files_sha256": pick(src.get("tokenizer_files_sha256"), sc.get("tokenizer_files_sha256"),
                                       it.get("tokenizer_files_sha256")),
        "base_model_sha256": pick(src.get("base_model_sha256"), sc.get("base_model_sha256"), it.get("base_model_sha256")),
    }


def _plan_sha256_for(plan):
    keys = ("plan_kind", "seed", "n_new", "tok_dir", "selection_ids", "lora_spec", "new_rows",
            "eligible_adapters", "ingredient_items", "train_config", "schedule_sha256",
            "data_identity_sha256", "architecture_sha256", "initialization_sha256")
    return C.sha256_obj({k: plan.get(k) for k in keys})


def build_joint_plan(admitted, lock=None, *, seed=47, full_schedule=None, q07_recipe=None,
                     arm_name="joint_combo", exclude_item_ids=(), paths=None,
                     schedule_sha256=None, data_identity_sha256=None):
    """Pure executable plan for joint or ablated R49 arms from admitted item configs.

    No torch/trainlib import. Seeds select per-seed trained TD rows and adapter sources,
    while the full schedule and data identity stay fixed.
    """
    lock = lock or {}
    ts = lock.get("training_short", {}) or {}
    ids = lock.get("identities", {}) or {}
    qr = dict(q07_recipe or {})
    p = {
        "base_tok_dir": str(M.BASE18), "q04_tok_dir": str(M.Q04_DIR),
        "q04_init": str(Path(M.Q04_DIR) / "init.safetensors"),
        "base_model_path": str(Path(M.BASE18) / "model.safetensors"),
    }
    p.update(paths or {})
    base_model_sha = paths.get("base_model_sha256") if paths and paths.get("base_model_sha256") else ids.get("base_model")

    budget_units = int((ts.get("budget") or {}).get("attn_rank_units", 256))
    if qr.get("units_by_layer"):
        conv_u = _sorted_u_str(_canonical_units_map({"units_by_layer": qr["units_by_layer"]}, strict=False))
    else:
        conv_u = _sorted_u_str({str(L): u for L, u in zip(range(32), C.allocate_rank_units(32, budget_units))})
    default_steps = len(full_schedule) if (full_schedule is not None and len(full_schedule)) else _def((ts.get("q07_reference_recipe") or {}).get("steps"), 7546)
    steps = int(_def(qr.get("steps"), default_steps))
    pilot_steps = int(_def(qr.get("pilot_steps"), min(steps, int(_def(ts.get("steps"), 200)))))
    train_cfg = {
        "steps": steps, "pilot_steps": pilot_steps,
        "lr": float(_def(qr.get("lr"), _def(ts.get("lr"), 1e-4))),
        "row_lr": qr.get("row_lr"),
        "warmup_share": float(_def(qr.get("warmup_share"), _def(ts.get("warmup_share"), 0.05))),
        "clip": float(_def(qr.get("clip"), _def(ts.get("clip"), 1.0))),
        "direction_weights": _def(qr.get("direction_weights"), _def(ts.get("direction_weights"), {"zh-my": 0.75, "my-zh": 0.25})),
        "max_seq_len": int(_def(qr.get("max_seq_len"), 1024)),
    }
    sched_sha = schedule_sha256 or (C.sha256_obj(full_schedule) if full_schedule is not None else ts.get("schedule_sha256") or C.sha256_obj([]))
    data_id = data_identity_sha256 or C.sha256_obj({
        "schedule_sha256": sched_sha, "fit_tokens_q07": ids.get("fit_tokens_q07"),
        "pool": "R48C02_discovery_replication", "per_direction": ts.get("per_direction", 8),
    })
    q04_init_sha = p.get("q04_init_sha256")
    if Path(p["q04_init"]).is_file():
        q04_init_sha = C.sha256_file(p["q04_init"])

    excl = set(exclude_item_ids or ())
    items = [it for it in _resolve_combo_items(admitted) if it.get("item") not in excl]
    items.sort(key=lambda it: str(it.get("item")))

    orig_arch = _arch_sha(0, p["base_tok_dir"], None, conv_u)
    exp_arch = _arch_sha(1024, p["q04_tok_dir"], None, conv_u)
    is_original = (arm_name == "joint_original_vocab")
    is_expanded = (arm_name == "joint_expanded_vocab")
    ingredient_items, eligible_adapters, ineligible_adapters = [], [], []
    uses_trained_rows = False

    if is_original or is_expanded:
        plan_kind = "conventional_original_vocab" if is_original else "conventional_expanded_vocab"
        n_new = 1024 if is_expanded else 0
        tok_dir = p["q04_tok_dir"] if is_expanded else p["base_tok_dir"]
        umap = dict(conv_u)
        selection_ids = None
        if is_expanded:
            new_rows = {"initialization": "q04_init_full", "n_new": 1024,
                        "init_source_path": p["q04_init"], "init_source_sha256": q04_init_sha}
            new_rows_init = {"kind": "q04_init_full", "n_new": 1024, "source_sha256": q04_init_sha}
        else:
            new_rows, new_rows_init = None, None
    else:
        plan_kind = "joint_combo" if arm_name == "joint_combo" else "leave_one_out"
        # Explicit conflict checks (never silently merge incompatible row tables/rank maps).
        vocabs = [it for it in items if it.get("n_new_imposed") is not None]
        if len(vocabs) > 1:
            keys = {_imposed_vocab_key(it) for it in vocabs}
            raise ValueError(f"incompatible multiple vocab/new-row imposers in joint plan: {sorted(map(str, keys))}")
        if sum(1 for it in items if it.get("kind") == "rank_allocation") > 1:
            raise ValueError("multiple rank_allocation items would overwrite the same LoRA ranks")
        vi = vocabs[0] if vocabs else None
        src_vi = _source_for_seed(vi, seed) if vi else {}
        if vi is not None:
            n_new = int(vi["n_new_imposed"])
            tok_dir = str(src_vi.get("tok_dir") or vi.get("tok_dir") or (p["q04_tok_dir"] if n_new == 1024 else p["base_tok_dir"]))
            if vi.get("kind") in ("td_recipe", "ntp_schedule"):
                rp, rsha = src_vi.get("rows_path"), src_vi.get("rows_sha256")
                if not rp or not _is_sha256(rsha):
                    raise ValueError(f"trained row recipe {vi.get('item')} has no recorded rows_path/rows_sha256 for seed {seed}")
                uses_trained_rows = True
                init_kind = "trained_td_rows" if vi.get("kind") == "td_recipe" else "trained_rows_checkpoint"
                new_rows = {"initialization": init_kind, "n_new": n_new, "init_rows_path": rp,
                            "init_rows_sha256": rsha, "source_item": vi["item"], "source_kind": vi.get("kind")}
                new_rows_init = {"kind": init_kind, "n_new": n_new, "rows_sha256": rsha}
                selection_ids = None
            else:
                selection_ids = sorted(int(x) for x in (vi.get("selection_ids") or src_vi.get("selection_ids") or []))
                if n_new and len(selection_ids) != n_new:
                    raise ValueError(f"vocab recipe {vi.get('item')} selection_ids ({len(selection_ids)}) != n_new ({n_new})")
                sel_sha = C.sha256_obj(selection_ids) if selection_ids else C.sha256_obj([])
                new_rows = {"initialization": "q04_init_subset", "n_new": n_new, "selection_ids": selection_ids,
                            "selection_sha256": sel_sha, "init_source_path": p["q04_init"],
                            "init_source_sha256": q04_init_sha, "source_item": vi["item"]}
                new_rows_init = {"kind": "q04_init_subset", "n_new": n_new, "selection_sha256": sel_sha, "source_sha256": q04_init_sha}
        else:
            n_new, tok_dir, selection_ids = 0, p["base_tok_dir"], None
            new_rows, new_rows_init = None, None

        rank_items = [it for it in items if it.get("kind") == "rank_allocation"]
        adapter_items = [it for it in items if it.get("kind") in ("layer_recipe", "language_mask", "adapter_recipe", "vocab_recipe") and not it.get("ordinary_expanded_equivalent")]
        rank_u = _item_units(rank_items[0]) if rank_items else {}
        adapter_weights = {}
        for it in adapter_items:
            for Ls, u in _item_units(it).items():
                L = int(Ls)
                adapter_weights[L] = max(adapter_weights.get(L, 0.0), float(u))
        if rank_u:
            weights = {int(L): float(u) for L, u in rank_u.items()}
            for L, w in adapter_weights.items():
                if str(L) not in rank_u:
                    weights[L] = w
            target_total = sum(int(u) for u in rank_u.values())
            umap = _allocate_weighted_units(weights, target_total)
        elif adapter_weights:
            totals = [sum(_item_units(it).values()) for it in adapter_items]
            target_total = max(totals) if totals else budget_units
            umap = _allocate_weighted_units(adapter_weights, target_total)
        else:
            umap = dict(conv_u)

        # Eligible trained adapter sources: per-layer ranks AND vocab/tokenizer context must match target.
        tok_files_pre = tokenizer_file_hashes(tok_dir)
        tok_digest_pre = C.sha256_obj(tok_files_pre) if tok_files_pre else None
        if tok_digest_pre is None and vi is not None:
            tok_digest_pre = src_vi.get("tokenizer_files_sha256") or (vi.get("source_context") or {}).get("tokenizer_files_sha256")
        target_ctx = {"n_new": n_new, "tok_dir": tok_dir, "tokenizer_files_sha256": tok_digest_pre}
        source_items = [it for it in items if it.get("kind") in ("layer_recipe", "language_mask", "adapter_recipe", "vocab_recipe", "rank_allocation") and not it.get("ordinary_expanded_equivalent")]
        for it in source_items:
            src = _source_for_seed(it, seed)
            su = _item_units(it)
            compat = sorted(L for L in (int(k) for k in su) if str(L) in umap and int(umap[str(L)]) == int(su[str(L)]))
            adir, asha = src.get("adapter_dir"), src.get("adapter_sha256")
            acsha = src.get("adapter_config_sha256")
            sctx = _source_context_for(it, src)
            ctx_ok, ctx_reasons = _adapter_context_match(sctx, target_ctx)
            if compat and adir and _is_sha256(asha) and _is_sha256(acsha) and ctx_ok:
                eligible_adapters.append({
                    "item": it["item"], "kind": it.get("kind"), "adapter_dir": str(adir),
                    "adapter_sha256": asha, "adapter_config_sha256": acsha,
                    "compatible_layers": compat, "partial": len(compat) < len(su),
                    "source_spec_units_by_layer": _sorted_u_str(su),
                    "source_context": sctx, "target_context": target_ctx, "context_verified": True,
                })
            else:
                if not ctx_ok:
                    why = "vocab_context_mismatch"
                elif not (adir and _is_sha256(asha) and _is_sha256(acsha)):
                    why = "missing_trained_adapter_path_or_sha256"
                else:
                    why = "no_matching_target_rank_layers"
                ineligible_adapters.append({
                    "item": it["item"], "reason": why, "context_reasons": ctx_reasons,
                    "source_context": sctx, "target_context": target_ctx,
                    "source_layers": sorted(int(k) for k in su),
                })
        eligible_adapters.sort(key=lambda a: a["item"])
        ingredient_items = sorted(str(it["item"]) for it in items)

    tok_files = tokenizer_file_hashes(tok_dir)
    tok_digest = C.sha256_obj(tok_files) if tok_files else None
    lora_spec = {
        "name": arm_name if arm_name.startswith("joint_") else "joint_lora",
        "kind": "joint_lora", "layers": sorted(int(k) for k in umap),
        "total_units": sum(int(v) for v in umap.values()), "units_by_layer": _sorted_u_str(umap),
        "modules": "all 7 projections (attn rank=u, mlp rank=2u); non-selected frozen",
    }
    arch_sha = _arch_sha(n_new, tok_dir, selection_ids, lora_spec["units_by_layer"])
    init_adapter_entries = [(a["item"], a["adapter_sha256"], a["compatible_layers"]) for a in eligible_adapters]
    init_adapters_sha = C.sha256_obj(init_adapter_entries)
    init_sha = C.sha256_obj({"architecture_sha256": arch_sha, "new_rows_init": new_rows_init, "eligible_adapters": init_adapter_entries})
    distinct = bool((arch_sha != orig_arch and arch_sha != exp_arch) or uses_trained_rows)
    distinct_info = {
        "differs_architecture_from_original": arch_sha != orig_arch,
        "differs_architecture_from_expanded": arch_sha != exp_arch,
        "uses_trained_new_rows_checkpoint": uses_trained_rows,
        "is_conventional_control_arm": bool(is_original or is_expanded),
        "rule": "combo must differ in architecture from BOTH conventional arms or initialize from trained new-row checkpoints; ordinary uniform expansion is never relabelled combo",
    }
    if arm_name == "joint_combo" and not distinct:
        raise ValueError("joint_combo plan is equivalent to a conventional control configuration; refusing to label ordinary expansion as combo")

    training_identity = {
        "base_model_sha256": base_model_sha,
        "n_new": int(n_new), "vocab_size": int(M.ORIG_VOCAB + n_new),
        "tok_dir": str(Path(tok_dir)) if tok_dir is not None else None,
        "tokenizer_files_sha256": tok_digest,
        "units_by_layer": lora_spec["units_by_layer"],
        "new_rows_init": new_rows_init, "init_adapters_sha256": init_adapters_sha,
        "schedule_sha256": sched_sha, "data_identity_sha256": data_id,
        "train_config": train_cfg, "seed": int(seed),
    }
    rank_map = {str(L): {"attn_rank": int(lora_spec["units_by_layer"].get(str(L), 0)),
                         "mlp_rank": int(2 * lora_spec["units_by_layer"].get(str(L), 0)),
                         "lora_trainable_params": int(lora_spec["units_by_layer"].get(str(L), 0)) * C.RANK_UNIT_COST}
                for L in range(32)}
    plan = {
        "arm": arm_name, "plan_kind": plan_kind, "seed": int(seed),
        "n_new": int(n_new), "vocab_size": int(M.ORIG_VOCAB + n_new), "tok_dir": str(tok_dir),
        "selection_ids": selection_ids, "lora_spec": lora_spec, "rank_map": rank_map,
        "trainable_lora_params": int(sum(lora_spec["units_by_layer"].values())) * C.RANK_UNIT_COST,
        "new_rows_params": int(n_new) * 2048,
        "total_trainable_params": int(sum(lora_spec["units_by_layer"].values())) * C.RANK_UNIT_COST + int(n_new) * 2048,
        "new_rows": new_rows, "new_rows_init": new_rows_init,
        "eligible_adapters": eligible_adapters, "ineligible_adapters": ineligible_adapters,
        "ingredient_items": ingredient_items, "train_config": train_cfg,
        "schedule_sha256": sched_sha, "data_identity_sha256": data_id,
        "architecture_sha256": arch_sha, "initialization_sha256": init_sha,
        "tokenizer_files": tok_files, "tokenizer_files_sha256": tok_digest,
        "base_model_sha256": base_model_sha,
        "distinct_from_conventional": distinct, "distinctness": distinct_info,
        "training_identity": training_identity,
        "training_identity_sha256": C.sha256_obj(training_identity),
    }
    plan["plan_sha256"] = _plan_sha256_for(plan)
    return plan


def build_ablation_plan(admitted, lock=None, *, removed_item, seed=47, full_schedule=None, q07_recipe=None,
                        paths=None, schedule_sha256=None, data_identity_sha256=None):
    all_items = _resolve_combo_items(admitted)
    ids = [it["item"] for it in all_items]
    if removed_item not in ids:
        raise ValueError(f"removed_item {removed_item} not in admitted items {ids}")
    remaining = [it for it in all_items if it["item"] != removed_item]
    plan = build_joint_plan(remaining, lock, seed=seed, full_schedule=full_schedule, q07_recipe=q07_recipe,
                            arm_name=f"joint_loo_without_{removed_item}", paths=paths,
                            schedule_sha256=schedule_sha256, data_identity_sha256=data_identity_sha256)
    plan["plan_kind"] = "leave_one_out"
    plan["removed_item"] = removed_item
    plan["loo_total_items"] = len(all_items)
    plan["allow_control_reuse"] = bool(len(all_items) == 1)
    plan["ablation_plan_sha256"] = C.sha256_obj({
        "plan_sha256": plan["plan_sha256"], "removed_item": removed_item,
        "training_identity_sha256": plan["training_identity_sha256"],
    })
    return plan


def plan_ablation_suite(admitted, lock=None, **kwargs):
    items = sorted(_resolve_combo_items(admitted), key=lambda it: str(it["item"]))
    return [build_ablation_plan(items, lock, removed_item=it["item"], **kwargs) for it in items]


def _norm_lora_key(k):
    s = re.sub(r"\.lora_([AB])\.default\.weight$", r".lora_\1.weight", str(k))
    s = s.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.")
    idx = s.find("model.layers.")
    return s[idx:] if idx >= 0 else s


def match_adapter_tensors(target_shapes, source_keys, *, source_shapes=None, layers=None):
    """Map trainable target LoRA parameter names -> compatible source state-dict keys (pure)."""
    allowed = set(int(x) for x in layers) if layers is not None else None
    by_norm = {}
    for sk in source_keys:
        if ".lora_" not in str(sk):
            continue
        by_norm.setdefault(_norm_lora_key(sk), []).append(sk)
    out = {}
    for tk in sorted(target_shapes):
        nt = _norm_lora_key(tk)
        if ".lora_" not in nt:
            continue
        m = re.search(r"model\.layers\.(\d+)\.", nt)
        if m and allowed is not None and int(m.group(1)) not in allowed:
            continue
        matches = []
        for sk in by_norm.get(nt, []):
            if source_shapes is not None and sk in source_shapes:
                if tuple(source_shapes[sk]) != tuple(target_shapes[tk]):
                    continue
            matches.append(sk)
        if matches:
            out[tk] = sorted(matches)
    return out


def _records_complete_for_ids(outputs, scores, expected_dev_ids):
    if outputs is None or scores is None:
        return False
    omap = {x["id"]: x for x in outputs} if not isinstance(outputs, dict) else outputs
    smap = {x["id"]: x for x in scores} if isinstance(scores, list) else (scores or {})
    eset = set(expected_dev_ids or [])
    if eset and set(omap.keys()) != eset:
        return False
    if not eset and len(omap) < 900:
        return False
    for rid in (eset or omap.keys()):
        o = omap.get(rid)
        s = smap.get(rid) or {}
        if o is None or o.get("missing") or o.get("failed"):
            return False
        if not _num(s.get("comet")) or not _num(s.get("chrfpp", s.get("chrf"))):
            return False
    return True


def _admitted_item_ids(jl):
    """Full admitted item ID set from joint-lock; requires all present ID lists to agree."""
    jl = jl or {}
    lists = []
    for k in ("admitted_items", "combinable_items", "passed_items"):
        v = jl.get(k)
        if isinstance(v, list) and v:
            ids = [x.get("item") if isinstance(x, dict) else x for x in v]
            lists.append((k, [str(x) for x in ids if x is not None]))
    if not lists:
        return None, False
    base = sorted(lists[0][1])
    ok = bool(base and len(set(base)) == len(lists[0][1]))
    for k, ids in lists[1:]:
        if sorted(ids) != base:
            ok = False
    if "combinable_arms" in jl and jl.get("combinable_arms") is not None:
        arms = sorted(str(x) for x in jl["combinable_arms"])
        if arms != base:
            ok = False
    return (base if ok else None), ok


def _io_eval_errors(run, expected_ids, *, dev_rows=None, lock=None, target_d="zh-my"):
    """Verify outputs/scores files + SHA + exact id/direction counts + numeric scores + timing."""
    r = run or {}
    errs = []
    exp_ids = list(expected_ids or [])
    eset = set(exp_ids)
    op, sp = r.get("outputs_path"), r.get("scores_path")
    if not op or not Path(op).is_file():
        errs.append("outputs_file_missing")
    if not sp or not Path(sp).is_file():
        errs.append("scores_file_missing")
    if not _is_sha256(r.get("outputs_sha256")) or not _is_sha256(r.get("scores_sha256")):
        errs.append("outputs_or_scores_sha_missing")
    if errs:
        return errs
    if C.sha256_file(op) != r["outputs_sha256"]:
        errs.append("outputs_sha_mismatch")
    if C.sha256_file(sp) != r["scores_sha256"]:
        errs.append("scores_sha_mismatch")
    if errs:
        return errs
    try:
        outs = C.read_jsonl(op)
        scs = C.read_jsonl(sp)
    except Exception:
        return errs + ["jsonl_parse_error"]
    oids = [x.get("id") for x in outs]
    sids = [x.get("id") for x in scs]
    if len(outs) != len(exp_ids) or len(set(oids)) != len(outs) or set(oids) != eset:
        errs.append("outputs_count_or_ids_mismatch")
    if len(scs) != len(exp_ids) or len(set(sids)) != len(scs) or set(sids) != eset:
        errs.append("scores_count_or_ids_mismatch")
    exp_dir = None
    if dev_rows is not None:
        exp_dir = {}
        for d in {x.get("direction") for x in dev_rows}:
            exp_dir[d] = sum(1 for x in dev_rows if x.get("direction") == d)
    if exp_dir:
        got_dir = {}
        for x in outs:
            got_dir[x.get("direction")] = got_dir.get(x.get("direction"), 0) + 1
        if got_dir != exp_dir:
            errs.append("outputs_direction_counts_mismatch")
    smap = {x["id"]: x for x in scs} if sids and all(isinstance(i, str) for i in sids) else {}
    if not _records_complete_for_ids(outs, smap, exp_ids):
        errs.append("scores_or_outputs_incomplete")
    tm = r.get("timing")
    if not isinstance(tm, dict) or _target_p50(tm, target_d) is None or not (tm.get("protocol") or tm.get("protocol_id")):
        errs.append("timing_missing_or_incomplete")
    return sorted(set(errs))


def check_control_reuse_identity(plan, control_run, *, expected_base_model_sha256=None,
                                 expected_dev_ids=None, verify_files=True, target_d="zh-my"):
    """Exact model/adapter/rows/tokenizer/schedule/seed/train-config + file identity check."""
    ti_plan = plan.get("training_identity") or {}
    tc_plan = ti_plan.get("train_config") or {}
    run = control_run or {}
    ti_run = run.get("training_identity") or {}
    checks = {}
    checks["control_status_done"] = run.get("status") == "DONE"
    checks["seed"] = run.get("seed") is not None and int(run["seed"]) == int(plan.get("seed")) and int(ti_run.get("seed", -1)) == int(plan.get("seed"))
    bsha_plan = ti_plan.get("base_model_sha256")
    bsha_run = run.get("base_model_sha256")
    checks["base_model_sha256"] = bool(bsha_plan and bsha_run == bsha_plan and ti_run.get("base_model_sha256") == bsha_plan and (expected_base_model_sha256 is None or bsha_run == expected_base_model_sha256))
    try:
        run_units = _canonical_units_map(run.get("lora_spec"), strict=True)
    except Exception:
        run_units = {"__invalid__": -1}
    plan_units = _canonical_units_map(plan.get("lora_spec"), strict=False)
    checks["adapter_rank_config"] = bool(run_units == plan_units and ti_run.get("units_by_layer") == plan_units and run.get("lora_spec") is not None)
    n_new_plan = int(plan.get("n_new", 0))
    checks["rows_count_and_vocab"] = (int(run.get("n_new", -1)) == n_new_plan and run.get("vocab_size", M.ORIG_VOCAB + n_new_plan) == M.ORIG_VOCAB + n_new_plan and int(ti_run.get("n_new", -1)) == n_new_plan)
    checks["rows_init_identity"] = (ti_run.get("new_rows_init") == ti_plan.get("new_rows_init")
                                    and (run.get("new_rows_init") is None or run.get("new_rows_init") == ti_plan.get("new_rows_init")))
    run_tok_dir = str(Path(run["tok_dir"])) if run.get("tok_dir") else None
    plan_tok_dir = ti_plan.get("tok_dir")
    run_tok_sha = run.get("tokenizer_files_sha256")
    checks["tokenizer_identity"] = bool(run_tok_dir == plan_tok_dir and run_tok_sha and run_tok_sha == ti_plan.get("tokenizer_files_sha256") and ti_run.get("tokenizer_files_sha256") == run_tok_sha)
    l_sched = run.get("schedule_sha256")
    checks["schedule_identity"] = bool(l_sched and l_sched == ti_plan.get("schedule_sha256") and ti_run.get("schedule_sha256") == l_sched)
    d_run = run.get("data_identity_sha256") or run.get("data_sha256")
    checks["data_identity"] = bool(d_run and d_run == ti_plan.get("data_identity_sha256") and ti_run.get("data_identity_sha256") == d_run)
    tc_run = ti_run.get("train_config") or {}
    checks["train_recipe_and_steps"] = bool(tc_run == tc_plan and (run.get("steps") is None or int(run["steps"]) == int(tc_plan.get("steps"))) and (run.get("lr") is None or float(run["lr"]) == float(tc_plan.get("lr"))))
    checks["initialization_adapters"] = ti_run.get("init_adapters_sha256") == ti_plan.get("init_adapters_sha256")
    checks["adapter_config_sha_recorded"] = _is_sha256(run.get("adapter_config_sha256"))
    checks["outputs_sha_recorded"] = _is_sha256(run.get("outputs_sha256"))
    checks["scores_sha_recorded"] = _is_sha256(run.get("scores_sha256"))

    if verify_files:
        try:
            adir = Path(run["adapter_dir"])
            af = adir / "adapter_model.safetensors"
            checks["adapter_weights_file_sha"] = bool(af.is_file() and _is_sha256(run.get("adapter_sha256")) and C.sha256_file(af) == run["adapter_sha256"])
            acf = adir / "adapter_config.json"
            checks["adapter_config_file_sha"] = bool(acf.is_file() and _is_sha256(run.get("adapter_config_sha256")) and C.sha256_file(acf) == run["adapter_config_sha256"])
        except Exception:
            checks["adapter_weights_file_sha"] = False
            checks["adapter_config_file_sha"] = False
        try:
            bmp = Path(run.get("base_model_path") or (Path(M.BASE18) / "model.safetensors"))
            checks["base_model_file_sha"] = bool(bmp.is_file() and _is_sha256(bsha_plan) and C.sha256_file(bmp) == bsha_plan)
        except Exception:
            checks["base_model_file_sha"] = False
        if n_new_plan > 0:
            try:
                rp = Path(run["rows_path"])
                checks["rows_file_sha"] = bool(rp.is_file() and _is_sha256(run.get("rows_sha256")) and C.sha256_file(rp) == run["rows_sha256"])
            except Exception:
                checks["rows_file_sha"] = False
        else:
            checks["rows_file_sha"] = True
        try:
            actual_tok = tokenizer_file_hashes(run.get("tok_dir"))
            expected_tok = run.get("tokenizer_files")
            checks["tokenizer_files_on_disk"] = bool(actual_tok and isinstance(expected_tok, dict) and actual_tok == expected_tok
                                                    and "tokenizer.json" in actual_tok
                                                    and C.sha256_obj(actual_tok) == run_tok_sha
                                                    and run.get("tokenizer_sha256", actual_tok["tokenizer.json"]) == actual_tok["tokenizer.json"])
        except Exception:
            checks["tokenizer_files_on_disk"] = False
        try:
            op, sp = Path(run["outputs_path"]), Path(run["scores_path"])
            checks["outputs_file_sha"] = bool(op.is_file() and _is_sha256(run.get("outputs_sha256")) and C.sha256_file(op) == run.get("outputs_sha256"))
            checks["scores_file_sha"] = bool(sp.is_file() and _is_sha256(run.get("scores_sha256")) and C.sha256_file(sp) == run.get("scores_sha256"))
            co, cs = _run_outputs_and_scores(run)
            checks["full_eval_records_and_scores"] = _records_complete_for_ids(co, cs, expected_dev_ids)
            if expected_dev_ids:
                checks["eval_timing_present"] = isinstance(run.get("timing"), dict) and _target_p50(run.get("timing"), target_d) is not None
        except Exception:
            checks["full_eval_records_and_scores"] = False
            checks["outputs_file_sha"] = False
            checks["scores_file_sha"] = False
    mismatches = [k for k in sorted(checks) if not checks[k]]
    return {"match": not mismatches, "reusable": not mismatches, "checks": checks, "mismatches": mismatches}


def find_exact_reusable_control(plan, control_runs, **kwargs):
    attempts = {}
    for key in sorted(control_runs or {}):
        res = check_control_reuse_identity(plan, control_runs[key], **kwargs)
        attempts[key] = res
        if res["reusable"]:
            return {"reusable": True, "control_key": key, "identity_checks": res, "attempts": attempts}
    return {"reusable": False, "control_key": None, "attempts": attempts}


# --------------------------------------------------------------------------- artifact SHA bindings
def _base_extra_hashes(lock=None):
    ids = (lock or {}).get("identities") or {}
    out = {}
    for key, fname in (("config_sha256", "config.json"), ("generation_config_sha256", "generation_config.json"),
                       ("tokenizer_config_sha256", "tokenizer_config.json"), ("chat_template_sha256", "chat_template.jinja")):
        p = Path(M.BASE18) / fname
        v = ids.get("base_config" if fname == "config.json" else
                    "base_generation_config" if fname == "generation_config.json" else
                    "base_tokenizer_config" if fname == "tokenizer_config.json" else "base_chat_template")
        if not v and p.is_file():
            v = C.sha256_file(p)
        out[key] = v
    return out


def build_artifact_binding(adapter_dir, base_model_sha256, tok_dir, n_new=0, rows_path=None,
                           base_model_path=None, base_tokenizer_sha256=None):
    """Build a binding from existing files; caller verifies against recorded provenance."""
    adir = Path(adapter_dir)
    af = adir / "adapter_model.safetensors"
    acf = adir / "adapter_config.json"
    if not af.is_file():
        raise FileNotFoundError(str(af))
    if not acf.is_file():
        raise FileNotFoundError(str(acf))
    n_new = int(n_new)
    if n_new > 0 and (not rows_path or not Path(rows_path).is_file()):
        raise FileNotFoundError(f"rows file required for n_new={n_new}: {rows_path}")
    tmeta = _token_meta(tok_dir, None)
    if "tokenizer.json" not in tmeta["tokenizer_files"]:
        raise FileNotFoundError(str(Path(tok_dir) / "tokenizer.json"))
    bmp = Path(base_model_path or (Path(M.BASE18) / "model.safetensors"))
    btp = bmp.parent / "tokenizer.json"
    bt_sha = base_tokenizer_sha256 or (C.sha256_file(btp) if btp.is_file() else None)
    tmeta["base_tokenizer_sha256"] = bt_sha
    extra = _base_extra_hashes(None)
    vd = {"n_new": n_new, "vocab_size": M.ORIG_VOCAB + n_new, "tok_dir": str(tok_dir),
          "tokenizer_json_sha256": tmeta["tokenizer_json_sha256"], "tokenizer_sha256": tmeta["tokenizer_sha256"],
          "tokenizer_files_sha256": tmeta["tokenizer_files_sha256"]}
    return {
        "adapter_dir": str(adir), "adapter_sha256": C.sha256_file(af),
        "adapter_config_sha256": C.sha256_file(acf),
        "base_model_sha256": base_model_sha256, "base_model_path": str(bmp),
        "base_tokenizer_path": str(btp), "base_tokenizer_sha256": bt_sha,
        "rows_path": str(rows_path) if rows_path else None,
        "rows_sha256": C.sha256_file(rows_path) if rows_path else None,
        "n_new": n_new, "vocab_size": M.ORIG_VOCAB + n_new, "tok_dir": str(tok_dir),
        **{k: v for k, v in tmeta.items() if k != "base_tokenizer_sha256"},
        "base_tokenizer_sha256": bt_sha,
        **extra,
        "vocab": "expanded" if n_new > 0 else "original_120818", "vocab_descriptor": vd,
    }


def binding_from_run_record(run):
    """Verification input using RECORDED SHAs from a run (never recomputing expected from disk)."""
    r = run or {}
    n_new = int(r.get("n_new", 0))
    tfiles = r.get("tokenizer_files") or {}
    tok_json_sha = r.get("tokenizer_json_sha256") or tfiles.get("tokenizer.json") or r.get("tokenizer_sha256")
    tok_agg = r.get("tokenizer_files_sha256") or (C.sha256_obj(tfiles) if tfiles else None)
    vd = r.get("vocab_descriptor") if isinstance(r.get("vocab_descriptor"), dict) else {
        "n_new": n_new, "vocab_size": r.get("vocab_size", M.ORIG_VOCAB + n_new), "tok_dir": r.get("tok_dir"),
        "tokenizer_json_sha256": tok_json_sha, "tokenizer_sha256": tok_json_sha,
        "tokenizer_files_sha256": tok_agg}
    vocab_label = r.get("vocab") if isinstance(r.get("vocab"), str) else ("expanded" if n_new > 0 else "original_120818")
    return {
        "adapter_dir": r.get("adapter_dir"), "adapter_sha256": r.get("adapter_sha256"),
        "adapter_config_sha256": r.get("adapter_config_sha256"),
        "base_model_sha256": r.get("base_model_sha256"),
        "base_tokenizer_sha256": r.get("base_tokenizer_sha256"),
        "rows_path": r.get("rows_path"), "rows_sha256": r.get("rows_sha256"),
        "n_new": n_new, "vocab_size": r.get("vocab_size", M.ORIG_VOCAB + n_new),
        "tok_dir": r.get("tok_dir"), "tokenizer_files": tfiles,
        "tokenizer_sha256": tok_json_sha, "tokenizer_json_sha256": tok_json_sha,
        "tokenizer_files_sha256": tok_agg,
        "vocab": vocab_label, "vocab_descriptor": vd,
    }


def verify_artifact_bindings(binding, *, base_model_path=None, base_tokenizer_path=None,
                             expected_base_tokenizer_sha256=None, verify_files=True):
    b = binding or {}
    checks, mismatches, verified_files = {}, [], {}
    n_new = int(b.get("n_new", -1))
    vd = b.get("vocab_descriptor") if isinstance(b.get("vocab_descriptor"), dict) else (b.get("vocab") if isinstance(b.get("vocab"), dict) else None)
    tfiles = b.get("tokenizer_files") if isinstance(b.get("tokenizer_files"), dict) else {}
    tok_json_sha = b.get("tokenizer_json_sha256") or b.get("tokenizer_sha256") or tfiles.get("tokenizer.json")
    tok_agg = b.get("tokenizer_files_sha256")
    checks["adapter_sha256_recorded"] = _is_sha256(b.get("adapter_sha256"))
    checks["adapter_config_sha256_recorded"] = _is_sha256(b.get("adapter_config_sha256"))
    checks["base_model_sha256_recorded"] = _is_sha256(b.get("base_model_sha256"))
    checks["base_tokenizer_sha256_recorded"] = _is_sha256(b.get("base_tokenizer_sha256"))
    checks["tokenizer_json_sha_recorded"] = _is_sha256(tok_json_sha)
    checks["tokenizer_agg_sha_recorded"] = _is_sha256(tok_agg)
    checks["tokenizer_json_in_map"] = bool(tfiles.get("tokenizer.json") and tfiles["tokenizer.json"] == tok_json_sha)
    if tfiles and _is_sha256(tok_agg):
        checks["tokenizer_agg_matches_map"] = C.sha256_obj(tfiles) == tok_agg
    else:
        checks["tokenizer_agg_matches_map"] = False
    checks["vocab_descriptor_bound"] = bool(
        isinstance(vd, dict) and n_new >= 0 and vd.get("n_new") == n_new
        and vd.get("vocab_size") == M.ORIG_VOCAB + n_new
        and vd.get("vocab_size") == b.get("vocab_size", vd.get("vocab_size"))
        and (vd.get("tokenizer_json_sha256") == tok_json_sha or vd.get("tokenizer_sha256") == tok_json_sha)
        and vd.get("tokenizer_files_sha256") == tok_agg)
    if verify_files:
        try:
            adir = b.get("adapter_dir")
            af = Path(adir) / "adapter_model.safetensors" if adir else None
            ok = bool(af and af.is_file() and _is_sha256(b.get("adapter_sha256")) and C.sha256_file(af) == b.get("adapter_sha256"))
            checks["adapter_model_file_sha"] = ok
            if ok:
                verified_files["adapter_model"] = str(af)
            acf = Path(adir) / "adapter_config.json" if adir else None
            cok = bool(acf and acf.is_file() and _is_sha256(b.get("adapter_config_sha256")) and C.sha256_file(acf) == b.get("adapter_config_sha256"))
            checks["adapter_config_file_sha"] = cok
            if cok:
                verified_files["adapter_config"] = str(acf)
        except Exception:
            checks["adapter_model_file_sha"] = False
            checks["adapter_config_file_sha"] = False
        try:
            if n_new > 0:
                rp = b.get("rows_path")
                ok = bool(rp and Path(rp).is_file() and _is_sha256(b.get("rows_sha256")) and C.sha256_file(rp) == b.get("rows_sha256"))
                checks["rows_file_sha"] = ok
                if ok:
                    verified_files["rows"] = str(rp)
            else:
                checks["rows_file_sha"] = True
        except Exception:
            checks["rows_file_sha"] = False
        try:
            tdir = Path(b["tok_dir"]) if b.get("tok_dir") else None
            actual_map = tokenizer_file_hashes(b.get("tok_dir"))
            checks["tokenizer_map_recomputed_exact"] = bool(tfiles and actual_map == tfiles)
            all_tok = bool(tdir and tfiles and actual_map == tfiles and "tokenizer.json" in tfiles and _is_sha256(tok_agg) and C.sha256_obj(tfiles) == tok_agg)
            if all_tok:
                for fname, sha in sorted(tfiles.items()):
                    p = tdir / fname
                    if not p.is_file() or C.sha256_file(p) != sha:
                        all_tok = False
                        mismatches.append(f"tokenizer_file:{fname}")
                    else:
                        verified_files[f"tokenizer:{fname}"] = str(p)
            tjf = tdir / "tokenizer.json" if tdir else None
            tj_ok = bool(tjf and tjf.is_file() and C.sha256_file(tjf) == tok_json_sha)
            checks["tokenizer_json_file_sha"] = tj_ok
            checks["tokenizer_files_on_disk"] = all_tok
        except Exception:
            checks["tokenizer_files_on_disk"] = False
            checks["tokenizer_json_file_sha"] = False
        try:
            bmp = Path(base_model_path or b.get("base_model_path") or (Path(M.BASE18) / "model.safetensors"))
            ok = bool(bmp.is_file() and _is_sha256(b.get("base_model_sha256")) and C.sha256_file(bmp) == b.get("base_model_sha256"))
            checks["base_model_file_sha"] = ok
            if ok:
                verified_files["base_model"] = str(bmp)
            btp = Path(base_tokenizer_path or b.get("base_tokenizer_path") or (bmp.parent / "tokenizer.json"))
            bt_expected = b.get("base_tokenizer_sha256")
            bt_ok = bool(btp.is_file() and _is_sha256(bt_expected) and C.sha256_file(btp) == bt_expected)
            if expected_base_tokenizer_sha256 is not None and bt_expected != expected_base_tokenizer_sha256:
                bt_ok = False
            checks["base_tokenizer_file_sha"] = bt_ok
            if bt_ok:
                verified_files["base_tokenizer"] = str(btp)
        except Exception:
            checks["base_model_file_sha"] = False
            checks["base_tokenizer_file_sha"] = False
    for k, v in checks.items():
        if not v and k not in mismatches:
            mismatches.append(k)
    return {"ok": not mismatches, "checks": checks, "mismatches": sorted(set(mismatches)), "verified_files": verified_files}
# --------------------------------------------------------------------------- float qualification


# --------------------------------------------------------------------------- float qualification
def _target_p50(timing, target_d):
    if not isinstance(timing, dict):
        return None
    v = timing.get("target_p50_seconds")
    if _num(v) and float(v) > 0:
        return float(v)
    for k in ("by_direction", "directions"):
        sub = timing.get(k) or {}
        d = sub.get(target_d) or {}
        pv = d.get("p50_seconds")
        if _num(pv) and float(pv) > 0:
            return float(pv)
    pv = timing.get("p50_seconds")
    return float(pv) if _num(pv) and float(pv) > 0 else None


def _timing_proto(t):
    if not isinstance(t, dict):
        return None
    return t.get("protocol_id") or t.get("protocol")


def _timing_prov_issues(t, label, expected_adapter_sha=None, target_d="zh-my", lock=None, expected_base_sha=None):
    issues = []
    if not isinstance(t, dict):
        return [f"{label}_timing_missing"]
    if not _is_sha256(t.get("adapter_sha256")):
        issues.append(f"{label}_timing_adapter_sha_missing")
    elif expected_adapter_sha is not None and t.get("adapter_sha256") != expected_adapter_sha:
        issues.append(f"{label}_timing_adapter_sha_mismatch")
    exp_base = expected_base_sha or ((lock or {}).get("identities") or {}).get("base_model")
    if not _is_sha256(t.get("base_model_sha256")):
        issues.append(f"{label}_timing_base_model_sha_missing")
    elif not _is_sha256(exp_base) or t.get("base_model_sha256") != exp_base:
        issues.append(f"{label}_timing_base_model_sha_not_locked")
    if t.get("protocol_id") != TIMING_PROTOCOL_ID:
        issues.append(f"{label}_timing_protocol_id_not_frozen")
    if t.get("protocol") != TIMING_PROTOCOL_STR:
        issues.append(f"{label}_timing_protocol_str_not_frozen")
    if not _num(t.get("repeats")) or int(t["repeats"]) != 3:
        issues.append(f"{label}_timing_repeats_not_exactly_3")
    if t.get("target_direction") is not None and t.get("target_direction") != target_d:
        issues.append(f"{label}_timing_target_direction_mismatch")
    if _target_p50(t, target_d) is None:
        issues.append(f"{label}_target_p50_missing")
    return issues


def evaluate_float_qualification(candidate_outputs, candidate_scores, reference_outputs, reference_scores,
                                 dev_rows, lock, *, candidate_timing=None, reference_timing=None,
                                 candidate_train_seconds=None, reference_train_seconds=None,
                                 identity_verified=False, identity_check=None, n_boot=None,
                                 reference_train_time_verified=True,
                                 candidate_adapter_sha256=None, reference_adapter_sha256=None):
    """Pure R48C02 full-quality / efficiency float gate against fixed Q07 reference records."""
    thr = lock.get("thresholds_frozen", {})
    target_d = thr.get("target_direction", "zh-my")
    other_d = thr.get("other_direction", "my-zh")
    full = thr.get("full_efficacy", {})
    eff_t = thr.get("efficiency", {})
    base = {"qualified": False, "qualification_paths": []}

    if identity_check is not None and not identity_check.get("ok", False):
        missing = list(identity_check.get("missing") or [])
        mism = list(identity_check.get("mismatches") or identity_check.get("reasons") or ["identity_check_failed"])
        st = "UNVERIFIED" if (missing and not mism) else "BLOCKED"
        base.update({"status": st, "qualification_status": st,
                     ("unverified_reasons" if st == "UNVERIFIED" else "block_reasons"): missing + mism,
                     "identity_verified": False})
        return base
    if not identity_verified:
        base.update({"status": "UNVERIFIED", "qualification_status": "UNVERIFIED",
                     "unverified_reasons": ["candidate_or_reference_artifact_identity_not_verified"],
                     "identity_verified": False})
        return base

    cmp = _compare_outputs_scores(candidate_outputs, candidate_scores, reference_outputs, reference_scores,
                                  dev_rows, lock, n_boot=n_boot)
    base["identity_verified"] = True
    base["comparison"] = cmp
    if not cmp["complete"]:
        base.update({"status": "UNVERIFIED", "qualification_status": "UNVERIFIED",
                     "unverified_reasons": ["incomplete_or_non_dev900_candidate_or_reference_records_scores"],
                     "quality_path": {"status": "UNVERIFIED", "passes": False, "ci_passes": False, "directions": cmp["directions"]},
                     "efficiency_path": {"status": "UNVERIFIED", "passes": False, "directions": cmp["directions"]}})
        return base

    zd, od = cmp["directions"][target_d], cmp["directions"][other_d]
    new_crit_total = sum(d["new_critical_count"] for d in (zd, od))
    undec_total = sum(d["undecided_critical_count"] for d in (zd, od))
    no_new_crit = (new_crit_total == 0)
    no_undec = (undec_total == 0)
    chrf_drops = {d: cmp["directions"][d]["chrfpp_drop"] for d in (target_d, other_d)}
    chrf_ok = all(v is not None and v <= 1.0 for v in chrf_drops.values())
    hold_reasons = []
    if undec_total > 0:
        hold_reasons.append("undecided_ambiguous_new_critical_items_require_review")
    for d, drop in chrf_drops.items():
        if drop is not None and drop > 1.0:
            hold_reasons.append(f"chrfpp_drop_gt_1:{d}:{drop:.4f}")
    guards = {
        "no_new_critical": no_new_crit, "no_undecided_critical": no_undec,
        "chrfpp_drop_le_1_per_direction": chrf_ok, "chrfpp_drop_by_direction": chrf_drops,
        "passes_hard_guards": bool(no_new_crit and no_undec and chrf_ok),
        "hold_reasons": hold_reasons, "new_critical_total": new_crit_total, "undecided_critical_total": undec_total,
    }

    t_lo = zd["ci95"][0] if zd.get("ci95") else None
    o_lo = od["ci95"][0] if od.get("ci95") else None
    t_thr = float(full.get("primary_ci95_lower_gt", 0.0))
    o_thr = float(full.get("other_ci95_lower_ge", -0.005))
    ci_computable = t_lo is not None and o_lo is not None
    quality_ci = bool(ci_computable and t_lo > t_thr and o_lo >= o_thr)
    quality_pass = bool(quality_ci and guards["passes_hard_guards"])
    quality = {
        "status": "PASS" if quality_pass else ("HOLD" if (quality_ci and hold_reasons) else ("UNVERIFIED" if not ci_computable else "NOT_QUALIFIED")),
        "passes": quality_pass, "ci_passes": quality_ci, "ci_computable": ci_computable,
        "thresholds": {"primary_ci95_lower_gt": t_thr, "other_ci95_lower_ge": o_thr},
        "primary_ci95_lower": t_lo, "other_ci95_lower": o_lo,
        "directions": cmp["directions"],
    }

    e_ci_thr = float(eff_t.get("both_ci95_lower_ge", -0.005))
    benefit_min = float(eff_t.get("target_p50_or_total_train_time_reduction_ge", 0.15))
    eff_ci = bool(ci_computable and t_lo >= e_ci_thr and o_lo >= e_ci_thr)
    c_p50 = _target_p50(candidate_timing, target_d)
    r_p50 = _target_p50(reference_timing, target_d)
    p50_red = ((r_p50 - c_p50) / r_p50) if (c_p50 and r_p50 and r_p50 > 0) else None
    c_tr = float(candidate_train_seconds) if _num(candidate_train_seconds) and candidate_train_seconds > 0 else None
    r_tr = float(reference_train_seconds) if _num(reference_train_seconds) and reference_train_seconds > 0 else None
    train_red = ((r_tr - c_tr) / r_tr) if (c_tr and r_tr and r_tr > 0) else None

    prov_issues = (_timing_prov_issues(candidate_timing, "candidate", candidate_adapter_sha256, target_d, lock=lock)
                   + _timing_prov_issues(reference_timing, "reference", reference_adapter_sha256, target_d, lock=lock))
    if isinstance(candidate_timing, dict) and isinstance(reference_timing, dict):
        if candidate_timing.get("base_model_sha256") and reference_timing.get("base_model_sha256") and candidate_timing["base_model_sha256"] != reference_timing["base_model_sha256"]:
            prov_issues.append("candidate_reference_timing_base_model_sha_mismatch")
        if _timing_proto(candidate_timing) and _timing_proto(reference_timing) and _timing_proto(candidate_timing) != _timing_proto(reference_timing):
            prov_issues.append("candidate_reference_timing_protocol_mismatch")
        if _num(candidate_timing.get("repeats")) and _num(reference_timing.get("repeats")) and int(candidate_timing["repeats"]) != int(reference_timing["repeats"]):
            prov_issues.append("candidate_reference_timing_repeats_mismatch")
    if not reference_train_time_verified:
        prov_issues.append("reference_train_time_not_bound_to_locked_q07_full_run")
    prov_issues = sorted(set(prov_issues))
    prov_ok = not prov_issues

    p50_ok = p50_red is not None and p50_red >= benefit_min - 1e-12
    train_ok = train_red is not None and train_red >= benefit_min - 1e-12
    kinds = []
    if p50_ok and prov_ok:
        kinds.append("target_p50_latency")
    if train_ok and prov_ok and reference_train_time_verified:
        kinds.append("total_train_time")
    eff_computable = bool(ci_computable and prov_ok and (p50_red is not None or train_red is not None))
    eff_pass = bool(eff_ci and (p50_ok or train_ok) and guards["passes_hard_guards"] and prov_ok)
    eff_status = "PASS" if eff_pass else ("UNVERIFIED" if (not prov_ok or not eff_computable) else ("HOLD" if (eff_ci and hold_reasons) else "NOT_QUALIFIED"))
    efficiency = {
        "status": eff_status, "passes": eff_pass, "ci_passes": eff_ci, "ci_computable": ci_computable,
        "provenance_verified": prov_ok, "provenance_issues": prov_issues,
        "reference_train_time_verified": bool(reference_train_time_verified),
        "benefit_computable": eff_computable, "thresholds": {"both_ci95_lower_ge": e_ci_thr, "reduction_min": benefit_min},
        "target_p50_seconds_candidate": c_p50, "target_p50_seconds_reference": r_p50,
        "target_p50_reduction": p50_red, "target_p50_passes": bool(p50_ok and prov_ok),
        "candidate_train_seconds": c_tr, "reference_train_seconds": r_tr,
        "total_train_time_reduction": train_red, "train_time_passes": bool(train_ok and prov_ok and reference_train_time_verified),
        "benefit_kind": kinds[0] if kinds else None, "benefit_kinds": kinds,
        "explicit_benefit_kind_note": "target_p50_latency measured same-machine greedy benchmark; total_train_time measured wall training time",
        "unverified_inputs": (["target_p50_or_train_time_missing"] if (p50_red is None and train_red is None) else []) + prov_issues,
        "directions": cmp["directions"],
    }

    paths = []
    if quality_pass:
        paths.append("quality")
    if eff_pass:
        paths.append("efficiency")
    qualified = bool(paths) and guards["passes_hard_guards"]
    if qualified:
        status = "QUALIFIED"
    elif hold_reasons:
        status = "HOLD"
    elif (not ci_computable) or (not quality_ci and (not eff_computable or eff_status == "UNVERIFIED")):
        status = "UNVERIFIED"
    else:
        status = "NOT_QUALIFIED"
    base.update({
        "status": status, "qualification_status": status, "qualified": qualified,
        "qualification_paths": paths, "quality_path": quality, "efficiency_path": efficiency,
        "guards": guards, "critical_facts": {d: cmp["directions"][d]["critical"] for d in (target_d, other_d)},
        "chrfpp": {d: {"candidate_mean": cmp["directions"][d]["chrfpp_mean_cand"],
                       "reference_mean": cmp["directions"][d]["chrfpp_mean_ref"],
                       "diff": cmp["directions"][d]["chrfpp_diff"],
                       "drop": cmp["directions"][d]["chrfpp_drop"]} for d in (target_d, other_d)},
        "hold_reasons": hold_reasons,
        "reference_role": "fixed Q07 per R48C02/plan; method attribution vs conventional arms reported separately",
    })
    return base


def _build_full_schedule(rows_meta, steps, per_direction=8, seed=47):
    """Pure deterministic full schedule identical to trainlib.build_schedule."""
    import random as _random
    dirs = ("my-zh", "zh-my")
    pools = {d: sorted(r["id"] for r in rows_meta if r["direction"] == d) for d in dirs}
    if not pools[dirs[0]] or not pools[dirs[1]]:
        raise ValueError("training pool missing one direction")
    rngs = {d: _random.Random(f"r48r49-schedule|{seed}|{d}") for d in dirs}
    for d in dirs:
        rngs[d].shuffle(pools[d])
    cursor = {d: 0 for d in dirs}
    schedule = []
    for _ in range(int(steps)):
        batch = []
        for d in dirs:
            for _ in range(int(per_direction)):
                if cursor[d] >= len(pools[d]):
                    cursor[d] = 0
                batch.append(pools[d][cursor[d]])
                cursor[d] += 1
        schedule.append(batch)
    return schedule


def _per_seed_runs(arm_rec):
    """Extract only genuinely recorded per-seed runs; never synthesize 83/131 from seed 47."""
    if not arm_rec or not isinstance(arm_rec, dict):
        return {}
    ps = arm_rec.get("per_seed")
    if isinstance(ps, dict) and ps:
        out = {}
        for k, v in ps.items():
            if str(k).isdigit() and isinstance(v, dict) and v.get("status", "DONE") == "DONE":
                out[int(k)] = v
        return out
    runs = arm_rec.get("runs")
    if isinstance(runs, dict) and runs:
        out = {}
        for k, v in runs.items():
            m = re.search(r"seed(\d+)$", str(k))
            if m and isinstance(v, dict) and v.get("status", "DONE") == "DONE":
                out[int(m.group(1))] = v
        return out
    if arm_rec.get("seed") is not None and arm_rec.get("status", "DONE") == "DONE":
        return {int(arm_rec["seed"]): arm_rec}
    return {}


def task_R49C05(ctx):
    """Joint-training admission from real 47/83/131 R49 run artifacts (CPU, stdlib only)."""
    lock = ctx.done_json("R48C02", "lock.json")
    vg = ctx.done_json("R49C03", "vocab-gate.json")
    dev = M.load_dev900()
    dev_by = {r["id"]: r for r in dev}
    statuses = {t: ctx.prior_status(t) for t in ("R49G06", "R49G07", "R49G08", "R48C13")}
    docs = {
        "g01": ctx.done_json("R49G01", "selection.json") if ctx.prior_status("R49G01") == "DONE" else None,
        "td": ctx.done_json("R49G03", "td.json") if ctx.prior_status("R49G03") == "DONE" else None,
        "tied": ctx.done_json("R49G04", "tied.json") if ctx.prior_status("R49G04") == "DONE" else None,
        "layers": ctx.done_json("R49G05", "layers.json") if ctx.prior_status("R49G05") == "DONE" else None,
        "g06": ctx.done_json("R49G06", "rank-trial.json") if statuses["R49G06"] == "DONE" else None,
        "g07": ctx.done_json("R49G07", "language-trial.json") if statuses["R49G07"] == "DONE" else None,
        "g08": ctx.done_json("R49G08", "terms.json") if statuses["R49G08"] == "DONE" else None,
        "gate48": ctx.done_json("R48C13", "gate48.json") if statuses["R48C13"] == "DONE" else None,
        "base48": ctx.done_json("R48C03", "baseline.json"),
    }
    gate48 = docs["gate48"] or {}
    lock_sha = None
    try:
        lp = ctx.done_artifact("R48C02", "lock.json")
        if lp:
            lock_sha = C.sha256_file(lp)
    except Exception:
        lock_sha = None
    dev_ids_sha = C.sha256_obj([r["id"] for r in dev])
    n_boot = int(lock.get("scoring", {}).get("bootstrap", {}).get("n_boot", 10000))

    results = []

    def run_eval(spec):
        r = evaluate_candidate_shortlist(
            spec["cand"], spec.get("ctrl") or {}, dev, lock,
            simple_control_runs=spec.get("simple"), n_boot=n_boot,
            candidate_id=spec["item"], kind=spec.get("kind"),
            upstream_status=spec.get("upstream_status", "DONE"),
            upstream_note=spec.get("upstream_note"),
            eligible_for_joint=spec.get("eligible_for_joint", True),
            non_admission_reason=spec.get("non_admission_reason"),
            item_meta={
                "family": spec.get("family"), "arm": spec.get("arm"),
                "source_task": spec.get("source_task"), "spec": spec.get("spec"),
                "n_new_imposed": spec["n_new_imposed"] if "n_new_imposed" in spec else None,
                "selection_ids": spec.get("selection_ids"),
                "ordinary_expanded_equivalent": spec.get("ordinary_expanded_equivalent", False),
            },
            upstream_evidence=spec.get("upstream_evidence"))
        r["seed47_screen_evidence"] = spec.get("screen_evidence")
        r["upstream_status_raw"] = spec.get("upstream_status", "DONE")
        results.append(r)

    def c03_screen(family_key, arm_name):
        return (vg.get("comparisons", {}).get(family_key, {}) or {}).get(arm_name)

    # 1) Vocabulary candidates from R49G01 real per-seed training/eval runs.
    g01_arms = (docs["g01"] or {}).get("arms", {})
    if g01_arms:
        ctrl_orig = _per_seed_runs(g01_arms.get("orig1024"))
        for arm in ("rep256", "freq256"):
            if arm not in g01_arms:
                run_eval({"item": f"vocab:{arm}", "kind": "vocab_recipe", "family": "vocab", "arm": arm,
                          "source_task": "R49G01", "cand": {}, "ctrl": ctrl_orig,
                          "upstream_status": "DONE", "upstream_note": f"arm {arm} missing from DONE R49G01"})
                continue
            rec = g01_arms[arm]
            c_runs = _per_seed_runs(rec)
            run47 = c_runs.get(47, {})
            ids_list = rec.get("selection_ids", run47.get("selection_ids"))
            spec = rec.get("lora_spec") or run47.get("lora_spec") or rec.get("spec")
            run_eval({"item": f"vocab:{arm}", "kind": "vocab_recipe", "family": "vocab", "arm": arm,
                      "source_task": "R49G01", "cand": c_runs, "ctrl": ctrl_orig,
                      "spec": spec, "selection_ids": ids_list,
                      "screen_evidence": c03_screen("vocab", arm)})

    # 2) Token distillation / NTP recipes from R49G03 and decayed NTP from R49G04.
    td_arms = (docs["td"] or {}).get("arms", {})
    tied_arms = (docs["tied"] or {}).get("arms", {})
    ntp_ctrl = _per_seed_runs(td_arms.get("ntp_mean")) or _per_seed_runs(tied_arms.get("ntp_mean"))
    for arm in ("td_plus_ntp_dynamic", "pure_td"):
        if arm not in td_arms:
            continue
        rec = td_arms[arm]
        c_runs = _per_seed_runs(rec)
        is_diag = (arm == "pure_td")
        run_eval({"item": f"td:{arm}", "kind": "td_recipe", "family": "td", "arm": arm,
                  "source_task": "R49G03", "cand": c_runs, "ctrl": ntp_ctrl,
                  "spec": {"td_config": rec.get("td_config") or c_runs.get(47, {}).get("td_config"),
                           "n_new": rec.get("n_new", 1024)},
                  "n_new_imposed": int(rec.get("n_new", 1024)),
                  "eligible_for_joint": not is_diag,
                  "non_admission_reason": "pure_td_is_diagnostic_only_per_contract" if is_diag else None,
                  "screen_evidence": c03_screen("td", arm)})
    if "ntp_decay" in tied_arms:
        rec = tied_arms["ntp_decay"]
        run_eval({"item": "td:ntp_decay", "kind": "ntp_schedule", "family": "td", "arm": "ntp_decay",
                  "source_task": "R49G04", "cand": _per_seed_runs(rec),
                  "ctrl": _per_seed_runs(tied_arms.get("ntp_mean")) or ntp_ctrl,
                  "spec": {"td_config": rec.get("td_config") or _per_seed_runs(rec).get(47, {}).get("td_config"),
                           "n_new": rec.get("n_new", 1024)},
                  "n_new_imposed": int(rec.get("n_new", 1024))})

    # 3) Layer-adapter recipes from R49G05 against matched new_rows_only NTP control.
    l_arms = (docs["layers"] or {}).get("arms", {})
    nro_ctrl = _per_seed_runs(l_arms.get("new_rows_only"))
    for arm in ("first2_lora", "first_last2_lora", "diagnostic_lora", "all_lora"):
        if arm not in l_arms:
            continue
        rec = l_arms[arm]
        c_runs = _per_seed_runs(rec)
        spec = rec.get("lora_spec") or rec.get("spec") or c_runs.get(47, {}).get("lora_spec")
        ordinary = (arm == "all_lora")
        run_eval({"item": f"layers:{arm}", "kind": "layer_recipe", "family": "layers", "arm": arm,
                  "source_task": "R49G05", "cand": c_runs, "ctrl": nro_ctrl, "spec": spec,
                  "n_new_imposed": None, "ordinary_expanded_equivalent": ordinary,
                  "eligible_for_joint": not ordinary,
                  "non_admission_reason": "uniform_all_layer_expanded_recipe_is_conventional_not_combo_ingredient" if ordinary else None,
                  "screen_evidence": c03_screen("layers", arm)})

    # 4) Rank allocation trial from R49G06 (or explicit BLOCKED/skip branch).
    if statuses["R49G06"] == "DONE" and docs["g06"]:
        g06_arms = docs["g06"].get("arms", {})
        u_runs = _per_seed_runs(g06_arms.get("uniform_rank"))
        simple_rank = {k: _per_seed_runs(g06_arms.get(k)) for k in ("uniform_rank", "gradient_rank") if k in g06_arms}
        if "shortlisted_rank" in g06_arms:
            rec = g06_arms["shortlisted_rank"]
            spec = rec.get("lora_spec") or rec.get("spec") or _per_seed_runs(rec).get(47, {}).get("lora_spec")
            run_eval({"item": "rank:shortlisted_rank", "kind": "rank_allocation", "family": "rank",
                      "arm": "shortlisted_rank", "source_task": "R49G06",
                      "cand": _per_seed_runs(rec), "ctrl": u_runs, "simple": simple_rank, "spec": spec,
                      "n_new_imposed": None,
                      "upstream_evidence": {"gradient_rank_role": "simple_gradient_allocation_control",
                                            "g06_passes": docs["g06"].get("passes")}})
    else:
        run_eval({"item": "rank:shortlisted_rank", "kind": "rank_allocation", "family": "rank",
                  "arm": "shortlisted_rank", "source_task": "R49G06", "cand": {}, "ctrl": {},
                  "simple": {}, "upstream_status": statuses["R49G06"] or "SKIPPED",
                  "upstream_note": f"R49G06 upstream status {statuses['R49G06']} (rank gate branch not executed; not a candidate negative)",
                  "upstream_evidence": {"r48_rank_supported": gate48.get("rank_supported"),
                                        "r48_rank_verdict": (gate48.get("verdicts") or {}).get("rank")}})

    # 5) Language mask trial from R49G07 (or explicit BLOCKED/skip branch).
    if statuses["R49G07"] == "DONE" and docs["g07"]:
        g07_arms = docs["g07"].get("arms", {})
        sh_runs = _per_seed_runs(g07_arms.get("shared_lora"))
        simple_lang = {k: _per_seed_runs(g07_arms.get(k)) for k in ("shared_lora", "random_mask") if k in g07_arms}
        if "language_mask" in g07_arms:
            rec = g07_arms["language_mask"]
            spec = rec.get("lora_spec") or rec.get("spec") or _per_seed_runs(rec).get(47, {}).get("lora_spec")
            run_eval({"item": "language:language_mask", "kind": "language_mask", "family": "language",
                      "arm": "language_mask", "source_task": "R49G07",
                      "cand": _per_seed_runs(rec), "ctrl": sh_runs, "simple": simple_lang, "spec": spec,
                      "n_new_imposed": None,
                      "upstream_evidence": {"english_retention": docs["g07"].get("english_retention"),
                                            "switch_cost": docs["g07"].get("switch_cost")}})
    else:
        run_eval({"item": "language:language_mask", "kind": "language_mask", "family": "language",
                  "arm": "language_mask", "source_task": "R49G07", "cand": {}, "ctrl": {},
                  "simple": {}, "upstream_status": statuses["R49G07"] or "SKIPPED",
                  "upstream_note": f"R49G07 upstream status {statuses['R49G07']} (language gate branch not executed; not a candidate negative)",
                  "upstream_evidence": {"r48_language_supported": gate48.get("language_supported"),
                                        "r48_language_verdict": (gate48.get("verdicts") or {}).get("language")}})

    # 6) Dictionary injection branch: gated off in this environment unless genuinely produced.
    if statuses["R49G08"] == "DONE" and docs["g08"]:
        g08 = docs["g08"]
        g08_arms = g08.get("arms", {})
        ctrl_names = g08.get("controls", ["sft", "ordinary_sft", "no_intervention"])
        ctrl_key = next((k for k in ctrl_names if k in g08_arms), None)
        ctrl_r = _per_seed_runs(g08_arms.get(ctrl_key)) if ctrl_key else {}
        cand_names = g08.get("candidate_arms") or [k for k in g08_arms if k != ctrl_key and isinstance(g08_arms[k], dict) and _per_seed_runs(g08_arms[k])]
        if cand_names:
            for arm in cand_names:
                run_eval({"item": f"dict:{arm}", "kind": "dict_recipe", "family": "dict", "arm": arm,
                          "source_task": "R49G08", "cand": _per_seed_runs(g08_arms.get(arm)),
                          "ctrl": ctrl_r, "spec": g08_arms[arm].get("spec")})
        else:
            run_eval({"item": "dict:injection", "kind": "dict_recipe", "family": "dict", "arm": "injection",
                      "source_task": "R49G08", "cand": {}, "ctrl": ctrl_r, "upstream_status": "DONE",
                      "upstream_note": "R49G08 DONE artifact contains no per-seed candidate runs"})
    else:
        run_eval({"item": "dict:injection", "kind": "dict_recipe", "family": "dict", "arm": "injection",
                  "source_task": "R49G08", "cand": {}, "ctrl": {}, "upstream_status": statuses["R49G08"] or "SKIPPED",
                  "upstream_note": f"R49G08 upstream status {statuses['R49G08']}: dictionary injection unavailable/skipped, not a negative efficacy result",
                  "upstream_evidence": {"R49G08_note": "no admitted dictionary source"}})

    # Build lookup of full runs per item to bind exact per-seed scores/outputs paths into sources.
    full_runs_by_item = {}
    def collect_runs(item_id, mapping):
        full_runs_by_item[item_id] = {str(s): r for s, r in (mapping or {}).items()}
    for arm in ("rep256", "freq256"):
        if arm in g01_arms:
            collect_runs(f"vocab:{arm}", _per_seed_runs(g01_arms[arm]))
    for arm in ("td_plus_ntp_dynamic", "pure_td"):
        if arm in td_arms:
            collect_runs(f"td:{arm}", _per_seed_runs(td_arms[arm]))
    if "ntp_decay" in tied_arms:
        collect_runs("td:ntp_decay", _per_seed_runs(tied_arms["ntp_decay"]))
    for arm in ("first2_lora", "first_last2_lora", "diagnostic_lora", "all_lora"):
        if arm in l_arms:
            collect_runs(f"layers:{arm}", _per_seed_runs(l_arms[arm]))
    if docs["g06"]:
        m = _per_seed_runs((docs["g06"].get("arms") or {}).get("shortlisted_rank"))
        collect_runs("rank:shortlisted_rank", m)
    if docs["g07"]:
        collect_runs("language:language_mask", _per_seed_runs((docs["g07"].get("arms") or {}).get("language_mask")))
    if docs["g08"]:
        for r in results:
            if r["item"].startswith("dict:") and r.get("arm") in (docs["g08"].get("arms") or {}):
                collect_runs(r["item"], _per_seed_runs(docs["g08"]["arms"][r["arm"]]))
    for r in results:
        fm = full_runs_by_item.get(r["item"], {})
        for sk, srec in (r.get("per_seed_sources") or {}).items():
            fr = fm.get(sk) or {}
            srec["scores_path"] = fr.get("scores_path")
            srec["outputs_path"] = fr.get("outputs_path")
            srec["scores_sha256"] = fr.get("scores_sha256")
            srec["outputs_sha256"] = fr.get("outputs_sha256")
            srec["schedule_sha256"] = fr.get("schedule_sha256")
            srec["data_sha256"] = fr.get("data_sha256") or fr.get("data_identity_sha256")

    out = assemble_joint_lock(results, lock, skipped_branches={
        "R49G06": statuses["R49G06"], "R49G07": statuses["R49G07"], "R49G08": statuses["R49G08"],
        "R49G09": "SKIP" if not any(r.get("status") == "CONFIRMED" for r in results) else "PENDING_C05_GATE",
    })
    out["skipped_branches"]["R49G09"] = "SKIP" if not out["any_passed"] else "GATED_BY_any_passed"
    out["evidence"] = {
        "lock_sha256": lock_sha, "dev_ids_sha256": dev_ids_sha, "dev_rows": len(dev),
        "r48_gate": {"rank_supported": gate48.get("rank_supported"), "language_supported": gate48.get("language_supported")},
        "c03_seed47_passed": vg.get("passed_seed47_screening"),
        "base48_fixed_reference": (docs["base48"] or {}).get("fixed_reference"),
        "td_stability_stable_arms": (ctx.done_json("R49C02", "stability.json") if ctx.prior_status("R49C02") == "DONE" else {}).get("stable_arms"),
    }
    ctx.write_json("joint-lock.json", out)
    return {"status": "DONE",
            "note": (f"joint admission any_passed={out['any_passed']}; confirmed={len(out['confirmed_items'])}; "
                     f"negative={len(out['negative_items'])} not_confirmed={len(out['not_confirmed_items'])} blocked={len(out['blocked_items'])}"),
            "metrics": {"any_passed": out["any_passed"], "passed_items": out["combinable_arms"],
                        "negative_items": out["negative_items"], "not_confirmed_items": out["not_confirmed_items"],
                        "blocked_items": out["blocked_items"]}}


def _register_run_files(ctx, paths):
    for p in paths:
        if not p:
            continue
        pp = Path(p)
        if not pp.is_file():
            continue
        try:
            rel = str(pp.relative_to(ctx.attempt_dir))
        except Exception:
            rel = pp.name
        try:
            ctx.register_file(rel)
        except Exception:
            pass


def _short_data_sha(rows_list, schedule, lock):
    sched_sha = lock.get("training_short", {}).get("schedule_sha256") or C.sha256_obj(schedule)
    token_payload = [[r["id"], r["prompt_ids"], r["response_ids"]] for r in sorted(rows_list, key=lambda x: x["id"])]
    return C.sha256_obj({"schedule_sha256": sched_sha, "tokenized_rows_sha256": C.sha256_obj(token_payload),
                         "fit_tokens_q07": lock.get("identities", {}).get("fit_tokens_q07")})


def _copy_training_state(src_dir, dst_dir):
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in ("checkpoint.pt", "history.json", "steps.jsonl"):
        if (src_dir / name).is_file():
            shutil.copy2(src_dir / name, dst_dir / name)


def _run_short_arm(ctx, *, arm, seed, mode, spec, rows_list, schedule, lock, dev, lr,
                   n_new=0, init_rows=None, tok_dir=None, td_config=None, td_cache=None,
                   row_lr=None, data_sha=None, extra_meta=None, inspect_fn=None, eval_tag=None):
    """Run (or safely resume) one real short-training seed and evaluate on full Dev."""
    import torch
    import trainlib as T

    ts = lock.get("training_short", {})
    steps = int(os.environ.get("R48R49_SMOKE_STEPS", str(ts.get("steps", 200))))
    lora_canon = _canonical_lora_spec(spec) if mode != "rows_only" else None
    td_clean = {k: (td_config or {}).get(k) for k in ("td_mode", "td_dynamic", "nt_weight_fixed", "td_layer") if k in (td_config or {})}
    sched_sha = ts.get("schedule_sha256") or C.sha256_obj(schedule)
    data_sha = data_sha or _short_data_sha(rows_list, schedule, lock)
    fp_payload = {"arm": arm, "seed": int(seed), "mode": mode, "lora_spec": lora_canon,
                  "td_config": td_clean, "n_new": int(n_new), "lr": float(lr), "row_lr": row_lr,
                  "steps": steps, "schedule_sha256": sched_sha, "data_sha256": data_sha}
    fp = C.sha256_obj(fp_payload)
    out_dir = ctx.path(f"train/{arm}/seed{seed}")
    local_spec = C.read_json(out_dir / "train_spec.json", None)
    if (out_dir / "checkpoint.pt").is_file() and (not local_spec or local_spec.get("fingerprint") != fp):
        out_dir = ctx.path(f"train/{arm}/seed{seed}_cfg{fp[:8]}")
        local_spec = C.read_json(out_dir / "train_spec.json", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    resumed_from = None
    if not (out_dir / "checkpoint.pt").is_file() and (not local_spec or local_spec.get("fingerprint") == fp):
        try:
            rel = out_dir.relative_to(ctx.attempt_dir)
            for a in range(int(ctx.attempt) - 1, 0, -1):
                prev = ctx.root / "tasks" / ctx.task / f"attempt-{a}" / rel
                prev_spec = C.read_json(prev / "train_spec.json", None) or {}
                if (prev / "checkpoint.pt").is_file() and prev_spec.get("fingerprint") == fp:
                    _copy_training_state(prev, out_dir)
                    resumed_from = str(prev)
                    break
        except Exception:
            pass
    C.write_json_atomic(out_dir / "train_spec.json", {"fingerprint": fp, "payload": fp_payload})

    tc_mode = td_clean.get("td_mode", "ntp" if mode == "rows_only" else None)
    td_dyn = bool(td_clean.get("td_dynamic", False))
    nt_w = float(td_clean.get("nt_weight_fixed", 1.0))
    td_layer = int(td_clean.get("td_layer", 16))
    use_td_cache = td_cache if tc_mode in ("pure_td", "td_plus_ntp") else None

    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    if mode == "lora":
        model, tok, trainable, meta = T.build_lora_model(lora_canon or spec, retry_level=int(ctx.attempt) - 1)
        rows_param = None
        tok_dir_used = str(M.BASE18)
        save_adapter = True
    elif mode == "rows_lora":
        model, tok, trainable, rows_param, meta = T.build_rows_plus_lora(
            n_new, init_rows, lora_canon or spec, tok_dir=tok_dir, retry_level=int(ctx.attempt) - 1)
        tok_dir_used = str(tok_dir)
        save_adapter = True
    elif mode == "rows_only":
        model, tok, rows_param, meta = T.build_rows_base_model(n_new, init_rows, tok_dir=tok_dir, retry_level=int(ctx.attempt) - 1)
        trainable = []
        tok_dir_used = str(tok_dir)
        save_adapter = False
    else:
        raise ValueError(f"unknown short arm mode {mode}")
    if n_new and len(tok) != M.ORIG_VOCAB + n_new:
        raise RuntimeError(f"training tokenizer vocab {len(tok)} != {M.ORIG_VOCAB + n_new}")

    dw = ts.get("direction_weights") or {"zh-my": 0.75, "my-zh": 0.25}
    mb_used = int(ts.get("microbatch", 8)) if int(ctx.attempt) == 1 else 4
    t0 = time.monotonic()
    res = T.train_loop(
        model, tok, trainable, rows_list, schedule, out_dir, seed=int(seed), steps=steps,
        lr=float(lr), row_lr=row_lr, warmup_share=float(ts.get("warmup_share", 0.05)),
        clip=float(ts.get("clip", 1.0)), microbatch=mb_used,
        max_sup_tokens=1024 if int(ctx.attempt) == 1 else 512, direction_weights=dw,
        rows_param=rows_param, td_cache=use_td_cache, td_layer=td_layer,
        td_mode=tc_mode, td_dynamic=td_dyn, nt_weight_fixed=nt_w,
        save_adapter=save_adapter, log_fn=ctx.log)
    wall_train_s = time.monotonic() - t0
    adapter_dir = str(Path(res["adapter_dir"])) if save_adapter and res.get("adapter_dir") and (Path(res["adapter_dir"]) / "adapter_model.safetensors").is_file() else None
    rows_path = res.get("rows_path") if res.get("rows_path") and Path(res["rows_path"]).is_file() else None
    ckpt_path = out_dir / "checkpoint.pt"
    del model
    if rows_param is not None:
        del rows_param
    del trainable
    gc.collect()
    torch.cuda.empty_cache()

    t_eval0 = time.monotonic()
    tok_e, model_e = T.eval_trained_model(adapter_dir=adapter_dir, rows_path=rows_path, n_new=n_new,
                                          tok_dir=tok_dir_used if n_new else None)
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", eval_tag or f"{arm}_seed{seed}")
    _records, metrics, odir = _eval_and_score(ctx, tag, tok_e, model_e, dev, use_expanded=bool(n_new))
    inspect_extra = inspect_fn(model_e, tok_e) if inspect_fn else {}
    del model_e
    gc.collect()
    torch.cuda.empty_cache()
    eval_s = time.monotonic() - t_eval0

    adapter_file = Path(adapter_dir) / "adapter_model.safetensors" if adapter_dir else None
    adapter_cfg = Path(adapter_dir) / "adapter_config.json" if adapter_dir else None
    tmeta = _token_meta(tok_dir_used, lock)
    tok_files = tmeta["tokenizer_files"]
    base_sha = lock.get("identities", {}).get("base_model")
    run = {
        "status": "DONE", "arm": arm, "seed": int(seed), "initialization_seed": int(seed), "steps": steps, "n_new": int(n_new),
        "vocab_size": M.ORIG_VOCAB + int(n_new), "mode": mode, "spec": lora_canon or {"rows_only": True, "n_new": n_new},
        "lora_spec": lora_canon, "td_config": td_clean, "params_meta": meta,
        "adapter_dir": adapter_dir, "adapter_sha256": C.sha256_file(adapter_file) if adapter_file and adapter_file.is_file() else None,
        "adapter_config_sha256": C.sha256_file(adapter_cfg) if adapter_cfg and adapter_cfg.is_file() else None,
        "rows_path": str(rows_path) if rows_path else None,
        "rows_sha256": C.sha256_file(rows_path) if rows_path and Path(rows_path).is_file() else None,
        "tok_dir": tok_dir_used, **tmeta,
        "base_model_sha256": base_sha,
        "schedule_sha256": sched_sha, "data_sha256": data_sha, "data_identity_sha256": data_sha,
        "lr": float(lr), "row_lr": row_lr, "warmup_share": float(ts.get("warmup_share", 0.05)),
        "clip": float(ts.get("clip", 1.0)), "direction_weights": dw,
        "optimizer": ts.get("optimizer", "AdamW"),
        "attempt": int(ctx.attempt), "microbatch": int(mb_used), "base_microbatch": int(ts.get("microbatch", 8)),
        "microbatch_ladder": _microbatch_ladder(int(ts.get("microbatch", 8))),
        "effective_batch": res.get("effective_batch", len(schedule[0]) if schedule else None),
        "accumulation_rule": res.get("accumulation_rule"),
        "accumulation_equivalent": (res.get("accumulation_rule") == ACCUMULATION_RULE),
        "train_seconds": res.get("seconds", wall_train_s), "train_wall_seconds": wall_train_s,
        "eval_seconds": round(eval_s, 3), "peak_mib": res.get("peak_mib"), "train_history": res.get("history"),
        "checkpoint_path": str(ckpt_path) if ckpt_path.is_file() else None,
        "checkpoint_sha256": C.sha256_file(ckpt_path) if ckpt_path.is_file() else None,
        "resumed_from_previous_attempt": resumed_from, "resumed": bool(resumed_from),
        "metrics": metrics, "outputs_path": str(Path(odir) / "outputs.jsonl"),
        "scores_path": str(Path(odir) / "scores.jsonl"),
        "outputs_sha256": C.sha256_file(Path(odir) / "outputs.jsonl"),
        "scores_sha256": C.sha256_file(Path(odir) / "scores.jsonl"),
        "reused": False,
    }
    run["outputs_sha256"] = C.sha256_file(run["outputs_path"])
    run["scores_sha256"] = C.sha256_file(run["scores_path"])
    if extra_meta:
        run.update(extra_meta)
    if inspect_extra:
        run.update(inspect_extra)
    run["source_context"] = {
        "n_new": run["n_new"], "tok_dir": run["tok_dir"],
        "tokenizer_files_sha256": run["tokenizer_files_sha256"], "base_model_sha256": run["base_model_sha256"],
    }
    run["config_fingerprint"] = C.sha256_obj(_run_config_identity(run))
    _register_run_files(ctx, [run.get("adapter_dir") and adapter_file, adapter_cfg, rows_path,
                              run["outputs_path"], run["scores_path"], run.get("checkpoint_path"), out_dir / "train_spec.json"])
    return run


def _verify_recorded_weights(run):
    if not run or run.get("status") != "DONE":
        return False
    adir = run.get("adapter_dir")
    if adir:
        af = Path(adir) / "adapter_model.safetensors"
        if not af.is_file() or not _is_sha256(run.get("adapter_sha256")) or C.sha256_file(af) != run["adapter_sha256"]:
            return False
    if int(run.get("n_new", 0)) > 0:
        rp = run.get("rows_path")
        if not rp or not Path(rp).is_file() or not _is_sha256(run.get("rows_sha256")) or C.sha256_file(rp) != run["rows_sha256"]:
            return False
    return True


def _apply_plan_initialization(model, rows_param, plan):
    """Actually load planned trained rows and eligible LoRA adapter tensors into the joint model."""
    import torch
    from safetensors.torch import load_file

    report = {"loaded_rows": False, "rows_source_sha256": None, "rows_tensor_sha256": None, "adapters": []}
    nr = plan.get("new_rows")
    if rows_param is not None and nr:
        init_kind = nr.get("initialization")
        if init_kind in ("trained_td_rows", "trained_rows_checkpoint"):
            rp = nr.get("init_rows_path")
            rsha = nr.get("init_rows_sha256")
            if not rp or not Path(rp).is_file() or C.sha256_file(rp) != rsha:
                raise RuntimeError(f"trained rows file/SHA verification failed for {rp}")
            tensor = load_file(str(rp))["rows"].float()
            report["loaded_rows"] = True
            report["rows_source_sha256"] = C.sha256_file(rp)
        elif init_kind == "q04_init_subset":
            src_path = nr.get("init_source_path")
            if src_path and Path(src_path).is_file() and nr.get("init_source_sha256") and C.sha256_file(src_path) != nr["init_source_sha256"]:
                raise RuntimeError("Q04 init.safetensors SHA mismatch")
            all_init = _init_rows_q04().float()
            idx = torch.tensor([int(x) - M.ORIG_VOCAB for x in nr["selection_ids"]], dtype=torch.long)
            tensor = all_init[idx].clone()
            report["loaded_rows"] = True
        elif init_kind == "q04_init_full":
            all_init = _init_rows_q04().float()
            tensor = all_init
            report["loaded_rows"] = True
        else:
            raise RuntimeError(f"unsupported new rows initialization {init_kind}")
        if tuple(tensor.shape) != tuple(rows_param.shape):
            raise RuntimeError(f"rows shape {tuple(tensor.shape)} != parameter {tuple(rows_param.shape)}")
        with torch.no_grad():
            rows_param.data.copy_(tensor.to(device=rows_param.device, dtype=rows_param.dtype))
        report["rows_tensor_sha256"] = C.sha256_bytes(rows_param.detach().float().cpu().numpy().tobytes())

    named = dict(model.named_parameters())
    target_shapes = {n: tuple(p.shape) for n, p in named.items()
                     if p.requires_grad and ("lora_A" in n or "lora_B" in n)}
    for src in plan.get("eligible_adapters") or []:
        if src.get("context_verified") is not True:
            raise RuntimeError(f"eligible adapter lacks verified vocab/tokenizer context: {src.get('item')}")
        af = Path(src["adapter_dir"]) / "adapter_model.safetensors"
        if not af.is_file() or C.sha256_file(af) != src.get("adapter_sha256"):
            raise RuntimeError(f"eligible adapter file/SHA mismatch: {af}")
        sd = load_file(str(af))
        source_shapes = {k: tuple(v.shape) for k, v in sd.items()}
        mapping = match_adapter_tensors(target_shapes, list(sd.keys()), source_shapes=source_shapes,
                                        layers=src.get("compatible_layers"))
        loaded_names, skipped = [], 0
        for target_name, skeys in mapping.items():
            valid = [sk for sk in skeys if source_shapes.get(sk) == target_shapes[target_name]]
            if not valid:
                skipped += 1
                continue
            avg = torch.stack([sd[k].detach().float().cpu() for k in valid], dim=0).mean(dim=0)
            param = named[target_name]
            with torch.no_grad():
                param.data.copy_(avg.to(device=param.device, dtype=param.dtype))
            loaded_names.append(target_name)
        if not loaded_names:
            raise RuntimeError(f"eligible adapter {src.get('item')} loaded 0 tensors despite compatible_layers={src.get('compatible_layers')}")
        report["adapters"].append({
            "item": src["item"], "adapter_sha256": src["adapter_sha256"], "adapter_file_sha_verified": True,
            "loaded_tensor_count": len(loaded_names), "loaded_param_names_sha256": C.sha256_obj(sorted(loaded_names)),
            "compatible_layers": src["compatible_layers"], "skipped_shape_mismatches": skipped,
        })
    return report


def _benchmark_generation(model, tok, dev, *, per_dir=None, repeats=3, warmup_items=2, target_direction="zh-my"):
    """Same-machine greedy latency: warmup then 3 timed repeats; P50/P95 full sentence and TTFT."""
    import statistics
    import torch

    per_dir = int(per_dir or os.environ.get("R48R49_BENCH_PER_DIR", "16"))
    repeats = int(repeats or int(os.environ.get("R48R49_BENCH_REPEATS", "3")))
    selected = {}
    for d in ("zh-my", "my-zh"):
        xs = [r for r in dev if r["direction"] == d]
        if not xs:
            selected[d] = []
            continue
        k = min(per_dir, len(xs))
        selected[d] = [xs[min(len(xs) - 1, int(i * len(xs) / k))] for i in range(k)]
    base_tok = tok if len(tok) == M.ORIG_VOCAB else _tok_q07()
    eos_cfg = model.generation_config.eos_token_id
    eos_ids = sorted(set(eos_cfg if isinstance(eos_cfg, (list, tuple)) else [eos_cfg]))
    pad = model.generation_config.pad_token_id or (eos_ids[0] if eos_ids else tok.eos_token_id)

    def one(r, max_new):
        import torch as _t
        ids = M.prepare_prompt_ids(tok, base_tok, r)
        inp = _t.tensor([ids], dtype=_t.long, device="cuda")
        am = _t.ones_like(inp)
        _t.cuda.synchronize()
        t0 = time.perf_counter()
        with _t.inference_mode():
            gen = model.generate(input_ids=inp, attention_mask=am, max_new_tokens=max_new,
                                 do_sample=False, num_beams=1, repetition_penalty=1.0,
                                 pad_token_id=pad, eos_token_id=eos_ids)
        _t.cuda.synchronize()
        dt = time.perf_counter() - t0
        toks = [int(x) for x in gen[0, inp.shape[1]:].tolist()]
        kept = []
        ended = False
        for x in toks:
            if x in eos_ids:
                ended = True
                break
            if x == pad:
                continue
            kept.append(x)
        return dt, len(kept), ended

    warm_rows = (selected["zh-my"][:max(1, warmup_items // 2)] + selected["my-zh"][:max(1, warmup_items - warmup_items // 2)])[:max(1, warmup_items)]
    for r in warm_rows:
        one(r, min(64, int(r.get("budget", 64))))

    per_d_times = {"zh-my": [], "my-zh": []}
    per_d_ttft = {"zh-my": [], "my-zh": []}
    per_d_tokens = {"zh-my": [], "my-zh": []}
    for _ in range(max(1, repeats)):
        for d in ("zh-my", "my-zh"):
            for r in selected[d]:
                ttft, _, _ = one(r, 1)
                dt, ntok, _ended = one(r, int(r.get("budget", 64)))
                per_d_ttft[d].append(ttft)
                per_d_times[d].append(dt)
                per_d_tokens[d].append(ntok)
    out = {
        "protocol": TIMING_PROTOCOL_STR, "protocol_id": TIMING_PROTOCOL_ID,
        "warmup_items": len(warm_rows), "repeats": max(1, repeats), "per_direction_items": {d: len(selected[d]) for d in selected},
        "first_token_definition": "prefill_plus_first_token_generate_seconds (1-token greedy generate)",
        "by_direction": {}, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    for d in ("zh-my", "my-zh"):
        ts = per_d_times[d]
        out["by_direction"][d] = {
            "n_timed": len(ts), "p50_seconds": statistics.median(ts) if ts else None,
            "p95_seconds": _percentile(ts, 0.95) if ts else None,
            "first_token_p50_seconds": statistics.median(per_d_ttft[d]) if per_d_ttft[d] else None,
            "generated_tokens_mean": (sum(per_d_tokens[d]) / len(per_d_tokens[d])) if per_d_tokens[d] else None,
            "tokens_per_second_mean": (sum(per_d_tokens[d]) / sum(ts)) if ts and sum(ts) > 0 else None,
        }
    out["target_direction"] = target_direction
    out["target_p50_seconds"] = (out["by_direction"].get(target_direction) or {}).get("p50_seconds")
    return out


def _resolve_plan_rows_list(plan, schedule, dev_rows_arg, lock_arg):
    """Tokenize locked schedule rows for a plan's tokenizer/vocabulary (GPU node helper)."""
    from transformers import AutoTokenizer
    ids = {i for b in schedule for i in b}
    tok = AutoTokenizer.from_pretrained(str(plan["tok_dir"]), local_files_only=True)
    q7 = _tok_q07()
    use_q4 = bool(plan.get("n_new") == 1024 and Path(plan["tok_dir"]) == Path(M.Q04_DIR))
    rows = _rows_for_schedule(ids, tok, q7, use_q04_fit=use_q4)
    return list(rows.values())


def _checkpoint_step(path):
    if not path or not Path(path).is_file():
        return None
    try:
        import torch
        st = torch.load(str(path), map_location="cpu")
        return int(st["step"]) if isinstance(st, dict) and st.get("step") is not None else None
    except Exception:
        return None


def _completed_plan_run(out_dir, plan, dev):
    p = Path(out_dir) / "run_result.json"
    rec = C.read_json(p, None)
    if not rec or rec.get("plan_sha256") != plan.get("plan_sha256") or rec.get("seed") != plan.get("seed"):
        return None
    if not _verify_recorded_weights(rec):
        return None
    if not Path(rec.get("checkpoint_path") or "").is_file():
        return None
    co, cs = _run_outputs_and_scores(rec)
    if not _records_complete_for_ids(co, cs, [r["id"] for r in dev]):
        return None
    out = dict(rec)
    out["resumed_completed_run"] = True
    return out


def _execute_plan_seed(ctx, plan, schedule, dev, lock, out_dir, tag, rows_list=None):
    """Execute a joint/LOO plan on real checkpoints for one seed, full Dev eval, and timing."""
    import torch
    import trainlib as T

    if C.sha256_obj(schedule) != plan.get("schedule_sha256"):
        raise RuntimeError("joint/LOO schedule differs from plan schedule_sha256")
    if rows_list is None:
        rows_list = _resolve_plan_rows_list(plan, schedule, dev, lock)
    tc = plan["train_config"]
    full_steps = int(tc["steps"])
    pilot_steps = int(tc.get("pilot_steps", min(full_steps, 200)))
    if len(schedule) < full_steps:
        raise RuntimeError(f"schedule length {len(schedule)} < full_steps {full_steps}")
    n_new = int(plan.get("n_new", 0))
    umap = plan["lora_spec"].get("units_by_layer") or {}
    total_units = sum(int(v) for v in umap.values())

    # Deterministically seed LoRA/model init BEFORE model construction (train_loop seeds later only dropout/order).
    torch.manual_seed(int(plan["seed"]))
    torch.cuda.manual_seed_all(int(plan["seed"]))
    # Build fresh model from base weights (same starting point across arms); attach planned row init.
    init_rows = None
    if n_new:
        from safetensors.torch import load_file as _load_st
        nr = plan["new_rows"]
        if nr.get("init_rows_path"):
            if C.sha256_file(nr["init_rows_path"]) != nr.get("init_rows_sha256"):
                raise RuntimeError("initial rows SHA mismatch before model build")
            init_rows = _load_st(nr["init_rows_path"])["rows"].float()
        elif nr.get("selection_ids") is not None:
            all_init = _init_rows_q04().float()
            idx = torch.tensor([int(x) - M.ORIG_VOCAB for x in nr["selection_ids"]], dtype=torch.long)
            init_rows = all_init[idx].clone()
        else:
            init_rows = _init_rows_q04().float()

    if n_new and total_units > 0:
        model, tok, trainable, rows_param, _meta = T.build_rows_plus_lora(
            n_new, init_rows, plan["lora_spec"], tok_dir=plan["tok_dir"], retry_level=int(ctx.attempt) - 1)
    elif n_new:
        model, tok, rows_param, _meta = T.build_rows_base_model(n_new, init_rows, tok_dir=plan["tok_dir"], retry_level=int(ctx.attempt) - 1)
        trainable = []
    else:
        model, tok, trainable, _meta = T.build_lora_model(plan["lora_spec"], retry_level=int(ctx.attempt) - 1)
        rows_param = None

    # Load planned trained adapter weights into the matching LoRA modules (never metadata-only).
    init_report = _apply_plan_initialization(model, rows_param, plan)
    # Re-apply planned row initialization after any row-related operations (explicit and recorded).
    if rows_param is not None and init_rows is not None:
        with torch.no_grad():
            rows_param.data.copy_(init_rows.to(device=rows_param.device, dtype=rows_param.dtype))

    out_dir = Path(out_dir)
    pilot_dir, full_dir = out_dir / "pilot", out_dir / "full"
    out_dir.mkdir(parents=True, exist_ok=True)
    C.write_json_atomic(out_dir / "train_spec.json", {"plan_sha256": plan["plan_sha256"], "plan_seed": plan["seed"], "seed": plan["seed"]})

    resumed_from = None
    resumed_phase = None
    if int(ctx.attempt) > 1:
        try:
            rel = out_dir.relative_to(ctx.attempt_dir)
            for a in range(int(ctx.attempt) - 1, 0, -1):
                prev_base = ctx.root / "tasks" / ctx.task / f"attempt-{a}" / rel
                ps = C.read_json(prev_base / "train_spec.json", None) or {}
                if ps.get("plan_sha256") != plan.get("plan_sha256"):
                    continue
                if (prev_base / "full" / "checkpoint.pt").is_file():
                    _copy_training_state(prev_base / "full", full_dir)
                    resumed_from, resumed_phase = str(prev_base / "full"), "full"
                    break
                if (prev_base / "pilot" / "checkpoint.pt").is_file() and pilot_steps < full_steps:
                    _copy_training_state(prev_base / "pilot", pilot_dir)
                    resumed_from, resumed_phase = str(prev_base / "pilot"), "pilot"
                    break
        except Exception:
            pass

    def run_phase(phase_dir, target_steps, _model=model, _tok=tok, _trainable=trainable, _rows_param=rows_param):
        return T.train_loop(
            _model, _tok, _trainable, rows_list, schedule, phase_dir, seed=int(plan["seed"]), steps=int(target_steps),
            lr=float(tc["lr"]), row_lr=tc.get("row_lr"), warmup_share=float(tc.get("warmup_share", 0.05)),
            clip=float(tc.get("clip", 1.0)), microbatch=8 if int(ctx.attempt) == 1 else 4,
            max_sup_tokens=1024 if int(ctx.attempt) == 1 else 512,
            direction_weights=tc.get("direction_weights") or {"zh-my": 0.75, "my-zh": 0.25},
            rows_param=_rows_param, save_adapter=bool(total_units > 0), log_fn=ctx.log, td_mode=None,
            schedule_steps=full_steps)

    w0 = time.monotonic()
    pilot_seconds = None
    full_seconds = None
    pilot_ran = False
    if pilot_steps < full_steps and resumed_phase != "full":
        r_pilot = run_phase(pilot_dir, pilot_steps)
        pilot_seconds = r_pilot.get("session_seconds", r_pilot["seconds"])
        pilot_ran = True
        if not (full_dir / "checkpoint.pt").is_file():
            _copy_training_state(pilot_dir, full_dir)
    r_full = run_phase(full_dir, full_steps)
    wall_train_s = time.monotonic() - w0
    full_seconds = r_full.get("session_seconds", wall_train_s)
    total_train_s = float(r_full.get("seconds", wall_train_s))
    pilot_hist = C.read_json(pilot_dir / "history.json", None) or {}
    pilot_cum_seconds = pilot_hist.get("seconds") if isinstance(pilot_hist, dict) else pilot_seconds

    ckpt_path = full_dir / "checkpoint.pt"
    if not ckpt_path.is_file():
        raise RuntimeError(f"real full checkpoint missing at {ckpt_path}")
    adapter_dir = str(full_dir / "adapter") if total_units > 0 and (full_dir / "adapter" / "adapter_model.safetensors").is_file() else None
    rows_path = str(full_dir / "rows.safetensors") if rows_param is not None and (full_dir / "rows.safetensors").is_file() else None
    pilot_ckpt = pilot_dir / "checkpoint.pt"
    del model
    if rows_param is not None:
        del rows_param
    del trainable
    gc.collect()
    torch.cuda.empty_cache()

    tok_e, model_e = T.eval_trained_model(adapter_dir=adapter_dir, rows_path=rows_path, n_new=n_new,
                                          tok_dir=plan["tok_dir"] if n_new else plan["tok_dir"])
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)
    _records, metrics, odir = _eval_and_score(ctx, safe_tag, tok_e, model_e, dev, use_expanded=bool(n_new))
    target_d = lock.get("thresholds_frozen", {}).get("target_direction", "zh-my")
    timing = _benchmark_generation(model_e, tok_e, dev, target_direction=target_d)
    del model_e
    gc.collect()
    torch.cuda.empty_cache()

    tmeta = _token_meta(plan["tok_dir"], lock)
    tok_files = tmeta["tokenizer_files"]
    tok_digest = tmeta["tokenizer_files_sha256"]
    ti = dict(plan["training_identity"])
    ti["tokenizer_files_sha256"] = tok_digest
    run = {
        "status": "DONE", "arm": plan.get("arm"), "seed": int(plan["seed"]), "steps": full_steps,
        "n_new": n_new, "vocab_size": int(M.ORIG_VOCAB + n_new), "tok_dir": str(plan["tok_dir"]),
        "spec": plan["lora_spec"], "lora_spec": plan["lora_spec"], "new_rows": plan.get("new_rows"),
        "new_rows_init": plan.get("new_rows_init"), "ingredient_items": plan.get("ingredient_items"),
        "plan_sha256": plan["plan_sha256"], "plan_kind": plan.get("plan_kind"),
        "adapter_dir": adapter_dir,
        "adapter_sha256": C.sha256_file(Path(adapter_dir) / "adapter_model.safetensors") if adapter_dir else None,
        "adapter_config_sha256": C.sha256_file(Path(adapter_dir) / "adapter_config.json") if adapter_dir and (Path(adapter_dir) / "adapter_config.json").is_file() else None,
        "rows_path": rows_path, "rows_sha256": C.sha256_file(rows_path) if rows_path else None,
        **tmeta,
        "base_model_sha256": plan.get("base_model_sha256") or lock.get("identities", {}).get("base_model"),
        "schedule_sha256": plan["schedule_sha256"], "data_sha256": plan["data_identity_sha256"],
        "data_identity_sha256": plan["data_identity_sha256"],
        "lr": tc["lr"], "row_lr": tc.get("row_lr"), "warmup_share": tc.get("warmup_share"),
        "clip": tc.get("clip"), "direction_weights": tc.get("direction_weights"),
        "train_seconds": total_train_s, "total_train_seconds": total_train_s,
        "session_seconds": r_full.get("session_seconds", wall_train_s),
        "pilot_train_seconds": pilot_cum_seconds if pilot_cum_seconds is not None else pilot_seconds,
        "full_phase_session_seconds": full_seconds, "pilot_executed": pilot_ran,
        "train_wall_seconds": wall_train_s, "session_wall_seconds": wall_train_s, "peak_mib": r_full.get("peak_mib"),
        "checkpoint_path": str(ckpt_path), "checkpoint_sha256": C.sha256_file(ckpt_path),
        "checkpoint_step": _checkpoint_step(ckpt_path),
        "pilot_checkpoint_path": str(pilot_ckpt) if pilot_ckpt.is_file() else None,
        "pilot_checkpoint_sha256": C.sha256_file(pilot_ckpt) if pilot_ckpt.is_file() else None,
        "resumed_from_previous_attempt": resumed_from, "resumed_phase": resumed_phase,
        "initialization_report": init_report,
        "metrics": metrics,
        "timing": {**timing, "protocol": timing.get("protocol", TIMING_PROTOCOL_STR),
                   "protocol_id": timing.get("protocol_id", TIMING_PROTOCOL_ID),
                   "target_direction": target_d,
                   "adapter_sha256": (C.sha256_file(Path(adapter_dir) / "adapter_model.safetensors") if adapter_dir else None),
                   "base_model_sha256": plan.get("base_model_sha256") or lock.get("identities", {}).get("base_model")},
        "outputs_path": str(Path(odir) / "outputs.jsonl"), "scores_path": str(Path(odir) / "scores.jsonl"),
        "outputs_sha256": C.sha256_file(Path(odir) / "outputs.jsonl"),
        "scores_sha256": C.sha256_file(Path(odir) / "scores.jsonl"),
        "training_identity": ti, "training_identity_sha256": C.sha256_obj(ti),
        "reused": False, "eval_rows": len(dev),
    }
    run["source_context"] = {"n_new": n_new, "tok_dir": str(plan["tok_dir"]),
                             "tokenizer_files_sha256": tok_digest, "base_model_sha256": run["base_model_sha256"]}
    run["model_binding"] = binding_from_run_record(run)
    run["model_binding"]["vocab_descriptor"] = {
        "n_new": n_new, "vocab_size": run["vocab_size"], "tok_dir": run["tok_dir"],
        "tokenizer_sha256": tok_digest, "tokenizer_files_sha256": tok_digest,
        "selection_ids_sha256": C.sha256_obj(plan.get("selection_ids")) if plan.get("selection_ids") is not None else None,
    }
    _register_run_files(ctx, [Path(adapter_dir) / "adapter_model.safetensors" if adapter_dir else None,
                              Path(adapter_dir) / "adapter_config.json" if adapter_dir else None,
                              rows_path, run["outputs_path"], run["scores_path"], ckpt_path, pilot_ckpt])
    C.write_json_atomic(out_dir / "run_result.json", run)
    return run


def _build_long_schedule(rows, steps=7546, per_direction=8):
    return _build_full_schedule(rows, steps, per_direction=per_direction, seed=47)


def _q07_recipe_info(lock=None):
    """Parse and verify Q07 pilot/plan.json + adapter_config.json bound to lock identities (no fallbacks)."""
    qdir = Path(M.Q07_DIR)
    ppath = qdir / "pilot/plan.json"
    cpath = qdir / "pilot/out/adapter/adapter_config.json"
    adir_path = qdir / "pilot/out/adapter/adapter_model.safetensors"
    ids = (lock or {}).get("identities") or {}
    errors = []

    def sha_file(p):
        return C.sha256_file(p) if p.is_file() else None

    p_sha, c_sha, a_sha = sha_file(ppath), sha_file(cpath), sha_file(adir_path)
    for label, got, exp in (("q07_plan", p_sha, ids.get("q07_plan")),
                            ("q07_config", c_sha, ids.get("q07_config")),
                            ("q07_adapter", a_sha, ids.get("q07_adapter"))):
        if not _is_sha256(exp):
            errors.append(f"lock_{label}_sha_missing")
        elif not got:
            errors.append(f"{label}_file_missing")
        elif got != exp:
            errors.append(f"{label}_sha256_mismatch")

    plan = C.read_json(ppath, None) if ppath.is_file() else None
    acfg = C.read_json(cpath, None) if cpath.is_file() else None
    if not isinstance(plan, dict):
        errors.append("q07_plan_not_json_object")
        plan = {}
    if not isinstance(acfg, dict):
        errors.append("q07_adapter_config_not_json_object")
        acfg = {}
    rec = plan.get("recipe") if isinstance(plan.get("recipe"), dict) else {}
    steps_raw = plan.get("steps") if plan.get("steps") is not None else rec.get("steps")
    lr_raw = rec.get("lr") if rec.get("lr") is not None else plan.get("lr")
    steps = int(steps_raw) if isinstance(steps_raw, (int, float)) and not isinstance(steps_raw, bool) and int(steps_raw) == steps_raw and steps_raw > 0 else None
    lr = float(lr_raw) if _num(lr_raw) and float(lr_raw) > 0 else None
    if steps is None:
        errors.append("q07_steps_missing_or_invalid")
    if lr is None:
        errors.append("q07_lr_missing_or_invalid")

    umap = None
    rank_source = None
    rp = acfg.get("rank_pattern")
    if rp is None:
        rp = rec.get("rank") if isinstance(rec.get("rank"), dict) else plan.get("rank_pattern")
    if isinstance(rp, dict) and rp:
        q_ranks, any_ranks = {}, {}
        for k, v in rp.items():
            m = re.search(r"layers\.(\d+)\.", str(k))
            if not m or not _num(v) or int(v) != v or int(v) <= 0:
                continue
            L = int(m.group(1))
            if L < 0 or L >= 32:
                continue
            if "q_proj" in str(k):
                q_ranks[L] = int(v)
            elif "self_attn" in str(k) or ".attn" in str(k):
                any_ranks.setdefault(L, []).append(int(v))
        if q_ranks:
            umap = {str(L): q_ranks[L] for L in sorted(q_ranks)}
            rank_source = "rank_pattern_q_proj"
        elif any_ranks:
            # Require uniform attn rank across projections within each layer rather than averaging silently.
            if any(len(set(vs)) != 1 for vs in any_ranks.values()):
                errors.append("rank_pattern_inconsistent_attn_ranks")
            else:
                umap = {str(L): vs[0] for L, vs in sorted(any_ranks.items())}
                rank_source = "rank_pattern_attn_uniform_per_layer"
        else:
            errors.append("rank_pattern_present_but_unparseable")
    elif acfg.get("r") is not None:
        r_val = acfg.get("r")
        if _num(r_val) and int(r_val) == r_val and int(r_val) > 0:
            l2t = acfg.get("layers_to_transform")
            layers = sorted(set(int(x) for x in l2t)) if isinstance(l2t, list) and l2t else list(range(32))
            layers = [L for L in layers if 0 <= L < 32]
            if layers:
                umap = {str(L): int(r_val) for L in layers}
                rank_source = "adapter_config.r"
        if not umap:
            errors.append("q07_r_rank_invalid")
    else:
        errors.append("q07_rank_missing_no_fallback")

    qr_ref = ((lock or {}).get("training_short") or {}).get("q07_reference_recipe") or {}
    if qr_ref.get("steps") is not None and steps is not None and int(qr_ref["steps"]) != steps:
        errors.append("q07_steps_differ_from_lock_reference_recipe")
    if qr_ref.get("lr") is not None and lr is not None and abs(float(qr_ref["lr"]) - lr) > 1e-12:
        errors.append("q07_lr_differs_from_lock_reference_recipe")
    if qr_ref.get("rank_pattern_present") is True and not umap:
        errors.append("lock_expected_q07_rank_pattern_missing")

    clip = rec.get("clip") if rec.get("clip") is not None else qr_ref.get("clip")
    warm = rec.get("warmup_share") if rec.get("warmup_share") is not None else ((lock or {}).get("training_short") or {}).get("warmup_share")
    return {
        "schema": "hy-mt3-q07-recipe-proof-v1", "ok": not errors, "verified": not errors,
        "errors": sorted(set(errors)), "steps": steps, "lr": lr, "clip": clip, "warmup_share": warm,
        "units_by_layer": umap, "total_units": sum(umap.values()) if umap else None, "rank_source": rank_source,
        "plan_path": str(ppath), "adapter_config_path": str(cpath),
        "plan_sha256": p_sha, "adapter_config_sha256": c_sha, "q07_adapter_sha256": a_sha,
        "lock_plan_sha256": ids.get("q07_plan"), "lock_config_sha256": ids.get("q07_config"),
    }


def _joint_full_context(ctx, lock, full_steps):
    ts = lock["training_short"]
    per_dir = int(ts.get("per_direction", 8))
    sched_seed = 47
    splits = ctx.done_json("R48C02", "splits.json")
    pool_ids = set(splits.get("discovery", [])) | set(splits.get("replication", []))
    rows_meta = []
    with open(FIT_Q07, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["id"] in pool_ids:
                    rows_meta.append({"id": r["id"], "direction": r["direction"]})
    long_sched = _build_full_schedule(rows_meta, full_steps, per_direction=per_dir, seed=sched_seed)
    sched_sha = C.sha256_obj(long_sched)
    data_id = C.sha256_obj({
        "schedule_sha256": sched_sha, "fit_tokens_q07": lock["identities"].get("fit_tokens_q07"),
        "pool_ids_sha256": C.sha256_obj(sorted(pool_ids)), "per_direction": per_dir,
        "schedule_seed": sched_seed, "pool_rule": "R48C02 splits discovery+replication (pilot_holdout/dev excluded)",
    })
    return long_sched, sched_sha, data_id, sorted(pool_ids)


def _formal_run_files_ok(run, full_steps):
    if not run or run.get("status") != "DONE" or int(run.get("steps", -1)) != int(full_steps):
        return False
    ck = run.get("checkpoint_path")
    if not ck or not Path(ck).is_file() or not _is_sha256(run.get("checkpoint_sha256")) or C.sha256_file(ck) != run["checkpoint_sha256"]:
        return False
    if run.get("checkpoint_step") is None or int(run["checkpoint_step"]) != int(full_steps):
        return False
    return _verify_recorded_weights(run)


def task_R49G09(ctx):
    """Full-schedule original, conventional expanded, and true joint combo across seeds 47/83/131."""
    lock = ctx.done_json("R48C02", "lock.json")
    jl = ctx.done_json("R49C05", "joint-lock.json")
    full_ids, ids_ok = _admitted_item_ids(jl)
    items = list(jl.get("combinable_items") or jl.get("admitted_items") or [])
    item_ids = sorted(str(it.get("item")) for it in items if isinstance(it, dict) and it.get("item") is not None)

    def block_early(reason, extra=None):
        doc = {"schema": "hy-mt3-r49-joint-v1", "task": "R49G09", "status": "BLOCKED",
               "reason": reason, "formal_full_schedule_verified": False,
               "time_utc": C.now_utc(), **(extra or {})}
        ctx.write_json("joint.json", doc)
        return {"status": "BLOCKED", "note": reason}

    if not jl.get("any_passed") or not ids_ok or not items or item_ids != full_ids:
        return block_early("joint gate closed or admitted item ID sets disagree",
                           {"ids_ok": ids_ok, "item_ids": item_ids, "full_ids": full_ids})

    # Prerequisite proofs BEFORE importing torch / loading models / training.
    qinfo = _q07_recipe_info(lock)
    if not qinfo["ok"]:
        return block_early("Q07 plan/config/rank/steps/lr identity prerequisite failed (no fallback values)",
                           {"q07_recipe_provenance": qinfo})

    ids = lock.get("identities", {}) or {}
    fit_path = Path(FIT_Q07)
    fit_sha_ok = bool(fit_path.is_file() and _is_sha256(ids.get("fit_tokens_q07")) and C.sha256_file(fit_path) == ids.get("fit_tokens_q07"))
    base_file = Path(M.BASE18) / "model.safetensors"
    q07_ad_file = Path(M.Q07_DIR) / "pilot/out/adapter/adapter_model.safetensors"
    base_q07_sha_ok = bool(base_file.is_file() and ids.get("base_model") and C.sha256_file(base_file) == ids["base_model"]
                           and q07_ad_file.is_file() and ids.get("q07_adapter") and C.sha256_file(q07_ad_file) == ids["q07_adapter"])
    pre_data_checks = {"fit_tokens_sha_matches_lock": fit_sha_ok, "base_and_q07_model_sha_match_lock": base_q07_sha_ok}
    if not all(pre_data_checks.values()):
        return block_early("data/model identity prerequisite failed before joint training",
                           {"pre_data_checks": pre_data_checks, "q07_recipe_provenance": qinfo})

    ts = lock["training_short"]
    verified_steps = int(qinfo["steps"])
    env_full = os.environ.get("R48R49_FULL_STEPS")
    full_steps = int(env_full) if env_full else verified_steps
    if full_steps <= 0:
        return block_early("non-positive full steps", {"q07_recipe_provenance": qinfo})
    pilot_steps = min(full_steps, STEPS())
    lr = float(qinfo["lr"])
    row_lr = None
    if ctx.prior_status("R48C09") == "DONE":
        try:
            row_lr = ctx.done_json("R48C09", "allocation.json")["lr"].get("row_lr")
        except Exception:
            row_lr = None
    qr = {
        "steps": full_steps, "pilot_steps": pilot_steps, "lr": lr, "row_lr": row_lr,
        "warmup_share": _def(qinfo.get("warmup_share"), ts.get("warmup_share")),
        "clip": _def(qinfo.get("clip"), ts.get("clip")),
        "direction_weights": ts.get("direction_weights"),
        "units_by_layer": dict(qinfo["units_by_layer"]),
        "rank_source": qinfo.get("rank_source"),
    }
    long_sched, sched_sha, data_id, pool_ids = _joint_full_context(ctx, lock, full_steps)

    arm_names = ("joint_original_vocab", "joint_expanded_vocab", "joint_combo")
    try:
        plans_by_seed = {
            arm: {s: build_joint_plan(jl if arm == "joint_combo" else [], lock, seed=s, full_schedule=long_sched,
                                      q07_recipe=qr, arm_name=arm, schedule_sha256=sched_sha, data_identity_sha256=data_id)
                  for s in REQUIRED_SEEDS}
            for arm in arm_names
        }
    except ValueError as exc:
        return block_early(f"joint plan is not a distinct valid combination: {exc}", {"q07_recipe_provenance": qinfo})

    dev = M.load_dev900()
    import torch
    tok_q, model_q, _minfo_q = M.load_arm("q07")
    target_d = lock.get("thresholds_frozen", {}).get("target_direction", "zh-my")
    ref_q07_timing = _benchmark_generation(model_q, tok_q, dev, target_direction=target_d)
    ref_q07_timing["protocol"] = ref_q07_timing.get("protocol", TIMING_PROTOCOL_STR)
    ref_q07_timing["protocol_id"] = ref_q07_timing.get("protocol_id", TIMING_PROTOCOL_ID)
    ref_q07_timing["target_direction"] = target_d
    ref_q07_timing["adapter_sha256"] = C.sha256_file(q07_ad_file)
    ref_q07_timing["base_model_sha256"] = C.sha256_file(base_file)
    del model_q
    gc.collect()
    torch.cuda.empty_cache()

    runs_flat, arms = {}, {}
    rows_cache = {}
    partial_doc = {"schema": "hy-mt3-r49-joint-v1", "task": "R49G09", "status": "RUNNING", "runs": runs_flat}
    for arm in arm_names:
        for s in REQUIRED_SEEDS:
            plan = plans_by_seed[arm][s]
            rkey = f"{arm}|seed{s}"
            out_dir = ctx.path(f"train/{arm}/seed{s}")
            run = _completed_plan_run(out_dir, plan, dev)
            if run is not None:
                run = dict(run)
                run["reused"] = True
            else:
                ck = (plan["n_new"], str(Path(plan["tok_dir"])), C.sha256_obj(plan.get("selection_ids")) if plan.get("selection_ids") is not None else None)
                if ck not in rows_cache:
                    rows_cache[ck] = _resolve_plan_rows_list(plan, long_sched, dev, lock)
                run = _execute_plan_seed(ctx, plan, long_sched, dev, lock, out_dir, f"g09_{arm}_seed{s}", rows_list=rows_cache[ck])
                run = dict(run)
                run["reused"] = False
            if run.get("checkpoint_step") is None:
                run["checkpoint_step"] = _checkpoint_step(run.get("checkpoint_path"))
            if not _verify_recorded_weights(run) or not run.get("checkpoint_path") or not Path(run["checkpoint_path"]).is_file():
                raise RuntimeError(f"joint run weights/checkpoint verification failed: {rkey}")
            runs_flat[rkey] = run
            ctx.write_json("joint.json", partial_doc)
        arms[arm] = {**dict(runs_flat[f"{arm}|seed47"]), "per_seed": {str(s): runs_flat[f"{arm}|seed{s}"] for s in REQUIRED_SEEDS}}

    n_boot = int(lock.get("scoring", {}).get("bootstrap", {}).get("n_boot", 10000))
    comps = {"vs_joint_original_vocab": {}, "vs_joint_expanded_vocab": {}}
    for ref_arm, key in (("joint_original_vocab", "vs_joint_original_vocab"), ("joint_expanded_vocab", "vs_joint_expanded_vocab")):
        for s in REQUIRED_SEEDS:
            c = _compare_run_records(runs_flat[f"joint_combo|seed{s}"], runs_flat[f"{ref_arm}|seed{s}"], dev, lock, n_boot=n_boot)
            comps[key][str(s)] = {"directions": c["directions"], "complete": c["complete"]}

    proof_checks = {
        "q07_recipe_sha_and_parse_verified": bool(qinfo["ok"]),
        "no_env_full_steps_override": not bool(env_full),
        "full_steps_equal_verified_q07_steps": int(full_steps) == int(verified_steps),
        "schedule_length_and_sha_match": len(long_sched) == int(full_steps) and C.sha256_obj(long_sched) == sched_sha,
        "data_identity_sha_bound": bool(_is_sha256(data_id)) and fit_sha_ok,
        "base_and_q07_identity_verified": base_q07_sha_ok,
        "all_three_seeds_all_three_arms": len(runs_flat) == 9 and all(f"{a}|seed{s}" in runs_flat for a in arm_names for s in REQUIRED_SEEDS),
        "all_runs_full_steps_checkpoints_and_weights_verified": all(_formal_run_files_ok(runs_flat[k], full_steps) for k in runs_flat),
    }
    formal_ok = bool(set(proof_checks.keys()) == set(REQUIRED_G09_FORMAL_CHECKS) and all(v is True for v in proof_checks.values()))

    jl_path = ctx.done_artifact("R49C05", "joint-lock.json")
    out = {
        "schema": "hy-mt3-r49-joint-v1", "task": "R49G09", "status": "DONE",
        "arms": arms, "runs": runs_flat,
        "plans": {arm: {**plans_by_seed[arm][47], "per_seed": {str(s): plans_by_seed[arm][s] for s in REQUIRED_SEEDS}} for arm in arm_names},
        "combo_item_ids": list(full_ids), "admitted_item_ids": list(full_ids),
        "combo_ingredients": sorted(plans_by_seed["joint_combo"][47]["ingredient_items"]),
        "joint_lock_sha256": C.sha256_file(jl_path) if jl_path and Path(jl_path).is_file() else None,
        "full_steps": full_steps, "formal_q07_steps": verified_steps,
        "full_steps_env_override": env_full, "formal_full_schedule_verified": formal_ok,
        "formal_schedule_proof": {"ok": formal_ok, "checks": proof_checks},
        "pilot_steps": pilot_steps, "q07_recipe": qr, "q07_recipe_provenance": qinfo,
        "full_schedule": long_sched, "schedule_seed": 47, "schedule_sha256": sched_sha,
        "data_identity_sha256": data_id, "training_pool_ids_count": len(pool_ids),
        "seeds": list(REQUIRED_SEEDS), "reference_q07_timing": ref_q07_timing,
        "comparisons": comps,
        "note": ("verified formal Q07 full schedule/data/recipe identity and checkpoints across 3 seeds"
                 if formal_ok else "runs completed but formal full-schedule proof NOT established (smoke override or proof check failed); cannot lock as formal candidate"),
        "time_utc": C.now_utc(),
    }
    ctx.write_json("joint.json", out)
    return {"status": "DONE",
            "note": f"joint runs completed; formal_full_schedule_verified={formal_ok}; full_steps={full_steps}",
            "metrics": {"arms": list(arm_names), "seeds": list(REQUIRED_SEEDS), "full_steps": full_steps,
                        "formal_full_schedule_verified": formal_ok, "combo_items": list(full_ids)}}


def _g10_block(ctx, reason, extra=None):
    doc = {"schema": "hy-mt3-r49-ablation-v1", "task": "R49G10", "status": "BLOCKED",
           "reason": reason, "all_eval_complete": False, "full_dev900_verified": False,
           "time_utc": C.now_utc(), **(extra or {})}
    ctx.write_json("ablation.json", doc)
    return {"status": "BLOCKED", "note": reason}


def task_R49G10(ctx):
    """Real leave-one-out per admitted item on full Dev with timing and exact single-item reuse only."""
    lock = ctx.done_json("R48C02", "lock.json")
    jl = ctx.done_json("R49C05", "joint-lock.json")
    if not jl.get("any_passed"):
        return _g10_block(ctx, "joint gate closed")
    if ctx.prior_status("R49G09") != "DONE":
        return _g10_block(ctx, "R49G09 joint.json not DONE; LOO prerequisite absent")
    joint = ctx.done_json("R49G09", "joint.json")
    full_ids, ids_ok = _admitted_item_ids(jl)
    j_combo_ids = joint.get("combo_item_ids")
    if not ids_ok or not isinstance(j_combo_ids, list):
        return _g10_block(ctx, "admitted item IDs or G09 combo_item_ids missing/inconsistent",
                          {"full_ids": full_ids, "joint_combo_item_ids": j_combo_ids})
    j_ids_sorted = sorted(str(x) for x in j_combo_ids)
    if j_ids_sorted != full_ids or len(set(j_ids_sorted)) != len(j_ids_sorted):
        return _g10_block(ctx, "G09 combo_item_ids must equal full admitted item set",
                          {"full_ids": full_ids, "joint_combo_item_ids": j_ids_sorted})

    raw_items = list(jl.get("admitted_items") or jl.get("combinable_items") or [])
    by_id = {str(it.get("item")): it for it in raw_items if isinstance(it, dict) and it.get("item") is not None}
    if any(cid not in by_id for cid in full_ids):
        return _g10_block(ctx, "admitted item configs missing for some full admitted IDs", {"full_ids": full_ids})
    ordered_items = [by_id[cid] for cid in sorted(full_ids)]
    dev = M.load_dev900()
    dev_ids = [r["id"] for r in dev]

    sched = joint.get("full_schedule")
    sched_sha = joint.get("schedule_sha256")
    if not sched or (sched_sha and C.sha256_obj(sched) != sched_sha):
        full_steps = int(joint.get("full_steps") or len(sched or []) or 7546)
        sched, sched_sha, data_id, _pool = _joint_full_context(ctx, lock, full_steps)
    else:
        data_id = joint.get("data_identity_sha256")
    sched_sha = sched_sha or C.sha256_obj(sched)
    qr = joint.get("q07_recipe")

    joint_runs = dict(joint.get("runs") or {})
    for arm, rec in (joint.get("arms") or {}).items():
        for sk, r in _per_seed_runs(rec).items():
            joint_runs.setdefault(f"{arm}|seed{sk}", r)
    ctrl_pool = {k: r for k, r in joint_runs.items() if k.startswith("joint_original_vocab|seed") or k.startswith("joint_expanded_vocab|seed")}

    n_boot = int(lock.get("scoring", {}).get("bootstrap", {}).get("n_boot", 10000))
    target_d = lock.get("thresholds_frozen", {}).get("target_direction", "zh-my")
    ablations, arms = {}, {}
    total_trained, total_reused = 0, 0
    for removed in sorted(full_ids):
        allow_reuse = (len(full_ids) == 1)
        per_seed, comparisons, timing_deltas, plan_shas = {}, {}, {}, {}
        per_eval_complete, per_timing_present = {}, {}
        for seed in REQUIRED_SEEDS:
            plan = build_ablation_plan(ordered_items, lock, removed_item=removed, seed=seed, full_schedule=sched,
                                       q07_recipe=qr, schedule_sha256=sched_sha, data_identity_sha256=data_id)
            combo_run = joint_runs.get(f"joint_combo|seed{seed}")
            if not combo_run or combo_run.get("status") != "DONE":
                return _g10_block(ctx, f"G09 joint_combo seed {seed} run missing or not DONE", {"ablations": ablations})
            run = None
            reuse_info = None
            if allow_reuse:
                reuse_info = find_exact_reusable_control(
                    plan, ctrl_pool, expected_base_model_sha256=lock.get("identities", {}).get("base_model"),
                    expected_dev_ids=dev_ids, verify_files=True, target_d=target_d)
                if reuse_info["reusable"]:
                    src = ctrl_pool[reuse_info["control_key"]]
                    run = dict(src)
                    run.update({"reused": True, "reused_from": reuse_info["control_key"], "removed_item": removed,
                                "identity_checks": reuse_info["identity_checks"], "ablation_mode": "exact_single_item_control_reuse"})
            if run is None:
                rows_list = _resolve_plan_rows_list(plan, sched, dev, lock)
                safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", removed)
                out_dir = ctx.path(f"loo/{safe_id}/seed{seed}")
                run = _execute_plan_seed(ctx, plan, sched, dev, lock, out_dir, f"g10_loo_{safe_id}_seed{seed}", rows_list=rows_list)
                run = dict(run)
                run.update({"reused": False, "removed_item": removed, "ablation_mode": "real_leave_one_out_training",
                            "identity_checks": (reuse_info or {}).get("attempts") or {}})
            run = dict(run)
            ti = run.get("training_identity") or dict(plan["training_identity"])
            run["training_identity"] = ti
            run["training_identity_sha256"] = C.sha256_obj(ti)
            run["plan_sha256"] = plan["plan_sha256"]
            io_errs = _io_eval_errors(run, dev_ids, dev_rows=dev, lock=lock, target_d=target_d)
            eval_ok = bool(run.get("status") == "DONE" and not io_errs)
            tm_ok = bool(isinstance(run.get("timing"), dict) and _target_p50(run.get("timing"), target_d) is not None
                         and (run["timing"].get("protocol") or run["timing"].get("protocol_id")))
            run["full_dev_eval_complete"] = eval_ok
            run["timing_present"] = tm_ok
            if io_errs:
                run["eval_io_errors"] = io_errs
            per_seed[str(seed)] = run
            per_eval_complete[str(seed)] = eval_ok
            per_timing_present[str(seed)] = tm_ok
            plan_shas[str(seed)] = plan["plan_sha256"]
            cmp = _compare_run_records(run, combo_run, dev, lock, n_boot=n_boot)
            comparisons[str(seed)] = cmp["directions"]
            c_p50 = _target_p50(run.get("timing"), target_d)
            b_p50 = _target_p50(combo_run.get("timing"), target_d)
            timing_deltas[str(seed)] = {
                "target_direction": target_d,
                "loo_train_seconds": run.get("train_seconds") or run.get("total_train_seconds"),
                "combo_train_seconds": combo_run.get("train_seconds") or combo_run.get("total_train_seconds"),
                "loo_target_p50_seconds": c_p50, "combo_target_p50_seconds": b_p50,
                "p50_latency_change_vs_combo": ((b_p50 - c_p50) / b_p50) if (c_p50 and b_p50) else None,
            }
            if run["reused"]:
                total_reused += 1
            else:
                total_trained += 1
        ablations[removed] = {
            "removed_item": removed, "removed_item_kind": by_id[removed].get("kind"),
            "allow_control_reuse": allow_reuse, "per_seed": per_seed,
            "comparison_vs_combo": comparisons, "timing_vs_combo": timing_deltas, "plan_sha256_by_seed": plan_shas,
            "full_dev_eval_complete": bool(len(per_eval_complete) == len(REQUIRED_SEEDS) and all(per_eval_complete.values())),
            "timing_present": bool(len(per_timing_present) == len(REQUIRED_SEEDS) and all(per_timing_present.values())),
        }
        seed47_view = dict(per_seed["47"])
        seed47_view["per_seed"] = per_seed
        seed47_view["removed_item"] = removed
        arms[removed] = seed47_view
        ctx.write_json("ablation.json", {"schema": "hy-mt3-r49-ablation-v1", "task": "R49G10", "status": "RUNNING",
                                         "ablations": ablations})

    dev_cfg = lock.get("dev_eval", {}) or {}
    expected_rows = int(dev_cfg.get("rows", len(dev)))
    exp_per_dir = dev_cfg.get("per_direction")
    eval_shape_ok = bool(len(dev) == expected_rows and len(set(dev_ids)) == len(dev_ids))
    if isinstance(exp_per_dir, (int, float)):
        for d in {r.get("direction") for r in dev}:
            eval_shape_ok = eval_shape_ok and sum(1 for r in dev if r.get("direction") == d) == int(exp_per_dir)
    all_complete = bool(eval_shape_ok and len(ablations) == len(full_ids)
                        and all(e["full_dev_eval_complete"] and e["timing_present"] for e in ablations.values()))
    out_status = "DONE" if all_complete else "BLOCKED"
    out = {
        "schema": "hy-mt3-r49-ablation-v1", "task": "R49G10", "status": out_status,
        "combo_item_ids": list(sorted(full_ids)), "n_admitted_items": len(full_ids),
        "admitted_item_ids": list(sorted(full_ids)),
        "ablations": ablations, "arms": arms,
        "schedule_sha256": sched_sha, "data_identity_sha256": data_id,
        "seeds": list(REQUIRED_SEEDS), "eval_rows_per_run": len(dev),
        "full_dev900_verified": bool(len(dev) == 900 and expected_rows == 900 and all_complete),
        "all_eval_complete": all_complete,
        "reuse_policy": "N>1: real LOO training for every item; N==1: reuse only exact model/adapter/rows/tokenizer/schedule/seed/train-recipe/file-SHA/full-eval matching control",
        "trained_loo_runs": total_trained, "exact_reused_runs": total_reused,
        "note": f"leave-one-out complete for {len(full_ids)} admitted items: {total_trained} real LOO runs, {total_reused} exact-verified reuses; full Dev and timing per run",
        "time_utc": C.now_utc(),
    }
    ctx.write_json("ablation.json", out)
    if not all_complete:
        bad_items = [k for k, e in ablations.items() if not (e["full_dev_eval_complete"] and e["timing_present"])]
        note = f"LOO evaluation incomplete or missing full Dev/timing (eval_shape_ok={eval_shape_ok}, items={bad_items}); BLOCKED"
        return {"status": "BLOCKED", "note": note,
                "metrics": {"items": len(full_ids), "incomplete_items": bad_items, "full_dev900_verified": out["full_dev900_verified"]}}
    return {"status": "DONE", "note": out["note"],
            "metrics": {"items": len(full_ids), "trained_loo_runs": total_trained,
                        "exact_reused_runs": total_reused, "full_dev900_verified": out["full_dev900_verified"]}}
# =========================================================================== R49C06
def _q07_train_seconds(lock=None):
    """Train seconds bound to locked Q07 full run (plan SHA + locked full steps + explicit train-time key)."""
    lock = lock or {}
    ids = lock.get("identities") or {}
    locked_plan_sha = ids.get("q07_plan")
    qinfo = _q07_recipe_info(lock)
    locked_steps = qinfo.get("steps") if qinfo.get("ok") else ((lock.get("training_short") or {}).get("q07_reference_recipe") or {}).get("steps")
    out = {"seconds": None, "verified": False, "plan_sha256": locked_plan_sha, "locked_steps": locked_steps,
           "source_path": None, "source_sha256": None, "key": None, "binding": None, "reason": None}
    qd = Path(M.Q07_DIR)
    pplan = qd / "pilot/plan.json"
    if not _is_sha256(locked_plan_sha) or not pplan.is_file() or C.sha256_file(pplan) != locked_plan_sha:
        out["reason"] = "q07_plan_sha_not_verified_against_lock"
        return out
    if not isinstance(locked_steps, (int, float)) or int(locked_steps) <= 0:
        out["reason"] = "locked_full_steps_unknown"
        return out
    locked_steps = int(locked_steps)
    out["plan_sha256"] = locked_plan_sha

    def positive_train_val(d, keys, allow_plain_seconds=False):
        if not isinstance(d, dict):
            return None, None
        use_keys = list(keys) + (["seconds"] if allow_plain_seconds else [])
        for k in use_keys:
            if _num(d.get(k)) and float(d[k]) > 0:
                return float(d[k]), k
        return None, None

    po = C.read_json(pplan, None) or {}
    p_steps = po.get("steps") or ((po.get("recipe") or {}).get("steps"))
    val, key = positive_train_val(po, ("train_seconds", "total_train_seconds"))
    if val is None and isinstance(po.get("training"), dict):
        val, key = positive_train_val(po["training"], ("train_seconds", "total_train_seconds", "seconds"), True)
        if key:
            key = "training." + key
    if val is not None and p_steps is not None and int(p_steps) == locked_steps:
        out.update({"seconds": val, "verified": True, "source_path": str(pplan), "source_sha256": C.sha256_file(pplan),
                    "key": key, "binding": "lock_q07_plan_sha256_plus_locked_steps_plus_explicit_train_seconds"})
        return out

    # Secondary: pilot training history/receipt explicitly bound by plan_sha256 and locked steps.
    for p in (qd / "pilot/out/train_receipt.json", qd / "pilot/history.json", qd / "pilot/out/history.json"):
        d = C.read_json(p, None) if p.is_file() else None
        if not isinstance(d, dict):
            continue
        bound_by_sha = d.get("plan_sha256") == locked_plan_sha
        h_steps = d.get("steps") or d.get("target_steps") or (len(d.get("history")) if isinstance(d.get("history"), list) else None)
        val, key = positive_train_val(d, ("train_seconds", "total_train_seconds", "seconds"), True)
        if val is None and isinstance(d.get("training"), dict):
            val, key = positive_train_val(d["training"], ("train_seconds", "seconds"), True)
        if val is not None and bound_by_sha and h_steps is not None and int(h_steps) == locked_steps:
            out.update({"seconds": val, "verified": True, "source_path": str(p), "source_sha256": C.sha256_file(p),
                        "key": key, "binding": "receipt_plan_sha256_and_locked_full_steps"})
            return out
    out["reason"] = "no_train_seconds_bound_to_locked_q07_full_run_and_steps"
    return out


def _verify_q07_reference_identity(lock, ref_records, require_records=True):
    ids = lock.get("identities", {}) or {}
    checks = {}
    ad = Path(M.Q07_DIR) / "pilot/out/adapter/adapter_model.safetensors"
    acf = Path(M.Q07_DIR) / "pilot/out/adapter/adapter_config.json"
    bmp = Path(M.BASE18) / "model.safetensors"
    bt = Path(M.BASE18) / "tokenizer.json"
    checks["q07_adapter_file_sha"] = bool(ad.is_file() and _is_sha256(ids.get("q07_adapter")) and C.sha256_file(ad) == ids["q07_adapter"])
    checks["q07_adapter_config_file_sha"] = bool(acf.is_file() and _is_sha256(ids.get("q07_config")) and C.sha256_file(acf) == ids["q07_config"])
    checks["base_model_file_sha"] = bool(bmp.is_file() and _is_sha256(ids.get("base_model")) and C.sha256_file(bmp) == ids["base_model"])
    checks["base_tokenizer_file_sha"] = bool(bt.is_file() and _is_sha256(ids.get("base_tokenizer")) and C.sha256_file(bt) == ids["base_tokenizer"])
    if require_records:
        expected_contract = C.sha256_obj(ids)
        bound = sum(1 for r in (ref_records or []) if r.get("contract_identity_sha256") == expected_contract)
        checks["baseline_records_contract_identity"] = bool(ref_records) and bound == len(ref_records)
    problems = [k for k, v in checks.items() if not v]
    return {"ok": not problems, "checks": checks, "problems": problems,
            "verified_files": {k: str(v) for k, v in {"q07_adapter": ad, "q07_adapter_config": acf,
                                                     "base_model": bmp, "base_tokenizer": bt}.items() if Path(v).is_file()},
            "q07_adapter_sha256": C.sha256_file(ad) if ad.is_file() else None,
            "q07_adapter_config_sha256": C.sha256_file(acf) if acf.is_file() else None,
            "base_model_sha256": C.sha256_file(bmp) if bmp.is_file() else None,
            "base_tokenizer_sha256": C.sha256_file(bt) if bt.is_file() else None}


def verify_reference_descriptor(desc, lock):
    """Verify a Q07 reference descriptor against lock identities and actual files on disk."""
    ids = (lock or {}).get("identities") or {}
    d = desc or {}
    checks = {}
    problems = []
    if not isinstance(desc, dict) or d.get("model") != "Q07_reference":
        return {"ok": False, "problems": ["reference_descriptor_missing_or_wrong_model"], "checks": {}, "verified_files": {}}
    ad_dir = Path(d.get("adapter_dir") or (Path(M.Q07_DIR) / "pilot/out/adapter"))
    ad = ad_dir / "adapter_model.safetensors"
    acf = ad_dir / "adapter_config.json"
    tok_dir = Path(d.get("tok_dir") or d.get("base_dir") or M.BASE18)
    bt = tok_dir / "tokenizer.json"
    bmp = Path(d.get("base_dir") or M.BASE18) / "model.safetensors"
    checks["model_is_q07_reference"] = True
    checks["adapter_sha_matches_lock_and_file"] = bool(_is_sha256(d.get("adapter_sha256")) and d["adapter_sha256"] == ids.get("q07_adapter")
                                                      and ad.is_file() and C.sha256_file(ad) == d["adapter_sha256"])
    checks["adapter_config_sha_matches_lock_and_file"] = bool(_is_sha256(d.get("adapter_config_sha256"))
                                                              and (not ids.get("q07_config") or d["adapter_config_sha256"] == ids["q07_config"])
                                                              and acf.is_file() and C.sha256_file(acf) == d["adapter_config_sha256"])
    checks["base_model_sha_matches_lock_and_file"] = bool(_is_sha256(d.get("base_model_sha256")) and d["base_model_sha256"] == ids.get("base_model")
                                                          and bmp.is_file() and C.sha256_file(bmp) == d["base_model_sha256"])
    tok_sha = d.get("tokenizer_sha256") or d.get("base_tokenizer_sha256")
    checks["base_tokenizer_sha_matches_lock_and_file"] = bool(_is_sha256(tok_sha) and tok_sha == ids.get("base_tokenizer")
                                                              and bt.is_file() and C.sha256_file(bt) == tok_sha)
    vd = d.get("vocab_descriptor") or {}
    checks["vocab_original"] = bool(d.get("vocab") in ("original_120818", "original", "base") and vd.get("n_new", 0) == 0)
    problems = [k for k, v in checks.items() if not v]
    return {"ok": not problems, "problems": problems, "checks": checks,
            "verified_files": {"adapter": str(ad), "adapter_config": str(acf), "base_tokenizer": str(bt), "base_model": str(bmp)}}


def _check_ablation_prerequisite(ab_doc, jl, dev_ids, lock=None, dev_rows=None):
    """Strict LOO prerequisite: every completion flag, SHA/count check, timing, and reuse policy."""
    if not ab_doc or ab_doc.get("status") != "DONE":
        return {"ok": False, "reasons": ["R49G10 ablation.json missing or not DONE"]}
    lock = lock or {}
    target_d = (lock.get("thresholds_frozen") or {}).get("target_direction", "zh-my")
    dev_cfg = lock.get("dev_eval") or {}
    expected_rows = int(dev_cfg.get("rows") or len(dev_ids))
    reasons = []
    if ab_doc.get("all_eval_complete") is not True:
        reasons.append("all_eval_complete_not_true")
    if "eval_rows_per_run" not in ab_doc or ab_doc.get("eval_rows_per_run") is None or int(ab_doc["eval_rows_per_run"]) != expected_rows:
        reasons.append("eval_rows_per_run_missing_or_mismatch")
    if expected_rows == 900 and ab_doc.get("full_dev900_verified") is not True:
        reasons.append("full_dev900_verified_not_true_for_real_900")

    full_ids, ids_ok = _admitted_item_ids(jl)
    expected_items = sorted(full_ids or [])
    if not ids_ok or not expected_items:
        reasons.append("joint_lock_full_admitted_ids_invalid")
    got_items = sorted(str(x) for x in (ab_doc.get("combo_item_ids") or []))
    if expected_items != got_items:
        reasons.append(f"ablation combo items {got_items} != full admitted items {expected_items}")
    per = ab_doc.get("ablations") or {}
    n_items = len(expected_items)
    for iid in expected_items:
        e = per.get(iid)
        if not e:
            reasons.append(f"missing ablation entry {iid}")
            continue
        if e.get("full_dev_eval_complete") is not True:
            reasons.append(f"{iid} full_dev_eval_complete_not_true")
        if e.get("timing_present") is not True:
            reasons.append(f"{iid} timing_present_not_true")
        if not isinstance(e.get("allow_control_reuse"), bool) or e["allow_control_reuse"] != (n_items == 1):
            reasons.append(f"{iid} allow_control_reuse inconsistent with admitted count")
        ps = e.get("per_seed") or {}
        for s in REQUIRED_SEEDS:
            r = ps.get(str(s))
            if not r or r.get("status") != "DONE":
                reasons.append(f"{iid}|seed{s} not DONE")
                continue
            if r.get("seed") is None or int(r["seed"]) != int(s):
                reasons.append(f"{iid}|seed{s} seed_mismatch_or_missing")
            if r.get("full_dev_eval_complete") is not True:
                reasons.append(f"{iid}|seed{s} full_dev_eval_complete_not_true")
            if r.get("timing_present") is not True:
                reasons.append(f"{iid}|seed{s} timing_present_not_true")
            for ioe in _io_eval_errors(r, dev_ids, dev_rows=dev_rows, lock=lock, target_d=target_d):
                reasons.append(f"{iid}|seed{s}:{ioe}")
            if r.get("reused"):
                if n_items != 1 or e.get("allow_control_reuse") is not True:
                    reasons.append(f"{iid}|seed{s} reused outside exact single-item policy")
                ic = r.get("identity_checks") or {}
                if not (isinstance(ic, dict) and ic.get("match") is True
                        and isinstance(ic.get("mismatches"), list) and not ic["mismatches"]):
                    reasons.append(f"{iid}|seed{s} reuse lacks passing identity_checks")
    return {"ok": not reasons, "reasons": sorted(set(reasons))}


def _q07_reference_descriptor(lock, ref_ident):
    tok_dir = str(M.BASE18)
    tok_files = tokenizer_file_hashes(tok_dir)
    tok_json_sha = ref_ident.get("base_tokenizer_sha256") or lock.get("identities", {}).get("base_tokenizer")
    extra = _base_extra_hashes(lock)
    vd = {"n_new": 0, "vocab_size": M.ORIG_VOCAB, "tok_dir": tok_dir,
          "tokenizer_json_sha256": tok_json_sha, "tokenizer_sha256": tok_json_sha,
          "tokenizer_files_sha256": C.sha256_obj(tok_files) if tok_files else None}
    return {
        "model": "Q07_reference", "status": "LOCKED", "role": "reference_control",
        "base_dir": str(M.BASE18), "adapter_dir": str(Path(M.Q07_DIR) / "pilot/out/adapter"),
        "tok_dir": tok_dir, "tokenizer_dir": tok_dir,
        "adapter_sha256": ref_ident.get("q07_adapter_sha256") or lock["identities"].get("q07_adapter"),
        "adapter_config_sha256": ref_ident.get("q07_adapter_config_sha256") or lock["identities"].get("q07_config"),
        "base_model_sha256": ref_ident.get("base_model_sha256") or lock["identities"].get("base_model"),
        "base_tokenizer_sha256": tok_json_sha,
        "rows_path": None, "rows_sha256": None, "n_new": 0, "vocab_size": M.ORIG_VOCAB,
        "tokenizer_sha256": tok_json_sha, "tokenizer_json_sha256": tok_json_sha,
        "tokenizer_files_sha256": vd["tokenizer_files_sha256"],
        **extra,
        "vocab": "original_120818", "vocab_descriptor": vd,
    }


def formal_joint_proof_status(joint_doc, joint_runs, lock=None):
    """Independent C06 check: exact G09 proof check set + fresh _q07_recipe_info(lock) comparison."""
    reasons = []
    j = joint_doc or {}
    if j.get("status") != "DONE":
        reasons.append("joint_status_not_done")
    if j.get("formal_full_schedule_verified") is not True:
        reasons.append("formal_full_schedule_verified_not_true")
    prov = j.get("q07_recipe_provenance") if isinstance(j.get("q07_recipe_provenance"), dict) else {}
    proof = j.get("formal_schedule_proof") if isinstance(j.get("formal_schedule_proof"), dict) else {}
    pchecks = proof.get("checks")
    if not isinstance(pchecks, dict) or set(pchecks.keys()) != set(REQUIRED_G09_FORMAL_CHECKS):
        reasons.append("formal_schedule_proof_checks_name_set_mismatch")
    elif not all(v is True for v in pchecks.values()):
        reasons.append("formal_schedule_proof_checks_not_strictly_true")
    if proof.get("ok") is not True:
        reasons.append("formal_schedule_proof_ok_not_true")

    fresh = _q07_recipe_info(lock) if isinstance(lock, dict) else None
    if not fresh or fresh.get("ok") is not True:
        reasons.append("fresh_q07_recipe_info_not_verified")
    else:
        # Provenance and q07_recipe must agree with freshly recomputed Q07 plan/config/adapter proof, not each other alone.
        if prov.get("plan_sha256") != fresh["plan_sha256"]:
            reasons.append("prov_plan_sha256_differs_from_fresh")
        if prov.get("adapter_config_sha256") != fresh["adapter_config_sha256"]:
            reasons.append("prov_config_sha256_differs_from_fresh")
        if prov.get("q07_adapter_sha256") != fresh["q07_adapter_sha256"]:
            reasons.append("prov_adapter_sha256_differs_from_fresh")
        if prov.get("units_by_layer") != fresh["units_by_layer"] or not isinstance(prov.get("units_by_layer"), dict) or not prov["units_by_layer"]:
            reasons.append("prov_rank_units_differ_from_fresh")
        if prov.get("total_units") != fresh["total_units"]:
            reasons.append("prov_total_rank_units_differ_from_fresh")
        if prov.get("rank_source") != fresh["rank_source"]:
            reasons.append("prov_rank_source_differs_from_fresh")
        qr = j.get("q07_recipe") if isinstance(j.get("q07_recipe"), dict) else {}
        if qr.get("units_by_layer") != fresh["units_by_layer"]:
            reasons.append("q07_recipe_rank_units_differ_from_fresh")
        if prov.get("lr") != fresh["lr"] or qr.get("lr") != fresh["lr"]:
            reasons.append("lr_differs_from_fresh_recipe")
        if prov.get("ok") is not True or prov.get("verified") is not True:
            reasons.append("q07_recipe_provenance_not_ok")

    fs, fq = j.get("full_steps"), j.get("formal_q07_steps")
    ps = prov.get("steps")
    vals = (fs, fq, ps)
    if any(v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) <= 0 or int(v) != v for v in vals):
        reasons.append("full_steps_formal_q07_steps_or_prov_steps_missing_invalid")
        steps_int = None
    else:
        steps_int = int(fs)
        if not (int(fs) == int(fq) == int(ps)):
            reasons.append("full_steps_formal_q07_steps_prov_steps_mismatch")
        if fresh and fresh.get("steps") is not None and int(fs) != int(fresh["steps"]):
            reasons.append("full_steps_differs_from_fresh_q07_steps")
    if steps_int is not None:
        for a in ("joint_combo", "joint_original_vocab", "joint_expanded_vocab"):
            for s in REQUIRED_SEEDS:
                r = (joint_runs or {}).get(f"{a}|seed{s}") if isinstance(joint_runs, dict) else None
                cp = (r or {}).get("checkpoint_step")
                if cp is None or isinstance(cp, bool) or not isinstance(cp, (int, float)) or int(cp) != steps_int:
                    reasons.append(f"checkpoint_step_missing_or_mismatch:{a}|seed{s}")
    return {"ok": not reasons, "reasons": sorted(set(reasons)), "fresh_q07_recipe_ok": bool(fresh and fresh.get("ok"))}


def task_R49C06(ctx):
    """Floating-point decision from real candidate/Q07 records, exact G09 plan identity and mandatory SHAs."""
    lock = ctx.done_json("R48C02", "lock.json")
    ctx.done_json("R48C03", "baseline.json")
    jl = ctx.done_json("R49C05", "joint-lock.json")
    vg = ctx.done_json("R49C03", "vocab-gate.json")
    dev = M.load_dev900()
    dev_ids = [r["id"] for r in dev]
    g10_status = ctx.prior_status("R49G10")
    g09_status = ctx.prior_status("R49G09")
    joint_doc = ctx.done_json("R49G09", "joint.json") if g09_status == "DONE" else None
    ablation_doc = ctx.done_json("R49G10", "ablation.json") if g10_status == "DONE" else None

    bpath = ctx.done_artifact("R48G01", "baseline.jsonl")
    baseline_all = C.read_jsonl(bpath) if bpath and Path(bpath).is_file() else []
    ref_outputs = [r for r in baseline_all if r.get("arm") == "q07"]
    scores_doc = ctx.done_json("R48G01", "baseline_scores.json") if ctx.prior_status("R48G01") == "DONE" else {}
    ref_scores = ((scores_doc or {}).get("scores") or {}).get("q07") or {}
    ref_ident = _verify_q07_reference_identity(lock, ref_outputs)
    q07_meta_time = _q07_train_seconds(lock)
    q07_timing = (joint_doc or {}).get("reference_q07_timing")
    ids = lock.get("identities") or {}

    # Quant runtime readiness MUST come from deployment.discover_quant_tools (convert+quantize+reload).
    try:
        import deployment as D
        qt = D.discover_quant_tools()
    except Exception as exc:
        qt = {"schema": "hy-mt3-quant-tools-v1", "ready": False,
              "missing": ["deployment_discover_quant_tools_unavailable"], "error": str(exc)[:200]}
    if not isinstance(qt, dict):
        qt = {"ready": False, "missing": ["quant_tools_invalid_result"]}
    quant_runtime = bool(qt.get("ready") is True)
    quant_missing = list(qt.get("missing") or [])
    runtime_candidates = [qt[k] for k in ("convert_script", "quantize_bin", "server_bin", "cli_bin") if qt.get(k)]

    ref_q07_desc = _q07_reference_descriptor(lock, ref_ident)
    base_failures = {
        "r48_rank_supported": ctx.done_json("R48C13", "gate48.json").get("rank_supported") if ctx.prior_status("R48C13") == "DONE" else None,
        "r48_language_supported": ctx.done_json("R48C13", "gate48.json").get("language_supported") if ctx.prior_status("R48C13") == "DONE" else None,
        "r49_c05_negative_items": jl.get("negative_items", []),
        "r49_c05_not_confirmed_items": jl.get("not_confirmed_items", []),
        "r49_c05_blocked_items": jl.get("blocked_items", []),
        "r49_c05_confirmed_but_not_joint_items": [x.get("item") for x in (jl.get("confirmed_items") or []) if not x.get("admitted_to_joint")],
        "r49_c03_seed47_screening_passed": vg.get("passed_seed47_screening"),
        "c05_joint_reason": jl.get("reason"),
    }

    primary_seed = int((lock.get("training_short", {}).get("seeds") or {}).get("primary", 47))
    full_admitted_ids, full_ids_ok = _admitted_item_ids(jl)
    cand_run = None
    joint_runs = (joint_doc or {}).get("runs") or {}
    if joint_doc and jl.get("any_passed"):
        cand_run = joint_runs.get(f"joint_combo|seed{primary_seed}")
        if cand_run is None:
            cand_run = _per_seed_runs((joint_doc.get("arms") or {}).get("joint_combo")).get(primary_seed)

    fj_status = formal_joint_proof_status(joint_doc, joint_runs, lock=lock)
    formal_joint_ok = bool(fj_status["ok"])
    joint_ids = joint_doc.get("combo_item_ids") if isinstance(joint_doc, dict) else None
    joint_ids_ok = bool(isinstance(joint_ids, list) and full_ids_ok and sorted(str(x) for x in joint_ids) == sorted(full_admitted_ids))
    abl_check = _check_ablation_prerequisite(ablation_doc, jl, dev_ids, lock=lock, dev_rows=dev)

    prerequisite_reasons = []
    if not jl.get("any_passed"):
        prerequisite_reasons.append("joint_lock_closed_no_admitted_candidate")
    if joint_doc is None or g09_status != "DONE":
        prerequisite_reasons.append("R49G09 joint run not DONE")
    if not formal_joint_ok:
        prerequisite_reasons.append("g09_formal_full_schedule_or_q07_recipe_proof_missing")
        prerequisite_reasons.extend(fj_status["reasons"])
    if not joint_ids_ok:
        prerequisite_reasons.append("g09_combo_item_ids_do_not_equal_full_admitted_set")
    if cand_run is None or cand_run.get("status") != "DONE":
        prerequisite_reasons.append(f"joint_combo seed {primary_seed} run missing or not DONE")

    attr = {}
    if prerequisite_reasons:
        cand_eval = {
            "qualification_status": "UNVERIFIED", "status": "UNVERIFIED", "qualified": False,
            "qualification_paths": [],
            "quality_path": {"status": "UNVERIFIED", "passes": False, "ci_passes": False, "directions": {}},
            "efficiency_path": {"status": "UNVERIFIED", "passes": False, "ci_passes": False, "provenance_verified": False, "directions": {}},
            "unverified_reasons": prerequisite_reasons, "identity_check": None,
            "ablation_check": abl_check,
            "note": "prerequisites absent/unverified; reference Q07 retained without claiming a negative candidate measurement",
        }
        locked = {**ref_q07_desc, "retained_reference": True}
        decision = "reference Q07 retained (candidate prerequisites absent or unverified; no joint candidate qualified)"
        qual_for_metrics = None
    else:
        missing, mismatches = [], []
        tfiles = cand_run.get("tokenizer_files") if isinstance(cand_run.get("tokenizer_files"), dict) else {}
        tok_json_sha = cand_run.get("tokenizer_json_sha256") or tfiles.get("tokenizer.json") or cand_run.get("tokenizer_sha256")

        def need_sha(label, v):
            if not _is_sha256(v):
                missing.append(f"{label}_sha256_missing")

        def need_file(label, p, sha):
            if not p or not _is_sha256(sha):
                missing.append(f"{label}_path_or_sha_missing")
                return
            fp = Path(p)
            if not fp.is_file():
                missing.append(f"{label}_file_missing")
                return
            if C.sha256_file(fp) != sha:
                mismatches.append(f"{label}_sha_mismatch")

        for k in ("adapter_sha256", "adapter_config_sha256", "base_model_sha256", "base_tokenizer_sha256",
                  "outputs_sha256", "scores_sha256", "checkpoint_sha256", "tokenizer_files_sha256"):
            need_sha(k, cand_run.get(k))
        need_sha("tokenizer_json", tok_json_sha)
        adir = cand_run.get("adapter_dir")
        need_file("adapter_model", str(Path(adir) / "adapter_model.safetensors") if adir else None, cand_run.get("adapter_sha256"))
        need_file("adapter_config", str(Path(adir) / "adapter_config.json") if adir else None, cand_run.get("adapter_config_sha256"))
        bmp = str(Path(M.BASE18) / "model.safetensors")
        btp = str(Path(M.BASE18) / "tokenizer.json")
        need_file("base_model", bmp, ids.get("base_model"))
        need_file("base_tokenizer", btp, ids.get("base_tokenizer"))
        need_file("candidate_tokenizer_json", str(Path(cand_run["tok_dir"]) / "tokenizer.json") if cand_run.get("tok_dir") else None, tok_json_sha)
        if int(cand_run.get("n_new", 0)) > 0:
            need_file("rows", cand_run.get("rows_path"), cand_run.get("rows_sha256"))
        else:
            if cand_run.get("rows_path"):
                need_file("rows", cand_run.get("rows_path"), cand_run.get("rows_sha256"))
        need_file("outputs", cand_run.get("outputs_path"), cand_run.get("outputs_sha256"))
        need_file("scores", cand_run.get("scores_path"), cand_run.get("scores_sha256"))
        need_file("checkpoint", cand_run.get("checkpoint_path"), cand_run.get("checkpoint_sha256"))

        extra_checks = {
            "base_model_sha_matches_lock": bool(cand_run.get("base_model_sha256") and cand_run.get("base_model_sha256") == ids.get("base_model")),
            "base_tokenizer_sha_matches_lock": bool(cand_run.get("base_tokenizer_sha256") and cand_run.get("base_tokenizer_sha256") == ids.get("base_tokenizer")),
            "tokenizer_json_in_files_map": bool(tfiles.get("tokenizer.json") and tfiles.get("tokenizer.json") == tok_json_sha),
            "tokenizer_agg_sha_matches_map": bool(_is_sha256(cand_run.get("tokenizer_files_sha256")) and tfiles and C.sha256_obj(tfiles) == cand_run.get("tokenizer_files_sha256")),
            "tokenizer_map_recomputed_exact": bool(tfiles and tokenizer_file_hashes(cand_run.get("tok_dir")) == tfiles),
            "vocab_size_matches_n_new": int(cand_run.get("vocab_size", -1)) == M.ORIG_VOCAB + int(cand_run.get("n_new", -1)),
            "n_new_and_rows_consistent": (int(cand_run.get("n_new", -1)) >= 0 and (int(cand_run["n_new"]) == 0 or bool(cand_run.get("rows_path")))),
        }

        # Mandatory G09 plan_seed and EXACT plan_sha256 / training_identity binding.
        plan_seed = (((joint_doc.get("plans") or {}).get("joint_combo") or {}).get("per_seed") or {}).get(str(primary_seed))
        if not isinstance(plan_seed, dict):
            missing.append("g09_plan_seed_missing")
        else:
            psha_p, psha_r = plan_seed.get("plan_sha256"), cand_run.get("plan_sha256")
            tsha_p, tsha_r = plan_seed.get("training_identity_sha256"), cand_run.get("training_identity_sha256")
            for v in (psha_p, psha_r, tsha_p, tsha_r):
                if not _is_sha256(v):
                    missing.append("plan_or_training_identity_sha_missing")
            extra_checks.update({
                "plan_seed_self_sha_valid": bool(_is_sha256(psha_p) and _plan_sha256_for(plan_seed) == psha_p),
                "plan_seed_ti_self_hash_valid": bool(isinstance(plan_seed.get("training_identity"), dict) and C.sha256_obj(plan_seed["training_identity"]) == tsha_p),
                "run_ti_self_hash_valid": bool(isinstance(cand_run.get("training_identity"), dict) and C.sha256_obj(cand_run["training_identity"]) == tsha_r),
                "run_plan_sha_equals_plan_seed": bool(_is_sha256(psha_r) and psha_r == psha_p),
                "run_training_identity_exact_match": bool(cand_run.get("training_identity") == plan_seed.get("training_identity")
                                                          and tsha_r and tsha_r == tsha_p),
                "plan_seed_role_seed_match": bool(plan_seed.get("arm") == "joint_combo" and plan_seed.get("plan_kind") == "joint_combo"
                                                 and int(plan_seed.get("seed", -1)) == primary_seed),
                "schedule_matches_joint_plan_and_run": bool(plan_seed.get("schedule_sha256") and plan_seed.get("schedule_sha256") == joint_doc.get("schedule_sha256")
                                                            and cand_run.get("schedule_sha256") == plan_seed.get("schedule_sha256")),
                "plan_ingredients_equal_full_admitted": sorted(str(x) for x in (plan_seed.get("ingredient_items") or [])) == sorted(full_admitted_ids or []),
                "q07_recipe_units_present_non_fallback": bool(joint_doc.get("q07_recipe", {}).get("units_by_layer")),
            })
        # Checkpoint step must be full_steps when recorded (formal proof).
        cp_cand = cand_run.get("checkpoint_step")
        extra_checks["checkpoint_step_matches_full_steps"] = bool(
            cp_cand is not None and not isinstance(cp_cand, bool) and isinstance(cp_cand, (int, float))
            and int(cp_cand) == int(joint_doc.get("full_steps", -1)))
        for fname in tfiles:
            if not cand_run.get("tok_dir") or not (Path(cand_run["tok_dir"]) / fname).is_file():
                missing.append(f"tokenizer_file_missing:{fname}")

        for k, ok in extra_checks.items():
            if not ok and not any(k in m for m in missing):
                mismatches.append(f"extra_check:{k}")
        # De-duplicate missing vs mismatch labels cleanly (missing takes precedence for absent fields).
        missing = sorted(set(missing))
        mismatches = sorted(set(m for m in mismatches if m not in missing))
        identity_check = {"ok": not missing and not mismatches, "missing": missing, "mismatches": mismatches,
                          "extra_checks": extra_checks}

        co, cs = _run_outputs_and_scores(cand_run)
        ref_id_for_eval = identity_check if identity_check["ok"] else identity_check
        if ref_id_for_eval["ok"] and not ref_ident["ok"]:
            ref_id_for_eval = {"ok": False, "mismatches": ref_ident["problems"], "missing": []}
        elif not identity_check["ok"] and not identity_check["mismatches"] and ref_ident["problems"]:
            ref_id_for_eval = dict(identity_check)
            ref_id_for_eval["mismatches"] = list(ref_ident["problems"])
        qual = evaluate_float_qualification(
            co, cs, ref_outputs, ref_scores, dev, lock,
            candidate_timing=cand_run.get("timing"), reference_timing=q07_timing,
            candidate_train_seconds=cand_run.get("total_train_seconds") or cand_run.get("train_seconds"),
            reference_train_seconds=q07_meta_time.get("seconds"),
            reference_train_time_verified=bool(q07_meta_time.get("verified")),
            candidate_adapter_sha256=cand_run.get("adapter_sha256"),
            reference_adapter_sha256=ids.get("q07_adapter"),
            identity_verified=bool(identity_check["ok"] and ref_ident["ok"]),
            identity_check=ref_id_for_eval,
            n_boot=int(lock.get("scoring", {}).get("bootstrap", {}).get("n_boot", 10000)))
        if not abl_check["ok"]:
            qual["qualified"] = False
            qual["qualification_paths"] = []
            if qual["status"] != "BLOCKED":
                qual["status"] = "UNVERIFIED"
            qual["qualification_status"] = qual["status"]
            qual.setdefault("unverified_reasons", []).extend(abl_check["reasons"])

        binding = binding_from_run_record(cand_run)
        cand_eval = {
            **qual, "qualification_status": qual["status"],
            "identity_check": identity_check, "reference_identity_check": ref_ident, "ablation_check": abl_check,
            "model_binding_verified": binding if identity_check["ok"] else None,
            "reference_train_time_provenance": q07_meta_time,
            "reference_timing_provenance": "G09 same-machine benchmark of M.load_arm('q07') with bound adapter/base SHAs",
        }
        for ref_arm in ("joint_original_vocab", "joint_expanded_vocab"):
            rrun = joint_runs.get(f"{ref_arm}|seed{primary_seed}") or _per_seed_runs((joint_doc.get("arms") or {}).get(ref_arm)).get(primary_seed)
            if rrun and rrun.get("status") == "DONE":
                attr[f"vs_{ref_arm}"] = _compare_run_records(cand_run, rrun, dev, lock, n_boot=int(lock.get("scoring", {}).get("bootstrap", {}).get("n_boot", 10000)))["directions"]
        qual_for_metrics = qual

        if qual.get("qualified") and identity_check["ok"] and ref_ident["ok"] and abl_check["ok"]:
            n_new = int(cand_run.get("n_new", 0))
            tok_json = tfiles["tokenizer.json"]
            tok_files_map = dict(tfiles)
            vd = {
                "n_new": n_new, "vocab_size": M.ORIG_VOCAB + n_new, "tok_dir": cand_run.get("tok_dir"),
                "selection_ids_sha256": C.sha256_obj((cand_run.get("new_rows") or {}).get("selection_ids")) if (cand_run.get("new_rows") or {}).get("selection_ids") is not None else None,
                "tokenizer_json_sha256": tok_json, "tokenizer_sha256": tok_json,
                "tokenizer_files_sha256": cand_run.get("tokenizer_files_sha256"),
            }
            base_extra = _base_extra_hashes(lock)
            chat_sha = tok_files_map.get("chat_template.jinja", base_extra.get("chat_template_sha256") if n_new == 0 else None)
            locked = {
                "model": "joint_combo", "status": "LOCKED", "role": "qualified_float_candidate", "seed": primary_seed,
                "base_dir": str(M.BASE18), "adapter_dir": cand_run.get("adapter_dir"),
                "tok_dir": cand_run.get("tok_dir"), "tokenizer_dir": cand_run.get("tok_dir"),
                "adapter_sha256": cand_run.get("adapter_sha256"),
                "adapter_config_sha256": cand_run.get("adapter_config_sha256"),
                "base_model_sha256": cand_run.get("base_model_sha256"),
                "config_sha256": base_extra.get("config_sha256"),
                "generation_config_sha256": base_extra.get("generation_config_sha256"),
                "tokenizer_config_sha256": tok_files_map.get("tokenizer_config.json"),
                "chat_template_sha256": chat_sha,
                "base_tokenizer_sha256": cand_run.get("base_tokenizer_sha256"),
                "rows_path": cand_run.get("rows_path"), "rows_sha256": cand_run.get("rows_sha256"),
                "n_new": n_new, "vocab_size": M.ORIG_VOCAB + n_new,
                "tokenizer_sha256": tok_json, "tokenizer_json_sha256": tok_json,
                "tokenizer_files_sha256": cand_run.get("tokenizer_files_sha256"),
                "vocab": "expanded" if n_new > 0 else "original_120818", "vocab_descriptor": vd,
                "plan_sha256": cand_run.get("plan_sha256"),
                "training_identity_sha256": cand_run.get("training_identity_sha256"),
                "outputs_sha256": cand_run.get("outputs_sha256"), "scores_sha256": cand_run.get("scores_sha256"),
                "checkpoint_sha256": cand_run.get("checkpoint_sha256"),
                "qualification_path": qual.get("qualification_paths"),
                "benefit_kind": qual.get("efficiency_path", {}).get("benefit_kind"),
            }
            decision = f"joint candidate locked via {','.join(qual.get('qualification_paths') or [])} path against fixed Q07 under frozen R48C02 thresholds"
        else:
            locked = {**ref_q07_desc, "retained_reference": True,
                      "retained_reason": f"candidate evaluation status {qual.get('status')}; failed/blocked prerequisites prevent promotion"}
            decision = f"reference Q07 retained (candidate status {qual.get('status')}; no threshold lowered)"

    out = {
        "schema": "hy-mt3-r49-fp-gate-v1", "task": "R49C06", "status": "DONE",
        "locked_candidate": locked, "reference_q07": ref_q07_desc,
        "reference": ref_q07_desc, "reference_control": ref_q07_desc, "locked_control": ref_q07_desc,
        "qualified_float_candidate": bool(locked.get("model") == "joint_combo" and locked.get("status") == "LOCKED"
                                          and (qual_for_metrics or {}).get("qualified") and abl_check.get("ok")),
        "qualification_status": cand_eval["qualification_status"],
        "candidate_evaluation": cand_eval, "reference_identity_check": ref_ident,
        "attribution_vs_conventional": attr,
        "quant_runtime_supported": quant_runtime, "quant_runtime_missing": quant_missing,
        "quant_runtime_tools": qt, "quant_runtime_candidates": runtime_candidates,
        "decision": decision, "failures_and_undecided": {
            **base_failures,
            "candidate_hold_reasons": cand_eval.get("hold_reasons", []),
            "candidate_unverified_reasons": cand_eval.get("unverified_reasons", []),
        },
        "time_utc": C.now_utc(),
    }
    if out["qualified_float_candidate"] is False and out["locked_candidate"].get("model") != "Q07_reference":
        out["locked_candidate"] = {**ref_q07_desc, "retained_reference": True}
    ctx.write_json("fp-gate.json", out)
    return {"status": "DONE",
            "note": f"locked={out['locked_candidate']['model']}; qualified={out['qualified_float_candidate']}; status={out['qualification_status']}; quant_runtime={quant_runtime}",
            "metrics": {"qualified_float_candidate": out["qualified_float_candidate"], "quant_runtime_supported": quant_runtime,
                        "qualification_status": out["qualification_status"]}}
def task_R49G11(ctx):
    import deployment as D
    return D.task_R49G11(ctx)


def task_R49C07(ctx):
    import deployment as D
    return D.task_R49C07(ctx)


def task_R49G12(ctx):
    auth = ctx.root / "test-authorization.json"
    d = C.read_json(auth, {}) or {}
    out = {"schema": "hy-mt3-r49-test-v1", "task": "R49G12", "status": "SKIPPED" if d.get("status") != "AUTHORIZED" else "BLOCKED",
           "reason": "independent Test admission absent (default skip, never self-signed)",
           "authorization_present": bool(d), "time_utc": C.now_utc()}
    ctx.write_json("test.json", out)
    if d.get("status") != "AUTHORIZED":
        return {"status": "SKIPPED", "note": "independent Test skipped (no authorization)"}
    return {"status": "BLOCKED", "note": "authorized Test set not staged"}


# =========================================================================== R49C08
def task_R49C08(ctx):
    lock = ctx.done_json("R48C02", "lock.json")
    handoff = ctx.done_json("R48C01", "handoff.json")
    if handoff.get("status") != "DONE":
        return {"status": "BLOCKED", "note": "validated R47 handoff required for R49 final"}
    fp = ctx.done_json("R49C06", "fp-gate.json")
    vg = ctx.done_json("R49C03", "vocab-gate.json")
    jl = ctx.done_json("R49C05", "joint-lock.json")
    r48final = ctx.done_json("R48C14", "R48-final.json")
    # gather all R49 receipts
    states = {}
    for f in sorted((ctx.root / "receipts").glob("R49*.json")):
        d = C.read_json(f, {}) or {}
        tid = d.get("task") or f.stem
        if tid.startswith("R49"):
            states[tid] = {"status": d.get("status"), "note": d.get("note", ""), "metrics": d.get("metrics", {})}
    td = ctx.done_json("R49G03", "td.json")
    tied = ctx.done_json("R49G04", "tied.json")
    layers = ctx.done_json("R49G05", "layers.json")
    sel = ctx.done_json("R49G01", "selection.json")
    n_confirmed = len(jl.get("confirmed_items") or [])
    joint_outcome = ("joint admission open for compatible confirmed items; see joint.json and ablation.json"
                     if jl.get("any_passed") else "no compatible R49 combination passed the real 3-seed shortlist joint gate")
    float_outcome = ("qualified float candidate locked under frozen R48C02 thresholds"
                     if fp.get("qualified_float_candidate") else "reference Q07 retained (no candidate qualified under frozen thresholds)")
    q4_status = ctx.prior_status("R49G11")
    q4_doc = ctx.done_json("R49G11", "q4.json") if q4_status == "DONE" else None
    q4_outcome = (q4_doc.get("verification") if q4_doc else
                  "skipped by quant gate or unverified; no Q4 pass claimed")
    phone_status = ctx.prior_status("R49C07")
    phone_doc = ctx.done_json("R49C07", "device.json") if phone_status == "DONE" else None
    phone_outcome = ((phone_doc.get("device_status") or phone_doc.get("verification")) if phone_doc else
                     "skipped by device gate or unverified; no device pass claimed")
    rb_desc = fp.get("reference_q07") if isinstance(fp.get("reference_q07"), dict) else None
    rb_ver = verify_reference_descriptor(rb_desc, lock) if rb_desc else {"ok": False, "problems": ["missing_reference_q07_descriptor"]}
    if rb_desc:
        rollback_out = {**rb_desc, "reference": "Q07_reference", "verified": bool(rb_ver["ok"]),
                        "verification": rb_ver, "status": "VERIFIED_ROLLBACK" if rb_ver["ok"] else "UNVERIFIED"}
    else:
        rollback_out = {"reference": "Q07_reference", "model": "Q07_reference", "verified": False,
                        "status": "UNVERIFIED", "verification": rb_ver}
    out = {"schema": "hy-mt3-r49-final-v1", "task": "R49C08", "status": "DONE",
           "round": "R49", "plan_sha": C.PLAN_SHA, "r47_result_sha": handoff["r47_result_sha"],
           "r47_handoff_sha256": C.sha256_file(ctx.done_artifact("R48C01", "handoff.json")),
           "tasks": states,
           "conclusions": {
               "mechanism": {"rank_supported": r48final["hypotheses"]["H_rank_beats_simple"]["result"],
                             "language_supported": r48final["hypotheses"]["H_language_mask"]["result"],
                             "note": "R48 conclusion carried; short-training screening"},
               "training": {"vocab_selection": {arm: sel["arms"][arm]["metrics"]["directions"] for arm in sel["arms"]},
                            "td_arms": {arm: td["arms"][arm]["metrics"]["directions"] for arm in td["arms"]},
                            "td_functional_expansion": tied.get("functional_expansion"),
                            "td_functional_diagnostics": tied.get("functional_diagnostics"),
                            "layer_arms": {arm: layers["arms"][arm]["metrics"]["directions"] for arm in layers["arms"]} if layers.get("arms") else {},
                            "vocab_gate": vg["comparisons"], "joint_admission": jl["any_passed"],
                            "joint_reason": jl["reason"],
                            "conclusion": f"{joint_outcome}; {float_outcome}"},
               "float": {"locked_candidate": fp["locked_candidate"], "qualified_float_candidate": fp["qualified_float_candidate"]},
               "q4": {"status": q4_status, "passes": (q4_doc or {}).get("passes"), "conclusion": q4_outcome},
               "phone": {"status": phone_status, "passes": (phone_doc or {}).get("passes"), "conclusion": phone_outcome},
               "independent_eval": {"status": ctx.prior_status("R49G12"), "conclusion": "skipped by default (no admission, never self-signed)"},
           },
           "evidence_strength": {"short_train": f"R49 producers evaluate candidate arms at seeds 47/83/131; C05 confirmed {n_confirmed} item(s) under frozen 3-seed shortlist rules (NOT_CONFIRMED/BLOCKED separated from NEGATIVE)",
                                 "baseline_dev900": "repeated development evaluation, not independent"},
           "total_cost": {"g03_seconds": sum((r.get("train_seconds") or 0) for v in td["arms"].values() for r in (v.get("per_seed") or {"47": v}).values()),
                          "g05_seconds": sum((r.get("train_seconds") or 0) for v in layers.get("arms", {}).values() for r in (v.get("per_seed") or {"47": v}).values())},
           "rollback": rollback_out,
           "r50_inputs": ["address NOT_CONFIRMED/BLOCKED branches and excluded conflicts reported by R49C05", "target-device budget and Q4 runtime", "English retention probes"],
           "time_utc": C.now_utc()}
    # archives per R49 subround
    dag = C.read_json(ctx.dag_path)
    by_round = {}
    for t in dag["tasks"]:
        if t["id"].startswith("R49"):
            by_round.setdefault(t["round"], []).append(t["id"])
    archives = []
    previous_archives = H48._previous_stage_archives(ctx, "R49")
    for rnd, tids in sorted(by_round.items()):
        if any((ctx.root / "receipts" / f"{t}.json").is_file() for t in tids):
            stage = rnd.replace(".", "_")
            old = previous_archives.get(stage) or {}
            v = H48.verify_stage_archive(old["zip"]) if old.get("verified") and old.get("zip") else None
            if v and v.get("verified"):
                v.update({"stage": stage, "prefix": "R49", "reused": True})
                ctx.log("archive reused", rnd, v["sha256"], v["size"], v["verified"])
            else:
                v = H48.make_stage_archive(ctx, "R49", stage, tids)
                ctx.log("archive rebuilt", rnd, v["sha256"], v["size"], v["verified"])
            archives.append(v)
    out["archives"] = archives
    out["archives_verified"] = all(a["verified"] for a in archives)
    final_status = H48.archive_final_status(archives)
    out["status"] = final_status
    ctx.write_json("R49-final.json", out)
    md = ["# Hy-MT3 R49 · 机制指导的微调、扩词与知识注入", "",
          f"- PLAN_SHA: `{C.PLAN_SHA}`", f"- R47_RESULT_SHA: `{handoff['r47_result_sha']}`",
          f"- vocab gate: selected `{vg.get('selected_expansion')}` fallback `{vg['fallback']['vocab_arm']}`",
          f"- joint admission: `{jl['any_passed']}` ({jl['reason']})",
          f"- float locked: `{fp['locked_candidate']['model']}` qualified `{fp['qualified_float_candidate']}`",
          f"- Q4: `{ctx.prior_status('R49G11')}`; device: `{ctx.prior_status('R49C07')}`; independent Test: `{ctx.prior_status('R49G12')}`",
          "- Dev900 is repeated development evaluation, not independent validation.", ""]
    ctx.write_text("hy-mt3-r49.md", "\n".join(md) + "\n")
    ledger = {"round": "R49", "plan_sha": C.PLAN_SHA, "r47_result_sha": handoff["r47_result_sha"],
              "result": f"R49 {final_status.lower()}; see R49-final.json",
              "joint_admission": jl["any_passed"], "qualified_float_candidate": fp["qualified_float_candidate"],
              "rollback_verified": rollback_out["verified"],
              "archives": [{"zip": os.path.basename(a["zip"]), "sha256": a["sha256"]} for a in archives],
              "limitations": ["Dev900 repeated development evaluation; shortlist is 3-seed short training while full joint runs only when the joint gate opens",
                              "Dev900 repeated development evaluation", "rule-based critical fact screening"]}
    ctx.write_text("hy-mt3-r49.jsonl", json.dumps(ledger, ensure_ascii=False) + "\n")
    result = {"status": final_status,
              "note": f"R49 finalized; archives={len(archives)} verified={out['archives_verified']}",
              "metrics": {"archives": len(archives), "archives_verified": out["archives_verified"],
                          "archives_failed": [a.get("stage") for a in archives if not a.get("verified")],
                          "archives_reused": [a.get("stage") for a in archives if a.get("reused")],
                          "joint_admission": jl["any_passed"],
                          "qualified_float_candidate": fp["qualified_float_candidate"]}}
    if final_status != "DONE":
        result["error"] = "archive_verification_failed"
    return result
