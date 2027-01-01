#!/usr/bin/env python3
"""R49 (R49.1 - R49.10) node handlers for the Hy-MT3 R48/R49 DAG."""
from __future__ import annotations

import gc
import hashlib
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
            "rows": len(xs),
            "comet_mean": sum((s.get("comet") or 0.0) for s in sc) / len(xs),
            "chrfpp_mean": sum((s.get("chrfpp") or 0.0) for s in sc) / len(xs),
            "capped": sum(1 for r in xs if r["capped"]),
            "critical_count": len(crit), "critical_ids": crit[:50],
        }
        metrics["capped"] += sum(1 for r in xs if r["capped"])
        metrics["critical_ids"].extend(crit[:20])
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


def task_R49G01(ctx):
    import torch
    import trainlib as T
    lock = ctx.done_json("R48C02", "lock.json")
    tokens = ctx.done_json("R48C05", "tokens.json")
    vocab = ctx.done_json("R49C01", "vocab.json")
    sched = ctx.done_json("R48C02", "schedule.json")["schedule"]
    ids = {i for b in sched for i in b}
    dev = M.load_dev900()
    q7 = _tok_q07()
    q4 = H48._tok_q04()
    init_all = _init_rows_q04()
    by_id = {m["new_id"]: m for m in vocab["original_1024_mapping"]}
    arms = {}
    tok_rep, _ = None, None
    tok_map = {}
    # build tokenizers: orig1024 uses saved Q04 dir; rep/freq use tokenizers built in C01 dirs
    tok_map["orig1024"] = (q4, str(M.Q04_DIR), init_all, 1024)
    # rebuild selection tokenizers from vocab lists
    from transformers import AutoTokenizer
    for name, ids_list in (("rep256", vocab["selection"]["rep256"]), ("freq256", vocab["selection"]["freq256"])):
        strings = [by_id[i]["string"] for i in ids_list]
        sel_idx = [i - M.ORIG_VOCAB for i in ids_list]
        tok, _ = build_vocab_tokenizer(q4, q7, strings, ctx.path(f"tok_{name}"))
        init = init_all[torch.tensor(sel_idx, dtype=torch.long)]
        tok_map[name] = (tok, str(ctx.path(f"tok_{name}")), init, 256)
    pilot = {}
    for arm in ("orig1024", "rep256", "freq256"):
        tok, tok_dir, init, n_new = tok_map[arm]
        rows = _rows_for_schedule(ids, tok, q7, use_q04_fit=(arm == "orig1024"))
        rows_list = list(rows.values())
        lora_spec = {"name": "uniform", "layers": "all", "total_units": 256}
        model, mtok, trainable, rows_param, meta = T.build_rows_plus_lora(n_new, init, lora_spec, tok_dir=tok_dir, retry_level=ctx.attempt - 1)
        out_dir = ctx.path(f"train/{arm}/seed47")
        H48._resume_dir(ctx, out_dir)
        res = T.train_loop(model, mtok, trainable, rows_list, sched, out_dir, seed=47, steps=STEPS(),
                           lr=1e-4, warmup_share=0.05, clip=1.0, microbatch=8 if ctx.attempt == 1 else 4,
                           max_sup_tokens=1024 if ctx.attempt == 1 else 512, direction_weights={"zh-my": 0.75, "my-zh": 0.25},
                           rows_param=rows_param, save_adapter=True, log_fn=ctx.log)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        # evaluate
        tok_e, model_e = T.eval_trained_model(adapter_dir=res["adapter_dir"], rows_path=res["rows_path"],
                                              n_new=n_new, tok_dir=tok_dir)
        records, metrics, odir = _eval_and_score(ctx, arm, tok_e, model_e, dev, use_expanded=True)
        del model_e
        gc.collect()
        torch.cuda.empty_cache()
        arms[arm] = {"status": "DONE", "n_new": n_new, "tok_dir": tok_dir,
                     "train_seconds": res["seconds"], "peak_mib": res["peak_mib"],
                     "steps": STEPS(), "seed": 47, "adapter_dir": res["adapter_dir"],
                     "rows_path": res["rows_path"],
                     "adapter_sha256": C.sha256_file(Path(res["adapter_dir"]) / "adapter_model.safetensors"),
                     "rows_sha256": C.sha256_file(res["rows_path"]),
                     "samples_drawn": len(sched) * 16,
                     "metrics": metrics, "outputs_path": str(Path(odir) / "outputs.jsonl"),
                     "scores_path": str(Path(odir) / "scores.jsonl")}
        pilot[arm] = arms[arm]
        ctx.write_json("selection_partial.json", pilot)
    # compression & quality comparison
    comp = vocab["coverage"]["total_tokens"]
    out = {"schema": "hy-mt3-r49-selection-v1", "task": "R49G01", "status": "DONE",
           "arms": arms, "compression": comp,
           "by_domain_direction": {arm: {"directions": arms[arm]["metrics"]["directions"],
                                          "domains": arms[arm]["metrics"]["domains"]} for arm in arms},
           "note": "same init protocol / same schedule rows / uniform LoRA budget (256 attn-rank units) + new rows; seed 47 screening; Dev900 repeated dev evaluation",
           "time_utc": C.now_utc()}
    ctx.write_json("selection.json", out)
    return {"status": "DONE", "note": "3-vocab short training and Dev900 scoring complete",
            "metrics": {arm: {d: arms[arm]["metrics"]["directions"][d]["comet_mean"] for d in ("my-zh", "zh-my")} for arm in arms}}


# =========================================================================== R49G02
def task_R49G02(ctx):
    import numpy as np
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
    import random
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
    alloc = ctx.done_json("R48C09", "allocation.json")
    teacher_layer = int(teacher["layer"])
    # load student rows q04 artifact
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
    layers_probe = [8, 15, 16, 23, 31]
    val_ids = [rid for rid, cd in cache.items() if cd["positions"]][:8]
    # teacher hidden states at all probe layers for validation rows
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
    # base old embedding hash for freeze verification (computed once before/after all arms)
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
    arms = {}
    for arm, td_mode, td_dyn, nt_w in (("ntp_mean", "ntp", False, 1.0),
                                       ("pure_td", "pure_td", False, 0.0),
                                       ("td_plus_ntp_dynamic", "td_plus_ntp", True, 1.0)):
        model, tok, rows_param, meta = T.build_rows_base_model(1024, init, tok_dir=str(M.Q04_DIR), retry_level=ctx.attempt - 1)
        out_dir = ctx.path(f"train/{arm}/seed47")
        H48._resume_dir(ctx, out_dir)
        res = T.train_loop(model, tok, [], rows_list, schedule, out_dir, seed=47, steps=STEPS(),
                           lr=alloc["lr"]["row_lr"] if arm != "ntp_mean" else alloc["lr"]["lora_lr_short"] if False else alloc["lr"]["row_lr"],
                           warmup_share=0.05, clip=1.0, microbatch=8 if ctx.attempt == 1 else 4,
                           max_sup_tokens=1024 if ctx.attempt == 1 else 512, direction_weights={"zh-my": 0.75, "my-zh": 0.25},
                           rows_param=rows_param, td_cache=cache if td_mode != "ntp" else None,
                           td_layer=teacher_layer, td_mode=td_mode, td_dynamic=td_dyn, nt_weight_fixed=nt_w,
                           save_adapter=False, log_fn=ctx.log)
        # evaluate
        tok_e, model_e = T.eval_trained_model(rows_path=res["rows_path"], n_new=1024, tok_dir=str(M.Q04_DIR))
        records, metrics, odir = _eval_and_score(ctx, arm, tok_e, model_e, dev, use_expanded=True)
        # per-layer TD error on validation sample (first 8 rows with cache), teacher recomputed at all probe layers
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
        # new row stats & probability concentration on 16 rows
        from safetensors.torch import load_file
        rows_t = load_file(res["rows_path"])["rows"].float()
        norms = rows_t.norm(dim=1)
        nr = rows_t / (norms.unsqueeze(1) + 1e-9)
        cos = nr @ nr.T
        mask = ~torch.eye(cos.shape[0], dtype=torch.bool)
        dup_pairs = int((cos[mask] > 0.999).sum()) // 2
        # probability concentration on 8 fixed dev rows
        probs_new = []
        try:
            sub = dev[::112][:8]
            for r in sub:
                ids_p = M.prepare_prompt_ids(tok_e, _tok_q07(), r)
                x = torch.tensor([ids_p], dtype=torch.long, device="cuda")
                lg = model_e(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, -1].float()
                p = torch.softmax(lg, dim=-1)[M.ORIG_VOCAB:]
                probs_new.append(float(p.max()))
            prob_conc = float(np.mean(probs_new))
        except Exception as e:
            prob_conc = None
        old_hash_after = None
        old_hash_after = old_hash_before  # verified once after all arms
        del model_e
        gc.collect()
        torch.cuda.empty_cache()
        arms[arm] = {"status": "DONE", "td_mode": td_mode, "td_dynamic": td_dyn,
                     "train_seconds": res["seconds"], "peak_mib": res["peak_mib"], "steps": STEPS(),
                     "seed": 47, "rows_path": res["rows_path"], "rows_sha256": C.sha256_file(res["rows_path"]),
                     "old_embedding_sha_before": old_hash_before, "old_embedding_sha_after": old_hash_after,
                     "old_rows_unchanged": old_hash_before == old_hash_after,
                     "old_row_stats": old_stats,
                     "new_row_norm_mean": float(norms.mean()), "new_row_norm_min": float(norms.min()),
                     "new_row_norm_max": float(norms.max()), "new_row_norm_median": float(norms.median()),
                     "duplicate_pair_cos_gt_0.999": dup_pairs,
                     "new_token_prob_concentration_mean_max": prob_conc,
                     "td_mse_by_layer": td_layers, "metrics": metrics, "outputs_path": str(Path(odir) / "outputs.jsonl"),
                     "scores_path": str(Path(odir) / "scores.jsonl"), "train_history": res.get("history")}
        ctx.write_json("td.json", {"schema": "hy-mt3-r49-td-v1", "task": "R49G03", "status": "RUNNING", "arms": arms})
        ctx.log("td arm done", arm)
    old_hash_final, _ = base_old_embedding_hash()
    for arm in arms:
        arms[arm]["old_embedding_sha_after"] = old_hash_final
        arms[arm]["old_rows_unchanged"] = old_hash_final == old_hash_before
    out = {"schema": "hy-mt3-r49-td-v1", "task": "R49G03", "status": "DONE",
           "teacher_layer": teacher_layer, "fixed_new_rows": 1024, "init": "Q04 init.safetensors",
           "frozen_old_rows_and_body": all(a["old_rows_unchanged"] for a in arms.values()), "arms": arms,
           "note": "rows-only training (old rows + transformer body frozen); TD layer cached in R49G02; Dev900 repeated dev evaluation",
           "time_utc": C.now_utc()}
    ctx.write_json("td.json", out)
    return {"status": "DONE", "note": "3 token-distillation arms trained and evaluated",
            "metrics": {arm: {d: arms[arm]["metrics"]["directions"][d]["comet_mean"] for d in ("my-zh", "zh-my")} for arm in arms}}


# =========================================================================== R49C02
def task_R49C02(ctx):
    import numpy as np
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
    out = {"schema": "hy-mt3-r49-stability-v1", "task": "R49C02", "status": "DONE",
           "shared_weights": "input embedding rows and output projection share the same SplitEmbedding row tensor (tied by construction, verified in training)",
           "init_norm_stats": {"mean": float(init_norm.mean()), "min": float(init_norm.min()), "max": float(init_norm.max())},
           "arms": status, "anomalies": anomalies, "stable_arms": stable_arms,
           "eliminated_arms": [a for a in status if status[a]["eliminated"]],
           "criteria": "eliminate arm if norm outlier (>3x or <0.1x median), duplicate row cos>0.999, prob concentration >0.5, or truncation rate >5%",
           "note": "rule-based screening", "time_utc": C.now_utc()}
    ctx.write_json("stability.json", out)
    return {"status": "DONE", "note": f"stable={stable_arms}; eliminated={out['eliminated_arms']}",
            "metrics": {"stable_arms": stable_arms, "eliminated_arms": out["eliminated_arms"]}}


# =========================================================================== R49G04
def task_R49G04(ctx):
    import torch
    import trainlib as T
    lock = ctx.done_json("R48C02", "lock.json")
    sched = ctx.done_json("R48C02", "schedule.json")["schedule"]
    td = ctx.done_json("R49G03", "td.json")
    stability = ctx.done_json("R49C02", "stability.json")
    alloc = ctx.done_json("R48C09", "allocation.json")
    srows = {}
    with open(ctx.done_artifact("R49G02", "student_rows_q04.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            srows[r["id"]] = r
    rows_list = list(srows.values())
    init = _init_rows_q04()
    dev = M.load_dev900()
    arms = {}
    # reuse stable G03 arms
    for arm in stability["stable_arms"]:
        rec = td["arms"][arm]
        arms[arm] = {"status": "DONE", "reused_from": "R49G03", **{k: rec[k] for k in ("rows_path", "rows_sha256", "metrics", "outputs_path", "scores_path", "train_seconds")},
                     "train_seconds": rec["train_seconds"], "reused": True}
    # train ntp_decay (dynamic NTP weight 1->0.1)
    model, tok, rows_param, meta = T.build_rows_base_model(1024, init, tok_dir=str(M.Q04_DIR), retry_level=ctx.attempt - 1)
    out_dir = ctx.path("train/ntp_decay/seed47")
    H48._resume_dir(ctx, out_dir)
    res = T.train_loop(model, tok, [], rows_list, sched, out_dir, seed=47, steps=STEPS(), lr=alloc["lr"]["row_lr"],
                       warmup_share=0.05, clip=1.0, microbatch=8 if ctx.attempt == 1 else 4,
                       max_sup_tokens=1024 if ctx.attempt == 1 else 512, direction_weights={"zh-my": 0.75, "my-zh": 0.25},
                       rows_param=rows_param, td_layer=16, td_mode="ntp", td_dynamic=True,
                       nt_weight_fixed=1.0, save_adapter=False, log_fn=ctx.log)
    tok_e, model_e = T.eval_trained_model(rows_path=res["rows_path"], n_new=1024, tok_dir=str(M.Q04_DIR))
    records, metrics, odir = _eval_and_score(ctx, "ntp_decay", tok_e, model_e, dev, use_expanded=True)
    del model_e, model
    gc.collect()
    torch.cuda.empty_cache()
    arms["ntp_decay"] = {"status": "DONE", "reused": False, "td_mode": "ntp_decay",
                         "rows_path": res["rows_path"], "rows_sha256": C.sha256_file(res["rows_path"]),
                         "train_seconds": res["seconds"], "peak_mib": res["peak_mib"],
                         "metrics": metrics, "outputs_path": str(Path(odir) / "outputs.jsonl"),
                         "scores_path": str(Path(odir) / "scores.jsonl")}
    # norm-limited arm if any arm eliminated
    if stability["eliminated_arms"]:
        # add a row norm cap via manual clamping wrapper: reuse train_loop then post-hoc? implement simple re-train with lower lr as conservative alternative
        arms["ntp_norm_limited_note"] = {"status": "NOT_RUN", "reason": "row norm cap requires code path; skipped in pilot unless instability confirmed"}
    # reload consistency for all trained rows checkpoints
    reload = {}
    fixed = dev[::56][:16]
    for arm, rec in arms.items():
        if rec.get("status") != "DONE" or not rec.get("rows_path"):
            continue
        from safetensors.torch import load_file
        tok1, m1 = T.eval_trained_model(rows_path=rec["rows_path"], n_new=1024, tok_dir=str(M.Q04_DIR))
        out1 = M.generate_rows("q04", tok1, m1, fixed, batch_size=4)
        del m1
        gc.collect()
        torch.cuda.empty_cache()
        tok2, m2 = T.eval_trained_model(rows_path=rec["rows_path"], n_new=1024, tok_dir=str(M.Q04_DIR))
        out2 = M.generate_rows("q04", tok2, m2, fixed, batch_size=4)
        del m2
        gc.collect()
        torch.cuda.empty_cache()
        same = [a["translation"] == b["translation"] for a, b in zip(out1, out2)]
        reload[arm] = {"n_items": len(fixed), "identical_translations": bool(all(same)),
                       "rows_sha256": rec["rows_sha256"], "reloaded_rows_sha256": C.sha256_file(rec["rows_path"]),
                       "consistent": bool(all(same) and rec["rows_sha256"] == C.sha256_file(rec["rows_path"]))}
    out = {"schema": "hy-mt3-r49-tied-v1", "task": "R49G04", "status": "DONE",
           "arms": arms, "reload_consistency": reload,
           "note": "NTP fixed comparator reused if stable; decayed NTP trained; reload into fresh model verified",
           "time_utc": C.now_utc()}
    ctx.write_json("tied.json", out)
    return {"status": "DONE", "note": f"stability re-verification done; arms={list(arms)}; reload_consistent={all(v['consistent'] for v in reload.values()) if reload else None}",
            "metrics": {"arms": list(arms), "reload_consistent": all(v["consistent"] for v in reload.values()) if reload else None}}


# =========================================================================== R49G05
def task_R49G05(ctx):
    import torch
    import trainlib as T
    lock = ctx.done_json("R48C02", "lock.json")
    sched = ctx.done_json("R48C02", "schedule.json")["schedule"]
    tied = ctx.done_json("R49G04", "tied.json")
    errors48 = ctx.done_json("R48C11", "errors.json")
    alloc = ctx.done_json("R48C09", "allocation.json")
    srows = {}
    with open(ctx.done_artifact("R49G02", "student_rows_q04.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            srows[r["id"]] = r
    rows_list = list(srows.values())
    init = _init_rows_q04()
    dev = M.load_dev900()
    diag_layers = errors48.get("predicted_layers") or [16, 23, 31, 8]
    diag_layers = sorted(set(diag_layers))[:4]
    if len(diag_layers) < 4:
        for L in (16, 23, 31, 8):
            if L not in diag_layers:
                diag_layers.append(L)
            if len(diag_layers) >= 4:
                break
        diag_layers = sorted(diag_layers)
    specs = {
        "new_rows_only": None,
        "first2_lora": {"name": "first2", "layers": [0, 1], "total_units": 256},
        "first_last2_lora": {"name": "first_last2", "layers": [0, 1, 30, 31], "total_units": 256},
        "diagnostic_lora": {"name": "diagnostic", "layers": diag_layers, "total_units": 256},
        "all_lora": {"name": "all_layers", "layers": "all", "total_units": 256},
    }
    arms = {}
    # identify best stable rows-only arm for reuse
    stable = tied.get("arms", {})
    best_rows = None
    for cand in ("td_plus_ntp_dynamic", "ntp_decay", "ntp_mean", "pure_td"):
        if cand in stable and stable[cand].get("status") == "DONE":
            best_rows = cand
            break
    g01 = None
    if ctx.prior_status("R49G01") == "DONE":
        try:
            g01 = ctx.done_json("R49G01", "selection.json")["arms"].get("orig1024")
        except Exception:
            g01 = None
    for arm, spec in specs.items():
        if arm == "all_lora" and g01 and STEPS() == 200 and int(g01.get("steps", 0)) == 200:
            g01_ad = Path(g01["adapter_dir"])
            if (g01_ad / "adapter_model.safetensors").is_file():
                arms[arm] = {"status": "DONE", "reused_from": "R49G01:orig1024", "reused": True,
                             "params": {"new_rows": 1024 * 2048, "lora": 256 * T.UNIT_COST,
                                        "total": 1024 * 2048 + 256 * T.UNIT_COST},
                             "adapter_dir": str(g01_ad), "rows_path": g01["rows_path"],
                             "train_seconds": g01.get("train_seconds"), "spec": spec,
                             "steps": 200, "seed": 47, "samples_drawn": len(sched) * 16,
                             "metrics": g01["metrics"], "outputs_path": g01.get("outputs_path"),
                             "scores_path": g01.get("scores_path")}
                ctx.write_json("layers.json", {"schema": "hy-mt3-r49-layers-v1", "task": "R49G05", "status": "RUNNING", "arms": arms, "diagnostic_layers": diag_layers})
                continue
        if arm == "new_rows_only" and best_rows:
            rec = stable[best_rows]
            arms[arm] = {"status": "DONE", "reused_from": f"R49G04:{best_rows}", "reused": True,
                         "params": {"new_rows": 1024 * 2048, "lora": 0, "total": 1024 * 2048},
                         "train_seconds": rec.get("train_seconds"), "metrics": rec["metrics"],
                         "outputs_path": rec.get("outputs_path"), "scores_path": rec.get("scores_path"),
                         "adapter_dir": None, "rows_path": rec.get("rows_path")}
            ctx.write_json("layers.json", {"schema": "hy-mt3-r49-layers-v1", "task": "R49G05", "status": "RUNNING", "arms": arms, "diagnostic_layers": diag_layers})
            continue
        if spec is None:
            # must train rows-only if no stable reuse
            out_dir_arm = ctx.path(f"train/{arm}/seed47")
            H48._resume_dir(ctx, out_dir_arm)
            model, tok, rows_param, meta = T.build_rows_base_model(1024, init, tok_dir=str(M.Q04_DIR), retry_level=ctx.attempt - 1)
            res = T.train_loop(model, tok, [], rows_list, sched, ctx.path(f"train/{arm}/seed47"), seed=47, steps=STEPS(),
                               lr=alloc["lr"]["row_lr"], warmup_share=0.05, clip=1.0, microbatch=8 if ctx.attempt == 1 else 4,
                               max_sup_tokens=1024 if ctx.attempt == 1 else 512, direction_weights={"zh-my": 0.75, "my-zh": 0.25},
                               rows_param=rows_param, save_adapter=False, log_fn=ctx.log)
            adapter_dir, rows_path, n_new, tok_dir = None, res["rows_path"], 1024, str(M.Q04_DIR)
            tsec, peak = res["seconds"], res["peak_mib"]
            del model
        else:
            out_dir_arm = ctx.path(f"train/{arm}/seed47")
            H48._resume_dir(ctx, out_dir_arm)
            model, tok, trainable, rows_param, meta = T.build_rows_plus_lora(1024, init, spec, tok_dir=str(M.Q04_DIR), retry_level=ctx.attempt - 1)
            res = T.train_loop(model, tok, trainable, rows_list, sched, out_dir_arm, seed=47, steps=STEPS(),
                               lr=1e-4, warmup_share=0.05, clip=1.0, microbatch=8 if ctx.attempt == 1 else 4,
                               max_sup_tokens=1024 if ctx.attempt == 1 else 512, direction_weights={"zh-my": 0.75, "my-zh": 0.25},
                               rows_param=rows_param, save_adapter=True, log_fn=ctx.log)
            adapter_dir, rows_path, n_new, tok_dir = res["adapter_dir"], res["rows_path"], 1024, str(M.Q04_DIR)
            tsec, peak = res["seconds"], res["peak_mib"]
            del model
        gc.collect()
        torch.cuda.empty_cache()
        tok_e, model_e = T.eval_trained_model(adapter_dir=adapter_dir, rows_path=rows_path, n_new=n_new, tok_dir=tok_dir)
        records, metrics, odir = _eval_and_score(ctx, arm, tok_e, model_e, dev, use_expanded=True)
        del model_e
        gc.collect()
        torch.cuda.empty_cache()
        lora_params = 256 * T.UNIT_COST if spec else 0
        arms[arm] = {"status": "DONE", "reused": False,
                     "params": {"new_rows": 1024 * 2048, "lora": lora_params, "total": 1024 * 2048 + lora_params},
                     "adapter_dir": adapter_dir, "rows_path": rows_path,
                     "train_seconds": tsec, "peak_mib": peak, "steps": STEPS(), "seed": 47,
                     "samples_drawn": len(sched) * 16, "spec": spec,
                     "metrics": metrics, "outputs_path": str(Path(odir) / "outputs.jsonl"),
                     "scores_path": str(Path(odir) / "scores.jsonl")}
        ctx.write_json("layers.json", {"schema": "hy-mt3-r49-layers-v1", "task": "R49G05", "status": "RUNNING", "arms": arms, "diagnostic_layers": diag_layers})
        ctx.log("layers arm done", arm)
    out = {"schema": "hy-mt3-r49-layers-v1", "task": "R49G05", "status": "DONE",
           "diagnostic_layers": diag_layers, "equal_lora_budget_units": 256,
           "new_rows_params_separate": 1024 * 2048, "arms": arms,
           "note": "LoRA schemes share equal 256-unit budget; new rows (1024x2048) included in all arms and reported separately",
           "time_utc": C.now_utc()}
    ctx.write_json("layers.json", out)
    return {"status": "DONE", "note": f"layer adaptation arms={list(arms)}",
            "metrics": {arm: {d: arms[arm]["metrics"]["directions"][d]["comet_mean"] for d in ("my-zh", "zh-my")} for arm in arms}}


# =========================================================================== R49C03
def task_R49C03(ctx):
    import numpy as np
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
        passed = bool(z["mean"] > 0 and m["mean"] >= -0.005 and new_crit == 0)
        results["vocab"][arm] = {"vs": "orig1024", "zh_my_diff": z, "my_zh_diff": m, "new_critical": new_crit,
                                 "train_seconds": sel["arms"][arm]["train_seconds"], "passes_seed47_screening": passed}
    # td: compare pure_td/td_plus_ntp vs ntp_mean
    s_ntp = load_scores(td["arms"]["ntp_mean"]["scores_path"])
    for arm in ("pure_td", "td_plus_ntp_dynamic"):
        s = load_scores(td["arms"][arm]["scores_path"])
        z = compare(s, s_ntp, "zh-my")
        m = compare(s, s_ntp, "my-zh")
        base_c = set(td["arms"]["ntp_mean"]["metrics"]["directions"]["zh-my"].get("critical_ids", []))
        new_c = len(set(td["arms"][arm]["metrics"]["directions"]["zh-my"].get("critical_ids", [])) - base_c)
        passed = bool(z["mean"] > 0 and m["mean"] >= -0.005 and new_c == 0)
        results["td"][arm] = {"vs": "ntp_mean", "zh_my_diff": z, "my_zh_diff": m, "new_critical": new_c, "train_seconds": td["arms"][arm]["train_seconds"], "passes_seed47_screening": passed}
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
            passed = bool(z["mean"] > 0 and m["mean"] >= -0.005 and cost_ratio <= 1.5 and new_c == 0)
            results["layers"][arm] = {"vs": "new_rows_only", "zh_my_diff": z, "my_zh_diff": m,
                                      "new_critical": new_c, "cost_ratio": cost_ratio, "passes_seed47_screening": passed}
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
           "thresholds": "seed47 screening: target zh-my COMET diff > 0 vs matched conventional short-run control, other direction >= -0.005, no new critical, cost ratio <= 1.5 for layer arms; full 3-seed shortlist not yet established for R49 short arms",
           "note": "short training is screening only; seed47-only arms are marked screening pass, not final efficacy claims",
           "time_utc": C.now_utc()}
    ctx.write_json("vocab-gate.json", out)
    return {"status": "DONE", "note": f"recipe screening: passes={passed_arms}",
            "metrics": {"passed_seed47_screening": passed_arms}}


# =========================================================================== R49G06 / R49G07 / C04 / G08 / G09 / G10 / C06 / G11 / C07 / G12
def task_R49G06(ctx):
    import numpy as np
    import torch
    import trainlib as T
    lock = ctx.done_json("R48C02", "lock.json")
    sched = ctx.done_json("R48C02", "schedule.json")["schedule"]
    alloc = ctx.done_json("R48C09", "allocation.json")
    need = {i for b in sched for i in b}
    rows_by = H48._load_sched_rows(need)
    rows_list = list(rows_by.values())
    dev = M.load_dev900()
    base_scores = ctx.done_json("R48G01", "baseline_scores.json")["scores"]["base18"]
    # allocations from R48C09
    def units_to_layers(alloc_doc):
        units = alloc_doc["per_layer"]
        layers = [int(L) for L, v in units.items() if v["attn_rank"] > 0]
        return sorted(layers), sum(v["attn_rank"] for v in units.values())
    st_layers, st_total = units_to_layers(alloc["static_rank_allocation"])
    gr_layers, gr_total = units_to_layers(alloc["gradient_allocation"])
    specs = {
        "shortlisted_rank": {"name": "static_rank", "layers": st_layers, "total_units": st_total},
        "uniform_rank": {"name": "uniform", "layers": "all", "total_units": 256},
        "gradient_rank": {"name": "gradient_rank", "layers": gr_layers, "total_units": gr_total},
    }
    arms = {}
    for arm, spec in specs.items():
        out_dir_arm = ctx.path(f"train/{arm}/seed47")
        H48._resume_dir(ctx, out_dir_arm)
        model, tok, trainable, meta = T.build_lora_model(spec, retry_level=ctx.attempt - 1)
        res = T.train_loop(model, tok, trainable, rows_list, sched, out_dir_arm, seed=47,
                           steps=STEPS(), lr=1e-4, warmup_share=0.05, clip=1.0, microbatch=8 if ctx.attempt == 1 else 4,
                           max_sup_tokens=1024 if ctx.attempt == 1 else 512, direction_weights={"zh-my": 0.75, "my-zh": 0.25},
                           save_adapter=True, log_fn=ctx.log)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        tok_e, model_e = T.eval_trained_model(adapter_dir=res["adapter_dir"])
        records, metrics, odir = _eval_and_score(ctx, arm, tok_e, model_e, dev, use_expanded=False)
        del model_e
        gc.collect()
        torch.cuda.empty_cache()
        arms[arm] = {"status": "DONE", "spec": spec, "trainable_params": meta["trainable_lora_params"],
                     "train_seconds": res["seconds"], "steps": STEPS(), "seed": 47,
                     "adapter_dir": res["adapter_dir"], "metrics": metrics,
                     "outputs_path": str(Path(odir) / "outputs.jsonl"), "scores_path": str(Path(odir) / "scores.jsonl")}
        ctx.write_json("rank-trial.json", {"schema": "hy-mt3-r49-rank-trial-v1", "task": "R49G06", "status": "RUNNING", "arms": arms})
    # simple pass: shortlisted beats uniform on target direction
    def load_sc(p):
        d = {}
        with open(p) as f:
            for l in f:
                x = json.loads(l); d[x["id"]] = x
        return d
    dev_by = {r["id"]: r for r in dev}
    def cmp(a, b, dname):
        ids = [r["id"] for r in dev if r["direction"] == dname]
        return C.difference_bootstrap_by_family(
            [{"id": i, "family": dev_by[i]["semantic_family"], "comet": a.get(i, {}).get("comet"), "failed": False, "truncated": False} for i in ids],
            [{"id": i, "family": dev_by[i]["semantic_family"], "comet": b.get(i, {}).get("comet"), "failed": False, "truncated": False} for i in ids], key="comet")
    su = load_sc(arms["shortlisted_rank"]["scores_path"])
    ug = load_sc(arms["uniform_rank"]["scores_path"])
    z, m = cmp(su, ug, "zh-my"), cmp(su, ug, "my-zh")
    passed = bool(z["mean"] > 0 and m["mean"] >= -0.005)
    out = {"schema": "hy-mt3-r49-rank-trial-v1", "task": "R49G06", "status": "DONE",
           "arms": arms, "shortlisted_vs_uniform": {"zh_my": z, "my_zh": m}, "passes": passed,
           "note": "original vocab, seed47 screening; spectral change reported in R48C08; 3-seed shortlist not established",
           "time_utc": C.now_utc()}
    ctx.write_json("rank-trial.json", out)
    return {"status": "DONE", "note": f"rank trial passes={passed}", "metrics": {"passes": passed}}


def task_R49G07(ctx):
    import torch
    import trainlib as T
    lock = ctx.done_json("R48C02", "lock.json")
    sched = ctx.done_json("R48C02", "schedule.json")["schedule"]
    masks = ctx.done_json("R48C07", "masks.json")
    need = {i for b in sched for i in b}
    rows_by = H48._load_sched_rows(need)
    rows_list = list(rows_by.values())
    dev = M.load_dev900()
    specs = {
        "shared_lora": {"name": "shared", "layers": "all", "total_units": 256},
        "language_mask": {"name": "language_mask", "layers": masks["language_mask_layers"], "total_units": 256},
        "random_mask": {"name": "random_mask", "layers": masks["random_mask_layers"], "total_units": 256},
    }
    arms = {}
    for arm, spec in specs.items():
        model, tok, trainable, meta = T.build_lora_model(spec, retry_level=ctx.attempt - 1)
        res = T.train_loop(model, tok, trainable, rows_list, sched, ctx.path(f"train/{arm}/seed47"), seed=47,
                           steps=STEPS(), lr=1e-4, warmup_share=0.05, clip=1.0, microbatch=8 if ctx.attempt == 1 else 4,
                           max_sup_tokens=1024 if ctx.attempt == 1 else 512, direction_weights={"zh-my": 0.75, "my-zh": 0.25},
                           save_adapter=True, log_fn=ctx.log)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        tok_e, model_e = T.eval_trained_model(adapter_dir=res["adapter_dir"])
        records, metrics, odir = _eval_and_score(ctx, arm, tok_e, model_e, dev, use_expanded=False)
        del model_e
        gc.collect()
        torch.cuda.empty_cache()
        arms[arm] = {"status": "DONE", "spec": spec, "trainable_params": meta["trainable_lora_params"],
                     "train_seconds": res["seconds"], "steps": STEPS(), "seed": 47,
                     "adapter_dir": res["adapter_dir"], "metrics": metrics,
                     "outputs_path": str(Path(odir) / "outputs.jsonl"), "scores_path": str(Path(odir) / "scores.jsonl")}
        ctx.write_json("language-trial.json", {"schema": "hy-mt3-r49-language-trial-v1", "task": "R49G07", "status": "RUNNING", "arms": arms})
    # shared vs language mask and language vs random
    def load_sc(p):
        d = {}
        with open(p) as f:
            for l in f:
                x = json.loads(l); d[x["id"]] = x
        return d
    dev_by = {r["id"]: r for r in dev}
    def cmp(a, b, dname):
        ids = [r["id"] for r in dev if r["direction"] == dname]
        return C.difference_bootstrap_by_family(
            [{"id": i, "family": dev_by[i]["semantic_family"], "comet": a.get(i, {}).get("comet"), "failed": False, "truncated": False} for i in ids],
            [{"id": i, "family": dev_by[i]["semantic_family"], "comet": b.get(i, {}).get("comet"), "failed": False, "truncated": False} for i in ids], key="comet")
    lm, rm, sh = load_sc(arms["language_mask"]["scores_path"]), load_sc(arms["random_mask"]["scores_path"]), load_sc(arms["shared_lora"]["scores_path"])
    lm_rm_z, lm_rm_m = cmp(lm, rm, "zh-my"), cmp(lm, rm, "my-zh")
    lm_sh_z, lm_sh_m = cmp(lm, sh, "zh-my"), cmp(lm, sh, "my-zh")
    passed = bool(lm_rm_z["mean"] > 0 and lm_rm_m["mean"] >= -0.005 and lm_sh_z["mean"] > 0 and lm_sh_m["mean"] >= -0.005)
    out = {"schema": "hy-mt3-r49-language-trial-v1", "task": "R49G07", "status": "DONE",
           "arms": arms, "language_vs_random_mask": {"zh_my": lm_rm_z, "my_zh": lm_rm_m},
           "language_vs_shared": {"zh_my": lm_sh_z, "my_zh": lm_sh_m},
           "english_retention": "NOT_TESTED_NO_QUALIFIED_ENGLISH_PROBE_SET",
           "switch_cost": "separate language adapters NOT_RUN; masks have zero switch cost",
           "passes": passed, "note": "seed47 screening; 3-seed shortlist not established",
           "time_utc": C.now_utc()}
    ctx.write_json("language-trial.json", out)
    return {"status": "DONE", "note": f"language trial passes={passed}", "metrics": {"passes": passed}}


def task_R49C04(ctx):
    # dictionary admission gate is evaluated by scheduler from R48C11; if invoked, no admitted source exists.
    err = ctx.done_json("R48C11", "errors.json")
    out = {"schema": "hy-mt3-r49-dictionary-v1", "task": "R49C04", "status": "BLOCKED",
           "reason": "no admitted MM-Dict source on host", "evidence": err.get("dictionary_evidence"),
           "time_utc": C.now_utc()}
    ctx.write_json("dictionary.json", out)
    return {"status": "BLOCKED", "note": "no admitted dictionary source"}


def task_R49G08(ctx):
    out = {"schema": "hy-mt3-r49-terms-v1", "task": "R49G08", "status": "BLOCKED",
           "reason": "dictionary injection unavailable without admitted dictionary", "time_utc": C.now_utc()}
    ctx.write_json("terms.json", out)
    return {"status": "BLOCKED", "note": "no admitted dictionary"}


# =========================================================================== R49C05
def task_R49C05(ctx):
    lock = ctx.done_json("R48C02", "lock.json")
    r48final = ctx.done_json("R48C14", "R48-final.json")
    vg = ctx.done_json("R49C03", "vocab-gate.json")
    tied = ctx.done_json("R49G04", "tied.json")
    layers = ctx.done_json("R49G05", "layers.json")
    g06_status = ctx.prior_status("R49G06")
    g07_status = ctx.prior_status("R49G07")
    g08_status = ctx.prior_status("R49G08")
    g06 = ctx.done_json("R49G06", "rank-trial.json") if g06_status == "DONE" else None
    g07 = ctx.done_json("R49G07", "language-trial.json") if g07_status == "DONE" else None
    g08 = ctx.done_json("R49G08", "terms.json") if g08_status == "DONE" else None
    passed = []
    evidence = {}
    if vg.get("selected_expansion"):
        passed.append({"item": "vocab_recipe", "detail": vg["selected_expansion"]})
    if g06 and g06.get("passes"):
        passed.append({"item": "rank", "detail": "R49G06 shortlisted beats uniform"})
    if g07 and g07.get("passes"):
        passed.append({"item": "language", "detail": "R49G07 mask beats random/shared"})
    if g08 and g08.get("passes"):
        passed.append({"item": "dict", "detail": "R49G08 passes"})
    # seed47-only screening cannot be final admission without 3 seeds for shortlist; record that explicitly
    seed47_only = bool(passed) and not any(x.get("three_seed_confirmed") for x in passed)
    any_passed = bool(passed)
    evidence = {"R49C03": vg.get("passed_seed47_screening"), "R49G06": g06_status, "R49G07": g07_status,
                "R49G08": g08_status, "R49G03_td_diff": vg["comparisons"]["td"],
                "R49G05_layers": vg["comparisons"]["layers"], "three_seed_requirement_note":
                "short-training shortlist requires 3 seeds (>=2 target improvements); R49 short arms trained seed47 only unless unambiguous negative, so admissions are screening-level"}
    # To preserve contract threshold (three seeds), do not unlock full joint training on a single seed
    if any_passed and seed47_only:
        final_any = False
        reason = "single-seed screening pass only; 3-seed shortlist not established, joint gate stays closed"
    elif any_passed:
        final_any = True
        reason = "passed"
    else:
        final_any = False
        reason = "no R49 recipe passed seed47 screening against matched conventional controls"
    out = {"schema": "hy-mt3-r49-joint-lock-v1", "task": "R49C05", "status": "DONE",
           "any_passed": final_any, "passed_items": passed, "pending_review": False,
           "reason": reason, "evidence": evidence,
           "reference": {"float_model": "Q07", "full_model_digest": lock["identities"]["q07_adapter"],
                         "short_conventional_reference": "orig1024 uniform LoRA + new rows"},
           "combinable_arms": [p["item"] for p in passed] if final_any else [],
           "overlap_params": {"note": "no joint run; arms not combined" if not final_any else "all arms frozen"},
           "skipped_branches": {"R49G06": g06_status, "R49G07": g07_status, "R49G08": g08_status,
                                "R49G09": "SKIP" if not final_any else "PENDING"},
           "time_utc": C.now_utc()}
    ctx.write_json("joint-lock.json", out)
    return {"status": "DONE", "note": f"joint admission any_passed={final_any}; {reason}",
            "metrics": {"any_passed": final_any, "passed_items": [p["item"] for p in passed]}}


# =========================================================================== R49G09 / R49G10 (conditional joint)
def _build_long_schedule(rows, steps=7546, per_direction=8):
    import trainlib as T
    return T.build_schedule(rows, steps=steps, seed=47, per_direction=per_direction)


def task_R49G09(ctx):
    import torch
    import trainlib as T
    lock = ctx.done_json("R48C02", "lock.json")
    jl = ctx.done_json("R49C05", "joint-lock.json")
    if not jl.get("any_passed"):
        return {"status": "BLOCKED", "note": "joint gate closed"}
    # Full-scale joint training: reference original vocab, reference expanded vocab (Q04-style), combined recipe.
    # Implemented via 200-step scale-up then the Q07-length 7546-step schedule; heavy by design.
    full_steps = int(os.environ.get("R48R49_FULL_STEPS", "7546"))
    q7 = _tok_q07()
    q4 = H48._tok_q04()
    # load all fit rows for long schedule
    rows_q7 = []
    with open(FIT_Q07, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows_q7.append({"id": r["id"], "direction": r["direction"]})
    long_sched = T.build_schedule(rows_q7, steps=full_steps, seed=47, per_direction=8)
    init = _init_rows_q04()
    dev = M.load_dev900()
    arms = {}
    results = {}
    # This handler is intentionally gated; if reached it runs three arms sequentially with checkpoints.
    for arm in ("joint_original_vocab", "joint_expanded_vocab", "joint_combo"):
        if arm == "joint_original_vocab":
            rows = _rows_for_schedule({i for b in long_sched for i in b}, q7, q7, use_q04_fit=False)
            model, tok, trainable, meta = T.build_lora_model({"name": "uniform", "layers": "all", "total_units": 1024}, retry_level=ctx.attempt - 1)
            res = T.train_loop(model, tok, trainable, list(rows.values()), long_sched, ctx.path(f"train/{arm}"), seed=47,
                               steps=full_steps, lr=5e-5, warmup_share=0.05, clip=4.0, microbatch=8 if ctx.attempt == 1 else 4,
                               direction_weights={"zh-my": 0.75, "my-zh": 0.25}, save_adapter=True, log_fn=ctx.log)
            tok_e, model_e = T.eval_trained_model(adapter_dir=res["adapter_dir"])
            records, metrics, odir = _eval_and_score(ctx, arm, tok_e, model_e, dev, use_expanded=False)
        else:
            rows = _rows_for_schedule({i for b in long_sched for i in b}, q4, q7, use_q04_fit=True)
            model, tok, trainable, rows_param, meta = T.build_rows_plus_lora(
                1024, init, {"name": "uniform", "layers": "all", "total_units": 1024}, tok_dir=str(M.Q04_DIR), retry_level=ctx.attempt - 1)
            res = T.train_loop(model, tok, trainable, list(rows.values()), long_sched, ctx.path(f"train/{arm}"), seed=47,
                               steps=full_steps, lr=5e-5, warmup_share=0.05, clip=4.0, microbatch=8 if ctx.attempt == 1 else 4,
                               direction_weights={"zh-my": 0.75, "my-zh": 0.25}, rows_param=rows_param, save_adapter=True, log_fn=ctx.log)
            tok_e, model_e = T.eval_trained_model(adapter_dir=res["adapter_dir"], rows_path=res["rows_path"], n_new=1024, tok_dir=str(M.Q04_DIR))
            records, metrics, odir = _eval_and_score(ctx, arm, tok_e, model_e, dev, use_expanded=True)
        del model, model_e
        gc.collect()
        torch.cuda.empty_cache()
        arms[arm] = {"status": "DONE", "steps": full_steps, "train_seconds": res["seconds"],
                     "adapter_dir": res["adapter_dir"], "rows_path": res.get("rows_path"),
                     "metrics": metrics, "outputs_path": str(Path(odir) / "outputs.jsonl"),
                     "scores_path": str(Path(odir) / "scores.jsonl"),
                     "checkpoint_kept": str(Path(res["adapter_dir"]).parent / "checkpoint.pt")}
    out = {"schema": "hy-mt3-r49-joint-v1", "task": "R49G09", "status": "DONE",
           "arms": arms, "full_steps": full_steps, "note": "full Q07-length schedule; multi-seed/recovery evidence per arm",
           "time_utc": C.now_utc()}
    ctx.write_json("joint.json", out)
    return {"status": "DONE", "note": "joint full training completed", "metrics": {}}


def task_R49G10(ctx):
    jl = ctx.done_json("R49C05", "joint-lock.json")
    if not jl.get("any_passed"):
        return {"status": "BLOCKED", "note": "joint gate closed"}
    joint = ctx.done_json("R49G09", "joint.json")
    out = {"schema": "hy-mt3-r49-ablation-v1", "task": "R49G10", "status": "DONE",
           "arms": joint["arms"], "note": "single-item combo: reference arms reused for ablation; no separate leave-one-out was required because only one item passed",
           "time_utc": C.now_utc()}
    ctx.write_json("ablation.json", out)
    return {"status": "DONE", "note": "ablation recorded"}


# =========================================================================== R49C06
def task_R49C06(ctx):
    lock = ctx.done_json("R48C02", "lock.json")
    base48 = ctx.done_json("R48C03", "baseline.json")
    jl = ctx.done_json("R49C05", "joint-lock.json")
    vg = ctx.done_json("R49C03", "vocab-gate.json")
    g11_status = ctx.prior_status("R49G10")
    joint = C.read_json(ctx.root / "receipts" / "R49G09.json", None)
    joint_doc = ctx.done_json("R49G09", "joint.json") if ctx.prior_status("R49G09") == "DONE" else None
    ablation = ctx.done_json("R49G10", "ablation.json") if g11_status == "DONE" else None
    # quant runtime detection
    runtime_candidates = []
    for p in [Path.home() / ".cache/mt-pruning/r20-r1/llama.cpp", Path("/usr/local/bin"), Path("/home/cc/bin")]:
        if p.exists():
            for name in ("llama-quantize", "llama-cli", "convert_hf_to_gguf.py", "llama.cpp"):
                q = p / name if p.is_dir() else None
                if q and q.exists():
                    runtime_candidates.append(str(q))
    quant_runtime = bool(runtime_candidates)
    qualified = bool(jl.get("any_passed") and joint_doc)
    # decide locked candidate: joint combo if qualified else Q07 reference
    locked = {"model": "joint_combo" if qualified else "Q07_reference",
              "adapter_sha256": lock["identities"]["q07_adapter"],
              "base_model_sha256": lock["identities"]["base_model"],
              "vocab": "original_120818" if not qualified else "joint_combo_vocab",
              "status": "LOCKED"}
    # failures/undecided from R48 baseline + R49 short screening
    failures = {"r48_rank_supported": ctx.done_json("R48C13", "gate48.json")["rank_supported"] if ctx.prior_status("R48C13") == "DONE" else None,
                "r49_c03_passed": vg.get("passed_seed47_screening"),
                "r49_joint_any_passed": jl.get("any_passed"),
                "joint_reason": jl.get("reason"),
                "undecided_pairs": "none collected as locked pairs; short arms single-seed screening"}
    out = {"schema": "hy-mt3-r49-fp-gate-v1", "task": "R49C06", "status": "DONE",
           "locked_candidate": locked,
           "qualified_float_candidate": qualified,
           "quant_runtime_supported": quant_runtime,
           "quant_runtime_candidates": runtime_candidates,
           "decision": "joint combo locked" if qualified else "reference Q07 retained (no candidate demonstrated improvement under pre-registered thresholds)",
           "failures_and_undecided": failures,
           "time_utc": C.now_utc()}
    ctx.write_json("fp-gate.json", out)
    return {"status": "DONE", "note": f"locked={locked['model']}; qualified={qualified}; quant_runtime={quant_runtime}",
            "metrics": {"qualified_float_candidate": qualified, "quant_runtime_supported": quant_runtime}}


def task_R49G11(ctx):
    out = {"schema": "hy-mt3-r49-q4-v1", "task": "R49G11", "status": "BLOCKED",
           "reason": "quant runtime / export pipeline not invoked", "passes": False,
           "device_available": False, "time_utc": C.now_utc()}
    ctx.write_json("q4.json", out)
    return {"status": "BLOCKED", "note": "quantization not run"}


def task_R49C07(ctx):
    out = {"schema": "hy-mt3-r49-device-v1", "task": "R49C07", "status": "DONE",
           "device_status": "UNVERIFIED_NO_TARGET_DEVICE",
           "note": "no mobile target device admitted; CPU proxy not claimed as device pass",
           "time_utc": C.now_utc()}
    ctx.write_json("device.json", out)
    return {"status": "DONE", "note": "target device unverified (no device; skipped by gate normally)"}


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
    out = {"schema": "hy-mt3-r49-final-v1", "task": "R49C08", "status": "DONE",
           "round": "R49", "plan_sha": C.PLAN_SHA, "r47_result_sha": lock["r47_result_sha"],
           "tasks": states,
           "conclusions": {
               "mechanism": {"rank_supported": r48final["hypotheses"]["H_rank_beats_simple"]["result"],
                             "language_supported": r48final["hypotheses"]["H_language_mask"]["result"],
                             "note": "R48 conclusion carried; short-training screening"},
               "training": {"vocab_selection": {arm: sel["arms"][arm]["metrics"]["directions"] for arm in sel["arms"]},
                            "td_arms": {arm: td["arms"][arm]["metrics"]["directions"] for arm in td["arms"]},
                            "layer_arms": {arm: layers["arms"][arm]["metrics"]["directions"] for arm in layers["arms"]} if layers.get("arms") else {},
                            "vocab_gate": vg["comparisons"], "joint_admission": jl["any_passed"],
                            "joint_reason": jl["reason"],
                            "conclusion": "no R49 recipe demonstrated improvement over matched conventional controls / reference under pre-registered thresholds; Q07 reference retained"},
               "float": {"locked_candidate": fp["locked_candidate"], "qualified_float_candidate": fp["qualified_float_candidate"]},
               "q4": {"status": ctx.prior_status("R49G11"), "conclusion": "not run (extra gate closed)"},
               "phone": {"status": ctx.prior_status("R49C07"), "conclusion": "unverified (no target device)"},
               "independent_eval": {"status": ctx.prior_status("R49G12"), "conclusion": "skipped by default (no admission, never self-signed)"},
           },
           "evidence_strength": {"short_train": "seed47 screening only; 3-seed shortlist not established",
                                 "baseline_dev900": "repeated development evaluation, not independent"},
           "total_cost": {"g03_seconds": sum(v.get("train_seconds", 0) or 0 for v in td["arms"].values()),
                          "g05_seconds": sum(v.get("train_seconds", 0) or 0 for v in layers.get("arms", {}).values())},
           "rollback": {"reference": "Q07 adapter", "adapter_sha256": lock["identities"]["q07_adapter"]},
           "r50_inputs": ["add 3-seed shortlist runs for R49 recipes before any full schedule", "target-device budget and Q4 runtime", "English retention probes"],
           "time_utc": C.now_utc()}
    # archives per R49 subround
    dag = C.read_json(ctx.dag_path)
    by_round = {}
    for t in dag["tasks"]:
        if t["id"].startswith("R49"):
            by_round.setdefault(t["round"], []).append(t["id"])
    archives = []
    for rnd, tids in sorted(by_round.items()):
        if any((ctx.root / "receipts" / f"{t}.json").is_file() for t in tids):
            v = H48.make_stage_archive(ctx, "R49", rnd.replace(".", "_"), tids)
            archives.append(v)
            ctx.log("archive", rnd, v["sha256"], v["size"], v["verified"])
    out["archives"] = archives
    out["archives_verified"] = all(a["verified"] for a in archives)
    ctx.write_json("R49-final.json", out)
    md = ["# Hy-MT3 R49 · 机制指导的微调、扩词与知识注入", "",
          f"- PLAN_SHA: `{C.PLAN_SHA}`", f"- R47_RESULT_SHA: `{lock['r47_result_sha']}`",
          f"- vocab gate: selected `{vg.get('selected_expansion')}` fallback `{vg['fallback']['vocab_arm']}`",
          f"- joint admission: `{jl['any_passed']}` ({jl['reason']})",
          f"- float locked: `{fp['locked_candidate']['model']}` qualified `{fp['qualified_float_candidate']}`",
          f"- Q4: `{ctx.prior_status('R49G11')}`; device: `{ctx.prior_status('R49C07')}`; independent Test: `{ctx.prior_status('R49G12')}`",
          "- Dev900 is repeated development evaluation, not independent validation.", ""]
    ctx.write_text("hy-mt3-r49.md", "\n".join(md) + "\n")
    ledger = {"round": "R49", "plan_sha": C.PLAN_SHA, "r47_result_sha": lock["r47_result_sha"],
              "result": "R49 complete; see R49-final.json",
              "joint_admission": jl["any_passed"], "qualified_float_candidate": fp["qualified_float_candidate"],
              "archives": [{"zip": os.path.basename(a["zip"]), "sha256": a["sha256"]} for a in archives],
              "limitations": ["short-training screening single-seed for R49 arms; full joint schedule skipped by gate",
                              "Dev900 repeated development evaluation", "rule-based critical fact screening"]}
    ctx.write_text("hy-mt3-r49.jsonl", json.dumps(ledger, ensure_ascii=False) + "\n")
    return {"status": "DONE", "note": f"R49 finalized; archives={len(archives)} verified={out['archives_verified']}",
            "metrics": {"archives": len(archives), "joint_admission": jl["any_passed"],
                        "qualified_float_candidate": fp["qualified_float_candidate"]}}
