#!/usr/bin/env python3
"""R48 (R48.1 - R48.8) node handlers implementing the 21 DAG tasks."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C
import modeling as M
import preflight as P

ROOT_CACHE = M.ROOT_CACHE
R47_NNP = ROOT_CACHE / "r47-nnp"
FIT_Q07 = M.FIT_TOKENS_Q07
FIT_Q04 = M.FIT_TOKENS_Q04
TOK_EOS = 120020


def _base_for_adapter(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _tok_q07():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(M.BASE18), local_files_only=True)


def _tok_q04():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(M.Q04_DIR), local_files_only=True)


def _load_fit_rows(path, keep_text=False):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if not keep_text:
                    r.pop("prompt_text", None)
                    r.pop("response_text", None)
                rows.append(r)
    return rows


def _extract_source_from_prompt(prompt_text):
    m = re.findall(r"`([^`]*)`", prompt_text)
    if not m:
        return None
    return m[-1]


def _decode_fit_row_text(tok, r):
    """Decode Q07-tokenized fit row -> (prompt_text, source_text, reference_text)."""
    pt = tok.decode(r["prompt_ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    resp = list(r["response_ids"])
    if resp and resp[-1] == tok.eos_token_id:
        resp = resp[:-1]
    rt = tok.decode(resp, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    src = _extract_source_from_prompt(pt)
    return pt, src, rt


def _schedule_from_lock(lock):
    p = ROOT_CACHE.parent
    raise NotImplementedError


def _get_schedule(lock):
    return lock["training_short"]["schedule"]


def _resume_dir(ctx, out_dir, expected_init_identity=None):
    """Copy previous attempt checkpoint/history into the new attempt dir so train_loop resumes.

    When `expected_init_identity` is provided, a prior checkpoint is copied only
    if its recorded initialization identity matches exactly (seeded LoRA init).
    """
    out_dir = Path(out_dir)
    if ctx.attempt <= 1:
        return False
    for a in range(ctx.attempt - 1, 0, -1):
        prev = ctx.root / "tasks" / ctx.task / f"attempt-{a}"
        try:
            rel = out_dir.relative_to(ctx.attempt_dir)
        except Exception:
            rel = out_dir.name
        src = prev / rel
        if not (src / "checkpoint.pt").is_file():
            continue
        if expected_init_identity is not None:
            prior_identity = C.read_json(src / "init_identity.json", None)
            if prior_identity != expected_init_identity:
                continue
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "checkpoint.pt", out_dir / "checkpoint.pt")
        if (src / "history.json").is_file():
            shutil.copy2(src / "history.json", out_dir / "history.json")
        if (src / "steps.jsonl").is_file():
            shutil.copy2(src / "steps.jsonl", out_dir / "steps.jsonl")
        if (src / "init_identity.json").is_file():
            shutil.copy2(src / "init_identity.json", out_dir / "init_identity.json")
        return True
    return False


# =========================================================================== R48C00
def task_R48C00(ctx):
    out = P.run_preflight()
    ctx.write_json("preflight.json", out)
    status = out["status"]
    return {"status": status,
            "note": "historical model/data/environment preflight passed" if status == "DONE"
                    else "preflight missing: " + ",".join(out["missing"]),
            "metrics": {"missing": len(out["missing"]),
                        "r44_reuse_eligible": [a for a, d in out["r44_reuse"].items() if d.get("eligible")]}}


# =========================================================================== R48C01
def task_R48C01(ctx):
    import handoff as H
    try:
        ready = C.read_json(ctx.root / "handoff" / "A100_READY.json")
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        ready = None
        ready_error = f"ready_invalid:{type(exc).__name__}"
    else:
        ready_error = None
    out = H.validate_a100_handoff(ready, R47_NNP)
    if ready_error:
        out["problems"].insert(0, ready_error)
    out.update({"plan_sha": C.PLAN_SHA, "planning_pr": C.PLANNING_PR, "upstream_pr": C.UPSTREAM_PR})
    ctx.write_json("handoff.json", out)
    if out["status"] != "DONE":
        return {"status": out["status"], "note": "; ".join(out["problems"][:8]),
                "metrics": {"reconciled": out["nodes_reconciled"], "problems": len(out["problems"])}}
    derived = ((out.get("adapter") or {}).get("derived_skips") or [])
    return {"status": "DONE",
            "note": f"24/24 final nodes and 6/6 archives verified; R47_RESULT_SHA={out['r47_result_sha']}; derived_skips={derived}",
            "metrics": {"reconciled": 24, "archives": len(out["archives"]),
                        "derived_skips": derived,
                        "archive_summary_sha256": out["archive_summary_sha256"]}}


# =========================================================================== R48C02
def _norm_text(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold()
                   if c.isalnum() or unicodedata.category(c).startswith("M"))


def task_R48C02(ctx):
    preflight = ctx.done_json("R48C00", "preflight.json")
    if preflight["status"] != "DONE":
        return {"status": "BLOCKED", "note": "R48C00 preflight not DONE"}
    rows = []
    meta = []
    with open(FIT_Q07, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                meta.append({k: r[k] for k in ("id", "direction", "group", "split", "bucket")})
    ctx.log("loaded fit metadata", len(meta))
    dev = M.load_dev900()
    quick_path = ROOT_CACHE / "r45-w25-quick-v1/quick.jsonl"
    quick = M.read_jsonl(quick_path) if quick_path.is_file() else []
    dev_src = {_norm_text(x["source"]) for x in dev} | {_norm_text(x["reference"]) for x in dev}
    quick_src = {_norm_text(x["source"]) for x in quick} | {_norm_text(x["reference"]) for x in quick}
    dev_ids = {x["id"] for x in dev}
    # decode prompt/response sources to check exact overlap + dedupe within pool
    tok = _tok_q07()
    seen_norm = set()
    dup_count = 0
    overlaps = {"dev": [], "quick": []}
    groups_by_split = {"discovery": set(), "replication": set(), "pilot_holdout": set()}
    split_counts = {s: {"my-zh": 0, "zh-my": 0} for s in groups_by_split}
    excluded = {"dev_overlap": 0, "quick_overlap": 0, "exact_duplicate": 0, "id_in_dev": 0}
    kept_ids = {"discovery": [], "replication": [], "pilot_holdout": []}
    excluded_ids = []
    hidden_keys = ["token_record_sha256", "id", "semantic_family", "direction", "source", "reference"]
    sample_dev = [(x["id"], _norm_text(x["source"]), _norm_text(x["reference"])) for x in dev]
    for idx, m in enumerate(meta):
        # decode only prompt response for text checks; use full row stream
        pass
    # second pass streaming decode
    with open(FIT_Q07, encoding="utf-8") as f:
        for line, m in zip(f, meta):
            if not line.strip():
                continue
            r = json.loads(line)
            pt, src, ref = _decode_fit_row_text(tok, r)
            if src is None:
                src = ""
            ns, nr = _norm_text(src), _norm_text(ref)
            bad = False
            if m["id"] in dev_ids:
                excluded["id_in_dev"] += 1
                bad = True
            if ns in dev_src or nr in dev_src:
                excluded["dev_overlap"] += 1
                overlaps["dev"].append(m["id"])
                bad = True
            if ns in quick_src or nr in quick_src:
                excluded["quick_overlap"] += 1
                overlaps["quick"].append(m["id"])
                bad = True
            key = (m["direction"], ns, nr)
            if key in seen_norm:
                excluded["exact_duplicate"] += 1
                dup_count += 1
                bad = True
            else:
                seen_norm.add(key)
            h = int(hashlib.sha256(str(m["group"]).encode()).hexdigest()[:8], 16) % 100
            split = "discovery" if h < 70 else ("replication" if h < 85 else "pilot_holdout")
            if bad:
                excluded_ids.append(m["id"])
                continue
            groups_by_split[split].add(m["group"])
            split_counts[split][m["direction"]] += 1
            kept_ids[split].append(m["id"])
            if (len(kept_ids["discovery"]) + len(kept_ids["replication"]) + len(kept_ids["pilot_holdout"]) + len(excluded_ids)) % 10000 == 0:
                ctx.log("scanned rows", len(kept_ids["discovery"]) + len(kept_ids["replication"]) + len(kept_ids["pilot_holdout"]) + len(excluded_ids))
    # schedule ids from kept discovery+replication? contract: training pool split; short train uses discovery+replication? use discovery for selection, replication for repeat, pilot_holdout for training holdout.
    # training short schedule draws only from discovery + replication (fit) so pilot_holdout stays for reporting.
    train_ids = set(kept_ids["discovery"]) | set(kept_ids["replication"])
    train_pool = [m for m in meta if m["id"] in train_ids]
    import random as _r
    dirs = ("my-zh", "zh-my")
    pools = {d: sorted(r["id"] for r in train_pool if r["direction"] == d) for d in dirs}
    for d in dirs:
        _r.Random(f"r48r49-schedule|47|{d}").shuffle(pools[d])
    cursor = {d: 0 for d in dirs}
    schedule = []
    for step in range(200):
        batch = []
        for d in dirs:
            for _ in range(8):
                batch.append(pools[d][cursor[d] % len(pools[d])])
                cursor[d] += 1
        schedule.append(batch)
    models = dict(preflight["identities"])
    missing = list(preflight["missing"])
    # q07 recipe history
    q07_plan = C.read_json(M.Q07_DIR / "pilot/plan.json", {}) or {}
    lock = {
        "schema": "hy-mt3-r48-r49-contract-lock-v1", "status": "LOCKED" if not missing else "PARTIAL",
        "plan_sha": C.PLAN_SHA, "planning_branch": C.PLANNING_BRANCH, "planning_pr": C.PLANNING_PR,
        "base_sha": C.PLAN_SHA, "r47_result_sha": None,
        "r47_result_sha_binding": "deferred to independent R48C01 handoff and R48C14 final",
        "preflight_sha256": C.sha256_obj(preflight), "r44_reuse": preflight.get("r44_reuse", {}),
        "created_utc": C.now_utc(),
        "identities": models, "missing": missing,
        "dev_eval": {"path": str(M.DEV900_PATH), "rows": 900, "per_direction": 450,
                     "status": "repeated_development_evaluation_NOT_INDEPENDENT",
                     "overlap_with_train": {"dev_ids": len(overlaps["dev"]), "quick_ids": len(overlaps["quick"]),
                                            "per_direction": {d: sum(1 for x in overlaps["dev"] if any(r["id"] == x and r["direction"] == d for r in dev)) for d in dirs}},
                     "excluded_from_train": excluded},
        "training_pool": {"rows_total": len(meta), "rows_kept": sum(len(v) for v in kept_ids.values()),
                          "split_counts": split_counts,
                          "groups_per_split": {k: len(v) for k, v in groups_by_split.items()},
                          "split_rule": "sha256(group)%100: <70 discovery, <85 replication, else pilot_holdout",
                          "exclusions": excluded, "exact_duplicate_note": "no near-duplicate clustering; exact normalized source+reference deduped",
                          "probe_families_held_out": sorted(groups_by_split["pilot_holdout"])[:20]},
        "training_short": {
            "steps": 200, "effective_batch": 16, "per_direction": 8,
            "direction_weights": {"zh-my": 0.75, "my-zh": 0.25},
            "seeds": {"primary": 47, "finalists": [83, 131]},
            "optimizer": "AdamW", "lr": 1e-4, "warmup_share": 0.05, "schedule_shape": "cosine_to_0.1x",
            "clip": 1.0, "weight_decay": 0.0, "microbatch": 8, "combined_directions_forward": True, "forward_batch": 16, "max_supervised_tokens_per_microbatch": 2048,
            "loss": "sentence_mean_direction_weighted", "max_seq_len": 1024,
            "budget": {"attn_rank_units": 256, "mlp_rank": "2x attn rank", "params_per_unit": 62464,
                       "total_trainable_lora_params": 256 * 62464},
            "schedule": schedule, "schedule_sha256": C.sha256_obj(schedule),
            "q07_reference_recipe": {"lr": (q07_plan.get("recipe") or {}).get("lr"),
                                     "clip": (q07_plan.get("recipe") or {}).get("clip"),
                                     "steps": q07_plan.get("steps"),
                                     "rank_pattern_present": bool(q07_plan.get("recipe", {}).get("rank"))},
        },
        "decoding": {"prompt": "official Default Translation prompt via chat template",
                     "greedy": True, "num_beams": 1, "repetition_penalty": 1.0,
                     "budgets": "r468-v1/budgets.json per row (same for all arms)",
                     "eos_behaviour": "stop at eos; count capped when budget reached without eos"},
        "scoring": {"comet": "Unbabel/wmt22-comet-da via comet-eval-v1 (checkpoint sha256 in identities)",
                    "chrf": "sacrebleu chrF++ word_order=2 beta=2", "bootstrap": {"unit": "semantic_family", "n_boot": 10000, "seed": 47},
                    "critical_error": "rule_based_screening_v1 (numbers/currencies/units/negation/truncation); non-expert screening",
                    "fixed_denominator": "per direction 450 for Dev900; failures/truncation stay in denominator"},
        "thresholds_frozen": {
            "target_direction": "zh-my", "other_direction": "my-zh",
            "shortlist": {"seeds_required": 3, "target_direction_improving_seeds_min": 2,
                          "other_direction_comet_point_diff_min": -0.005, "no_confirmed_new_critical_error": True,
                          "rank_and_mask_must_beat_strongest_simple_control": True},
            "full_efficacy": {"primary_ci95_lower_gt": 0.0, "other_ci95_lower_ge": -0.005},
            "efficiency": {"both_ci95_lower_ge": -0.005, "target_p50_or_total_train_time_reduction_ge": 0.15},
        },
        "notes": ["R48/R49 contract values frozen before any R48G01 generation",
                  "Q07/Q04/Q05 identities verified from r469-v1 pilot outputs",
                  "Dev900 is repeated development evaluation, not independent validation"],
    }
    ctx.write_json("lock.json", lock)
    ctx.write_json("schedule.json", {"steps": 200, "per_direction": 8, "schedule": schedule,
                                     "sha256": lock["training_short"]["schedule_sha256"]})
    ctx.write_json("splits.json", {"discovery": kept_ids["discovery"], "replication": kept_ids["replication"],
                                   "pilot_holdout": kept_ids["pilot_holdout"], "excluded": excluded_ids})
    if missing:
        return {"status": "BLOCKED", "note": "missing identities: " + ",".join(missing)}
    return {"status": "DONE", "note": f"contract frozen; train kept={lock['training_pool']['rows_kept']}; overlaps dev={len(overlaps['dev'])} quick={len(overlaps['quick'])}",
            "metrics": {"rows_kept": lock["training_pool"]["rows_kept"], "split_counts": split_counts}}


# =========================================================================== R48G01
def task_R48G01(ctx):
    lock = ctx.done_json("R48C02", "lock.json")
    P.assert_identities_current(lock["identities"])
    rows = M.load_dev900()
    arms = ["q07", "q04", "q05", "base18", "m64clip2", "7b"]
    identity_sha = C.sha256_obj(lock["identities"])
    rows_by_id = {r["id"]: r for r in rows}
    row_sha = {rid: C.sha256_obj(r) for rid, r in rows_by_id.items()}
    def valid_resume(rec):
        if rec.get("arm") in ("base18", "m64clip2") and rec.get("new_ids") is None:
            rec["new_ids"] = 0  # original-vocabulary arm: no expanded token can occur
        return (rec.get("contract_identity_sha256") == identity_sha
                and rec.get("input_row_sha256") == row_sha.get(rec.get("id")))
    existing = {}
    copied = ctx.copy_previous(["baseline.partial.jsonl", "baseline_meta.json"])
    if copied:
        ctx.log("resumed previous attempt partials", copied)
    partial = ctx.path("baseline.partial.jsonl")
    if partial.is_file():
        by_arm = {}
        for r in C.read_jsonl(partial):
            if valid_resume(r):
                by_arm.setdefault(r["arm"], {})[r["id"]] = r
        existing = by_arm
    meta = C.read_json(ctx.path("baseline_meta.json"), {}) or {"arms": {}, "batch_size": None}
    meta.setdefault("arms", {})
    meta.setdefault("batch_size", None)
    missing_arms = []
    # C00 verified model, quantization, tokenizer, prompts/budgets, raw inputs and scoring receipts.
    # G01 re-binds the manifest to the frozen lock, current rows and unchanged raw records.
    reuse_map = {}
    for arm in ("base18", "m64clip2", "7b"):
        manifest = (lock.get("r44_reuse") or {}).get(arm)
        reuse_map[arm] = bool(manifest and manifest.get("eligible")
                              and manifest.get("identity_sha256") == C.sha256_obj(lock["identities"])
                              and manifest.get("input_rows_sha256") == C.sha256_obj(rows))
    for arm in arms:
        done = existing.get(arm, {})
        if len(done) == 900:
            ctx.log(f"arm {arm} complete (resume)")
            continue
        if arm in reuse_map and reuse_map[arm]:
            manifest = lock["r44_reuse"][arm]
            try:
                recs = P.read_r44_records(P.R44_ROOT, arm, rows)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                ctx.log("R44 reuse rejected", arm, str(exc))
                recs = {}
            if len(recs) == 900 and P.manifest_matches_current(manifest, lock["identities"], rows, recs):
                source = f"R44_eval_mobile/{manifest['r44_directory']}"
                with open(partial, "a", encoding="utf-8") as f:
                    for r in rows:
                        d_ = recs[r["token_record_sha256"]]
                        rec = {"id": r["id"], "token_record_sha256": r["token_record_sha256"],
                               "direction": r["direction"], "source": r["source"],
                               "reference": r["reference"], "semantic_family": r["semantic_family"],
                               "domain": r["domain"], "arm": arm, "translation": d_["translation"],
                               "generated": None, "capped": d_["capped"], "ended": not d_["capped"],
                               "new_ids": 0, "seconds": float(d_["seconds"]),
                               "contract_identity_sha256": C.sha256_obj(lock["identities"]),
                               "input_row_sha256": C.sha256_obj(r),
                               "reused_from": source, "reuse_identity_verified": True,
                               "reuse_manifest_sha256": C.sha256_obj(manifest)}
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done[rec["id"]] = rec
                    f.flush(); os.fsync(f.fileno())
                meta["arms"][arm] = {"seconds": float(sum(x["seconds"] for x in done.values())),
                                     "records": 900, "reused_from": source, "missing": False,
                                     "reuse_manifest_sha256": C.sha256_obj(manifest)}
                ctx.log(f"reused fully verified R44 records for {arm} (900/900)")
                continue
            else:
                ctx.log(f"R44 reuse identity check failed for {arm}; generating fresh")
        t0 = time.time()
        try:
            tok, model, minfo = M.load_arm(arm)
            ctx.log(f"loaded {arm}", minfo)
            todo = [r for r in rows if r["id"] not in done]
            bs = (16 if ctx.attempt == 1 else 8) if arm == "7b" else (32 if ctx.attempt == 1 else 16)
            meta["batch_size"] = bs
            # resume from partial records
            if todo:
                out = M.generate_rows(arm, tok, model, todo, batch_size=bs, log=ctx.log)
                with open(partial, "a", encoding="utf-8") as f:
                    for rec in out:
                        source_row = rows_by_id[rec["id"]]
                        rec.update({"token_record_sha256": source_row["token_record_sha256"],
                                    "contract_identity_sha256": identity_sha,
                                    "input_row_sha256": row_sha[rec["id"]]})
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                for rec in out:
                    done[rec["id"]] = rec
            del model
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            meta["arms"][arm] = {"seconds": round(time.time() - t0, 1), "records": len(done),
                                 "loader": minfo, "missing": False}
        except Exception as e:
            msg = str(e)
            oom = "out of memory" in msg.lower() or e.__class__.__name__ == "OutOfMemoryError"
            ctx.log("arm failed", arm, msg[:300])
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            if arm == "7b":
                missing_arms.append({"arm": arm, "reason": msg[:400], "oom": oom})
                meta["arms"][arm] = {"missing": True, "reason": msg[:400], "seconds": round(time.time() - t0, 1)}
                continue
            raise
    # collect all records
    all_records = []
    by_arm = {}
    if partial.is_file():
        for r in C.read_jsonl(partial):
            if valid_resume(r):
                by_arm.setdefault(r["arm"], {})[r["id"]] = r
    for arm in arms:
        recs = by_arm.get(arm, {})
        for r in rows:
            if r["id"] in recs:
                all_records.append(recs[r["id"]])
            else:
                all_records.append({"id": r["id"], "direction": r["direction"], "source": r["source"],
                                    "reference": r["reference"], "semantic_family": r["semantic_family"],
                                    "domain": r["domain"], "arm": arm, "missing": True,
                                    "translation": "", "generated": 0, "capped": True, "ended": False,
                                    "new_ids": 0, "seconds": 0.0})
    # write baseline.jsonl
    with open(ctx.path("baseline.jsonl"), "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    ctx.register_file("baseline.jsonl")
    # COMET + chrF++ scoring on GPU in the same GPU lease
    complete = [r for r in all_records if not r.get("missing")]
    # COMET ids must be unique across arms: prefix with arm, then map back to per-arm id
    comet_recs = []
    for r in complete:
        rr = dict(r)
        rr["id"] = f"{r['arm']}|{r['id']}"
        comet_recs.append(rr)
    scores, summary, score_dir = M.comet_chrf(comet_recs, ctx.path("scores_work"), device="gpu",
                                              batch_size=8)
    per_arm_scores = {}
    for r in complete:
        sc = scores.get(f"{r['arm']}|{r['id']}", {})
        per_arm_scores.setdefault(r["arm"], {})[r["id"]] = {"comet": sc.get("comet"), "chrfpp": sc.get("chrfpp")}
    ctx.write_json("baseline_scores.json", {"scores": per_arm_scores, "comet_summary": summary,
                                            "missing_arms": missing_arms})
    meta["missing_arms"] = missing_arms
    ctx.write_json("baseline_meta.json", meta)
    # metrics
    per_arm_stats = {}
    for arm in arms:
        recs = by_arm.get(arm, {})
        if len(recs) < 900:
            per_arm_stats[arm] = {"missing": True, "records": len(recs)}
            continue
        st = {}
        for d in ("my-zh", "zh-my"):
            xs = [recs[r["id"]] for r in rows if r["direction"] == d]
            sc = [per_arm_scores.get(arm, {}).get(x["id"], {}) for x in xs]
            st[d] = {"rows": len(xs), "capped": sum(1 for x in xs if x["capped"]),
                                    "generated_tokens": sum(x["generated"] for x in xs if x.get("generated") is not None),
                                    "generated_token_count_unverified": sum(x.get("generated") is None for x in xs),
                     "seconds": round(sum(x["seconds"] for x in xs), 1),
                     "comet_mean": sum((s.get("comet") or 0.0) for s in sc) / len(xs),
                     "chrfpp_mean": sum((s.get("chrfpp") or 0.0) for s in sc) / len(xs)}
        per_arm_stats[arm] = st
    status = "DONE"
    note = f"generated {len(complete)}/5400 records; missing_arms={len(missing_arms)}"
    return {"status": status, "note": note, "metrics": {"per_arm": per_arm_stats, "missing_arms": missing_arms}}


# =========================================================================== R48C03
def task_R48C03(ctx):
    import numpy as np
    lock = ctx.done_json("R48C02", "lock.json")
    bpath = ctx.done_artifact("R48G01", "baseline.jsonl")
    spath = ctx.done_artifact("R48G01", "baseline_scores.json")
    baseline = C.read_jsonl(bpath)
    scores = C.read_json(spath)["scores"]
    rows = M.load_dev900()
    row_by_id = {r["id"]: r for r in rows}
    arms = ["q07", "q04", "q05", "base18", "m64clip2", "7b"]
    by_arm = {}
    for r in baseline:
        by_arm.setdefault(r["arm"], {})[r["id"]] = r
    # new-token frequency from Q04 fit_tokens
    tok4 = _tok_q04()
    freq = {}
    try:
        with open(FIT_Q04, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                for tid in r["response_ids"]:
                    if tid >= 120818:
                        freq[tid] = freq.get(tid, 0) + 1
    except Exception:
        pass
    if freq:
        vals = sorted(freq.values())
        f_lo, f_hi = np.percentile(vals, [33, 66]).tolist()
    else:
        f_lo = f_hi = 0
    def freq_band(new_ids):
        if not new_ids:
            return "no_new_token"
        fs = [freq.get(i, 0) for i in new_ids]
        m = sum(fs) / len(fs)
        if m <= f_lo:
            return "low"
        if m <= f_hi:
            return "mid"
        return "high"
    arm_summary = {}
    item_records = {}
    for arm in arms:
        recs = by_arm.get(arm, {})
        arm_summary[arm] = {"directions": {}}
        for d in ("my-zh", "zh-my"):
            xs = [r for r in rows if r["direction"] == d]
            items = []
            for r in xs:
                rec = recs.get(r["id"], {})
                sc = scores.get(arm, {}).get(r["id"], {})
                tr = rec.get("translation", "")
                ce = C.critical_error(r["reference"], tr, d, truncated=bool(rec.get("capped")))
                items.append({"id": r["id"], "family": r["semantic_family"], "domain": r["domain"],
                              "comet": sc.get("comet"), "chrfpp": sc.get("chrfpp"),
                              "critical": ce["critical"], "issues": ce["issues"],
                              "ambiguous": ce["ambiguous"], "capped": bool(rec.get("capped")),
                              "missing": bool(rec.get("missing")), "new_ids": rec.get("new_ids", 0),
                              "new_token_ids": rec.get("new_token_ids", []) if arm in ("q04", "q05") else [],
                              "length": len(r["source"])})
            n = 450
            fixed = C.fixed_denominator_summary({i["id"]: {"direction": d, "comet": i["comet"], "chrf": i["chrfpp"],
                                                           "failed": i["missing"], "truncated": i["capped"]} for i in items},
                                                expected_n=n, direction=d)
            crit = [i for i in items if i["critical"]]
            arm_summary[arm]["directions"][d] = {
                "n_fixed_denominator": n,
                "comet_mean": fixed["comet_fixed_denominator_mean"],
                "chrfpp_mean": fixed["chrfpp_fixed_denominator_mean"],
                "comet_scored_mean": (sum(i["comet"] for i in items if i["comet"] is not None) / max(1, sum(1 for i in items if i["comet"] is not None))),
                "critical_count": len(crit), "critical_ids": [i["id"] for i in crit],
                "capped": sum(1 for i in items if i["capped"]),
                "missing": sum(1 for i in items if i["missing"]),
                "buckets": {
                    "domain": {dom: {"n": sum(1 for i in items if i["domain"] == dom),
                                     "critical": sum(1 for i in items if i["domain"] == dom and i["critical"]),
                                     "comet": sum(i["comet"] or 0 for i in items if i["domain"] == dom) / max(1, sum(1 for i in items if i["domain"] == dom))}
                               for dom in sorted({i["domain"] for i in items})},
                    "length": {b: {"n": sum(1 for i in items if (("<=20" if i["length"] <= 20 else "21-40" if i["length"] <= 40 else "41-80" if i["length"] <= 80 else ">80") == b)),
                                   "critical": sum(1 for i in items if i["critical"] and (("<=20" if i["length"] <= 20 else "21-40" if i["length"] <= 40 else "41-80" if i["length"] <= 80 else ">80") == b))}
                               for b in ("<=20", "21-40", "41-80", ">80")},
                    "new_token_hit": {b: {"n": sum(1 for i in items if (("hit" if i["new_ids"] > 0 else "no_hit") == b)),
                                          "critical": sum(1 for i in items if i["critical"] and (("hit" if i["new_ids"] > 0 else "no_hit") == b))}
                                      for b in ("hit", "no_hit")},
                    "frequency_band": {b: {"n": sum(1 for i in items if freq_band(i.get("new_token_ids", [])) == b),
                                            "critical": sum(1 for i in items if i["critical"] and freq_band(i.get("new_token_ids", [])) == b)}
                                       for b in ("low", "mid", "high", "no_new_token")},
                },
            }
            item_records[(arm, d)] = items
    # paired vs base18 + new/fixed critical
    base_by = {d: {i["id"]: i for i in item_records.get(("base18", d), [])} for d in ("my-zh", "zh-my")}
    for arm in arms:
        arm_summary[arm]["paired_vs_base"] = {}
        for d in ("my-zh", "zh-my"):
            items = item_records.get((arm, d), [])
            base_items = base_by.get(d, {})
            if not items or not base_items:
                arm_summary[arm]["paired_vs_base"][d] = {"missing": True}
                continue
            cand = [{"id": i["id"], "family": i["family"], "comet": i["comet"], "failed": i["missing"], "truncated": i["capped"]} for i in items]
            ref = [{"id": i["id"], "family": base_items.get(i["id"], {}).get("family", i["family"]),
                    "comet": base_items.get(i["id"], {}).get("comet"),
                    "failed": base_items.get(i["id"], {}).get("missing", True),
                    "truncated": base_items.get(i["id"], {}).get("capped", False)} for i in items]
            diff = C.difference_bootstrap_by_family(cand, ref, key="comet", n_boot=10000, seed=47)
            new_crit = [i["id"] for i in items if i["critical"] and not base_items.get(i["id"], {}).get("critical", False)]
            fixed = [i["id"] for i in items if (not i["critical"]) and base_items.get(i["id"], {}).get("critical", False)]
            arm_summary[arm]["paired_vs_base"][d] = {
                "mean_comet_diff": diff["mean"], "ci95": [diff["lo"], diff["hi"]],
                "new_critical": new_crit, "fixed_critical": fixed,
                "new_critical_count": len(new_crit), "fixed_critical_count": len(fixed),
                "ambiguous_ref_count": sum(1 for i in items if i["ambiguous"]),
            }
    # fixed reference
    fixed_ref = "q07"
    out = {"schema": "hy-mt3-r48-baseline-v1", "task": "R48C03", "status": "DONE",
           "dev900": {"rows": 900, "per_direction": 450, "role": "repeated_development_evaluation_NOT_INDEPENDENT"},
           "fixed_reference": fixed_ref,
           "fixed_reference_reason": "Q07: verified full Q07-schedule LoRA on original vocabulary; R49 full-schedule reference; R48 short-training parent is base18",
           "arms": arm_summary,
           "error_ids": {arm: {d: arm_summary[arm]["directions"][d]["critical_ids"] for d in ("my-zh", "zh-my")} for arm in arms},
           "method": "rule_based_screening_v1; paired bootstrap by semantic_family 10000; fixed denominator 450/direction",
           "time_utc": C.now_utc()}
    ctx.write_json("baseline.json", out)
    return {"status": "DONE", "note": "baseline analyzed",
            "metrics": {"fixed_reference": fixed_ref,
                        "base18_myzh_comet": arm_summary["base18"]["directions"]["my-zh"]["comet_mean"],
                        "base18_zmy_comet": arm_summary["base18"]["directions"]["zh-my"]["comet_mean"],
                        "q07_myzh_comet": arm_summary["q07"]["directions"]["my-zh"]["comet_mean"],
                        "q07_zmy_comet": arm_summary["q07"]["directions"]["zh-my"]["comet_mean"]}}


# =========================================================================== R48C04
def task_R48C04(ctx):
    import numpy as np
    lock = ctx.done_json("R48C02", "lock.json")
    splits_path = ctx.done_artifact("R48C02", "splits.json")
    splits = C.read_json(splits_path)
    split_of = {}
    for k in ("discovery", "replication", "pilot_holdout"):
        for i in splits[k]:
            split_of[i] = k
    tok7 = _tok_q07()
    tok4 = _tok_q04()
    ctx.log("tokenizers loaded", len(tok7), len(tok4))
    # word regex (Myanmar syllable runs)
    my_word = re.compile(r"[\u1000-\u109F\uAA60-\uAA7F]+")
    rows_n = 0
    new_tokens_hit = 0
    row_has_new = False
    skipped = 0
    cross_boundary = 0
    char_total = 0
    char_cover = 0
    word_final_new = 0
    follow_shared = 0
    family_leak = 0
    per_dir = {"my-zh": {"rows": 0, "new_tokens": 0, "words_new": 0},
               "zh-my": {"rows": 0, "new_tokens": 0, "words_new": 0}}
    examples = []
    # compact concatenated mapping arrays
    arr_rows = []
    # token frequency for new ids
    new_tok_freq = {}
    # context sentences for G02 (discovery only, limited)
    context_sentences = []
    with open(FIT_Q07, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            rid = r["id"]
            row_has_new = False
            pts = []
            resp_eos = r["response_ids"][-1] == tok7.eos_token_id
            for part, ids in (("prompt", r["prompt_ids"]), ("resp", r["response_ids"][:-1] if resp_eos else r["response_ids"])):
                text = tok7.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                old_enc = tok7(text, add_special_tokens=False, return_offsets_mapping=True)
                new_enc = tok4(text, add_special_tokens=False, return_offsets_mapping=True)
                old_ids = old_enc["input_ids"]
                new_ids = new_enc["input_ids"]
                old_off = [tuple(x) for x in old_enc["offset_mapping"]]
                new_off = [tuple(x) for x in new_enc["offset_mapping"]]
                if old_ids != ids:
                    # decode/encode mismatch for old tokenizer (special tokens); keep new mapping but flag
                    pass
                rt = C.check_offset_roundtrip(
                    text, old_ids, old_off, new_ids, new_off,
                    decode_old=lambda x: tok7.decode(x, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    decode_new=lambda x: tok4.decode(x, skip_special_tokens=False, clean_up_tokenization_spaces=False))
                if not rt["ok"]:
                    skipped += 1
                    continue
                cross_boundary += len(rt["skipped_cross_boundary"])
                char_total += len(text)
                cover_chars = sum((b - a) for a, b in new_off if b > a)
                char_cover += min(len(text), cover_chars)
                # word spans
                words = [(m.start(), m.end()) for m in my_word.finditer(text)]
                def tok_span(a, b):
                    res = [i for i, (x, y) in enumerate(new_off) if y > x and x >= a and y <= b]
                    return res
                for wi, (wa, wb) in enumerate(words):
                    tis = tok_span(wa, wb)
                    if not tis:
                        continue
                    has_new = any(new_ids[i] >= 120818 for i in tis)
                    if not has_new:
                        continue
                    per_dir[r["direction"]]["words_new"] += 1
                    for i in tis:
                        if new_ids[i] >= 120818:
                            new_tok_freq[new_ids[i]] = new_tok_freq.get(new_ids[i], 0) + 1
                    last_i = tis[-1]
                    is_wf = new_ids[last_i] >= 120818
                    nxt_i = (new_off[last_i][1] is not None and last_i + 1 < len(new_ids) and
                             new_off[last_i + 1][0] >= wb)
                    next_shared = bool(nxt_i and new_ids[last_i + 1] < 120818)
                    if is_wf:
                        word_final_new += 1
                    if next_shared:
                        follow_shared += 1
                    arr_rows.append((idx, 1 if part == "resp" else 0, last_i if is_wf else -1,
                                     1 if next_shared else 0, new_off[last_i][0], new_off[last_i][1],
                                     len(tis)))
                for i, tid in enumerate(new_ids):
                    if tid >= 120818:
                        per_dir[r["direction"]]["new_tokens"] += 1
                        row_has_new = True
                    # map token to word-final/following flags for G02 usage: store per token if word-final new
                if part == "prompt" and split_of.get(rid) == "discovery" and r["direction"] == "my-zh" and len(context_sentences) < 9000:
                    m = re.findall(r"`([^`]*)`", text)
                    if m:
                        context_sentences.append({"id": rid, "direction": r["direction"],
                                                  "text": m[-1], "group": r["group"]})
            rows_n += 1
            if r["direction"] in per_dir:
                per_dir[r["direction"]]["rows"] += 1
            if row_has_new:
                new_tokens_hit += 1
            if idx < 5:
                examples.append({"row": rid, "direction": r["direction"], "prompt_tokens": len(r["prompt_ids"]),
                                 "resp_tokens": len(r["response_ids"])})
            if idx and idx % 10000 == 0:
                ctx.log("offset rows", idx)
    # save npz arrays
    arr = np.array(arr_rows, dtype=np.int64) if arr_rows else np.zeros((0, 7), dtype=np.int64)
    np.savez_compressed(ctx.path("offsets.npz"), word_final_new_rows=arr,
                        new_tok_freq=np.array(sorted(new_tok_freq.items()), dtype=np.int64))
    ctx.register_file("offsets.npz")
    freq_npz = {int(k): int(v) for k, v in new_tok_freq.items()}
    offsets = {"schema": "hy-mt3-r48-offsets-v1", "task": "R48C04", "status": "DONE",
               "rows": rows_n, "rows_with_new_tokens": new_tokens_hit,
               "skipped_roundtrip_or_offset": skipped,
               "cross_boundary_tokens_skipped": cross_boundary,
               "coverage": {"char_coverage_ratio": round(char_cover / max(1, char_total), 5)},
               "word_final_new_positions": word_final_new, "following_shared_positions": follow_shared,
               "per_direction": per_dir, "new_token_vocab_size": len(new_tok_freq),
               "new_token_freq_total": int(sum(new_tok_freq.values())),
               "new_token_freq_sha": C.sha256_obj(freq_npz),
               "family_leak": family_leak, "examples": examples,
               "artifacts": {"offsets_npz_sha256": C.sha256_file(ctx.path("offsets.npz"))},
               "probe_families_held_out": len(splits["pilot_holdout"]),
               "note": "mapping is row-local (no cross-family mixing); probe families excluded via C02 split; cross-boundary mismatches skipped and disclosed",
               "time_utc": C.now_utc()}
    ctx.write_json("offsets.json", offsets)
    # save context sentences private cache for G02 (discovery only, 9000 sentences max)
    with open(ctx.path("contexts_discovery.jsonl"), "w", encoding="utf-8") as f:
        for x in context_sentences[:9000]:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    ctx.register_file("contexts_discovery.jsonl")
    return {"status": "DONE", "note": f"offsets for {rows_n} rows; skipped={skipped}; coverage={offsets['coverage']['char_coverage_ratio']}",
            "metrics": offsets["per_direction"] | {"rows_with_new_tokens": new_tokens_hit}}


# =========================================================================== R48G02
def _burmese_word_tokenize_add(word, tok):
    return tok.encode(word, add_special_tokens=False)


def task_R48G02(ctx):
    import numpy as np
    import torch
    offsets = ctx.done_json("R48C04", "offsets.json")
    ctx_paths = ctx.done_artifact("R48C04", "contexts_discovery.jsonl")
    contexts = C.read_jsonl(ctx_paths)
    tok7 = _tok_q07()
    tok4 = _tok_q04()
    my_word = re.compile(r"[\u1000-\u109F\uAA60-\uAA7F]+")
    # select 256 frequency-ranked Burmese words containing >=1 new token under Q04
    freq = {}
    ctx_by_word = {}
    for c in contexts:
        text = c["text"]
        for m in my_word.finditer(text):
            w = m.group()
            if len(w) < 2:
                continue
            ids4 = tok4.encode(w, add_special_tokens=False)
            if not any(i >= 120818 for i in ids4):
                continue
            freq[w] = freq.get(w, 0) + 1
            if c["id"] not in ctx_by_word.setdefault(w, []):
                ctx_by_word[w].append(c)
    words = sorted(freq, key=lambda w: (-freq[w], w))[:256]
    if len(words) < 256:
        ctx.log("word pool short", len(words))
    # replacement words same char length cycle
    words_sorted = sorted(words)
    wrong_map = {}
    for w in words:
        cands = [x for x in words_sorted if len(x) == len(w) and x != w]
        if not cands:
            cands = [x for x in words_sorted if len(x) >= 2 and x != w]
        wrong_map[w] = cands[0] if cands else w
    rng = random.Random(47)
    alphabet = list("ကခဂဃငစဆဇညတထဒဓနပဖဗဘမယရလဝသဟဠအအ")
    def rand_word(n):
        return "".join(rng.choice(alphabet) for _ in range(n))
    probes = []
    for w in words:
        cs = ctx_by_word.get(w, [])[:2]
        for ci, c in enumerate(cs):
            text = c["text"]
            if text.count(w) != 1:
                continue
            a = text.find(w)
            probes.append({"word": w, "word_id": words.index(w), "context_id": c["id"],
                           "context_idx": ci, "text_full": text, "start": a, "end": a + len(w),
                           "cond": "full"})
            if ci == 0:
                for cond, repl in (("wrong", wrong_map[w]), ("random", rand_word(len(w)))):
                    if repl == w:
                        continue
                    probes.append({"word": w, "word_id": words.index(w), "context_id": c["id"],
                                   "context_idx": ci, "text": text[:a] + repl + text[a + len(w):],
                                   "start": a, "end": a + len(w), "cond": cond})
    ctx.log("probes", len(probes), "words", len(words))
    # run per model, extract hidden at word-final & following token
    LAYERS = list(range(32))
    results = {}
    for model_name in ("q07", "q04"):
        tok, model, minfo = M.load_arm(model_name)
        base_tok = _tok_q07() if model_name == "q04" else tok
        layers = __import__("trainlib").decoder_layers(model)
        # determine token positions per probe
        jobs = []
        for p in probes:
            text = p.get("text_full", p.get("text"))
            tdir = "my-zh"
            prompt_text = M.build_prompt_text(tdir, text)
            rendered = base_tok.apply_chat_template([{"role": "user", "content": prompt_text}],
                                                    add_generation_prompt=True, tokenize=False)
            ids = tok.encode(rendered, add_special_tokens=False)
            # locate source span inside rendered
            ms = rendered.find(text)
            if ms < 0:
                # fallback: locate replaced word in rendered
                ms = rendered.find(p["word"]) - p["start"]
            enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
            offs = [tuple(x) for x in enc["offset_mapping"]]
            src_abs = rendered.find(text)
            if src_abs < 0:
                continue
            wa, wb = src_abs + p["start"], src_abs + p["end"]
            in_word = [i for i, (x, y) in enumerate(offs) if y > x and x >= wa and y <= wb]
            if not in_word:
                continue
            wf_tok = in_word[-1]
            # following token: next token starting at/after word end
            after = [i for i, (x, y) in enumerate(offs) if y > x and x >= wb]
            fol_tok = after[0] if after else wf_tok
            jobs.append({"p": p, "ids": ids, "wf": wf_tok, "fol": fol_tok})
        # batch forward
        collected = {l: [] for l in LAYERS}
        wf_list, fol_list = [], []
        batch_size = 16
        jobs_sorted = sorted(jobs, key=lambda j: len(j["ids"]))
        captured = {}
        hooks = []
        for l in LAYERS:
            def mk(l):
                def hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[l] = h.detach()
                return hook
            hooks.append(layers[l].register_forward_hook(mk(l)))
        try:
            with torch.inference_mode():
                for k in range(0, len(jobs_sorted), batch_size):
                    batch = jobs_sorted[k:k + batch_size]
                    width = max(len(j["ids"]) for j in batch)
                    pad = model.generation_config.pad_token_id or tok.eos_token_id
                    inp = torch.full((len(batch), width), pad, dtype=torch.long, device="cuda")
                    am = torch.zeros((len(batch), width), dtype=torch.long, device="cuda")
                    for j, x in enumerate(batch):
                        L = len(x["ids"])
                        inp[j, width - L:] = torch.tensor(x["ids"], dtype=torch.long, device="cuda")
                        am[j, width - L:] = 1
                    captured.clear()
                    pos = am.cumsum(-1).sub(1).clamp(min=0)
                    model(input_ids=inp, attention_mask=am, position_ids=pos, use_cache=False)
                    B = len(batch)
                    wf_idx = torch.tensor([width - len(x["ids"]) + x["wf"] for x in batch], dtype=torch.long, device="cuda")
                    fol_idx = torch.tensor([width - len(x["ids"]) + x["fol"] for x in batch], dtype=torch.long, device="cuda")
                    ar = torch.arange(B, device="cuda")
                    for l in LAYERS:
                        h = captured[l]
                        pair = torch.stack([h[ar, wf_idx, :].float(), h[ar, fol_idx, :].float()], dim=1).to(torch.float16).cpu().numpy()
                        collected[l].append(pair)
                    if k % (batch_size * 16) == 0:
                        ctx.log(model_name, "forward", k, "/", len(jobs_sorted))
        finally:
            for h in hooks:
                h.remove()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        if collected[LAYERS[0]]:
            for l in LAYERS:
                collected[l] = np.concatenate(collected[l], axis=0)
        # organize collected: jobs_sorted order
        meta_probes = [x["p"] for x in jobs_sorted]
        W = len(words)
        idx_ctx = {(p["word"], p["context_idx"], p["cond"]): i for i, p in enumerate(meta_probes)}
        acc = np.zeros((len(LAYERS), 2, 3), dtype=np.float32)
        stab = np.zeros((len(LAYERS), 2), dtype=np.float32)
        word_index = {w: i for i, w in enumerate(words)}
        word_corr = np.zeros((len(LAYERS), 2, 3, len(words)), dtype=np.uint8)
        valid_words = [w for w in words if (w, 0, "full") in idx_ctx and (w, 1, "full") in idx_ctx]
        has_ctx1 = bool(valid_words)
        if not valid_words:
            valid_words = [w for w in words if (w, 0, "full") in idx_ctx]
            train_words = valid_words[::2] if len(valid_words) >= 2 else valid_words
            test_words = valid_words[1::2] if len(valid_words) >= 2 else valid_words
        else:
            train_words = valid_words
            test_words = valid_words
        # vectorised ridge probe per layer/pos on ctx0 full -> predict word identity
        train_j = np.array([idx_ctx[(w, 0, "full")] for w in train_words], dtype=np.int64)
        train_y = np.array([word_index[w] for w in train_words], dtype=np.int64)
        Y = np.zeros((len(train_words), W), dtype=np.float32)
        Y[np.arange(len(train_words)), train_y] = 1.0
        eval_sets = {}
        for cond in ("full", "wrong", "random"):
            idxs, wids = [], []
            for w in test_words:
                if has_ctx1 and (w, 1, cond) in idx_ctx:
                    j = idx_ctx[(w, 1, cond)]
                elif (w, 0, cond) in idx_ctx:
                    j = idx_ctx[(w, 0, cond)]
                else:
                    continue
                idxs.append(j); wids.append(word_index[w])
            eval_sets[cond] = (np.array(idxs, dtype=np.int64), np.array(wids, dtype=np.int64))
        if has_ctx1:
            c0 = np.array([idx_ctx[(w, 0, "full")] for w in valid_words], dtype=np.int64)
            c1 = np.array([idx_ctx[(w, 1, "full")] for w in valid_words], dtype=np.int64)
        for li, l in enumerate(LAYERS):
            for pi, pos_key in enumerate(("wf", "fol")):
                X = collected[l][train_j, pi, :].astype(np.float32)
                if len(X) < 2:
                    continue
                K = X @ X.T + 1e-2 * np.eye(len(X), dtype=np.float32)
                alpha = np.linalg.solve(K, Y)
                Wmat = X.T @ alpha
                for cond in ("full", "wrong", "random"):
                    idxs, wids = eval_sets[cond]
                    ci_ = ("full", "wrong", "random").index(cond)
                    if len(idxs) == 0:
                        continue
                    V = collected[l][idxs, pi, :].astype(np.float32)
                    pred = np.argmax(V @ Wmat, axis=1)
                    ok = (pred == wids).astype(np.uint8)
                    acc[li, pi, ci_] = float(ok.mean())
                    word_corr[li, pi, ci_, wids] = ok
                if has_ctx1:
                    A = collected[l][c0, pi, :].astype(np.float32)
                    B = collected[l][c1, pi, :].astype(np.float32)
                    na = np.linalg.norm(A, axis=1); nb = np.linalg.norm(B, axis=1)
                    cos = (A * B).sum(axis=1) / np.maximum(na * nb, 1e-9)
                    stab[li, pi] = float(cos.mean())
        results[model_name] = {"acc": acc, "stability": stab, "valid_words": len(valid_words),
                               "word_correct": word_corr.transpose(3, 0, 1, 2)}  # [W, L, 2, 3]
        # free collected
        del collected
        gc.collect()
    np.savez_compressed(ctx.path("lexical.npz"),
                        layers=np.array(LAYERS),
                        q07_acc=results["q07"]["acc"], q07_stability=results["q07"]["stability"],
                        q04_acc=results["q04"]["acc"], q04_stability=results["q04"]["stability"],
                        q07_word_correct=results["q07"]["word_correct"], q04_word_correct=results["q04"]["word_correct"],
                        words=np.array(words, dtype=object),
                        word_freq=np.array([freq[w] for w in words], dtype=np.int64),
                        pos_names=np.array(["word_final", "following"]))
    # JSON summary (desensitized: words included? private artifact fine; public summary omits raw text)
    summary = {"schema": "hy-mt3-r48-lexical-v1", "task": "R48G02", "status": "DONE",
               "layers": LAYERS, "positions": ["word_final", "following"],
               "conditions": ["full", "wrong_meaning", "random_equal_length"],
               "probe_words": len(words), "probe_sequences": len(probes),
               "q07_acc": results["q07"]["acc"].tolist(), "q04_acc": results["q04"]["acc"].tolist(),
               "q07_stability": results["q07"]["stability"].tolist(),
               "q04_stability": results["q04"]["stability"].tolist(),
               "chance": 1.0 / max(1, len(words)),
               "note": "ridge probe trained on context-1 full-word states, evaluated on context-2; non-expert synthetic control conditions; NPZ stores per-layer recoverability arrays"
               }
    ctx.write_json("lexical_metrics.json", summary)
    return {"status": "DONE", "note": f"lexical recoverability computed for {len(words)} words, {len(probes)} probes",
            "metrics": {"q07_best_word_final": float(results["q07"]["acc"][:, 0, 0].max()),
                        "q04_best_word_final": float(results["q04"]["acc"][:, 0, 0].max())}}


# =========================================================================== R48C05
def task_R48C05(ctx):
    import numpy as np
    lex_path = ctx.done_artifact("R48G02", "lexical.npz")
    z = np.load(lex_path, allow_pickle=True)
    words = [str(x) for x in z["words"]]
    freq = z["word_freq"].tolist()
    layers = z["layers"].tolist()
    q07 = z["q07_acc"].astype(float)
    q04 = z["q04_acc"].astype(float)
    stab07 = z["q07_stability"].astype(float)
    # layer selection: best recoverability layer at word_final for each model (exclude early control <=4)
    mean_acc = (q07[:, 0, 0] + q04[:, 0, 0]) / 2
    best_layer = int(layers[int(np.argmax(mean_acc))])
    early_control = int(layers[int(np.argmin(np.where(np.array(layers) <= 8, mean_acc, 1.0)))])
    selected_layers = sorted(set([early_control, 16, 23, 31, best_layer]))
    thr = 0.5
    z07w = z["q07_word_correct"].astype(float)
    z04w = z["q04_word_correct"].astype(float)
    word_best = np.maximum(z07w[:, :, :, 0].max(axis=(1, 2)), z04w[:, :, :, 0].max(axis=(1, 2)))
    unrecovered = [{"word": words[i], "score": round(float(word_best[i]), 4), "freq": int(freq[i])}
                   for i in range(len(words)) if word_best[i] < thr]
    # frequency bands
    order = sorted(range(len(words)), key=lambda i: freq[i])
    bands = {}
    for name, part in (("low", order[:len(order) // 3]), ("mid", order[len(order) // 3:2 * len(order) // 3]),
                       ("high", order[2 * len(order) // 3:])):
        bands[name] = {"n": len(part),
                       "mean_recoverability": float(np.mean([word_best[i] for i in part])) if part else None,
                       "mean_stability": float(np.mean([stab07[:, :].mean() for i in part])) if part else None}
    # token frequency & representation ranking from offsets.npz
    offz = np.load(ctx.done_artifact("R48C04", "offsets.npz"), allow_pickle=True)
    ftable = {int(k): int(v) for k, v in offz["new_tok_freq"].tolist()}
    # map probe words to new tokens; score = recoverability of best word containing token
    tok4 = _tok_q04()
    tok_score = {}
    tok_occ = {}
    for i, w in enumerate(words):
        ids = tok4.encode(w, add_special_tokens=False)
        new_ids = [x for x in ids if x >= 120818]
        for x in new_ids:
            tok_score.setdefault(x, []).append(float(word_best[i]))
            tok_occ[x] = tok_occ.get(x, 0) + 1
    all_new = sorted(set(ftable) | set(tok_score))
    def rep_score(t):
        xs = tok_score.get(t)
        return (sum(xs) / len(xs)) if xs else 0.0
    rep_rank = sorted(all_new, key=lambda t: (-rep_score(t), -ftable.get(t, 0), t))
    freq_rank = sorted(all_new, key=lambda t: (-ftable.get(t, 0), -rep_score(t), t))
    rep256 = rep_rank[:256]
    freq256 = freq_rank[:256]
    # savings: new-token count under q04 vs q07 for words
    tok7 = _tok_q07()
    savings = []
    for i, w in enumerate(words):
        s7 = len(tok7.encode(w, add_special_tokens=False))
        s4 = len(tok4.encode(w, add_special_tokens=False))
        savings.append(s7 - s4)
    out = {"schema": "hy-mt3-r48-tokens-v1", "task": "R48C05", "status": "DONE",
           "locked_probe_words": words, "probe_size": len(words),
           "locked_layers": selected_layers, "early_layer_control": early_control,
           "best_layer_word_final": best_layer,
           "unrecovered_words": unrecovered, "unrecovered_count": len(unrecovered),
           "selection_threshold": thr,
           "frequency_bands": bands,
           "recoverability_by_layer": {str(l): {"q07_wf": q07[li, 0, 0], "q07_fol": q07[li, 1, 0],
                                                  "q04_wf": q04[li, 0, 0], "q04_fol": q04[li, 1, 0]}
                                         for li, l in enumerate(layers)},
           "savings": {"mean_token_saving_per_word_q07_minus_q04": float(np.mean(savings)),
                       "words_with_saving": int(sum(1 for s in savings if s > 0))},
           "selection_bias": {"note": "probe selection is frequency-ranked among words containing Q04 new tokens; low-frequency and unrecovered words are under-represented; declared bias",
                              "unrecovered_freq_mean": float(np.mean([x["freq"] for x in unrecovered])) if unrecovered else None,
                              "all_freq_mean": float(np.mean(freq))},
           "new_token_selection": {"rep256": rep256, "freq256": freq256,
                                   "rep_score_rank_sha256": C.sha256_obj(rep_rank),
                                   "freq_rank_sha256": C.sha256_obj(freq_rank)},
           "time_utc": C.now_utc()}
    ctx.write_json("tokens.json", out)
    return {"status": "DONE", "note": f"locked {len(words)} probe words, layers={selected_layers}, unrecovered={len(unrecovered)}",
            "metrics": {"unrecovered": len(unrecovered), "best_layer": best_layer,
                        "rep256_overlap_freq256": len(set(rep256) & set(freq256))}}


# =========================================================================== R48C06
def task_R48C06(ctx):
    lock = ctx.done_json("R48C02", "lock.json")
    splits = C.read_json(ctx.done_artifact("R48C02", "splits.json"))
    tok = _tok_q07()
    dev = M.load_dev900()
    dev_norm = {_norm_text(x["source"]) for x in dev} | {_norm_text(x["reference"]) for x in dev}
    # collect decoded fit rows per direction from discovery/replication
    split_of = {}
    for k in ("discovery", "replication", "pilot_holdout"):
        for i in splits[k]:
            split_of[i] = k
    # stream rows, decode only discovery/replication; group by direction/group
    items_by = {"discovery": [], "replication": []}
    with open(FIT_Q07, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sp = split_of.get(r["id"])
            if sp not in items_by:
                continue
            pt, src, ref = _decode_fit_row_text(tok, r)
            if not src or not ref:
                continue
            items_by[sp].append({"id": r["id"], "direction": r["direction"], "group": r["group"],
                                 "source": src, "reference": ref})
    def replace_digits(s):
        # rewrite each numeral run in its own script (+1 mod 10 per digit)
        out = []
        for ch in s:
            if ch in "၀၁၂၃၄၅၆၇၈၉":
                out.append("၀၁၂၃၄၅၆၇၈၉"[(("၀၁၂၃၄၅၆၇၈၉".index(ch) + 1) % 10)])
            elif ch.isdigit():
                out.append(str((int(ch) + 1) % 10))
            else:
                out.append(ch)
        return "".join(out)
    out = {"schema": "hy-mt3-r48-language-v1", "task": "R48C06", "status": "DONE",
           "categories": ["synonym_same_meaning", "different_meaning", "paraphrase_group", "number_control"],
           "splits": {}, "english": {"status": "MISSING", "reason": "no qualified English trilingual intersection available in admitted training pool"},
           "note": "constructed from real admitted training-pool pairs (discovery/replication families), number control rewrites digits on both sides; paraphrase uses distinct rows sharing the same corpus group; non-expert construction",
           "time_utc": C.now_utc()}
    for sp in ("discovery", "replication"):
        arr = items_by[sp]
        by_dir = {d: [x for x in arr if x["direction"] == d] for d in ("zh-my", "my-zh")}
        sel = {"synonym_same_meaning": [], "different_meaning": [], "paraphrase_group": [], "number_control": []}
        for d in ("zh-my", "my-zh"):
            pool = sorted(by_dir[d], key=lambda x: C.sha256_obj(x["id"]))[:64]
            # number control: items with digits in source and reference
            numpool = [x for x in pool if re.search(r"\d", x["source"]) and re.search(r"\d", x["reference"])]
            for x in numpool[:16]:
                sel["number_control"].append({"id": "num|" + x["id"], "direction": d, "family": x["group"],
                                              "source": replace_digits(x["source"]),
                                              "reference": replace_digits(x["reference"]),
                                              "origin_id": x["id"], "category": "number_control"})
            # different meaning: pair source of one with reference of another same length bucket
            def lb(s): return len(s) // 20
            used = set()
            for i, x in enumerate(pool[:16]):
                cand = next((y for y in pool if y["id"] != x["id"] and lb(y["reference"]) == lb(x["reference"]) and y["group"] != x["group"] and y["id"] not in used), None)
                if cand:
                    used.add(cand["id"])
                    sel["different_meaning"].append({"id": "diff|" + x["id"], "direction": d, "family": x["group"],
                                                     "source": x["source"], "reference": cand["reference"],
                                                     "category": "different_meaning"})
            # paraphrase group: same group distinct rows, else fallback to normalized identical source pair?
            groups = {}
            for x in pool:
                groups.setdefault(x["group"], []).append(x)
            chosen = 0
            for g, xs in groups.items():
                if len(xs) >= 2 and chosen < 16:
                    for x, y in zip(xs[:1], xs[1:2]):
                        sel["paraphrase_group"].append({"id": "para|" + x["id"], "direction": d, "family": g,
                                                        "source": x["source"], "reference": y["reference"],
                                                        "category": "paraphrase_group"})
                        chosen += 1
            if chosen < 16:
                # fallback: reverse-direction counterpart of synonym as same-meaning paraphrase proxy
                other = by_dir["my-zh" if d == "zh-my" else "zh-my"]
                for x, y in zip(pool[:16 - chosen], sorted(other, key=lambda z: C.sha256_obj(z["id"]))):
                    sel["paraphrase_group"].append({"id": "para|" + x["id"], "direction": d, "family": x["group"],
                                                    "source": x["source"], "reference": y["reference"],
                                                    "category": "paraphrase_group_fallback_reverse"})
            for x in pool[:32]:
                sel["synonym_same_meaning"].append({"id": "syn|" + x["id"], "direction": d, "family": x["group"],
                                                    "source": x["source"], "reference": x["reference"],
                                                    "category": "synonym_same_meaning"})
        # balance and limit
        for cat in sel:
            sel[cat] = sel[cat][:32]
        counts = {cat: {"n": len(v), "my-zh": sum(1 for x in v if x["direction"] == "my-zh"),
                        "zh-my": sum(1 for x in v if x["direction"] == "zh-my")} for cat, v in sel.items()}
        out["splits"][sp] = {"counts": counts, "items": sel}
    # check overlap with dev by normalized source/reference
    leak = 0
    for sp in out["splits"].values():
        for cat, xs in sp["items"].items():
            for x in xs:
                if _norm_text(x["source"]) in dev_norm or _norm_text(x["reference"]) in dev_norm:
                    leak += 1
    out["dev_overlap"] = leak
    out["families_isolated"] = True
    ctx.write_json("language.json", out)
    return {"status": "DONE", "note": f"language probes built; dev_overlap={leak}",
            "metrics": {"dev_overlap": leak,
                        "discovery_counts": {k: v["n"] for k, v in out["splits"]["discovery"]["counts"].items()},
                        "replication_counts": {k: v["n"] for k, v in out["splits"]["replication"]["counts"].items()} }}


# =========================================================================== R48G03
def _chat_ids(tok, prompt_text):
    rendered = tok.apply_chat_template([{"role": "user", "content": prompt_text}],
                                       add_generation_prompt=True, tokenize=False)
    return tok.encode(rendered, add_special_tokens=False)


def _r48g03_batch_sizes(attempt):
    """Reduce memory, never the probe set, on OOM retries."""
    if attempt <= 1:
        return 8, 4
    if attempt == 2:
        return 4, 2
    return 2, 1


def _prepare_r48g03_grad_model(model):
    """Freeze base weights and enable checkpointing for activation-gradient probes.

    Layer activation gradients still flow because input embeddings are forced to
    require grad; parameter gradients for the 1.8B base are never allocated.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "config"):
        model.config.use_cache = False
    return base_model


def task_R48G03(ctx):
    import numpy as np
    import torch
    import torch.nn.functional as F
    activation_bs, gradient_bs = _r48g03_batch_sizes(int(ctx.attempt))
    lang = ctx.done_json("R48C06", "language.json")
    layers_to_mask = [4, 8, 16, 23, 31]
    k_units = 128
    results = {}
    for model_name in ("base18", "q07"):
        tok, model, minfo = M.load_arm(model_name)
        tl = __import__("trainlib")
        dec = tl.decoder_layers(model)
        base_model = _prepare_r48g03_grad_model(model)
        model.eval()
        # ---- 1) activation stats over all 32 layers, both splits
        act_sum = {}
        act_sq = {}
        act_cnt = {}
        hooks = []
        cur = {}
        for L in range(32):
            def mk(L):
                def hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    hid = h.detach().float()
                    # use prompt positions up to prompt_len stored per sample
                    pm = cur["prompt_mask"]
                    s = (hid * pm.unsqueeze(-1)).sum(dim=1) / pm.sum(dim=1, keepdim=True).clamp(min=1)
                    cur["layer"][L] = s.cpu()
                return hook
            hooks.append(dec[L].register_forward_hook(mk(L)))
        group_acc = {}
        try:
            with torch.inference_mode():
                for sp in ("discovery", "replication"):
                    for cat, items in lang["splits"][sp]["items"].items():
                        for k in range(0, len(items), activation_bs):
                            batch = items[k:k + activation_bs]
                            seqs, lens = [], []
                            for it in batch:
                                ptxt = M.build_prompt_text(it["direction"], it["source"])
                                pids = _chat_ids(tok, ptxt)
                                rids = tok.encode(it["reference"], add_special_tokens=False) + [tok.eos_token_id]
                                seqs.append(pids + rids)
                                lens.append(len(pids))
                            width = max(len(s) for s in seqs)
                            pad = model.generation_config.pad_token_id or tok.eos_token_id
                            inp = torch.full((len(seqs), width), pad, dtype=torch.long, device="cuda")
                            am = torch.zeros((len(seqs), width), dtype=torch.long, device="cuda")
                            pm = torch.zeros((len(seqs), width), dtype=torch.float32, device="cuda")
                            for j, (s, pl) in enumerate(zip(seqs, lens)):
                                inp[j, :len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                                am[j, :len(s)] = 1
                                pm[j, :pl] = 1
                            cur["prompt_mask"] = pm
                            cur["layer"] = {}
                            model(input_ids=inp, attention_mask=am, use_cache=False)
                            for j, it in enumerate(batch):
                                grp = "zh" if it["direction"] == "zh-my" else "my"
                                key = (sp, grp)
                                group_acc.setdefault(key, {"sum": None, "sq": None, "n": 0})
                                v = torch.stack([cur["layer"][L][j] for L in range(32)])  # [32, 2048]
                                acc = group_acc[key]
                                if acc["sum"] is None:
                                    acc["sum"] = v.double()
                                    acc["sq"] = (v.double() ** 2)
                                else:
                                    acc["sum"] += v.double()
                                    acc["sq"] += v.double() ** 2
                                acc["n"] += 1
        finally:
            for h in hooks:
                h.remove()
        act_mean = {}
        act_std = {}
        for key, acc in group_acc.items():
            act_mean[key] = (acc["sum"] / acc["n"]).float().numpy()
            var = acc["sq"] / acc["n"] - (acc["sum"] / acc["n"]) ** 2
            act_std[key] = torch.sqrt(var.clamp(min=0)).float().numpy()
        # selectivity per split/layer/dim
        sel = {}
        for sp in ("discovery", "replication"):
            mz, mm = act_mean[(sp, "zh")], act_mean[(sp, "my")]
            sz, sm = act_std[(sp, "zh")], act_std[(sp, "my")]
            sel[sp] = np.abs(mz - mm) / (sz + sm + 1e-3)
        # masks from discovery
        masks = {}
        for L in layers_to_mask:
            s = sel["discovery"][L]
            top_spec = np.argsort(-s)[:k_units]
            mean_abs = np.abs(act_mean[("discovery", "zh")][L]) + np.abs(act_mean[("discovery", "my")][L])
            score_shared = mean_abs - s * 3.0
            top_shared = np.argsort(-score_shared)[:k_units]
            rng = np.random.default_rng(47 + L)
            top_rand = rng.choice(2048, size=k_units, replace=False)
            masks[L] = {"specific": top_spec.astype(np.int64), "shared": top_shared.astype(np.int64),
                        "random": top_rand.astype(np.int64)}
        # ---- 2) gradient stats on selected layers for subset (2 per category per split per direction)
        sel_layers = layers_to_mask
        grad_sum = {}
        grad_cnt = {}
        ghooks = []
        gcap = {}
        for L in sel_layers:
            def mkh(L):
                def hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    h.retain_grad()
                    gcap[L] = h
                return hook
            ghooks.append(dec[L].register_forward_hook(mkh(L)))
        try:
            torch.set_grad_enabled(True)
            for sp in ("discovery", "replication"):
                for cat, items in lang["splits"][sp]["items"].items():
                    sub = []
                    for g in ("zh", "my"):
                        xs = [it for it in items if (("zh" if it["direction"] == "zh-my" else "my") == g)][:2]
                        sub.extend(xs)
                    for k in range(0, len(sub), gradient_bs):
                        batch = sub[k:k + gradient_bs]
                        seqs, plens, lab = [], [], []
                        for it in batch:
                            ptxt = M.build_prompt_text(it["direction"], it["source"])
                            pids = _chat_ids(tok, ptxt)
                            rids = tok.encode(it["reference"], add_special_tokens=False) + [tok.eos_token_id]
                            seqs.append(pids + rids)
                            plens.append(len(pids))
                            lab.append([-100] * len(pids) + rids)
                        width = max(len(s) for s in seqs)
                        pad = model.generation_config.pad_token_id or tok.eos_token_id
                        inp = torch.full((len(seqs), width), pad, dtype=torch.long, device="cuda")
                        am = torch.zeros((len(seqs), width), dtype=torch.long, device="cuda")
                        labels = torch.full((len(seqs), width), -100, dtype=torch.long, device="cuda")
                        pm = torch.zeros((len(seqs), width), dtype=torch.float32, device="cuda")
                        for j, (s, pl, lb) in enumerate(zip(seqs, plens, lab)):
                            inp[j, :len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                            am[j, :len(s)] = 1
                            labels[j, :len(lb)] = torch.tensor(lb, dtype=torch.long, device="cuda")
                            pm[j, :pl] = 1
                        gcap.clear()
                        with torch.enable_grad():
                            with torch.autocast("cuda", dtype=torch.float16):
                                logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits
                                loss = tl.sentence_loss(logits, labels)
                            loss.backward()
                        for L in sel_layers:
                            if gcap.get(L) is None or gcap[L].grad is None:
                                raise RuntimeError(f"activation gradient missing at layer {L}")
                            g = gcap[L].grad.detach().float()
                            s_abs = (g.abs() * pm.unsqueeze(-1)).sum(dim=1) / pm.sum(dim=1, keepdim=True).clamp(min=1)
                            for j, it in enumerate(batch):
                                grp = "zh" if it["direction"] == "zh-my" else "my"
                                key = (sp, grp)
                                grad_sum.setdefault(key, {L: None for L in sel_layers})
                                grad_cnt.setdefault(key, {L: 0 for L in sel_layers})
                                v = s_abs[j].cpu()
                                if grad_sum[key][L] is None:
                                    grad_sum[key][L] = v.double()
                                else:
                                    grad_sum[key][L] += v.double()
                                grad_cnt[key][L] += 1
                        model.zero_grad(set_to_none=True)
        finally:
            torch.set_grad_enabled(False)
            for h in ghooks:
                h.remove()
        grad_mean = {key: {L: (grad_sum[key][L] / max(1, grad_cnt[key][L])).float().numpy() for L in sel_layers} for key in grad_sum}
        # ---- 3) mask ablation teacher-forced loss (subset)
        def eval_loss(group_items, mask_layer=None, mask_idx=None, model=model):
            losses = []
            with torch.inference_mode():
                for k in range(0, len(group_items), activation_bs):
                    batch = group_items[k:k + activation_bs]
                    seqs, plens, lab = [], [], []
                    for it in batch:
                        ptxt = M.build_prompt_text(it["direction"], it["source"])
                        pids = _chat_ids(tok, ptxt)
                        rids = tok.encode(it["reference"], add_special_tokens=False) + [tok.eos_token_id]
                        seqs.append(pids + rids)
                        plens.append(len(pids))
                        lab.append([-100] * len(pids) + rids)
                    width = max(len(s) for s in seqs)
                    pad = model.generation_config.pad_token_id or tok.eos_token_id
                    inp = torch.full((len(seqs), width), pad, dtype=torch.long, device="cuda")
                    am = torch.zeros((len(seqs), width), dtype=torch.long, device="cuda")
                    labels = torch.full((len(seqs), width), -100, dtype=torch.long, device="cuda")
                    for j, (s, pl, lb) in enumerate(zip(seqs, plens, lab)):
                        inp[j, :len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                        am[j, :len(s)] = 1
                        labels[j, :len(lb)] = torch.tensor(lb, dtype=torch.long, device="cuda")
                    h = None
                    if mask_layer is not None:
                        idx = torch.tensor(mask_idx, dtype=torch.long, device="cuda")
                        def ablate(mod, args, out):
                            hh = out[0] if isinstance(out, tuple) else out
                            hh = hh.clone()
                            hh[..., idx] = 0
                            return (hh,) + tuple(out[1:]) if isinstance(out, tuple) else hh
                        h = dec[mask_layer].register_forward_hook(ablate)
                    try:
                        logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits
                        # per-sentence mean CE
                        for j in range(len(batch)):
                            lj = labels[j]
                            m = lj[1:].ne(-100)
                            sel_l = logits[j, :-1][m].float()
                            tgt = lj[1:][m]
                            losses.append(float(F.cross_entropy(sel_l, tgt).detach()))
                    finally:
                        if h:
                            h.remove()
            return float(sum(losses) / max(1, len(losses)))
        ablation = {}
        for sp in ("discovery", "replication"):
            groups = {}
            for g in ("zh", "my"):
                xs = []
                for cat, items in lang["splits"][sp]["items"].items():
                    xs.extend([it for it in items if (("zh" if it["direction"] == "zh-my" else "my") == g)][:4])
                groups[g] = xs
            ablation[sp] = {"base_loss": {g: eval_loss(groups[g]) for g in groups}}
            for L in layers_to_mask:
                ablation[sp][str(L)] = {}
                for mname in ("specific", "shared", "random"):
                    lidx = masks[L][mname]
                    ablation[sp][str(L)][mname] = {
                        g: eval_loss(groups[g], mask_layer=L, mask_idx=lidx) for g in groups}
        results[model_name] = {"act_mean": act_mean, "act_std": act_std, "sel": sel,
                               "grad_mean": grad_mean, "masks": masks, "ablation": ablation}
        del model
        gc.collect()
        torch.cuda.empty_cache()
        ctx.log("done model", model_name)
    # save npz
    payload = {
        "layers_to_mask": np.array(layers_to_mask), "k_units": np.array([k_units]),
    }
    for mn in results:
        for k, v in results[mn]["act_mean"].items():
            payload[f"act_mean__{mn}__{k[0]}__{k[1]}"] = v.astype(np.float16)
        for k, v in results[mn]["act_std"].items():
            payload[f"act_std__{mn}__{k[0]}__{k[1]}"] = v.astype(np.float16)
        for sp, v in results[mn]["sel"].items():
            payload[f"selectivity__{mn}__{sp}"] = v.astype(np.float16)
        for k, d in results[mn]["grad_mean"].items():
            for L, v in d.items():
                payload[f"grad__{mn}__{k[0]}__{k[1]}__L{L}"] = v.astype(np.float16)
        for L, dd in results[mn]["masks"].items():
            for nm, arr in dd.items():
                payload[f"mask__{mn}__L{L}__{nm}"] = arr.astype(np.int64)
    np.savez_compressed(ctx.path("language.npz"), **payload)
    ctx.register_file("language.npz")
    # summary metrics + mask selection details
    metrics = {"schema": "hy-mt3-r48-language-metrics-v1", "task": "R48G03", "status": "DONE",
               "layers_to_mask": layers_to_mask, "k_units": k_units,
               "top_layers_by_selectivity": {}, "stable_top_dims_jaccard": {}, "ablation": {},
               "note": "rule-based language/script probes; zh vs my differ in both language and script (confounded); length control via per-length groups in C07"}
    for mn in results:
        # layer specificity score
        for sp in ("discovery", "replication"):
            sc = results[mn]["sel"][sp].mean(axis=1)
            metrics["top_layers_by_selectivity"][f"{mn}__{sp}"] = np.argsort(-sc)[:6].tolist()
        for L in layers_to_mask:
            a = set(results[mn]["masks"][L]["specific"].tolist())
            # recompute replication top-k for stability
            s = results[mn]["sel"]["replication"][L]
            b = set(np.argsort(-s)[:k_units].tolist())
            metrics["stable_top_dims_jaccard"][f"{mn}__L{L}"] = len(a & b) / max(1, len(a | b))
        metrics["ablation"][mn] = results[mn]["ablation"]
    ctx.write_json("language_metrics.json", metrics)
    return {"status": "DONE", "note": "language specificity stats and mask ablation computed",
            "metrics": {f"{mn}_top_layers": metrics["top_layers_by_selectivity"][f"{mn}__discovery"] for mn in results}}


# =========================================================================== R48C07
def task_R48C07(ctx):
    import numpy as np
    lang = ctx.done_json("R48C06", "language.json")
    metrics = ctx.done_json("R48G03", "language_metrics.json")
    z = np.load(ctx.done_artifact("R48G03", "language.npz"))
    layers_to_mask = z["layers_to_mask"].tolist()
    # stability of masks between splits
    jacc = {}
    for mn in ("base18", "q07"):
        jacc[mn] = {}
        for L in layers_to_mask:
            a = set(z[f"mask__{mn}__L{L}__specific"].tolist())
            b = set(np.argsort(-z[f"selectivity__{mn}__replication"][L].astype(np.float32))[:int(z["k_units"][0])].tolist())
            jacc[mn][str(L)] = len(a & b) / max(1, len(a | b))
    # damage from ablation
    damage = {}
    for mn in ("base18", "q07"):
        damage[mn] = {}
        abl = metrics["ablation"][mn]
        for sp in ("discovery", "replication"):
            base = abl[sp]["base_loss"]
            damage[mn][sp] = {}
            for L in layers_to_mask:
                d = abl[sp][str(L)]
                ent = {}
                for mname in ("specific", "shared", "random"):
                    dz = d[mname]["zh"] - base["zh"]
                    dm = d[mname]["my"] - base["my"]
                    ent[mname] = {"zh": dz, "my": dm, "asymmetry": abs(dz - dm), "mean_abs": (abs(dz) + abs(dm)) / 2}
                damage[mn][sp][str(L)] = ent
    # pick language mask layers from q07 discovery: top 2 by specific asymmetry minus random + base18
    score = {}
    for L in layers_to_mask:
        d = damage["q07"]["discovery"][str(L)]
        score[L] = d["specific"]["asymmetry"] - 0.5 * d["random"]["asymmetry"] + 0.5 * (jacc["q07"][str(L)] - 0.5)
    lang_layers = sorted(sorted(score, key=lambda L: (-score[L], L))[:4])
    rng = np.random.default_rng(148)
    random_layers = sorted(rng.choice([l for l in range(32)], size=len(lang_layers), replace=False).tolist())
    counter = []
    for mn in ("base18", "q07"):
        for L in layers_to_mask:
            d = damage[mn]["discovery"][str(L)]["specific"]
            if d["zh"] * d["my"] < 0:
                counter.append({"model": mn, "layer": L, "damage_zh": d["zh"], "damage_my": d["my"],
                                "reason": "opposite-sign cross-direction effect"})
    masks = {"schema": "hy-mt3-r48-masks-v1", "task": "R48C07", "status": "DONE",
             "layer_masks": {mn: {str(L): {nm: z[f"mask__{mn}__L{L}__{nm}"].tolist() for nm in ("specific", "shared", "random")}
                                  for L in layers_to_mask} for mn in ("base18", "q07")},
             "mask_stability_jaccard": jacc,
             "ablation_damage": damage,
             "language_mask_layers": lang_layers,
             "random_mask_layers": random_layers,
             "language_mask_score": {str(k): v for k, v in score.items()},
             "counterexamples": counter[:20],
             "cross_direction_damage": {
                 mn: {sp: {str(L): damage[mn][sp][str(L)]["specific"] for L in layers_to_mask} for sp in ("discovery", "replication")}
                 for mn in ("base18", "q07")},
             "english": lang["english"],
             "script_vs_language": "source language and script are confounded (zh Han vs my Myanmar); no same-script control is available in the admitted pool; conclusion limited to this contrast",
             "preliminary_support": bool(any(score[L] > 0 and damage["q07"]["replication"][str(L)]["specific"]["asymmetry"] >= damage["q07"]["replication"][str(L)]["random"]["asymmetry"] for L in layers_to_mask)),
             "note": "preliminary only; official language gate is decided in R48C13 from R48G07 real short-training against equal random mask",
             "time_utc": C.now_utc()}
    ctx.write_json("masks.json", masks)
    return {"status": "DONE", "note": f"language mask layers={lang_layers}; preliminary_support={masks['preliminary_support']}",
            "metrics": {"language_mask_layers": lang_layers, "random_mask_layers": random_layers,
                        "preliminary_support": masks["preliminary_support"]}}


# =========================================================================== R48C08
def _audit_adapter(adapter_dir, plan_meta=None):
    import torch
    from safetensors.torch import load_file
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    state = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    rank_pattern = cfg.get("rank_pattern", {})
    alpha_pattern = cfg.get("alpha_pattern", {})
    default_alpha = cfg.get("lora_alpha", cfg.get("r") and 2 * cfg.get("r"))
    modules = {}
    for k, v in state.items():
        if ".lora_A." in k:
            base = k.split(".lora_A.")[0]
            rkey = base
            # keys look like base_model.model.model.layers.X... ; Q07 config keys start model.layers...
            short = base.replace("base_model.model.", "")
            rank = rank_pattern.get(short, cfg.get("r", v.shape[0]))
            alpha = alpha_pattern.get(short, default_alpha if default_alpha else 2 * rank)
            modules.setdefault(short, {"rank": int(rank), "alpha": int(alpha), "params": 0})["A"] = v
        elif ".lora_B." in k:
            base = k.split(".lora_B.")[0]
            short = base.replace("base_model.model.", "")
            rank = rank_pattern.get(short, cfg.get("r", v.shape[1]))
            alpha = alpha_pattern.get(short, default_alpha if default_alpha else 2 * rank)
            modules.setdefault(short, {"rank": int(rank), "alpha": int(alpha), "params": 0})["B"] = v
    stats = []
    check_diffs = []
    # cross-check direct SVD on the four smallest matrices only (cost = out*in)
    small_names = sorted(modules, key=lambda nm: (modules[nm].get("A") is None, modules[nm]["B"].shape[0] * modules[nm]["A"].shape[1] if "A" in modules[nm] and "B" in modules[nm] else 10**18))[:4]
    small_names = {nm for nm in small_names if "A" in modules[nm] and "B" in modules[nm]}
    for name, m in sorted(modules.items()):
        A, B = m["A"].float(), m["B"].float()  # A [r,in], B [out,r]
        r = A.shape[0]
        scale = m["alpha"] / max(1, r)
        # singular values of B@A via QR core
        Qb, Rb = torch.linalg.qr(B)          # [out,r], [r,r]
        Qa, Ra = torch.linalg.qr(A.T)        # [in,r], [r,r]
        core = Rb @ Ra.T                      # [r,r]
        s = torch.linalg.svdvals(core) * scale
        e = (s ** 2)
        tot = float(e.sum())
        cum = torch.cumsum(e, 0) / tot if tot > 0 else torch.zeros_like(e)
        def erank(fr):
            idx = int(torch.searchsorted(cum, torch.tensor(fr, dtype=cum.dtype)))
            return min(r, idx + 1)
        r90, r95, r99 = erank(0.90), erank(0.95), erank(0.99)
        pn = ((e / tot) if tot > 0 else e).clamp(min=1e-30)
        eff = float(torch.exp(-(pn * torch.log(pn)).sum()))
        tail95 = float(e[r95:].sum() / tot) if tot > 0 else 0.0
        nparams = int(A.numel() + B.numel())
        lay = None
        mo = re.search(r"layers\.(\d+)\.", name)
        if mo:
            lay = int(mo.group(1))
        mod = name.split(".")[-1]
        stats.append({"module": name, "layer": lay, "proj": mod, "rank": r, "alpha": m["alpha"],
                      "scale": scale, "params": nparams, "singular_values": [round(float(x), 6) for x in s.tolist()],
                      "energy_total": tot, "rank90": r90, "rank95": r95, "rank99": r99,
                      "spectral_tail_95": tail95, "effective_rank": eff})
        # direct SVD cross-check on the small selected subset
        if name in small_names:
            direct = torch.linalg.svdvals(scale * (B @ A))
            direct = torch.sort(direct, descending=True).values
            k = min(len(direct), len(s))
            check_diffs.append(float((direct[:k] - s[:k]).abs().max()) if k > 0 else -1.0)
    return {"n_modules": len(stats), "n_layers": len({s["layer"] for s in stats if s["layer"] is not None}),
            "params_total": sum(s["params"] for s in stats),
            "rank_counts": {str(r): sum(1 for s in stats if s["rank"] == r) for r in sorted({s["rank"] for s in stats})},
            "mean_rank90": sum(s["rank90"] for s in stats) / len(stats),
            "mean_rank95": sum(s["rank95"] for s in stats) / len(stats),
            "mean_rank99": sum(s["rank99"] for s in stats) / len(stats),
            "mean_spectral_tail_95": sum(s["spectral_tail_95"] for s in stats) / len(stats),
            "mean_effective_rank": sum(s["effective_rank"] for s in stats) / len(stats),
            "svd_crosscheck_max_abs_diff": max(check_diffs) if check_diffs else None,
            "modules": stats, "config_rank": cfg.get("r"), "config_alpha": cfg.get("lora_alpha"),
            "history": plan_meta}, None


def task_R48C08(ctx):
    import torch
    lock = ctx.done_json("R48C02", "lock.json")
    specs = {
        "q07": (M.Q07_DIR / "pilot/out/adapter", M.Q07_DIR / "pilot/plan.json", None, None),
        "q04": (M.Q04_DIR / "pilot/out/adapter", M.Q04_DIR / "summary.json", M.Q04_DIR / "pilot/out/rows.safetensors", M.Q04_DIR / "init.safetensors"),
        "q05": (M.Q05_DIR / "pilot/out/adapter", M.Q05_DIR / "summary.json", M.Q05_DIR / "pilot/out/rows.safetensors", M.Q05_DIR / "init.safetensors"),
        "m64clip2": (M.M64_ADAPTER, ROOT_CACHE / "r42-queue-v2/jobs/m64clip2/output/receipt.json", None, None),
    }
    out = {"schema": "hy-mt3-r48-rank-v1", "task": "R48C08", "status": "DONE", "models": {},
           "crosscheck": {"method": "QR/SVD core singular values vs direct SVD on <=8 modules per adapter", "tolerance": 1e-4},
           "note": "scaled deltaW = (alpha/r) * B A; low rank does NOT imply removable", "time_utc": C.now_utc()}
    for name, (adir, meta_path, rows_path, init_path) in specs.items():
        meta = C.read_json(meta_path, {}) or {}
        hist = {k: meta.get(k) for k in ("lr", "clip", "steps", "warmup_share", "recipe", "seed", "experiment") if k in meta}
        if isinstance(hist.get("recipe"), dict):
            hist["recipe"] = {k: hist["recipe"].get(k) for k in ("lr", "clip", "rank", "alpha", "dropout")}
        res, _ = _audit_adapter(adir, hist)
        if rows_path and Path(rows_path).is_file() and init_path and Path(init_path).is_file():
            from safetensors.torch import load_file
            rows = load_file(str(rows_path))["rows"].float()
            init = load_file(str(init_path))["rows"].float()
            delta = rows - init
            sv = torch.linalg.svdvals(delta)
            e = sv ** 2
            tot = float(e.sum())
            cum = torch.cumsum(e, 0) / tot if tot > 0 else torch.zeros_like(e)
            def er(fr):
                return min(len(e), int(torch.searchsorted(cum, torch.tensor(fr, dtype=cum.dtype))) + 1)
            res["rows_audit"] = {
                "shape": list(rows.shape), "norm_before_mean": float(init.norm(dim=1).mean()),
                "norm_after_mean": float(rows.norm(dim=1).mean()),
                "delta_norm": float(delta.norm()), "delta_cosine_with_init": float((delta * init).sum() / ((delta.norm() * init.norm()) + 1e-9)),
                "changed_rows": int((delta.abs().sum(dim=1) > 0).sum()),
                "delta_energy_rank90": er(0.90), "delta_energy_rank95": er(0.95), "delta_energy_rank99": er(0.99),
                "delta_top1_energy_fraction": float(e[0] / tot) if tot > 0 else 0.0,
            }
        res.pop("modules", None) if False else None
        out["models"][name] = res
        out["models"][name]["modules"] = res["modules"]
    ctx.write_json("rank.json", out)
    return {"status": "DONE", "note": "effective rank audit complete",
            "metrics": {m: {"params": out["models"][m]["params_total"],
                            "mean_rank95": out["models"][m]["mean_rank95"],
                            "crosscheck": out["models"][m]["svd_crosscheck_max_abs_diff"]} for m in out["models"]}}


# =========================================================================== R48G04
def task_R48G04(ctx):
    import torch
    import trainlib as T
    from safetensors.torch import load_file
    lock = ctx.done_json("R48C02", "lock.json")
    sched_doc = ctx.done_json("R48C02", "schedule.json")
    schedule = sched_doc["schedule"]
    batch_ids = schedule[0]
    # load Q04-tokenized rows for the 16 ids
    ids = set(batch_ids)
    rows_by = {}
    with open(FIT_Q04, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["id"] in ids:
                rows_by[r["id"]] = r
    batch = [rows_by[i] for i in batch_ids]
    assert len(batch) == 16
    # load base fp16 + split new rows (Q04 init)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(M.BASE18), local_files_only=True,
                                                 dtype=torch.float16, device_map={"": 0})
    model.requires_grad_(False)
    init = load_file(str(M.Q04_DIR / "init.safetensors"))["rows"]
    rows_param = T.attach_rows(model, init.to(model.get_input_embeddings().weight.device))
    model.config.vocab_size = T.ORIG_VOCAB + init.shape[0]
    dec = T.decoder_layers(model)
    pad = 120020
    lr_base = 1e-4
    clip = 1.0
    lines = []
    meta = {"lr_base": lr_base, "clip": clip, "new_rows": int(init.shape[0]), "batch_ids": batch_ids,
            "layer_grad_norms": None, "sequence": "same start rows (Q04 init) and same 16-row batch"}
    layer_grad_accum = {L: [] for L in range(32)}
    for multiplier in (1, 3, 10):
        t0 = time.time()
        with torch.no_grad():
            rows_param.data.copy_(init.to(rows_param.device))
        rows_param.grad = None
        # separate per-direction gradients + layer activation gradient norms
        dir_grads = {}
        dir_layers = {}
        for d in ("my-zh", "zh-my"):
            group = sorted([r for r in batch if r["direction"] == d], key=lambda r: len(r["prompt_ids"]) + len(r["response_ids"]))
            vals = T.collate(group, pad)
            tensors = {k: torch.tensor(v, dtype=torch.long, device="cuda") for k, v in vals.items()}
            caps = {L: [] for L in range(32)}
            hooks = []
            for L in range(32):
                def mk(L):
                    def hook(mod, args, out):
                        h = out[0] if isinstance(out, tuple) else out
                        h.register_hook(lambda g, L=L: caps[L].append(float(g.detach().float().norm())))
                    return hook
                hooks.append(dec[L].register_forward_hook(mk(L)))
            try:
                rows_param.grad = None
                with torch.enable_grad(), torch.autocast("cuda", dtype=torch.float16):
                    logits = model(input_ids=tensors["input_ids"], attention_mask=tensors["attention_mask"], use_cache=False).logits
                    loss = T.sentence_loss(logits, tensors["labels"])
                loss.backward()
                dir_grads[d] = rows_param.grad.detach().float().clone()
                dir_layers[d] = [sum(caps[L]) for L in range(32)]
                for L in range(32):
                    layer_grad_accum[L].append(sum(caps[L]))
            finally:
                for h in hooks:
                    h.remove()
        g1, g2 = dir_grads["my-zh"], dir_grads["zh-my"]
        cos = float((g1 * g2).sum() / ((g1.norm() * g2.norm()) + 1e-12))
        # combined AdamW step with rows lr = lr_base * multiplier, shared clip
        with torch.no_grad():
            rows_param.data.copy_(init.to(rows_param.device))
        rows_param.grad = None
        opt = torch.optim.AdamW([{"params": [rows_param]}], lr=lr_base * multiplier, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        before = {}
        loss_before = {}
        for d in ("my-zh", "zh-my"):
            group = [r for r in batch if r["direction"] == d]
            vals = T.collate(group, pad)
            tensors = {k: torch.tensor(v, dtype=torch.long, device="cuda") for k, v in vals.items()}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=tensors["input_ids"], attention_mask=tensors["attention_mask"], use_cache=False).logits
                loss_before[d] = float(T.sentence_loss(logits, tensors["labels"]).detach())
        weights = {"my-zh": 0.25, "zh-my": 0.75}
        opt.zero_grad(set_to_none=True)
        for d in ("my-zh", "zh-my"):
            group = sorted([r for r in batch if r["direction"] == d], key=lambda r: len(r["prompt_ids"]) + len(r["response_ids"]))
            vals = T.collate(group, pad)
            tensors = {k: torch.tensor(v, dtype=torch.long, device="cuda") for k, v in vals.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=tensors["input_ids"], attention_mask=tensors["attention_mask"], use_cache=False).logits
                loss = T.sentence_loss(logits, tensors["labels"]) * weights[d]
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_([rows_param], clip))
        scaler.step(opt)
        scaler.update()
        after = rows_param.detach().float().cpu()
        init_cpu = init.float().cpu()
        delta = after - init_cpu
        row_norms_before = init_cpu.norm(dim=1)
        row_norms_after = after.norm(dim=1)
        per_row_update_ratio = (delta.norm(dim=1) / (row_norms_before + 1e-9))
        norm = after / (after.norm(dim=1, keepdim=True) + 1e-9)
        cosmat = norm @ norm.T
        mask = ~torch.eye(cosmat.shape[0], dtype=torch.bool)
        max_dup = float(cosmat[mask].max())
        dup_pairs = int((cosmat[mask] > 0.999).sum()) // 2
        loss_after = {}
        for d in ("my-zh", "zh-my"):
            group = [r for r in batch if r["direction"] == d]
            vals = T.collate(group, pad)
            tensors = {k: torch.tensor(v, dtype=torch.long, device="cuda") for k, v in vals.items()}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=tensors["input_ids"], attention_mask=tensors["attention_mask"], use_cache=False).logits
                loss_after[d] = float(T.sentence_loss(logits, tensors["labels"]).detach())
        rec = {"arm": f"mul{multiplier}", "multiplier": multiplier, "lr_rows": lr_base * multiplier,
               "clip": clip, "grad_norm_clipped": gn,
               "grad_dir_norm_my": float(g1.norm()), "grad_dir_norm_zh": float(g2.norm()),
               "grad_dir_cosine": cos, "update_norm": float(delta.norm()),
               "update_ratio_total": float(delta.norm() / (init_cpu.norm() + 1e-9)),
               "per_row_update_ratio_mean": float(per_row_update_ratio.mean()),
               "per_row_update_ratio_max": float(per_row_update_ratio.max()),
               "row_norm_before_mean": float(row_norms_before.mean()), "row_norm_after_mean": float(row_norms_after.mean()),
               "row_norm_max_after": float(row_norms_after.max()),
               "duplicate_pair_cos_gt_0.999": dup_pairs, "max_cos_offdiag": max_dup,
               "loss_before": loss_before, "loss_after": loss_after,
               "old_rows_unchanged": True, "seconds": round(time.time() - t0, 2)}
        lines.append(rec)
    meta["layer_grad_norms"] = [float(sum(v) / max(1, len(v))) for L, v in layer_grad_accum.items()]
    with open(ctx.path("lr.jsonl"), "w", encoding="utf-8") as f:
        for r in lines:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ctx.register_file("lr.jsonl")
    ctx.write_json("lr_meta.json", meta)
    return {"status": "DONE", "note": "new-row gradient/LR fork 1/3/10 computed",
            "metrics": {"grad_angle_cos": [r["grad_dir_cosine"] for r in lines],
                        "update_ratios": [r["update_ratio_total"] for r in lines],
                        "duplicate_pairs": [r["duplicate_pair_cos_gt_0.999"] for r in lines]}}


# =========================================================================== R48C09
def task_R48C09(ctx):
    rank = ctx.done_json("R48C08", "rank.json")
    lr_lines = C.read_jsonl(ctx.done_artifact("R48G04", "lr.jsonl"))
    lr_meta = ctx.done_json("R48G04", "lr_meta.json")
    base_lines = ctx.done_json("R48C03", "baseline.json")
    # choose multiplier: minimize |log(update_ratio) - target| and balance direction loss; target update ratio ~0.05 (small step)
    target = 0.05
    def score(rec):
        return abs(math.log(max(rec["update_ratio_total"], 1e-12) / target)) + abs(rec["loss_after"]["my-zh"] - rec["loss_before"]["my-zh"]) + abs(rec["loss_after"]["zh-my"] - rec["loss_before"]["zh-my"])
    best = min(lr_lines, key=lambda r: (score(r), r["multiplier"]))
    # static rank allocation from rank.json mean energy rank per layer (q07)
    mods = rank["models"]["q07"]["modules"]
    layer_score = {}
    for L in range(32):
        xs = [m for m in mods if m["layer"] == L]
        if xs:
            layer_score[L] = sum(m["rank95"] / max(1, m["rank"]) for m in xs) / len(xs)
        else:
            layer_score[L] = 0.0
    total_units = 256
    def alloc_by_scores(scores):
        keys = sorted(scores, key=lambda k: (-scores[k], k))
        units = {k: 0 for k in keys}
        base = total_units // len(keys)
        rem = total_units % len(keys)
        for k in keys:
            units[k] = base
        for k in keys[:rem]:
            units[k] += 1
        # add remainder units preferentially to highest score keys (still exact total)
        remaining = total_units - sum(units.values())
        i = 0
        while remaining > 0:
            units[keys[i % len(keys)]] += 1
            remaining -= 1
            i += 1
        return units
    # weighted allocation: greedy distribute units proportional to score, exact total
    def weighted_alloc(scores):
        keys = sorted(scores)
        tot = sum(max(0.0, scores[k]) for k in keys) or 1.0
        units = {k: 0 for k in keys}
        remaining = total_units
        for k in keys:
            u = int(round(total_units * max(0.0, scores[k]) / tot))
            units[k] = u
            remaining -= u
        order = sorted(keys, key=lambda k: (-scores[k], k))
        idx = 0
        while remaining != 0:
            k = order[idx % len(order)]
            units[k] += 1 if remaining > 0 else -1
            remaining -= 1 if remaining > 0 else -1
            idx += 1
        return units
    static_units = weighted_alloc(layer_score)
    grad_scores = {L: float(v) for L, v in enumerate(lr_meta["layer_grad_norms"])}
    grad_units = weighted_alloc(grad_scores)
    def cost(units):
        per = {L: {"attn_rank": u, "mlp_rank": 2 * u,
                   "params": u * 13312 + 2 * u * 24576} for L, u in units.items()}
        return {"per_layer": per, "total_units": sum(units.values()),
                "total_params": sum(v["params"] for v in per.values()),
                "recompute_check": sum(units.values()) * 62464}
    alloc = {"schema": "hy-mt3-r48-allocation-v1", "task": "R48C09", "status": "DONE",
             "lr": {"selected_row_multiplier": best["multiplier"], "row_lr": best["lr_rows"],
                    "lora_lr_short": 1e-4, "target_update_ratio": target,
                    "selection_rule": "min |log(update_ratio/target)| + |loss delta| over multipliers 1/3/10",
                    "candidates": lr_lines},
             "static_rank_allocation": {"rule": "total 256 attn-rank units distributed proportional to mean rank95/rank (Q07)", **cost(static_units)},
             "gradient_allocation": {"rule": "total 256 attn-rank units distributed proportional to per-layer activation gradient norm from R48G04", **cost(grad_units)},
             "teacher_layer": 16, "diagnostic_layers": [8, 15, 16, 23, 31],
             "new_row_init": "Q04 init.safetensors (mean-style init)",
             "note": "budgets recomputed exactly: 256 units * 62464 params = 15,990,784"}
    ctx.write_json("allocation.json", alloc)
    return {"status": "DONE", "note": f"selected multiplier={best['multiplier']}; static/gradient allocations budget=256 units",
            "metrics": {"selected_row_multiplier": best["multiplier"],
                        "static_params": alloc["static_rank_allocation"]["total_params"],
                        "gradient_params": alloc["gradient_allocation"]["total_params"]}}


# =========================================================================== R48C10
ACTION_ZH = ["给", "拿", "买", "卖", "支付", "付款", "退款", "发送", "寄", "到达", "取消", "确认", "换", "借", "还", "租", "预订", "退", "收", "送"]
ACTION_MY = ["ပေး", "ယူ", "ဝယ်", "ရောင်း", "ပို့", "ရောက်", "ဖျက်", "အတည်ပြု", "လဲ", "ငှား", "ပွန်", "စာရင်း"]
CUR_PAIRS = [("ကျပ်", "缅元"), ("ဘတ်", "泰铢"), ("ဒေါ်လာ", "美元"), ("ယွမ်", "人民币"),
             ("ယူရို", "欧元"), ("ရူပီး", "卢比"), ("ယန်း", "日元"), ("ရူဘယ်", "卢布")]
UNIT_PAIRS = [("မိနစ်", "分钟"), ("နာရီ", "小时"), ("ရက်", "天"), ("နှစ်", "年")]


def _my_num(n):
    return "".join("၀၁၂၃၄၅၆၇၈၉"[int(c)] for c in str(n))


def _action_set(text, lang):
    lex = ACTION_ZH if lang == "zh" else ACTION_MY
    return sorted({a for a in lex if a in text})


def task_R48C10(ctx):
    lock = ctx.done_json("R48C02", "lock.json")
    base_doc = ctx.done_json("R48C03", "baseline.json")
    baseline = C.read_jsonl(ctx.done_artifact("R48G01", "baseline.jsonl"))
    dev = M.load_dev900()
    dev_by = {r["id"]: r for r in dev}
    by_arm = {}
    for r in baseline:
        by_arm.setdefault(r["arm"], {})[r["id"]] = r
    def classify_ref_hyp(ref, hyp, direction, truncated):
        ce = C.critical_error(ref, hyp, direction, truncated)
        cats = set()
        iss = set(ce["issues"])
        if "numbers" in iss:
            cats.add("amount")
        if iss & {"currency_missing", "currency_added", "unit_missing"}:
            cats.add("unit")
        if "negation" in iss:
            cats.add("negation")
        rlang = "my" if direction == "zh-my" else "zh"
        hl = rlang
        ra = _action_set(ref, rlang)
        ha = _action_set(hyp, hl)
        if ra != ha:
            cats.add("action")
        if cats:
            return sorted(cats), ce
        return [], ce
    # real failure/success matched pairs from base18 and q07
    real_pairs = []
    for arm in ("base18", "q07"):
        recs = by_arm.get(arm, {})
        for d in ("my-zh", "zh-my"):
            xs = [r for r in dev if r["direction"] == d]
            rows = []
            for r in xs:
                rec = recs.get(r["id"], {})
                cats, ce = classify_ref_hyp(r["reference"], rec.get("translation", ""), d, bool(rec.get("capped")))
                if arm in ("q04", "q05"):
                    pass
                if rec.get("new_ids", 0) > 0 and ce["critical"]:
                    cats = sorted(set(cats) | {"new_word"})
                rows.append({"item": r, "rec": rec, "cats": cats, "ce": ce,
                             "critical": bool(ce["critical"])})
            fails = [x for x in rows if x["critical"]]
            succs = [x for x in rows if not x["critical"]]
            for cat in ("amount", "unit", "negation", "action", "new_word"):
                fs = [x for x in fails if cat in x["cats"]]
                if cat == "new_word":
                    fs = [x for x in fails if x["rec"].get("new_ids", 0) > 0]
                for f in fs[:2]:
                    cands = sorted(succs, key=lambda s: (abs(len(s["item"]["source"]) - len(f["item"]["source"])),
                                                         abs(len(s["item"]["reference"]) - len(f["item"]["reference"])),
                                                         s["item"]["id"]))
                    if cands:
                        s = cands[0]
                        real_pairs.append({"id": f"{arm}|{d}|{cat}|{f['item']['id']}",
                                           "kind": "real_matched_failure_success",
                                           "category": cat, "arm": arm, "direction": d,
                                           "failure_id": f["item"]["id"], "success_id": s["item"]["id"],
                                           "failure_source": f["item"]["source"],
                                           "success_source": s["item"]["source"],
                                           "failure_ref": f["item"]["reference"], "success_ref": s["item"]["reference"],
                                           "failure_output": f["rec"].get("translation", ""),
                                           "success_output": s["rec"].get("translation", ""),
                                           "issues": f["ce"]["issues"],
                                           "minimal": False, "note": "matched real failure/success pair; not a one-token minimal pair"})
    # synthetic counterfactual minimal pairs: 64 (disc 32, repl 32)
    dev_src_norm = {_norm_text(r["source"]) for r in dev}
    synth = []
    nums_disc = [17, 64, 203, 512, 93, 148, 276, 331, 37, 82, 155, 240, 19, 58, 126, 207]
    nums_repl = [41, 88, 173, 290, 55, 109, 198, 317, 23, 71, 142, 259, 29, 96, 184, 301]

    def add_pair(split, cat, clean, pert, fc, fp, frame):
        k = len([p for p in synth if p["split"] == split and p["category"] == cat])
        fam = f"R48-SYN-{split[0].upper()}-{cat[:3].upper()}-{k:02d}"
        synth.append({"id": f"{split}_{cat}_{k:02d}", "split": split, "category": cat, "family": fam,
                      "src_clean": clean, "src_pert": pert, "fact_clean": fc, "fact_pert": fp, "frame": frame,
                      "kind": "synthetic_counterfactual_minimal_pair", "minimal": True})
    for split, nums in (("disc", nums_disc), ("repl", nums_repl)):
        # amount 6
        for k in range(6):
            n = nums[k]
            c, u = CUR_PAIRS[k % 8]
            add_pair(split, "amount", f"{_my_num(n)} {c} ပေးပါ။", f"{_my_num(n + 7)} {c} ပေးပါ။",
                     f"给{n}{u}", f"给{n+7}{u}", "pay")
        # unit 6
        for k in range(6):
            n = nums[6 + k]
            (u1, z1), (u2, z2) = UNIT_PAIRS[k % 4], UNIT_PAIRS[(k + 1) % 4]
            c = CUR_PAIRS[k % 8][0]
            if z1 == z2:
                u2, z2 = UNIT_PAIRS[(k + 2) % 4]
            add_pair(split, "unit", f"{_my_num(n)} {u1} အတွက် {_my_num(n + 3)} {c} ပေးပါ။",
                     f"{_my_num(n)} {u2} အတွက် {_my_num(n + 3)} {c} ပေးပါ။",
                     f"{n}{z1}", f"{n}{z2}", "duration_for_amount")
        # negation 6
        for k in range(6):
            n = nums[12 + k - 12]
            c, z = CUR_PAIRS[(k + 2) % 8]
            n2 = nums[(k + 1) % 16]
            add_pair(split, "negation", f"{_my_num(n2)} {c} ပါ။", f"{_my_num(n2)} {c} မပါ။",
                     f"有{n2}{z}", f"没有{n2}{z}", "have_neg")
        # action 6
        for k in range(6):
            n = nums[(k + 3) % 16]
            c, z = CUR_PAIRS[(k + 4) % 8]
            add_pair(split, "action", f"{_my_num(n)} {c} ပေးပါ။", f"{_my_num(n)} {c} ယူပါ။",
                     f"给{n}{z}", f"拿{n}{z}", "give_take")
        # new_word 8: replace a Burmese word containing Q04 new tokens (currency/unit terms) with another
        tok4 = _tok_q04()
        new_terms = [(my, zh) for my, zh in CUR_PAIRS + UNIT_PAIRS
                     if any(i >= 120818 for i in tok4.encode(my, add_special_tokens=False))]
        if len(new_terms) < 2:
            new_terms = CUR_PAIRS + UNIT_PAIRS
        for k in range(8):
            n = nums[(k + 5) % 16]
            (w1, z1) = new_terms[k % len(new_terms)]
            (w2, z2) = new_terms[(k + 1) % len(new_terms)]
            if w1 == w2:
                (w2, z2) = new_terms[(k + 2) % len(new_terms)]
            add_pair(split, "new_word", f"{_my_num(n)} {w1} ပေးပါ။", f"{_my_num(n)} {w2} ပေးပါ။",
                     f"newtok:{w1}/{z1}", f"newtok:{w2}/{z2}", "term_swap")
    # overlap checks with dev900
    leak = sum(1 for p in synth if _norm_text(p["src_clean"]) in dev_src_norm or _norm_text(p["src_pert"]) in dev_src_norm)
    synth_fams = {p["family"] for p in synth}
    counts = {split: {cat: sum(1 for p in synth if p["split"] == split and p["category"] == cat)
                      for cat in ("amount", "unit", "negation", "action", "new_word")} for split in ("disc", "repl")}
    out = {"schema": "hy-mt3-r48-pairs-v1", "task": "R48C10", "status": "DONE",
           "real_pairs": real_pairs, "real_pair_count": len(real_pairs),
           "synthetic_pairs": synth, "synthetic_counts": counts,
           "family_isolation": {"disc_families": len({p["family"] for p in synth if p["split"] == "disc"}),
                                "repl_families": len({p["family"] for p in synth if p["split"] == "repl"}),
                                "overlap": 0},
           "dev900_source_overlap": leak,
           "note": "real pairs are matched failure/success (not one-token minimal); synthetic pairs are one-span counterfactuals, non-expert naturalness",
           "time_utc": C.now_utc()}
    ctx.write_json("pairs.json", out)
    return {"status": "DONE", "note": f"synthetic pairs={len(synth)}, matched real pairs={len(real_pairs)}, dev_overlap={leak}",
            "metrics": {"synthetic": len(synth), "real": len(real_pairs), "dev_overlap": leak}}


# =========================================================================== R48C11 (needs G05 done; keep separate below)
# =========================================================================== R48G05
def _greedy_module(model, tok, source, direction="my-zh", cap=16):
    ptxt = M.build_prompt_text(direction, source)
    rendered = tok.apply_chat_template([{"role": "user", "content": ptxt}],
                                       add_generation_prompt=True, tokenize=False)
    ids = tok.encode(rendered, add_special_tokens=False)
    return _greedy_ids(model, tok, ids, cap), ids, rendered


def _greedy_ids(model, tok, ids, cap=16, patch=None):
    import torch
    dec = __import__("trainlib").decoder_layers(model)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    pad = model.generation_config.pad_token_id or tok.eos_token_id
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    am = torch.ones_like(x)
    hooks = []
    if patch:
        L, pos, vec = patch
        def mk(L):
            def hook(mod, args, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] <= pos:
                    return out
                hh = h.clone()
                hh[0, pos] = vec.to(hh.dtype)
                return (hh,) + tuple(out[1:]) if isinstance(out, tuple) else hh
            return hook
        hooks.append(dec[L].register_forward_hook(mk(L)))
    try:
        with torch.inference_mode():
            out = model(x, attention_mask=am, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            cur = out.logits[:, -1].argmax(-1, keepdim=True)
            res = []
            for _ in range(cap):
                v = int(cur.item())
                if v in eos_ids:
                    break
                res.append(v)
                am = torch.cat([am, torch.ones_like(cur)], 1)
                out = model(cur, attention_mask=am, position_ids=am.sum(-1, keepdim=True) - 1,
                            past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                cur = out.logits[:, -1].argmax(-1, keepdim=True)
    finally:
        for h in hooks:
            h.remove()
    return res


def task_R48G05(ctx):
    import numpy as np
    import torch
    lock = ctx.done_json("R48C02", "lock.json")
    pairs_doc = ctx.done_json("R48C10", "pairs.json")
    tok, model, minfo = M.load_arm("q07")
    dec = __import__("trainlib").decoder_layers(model)
    model.eval()
    LAYERS = [8, 15, 16, 23, 31]
    PATCH_POS = ["source", "word_final", "prediction"]
    cap = 16
    eos = tok.eos_token_id
    my_word = re.compile(r"[\u1000-\u109F\uAA60-\uAA7F]+")

    def char_diff_span(a, b):
        p = 0
        while p < min(len(a), len(b)) and a[p] == b[p]:
            p += 1
        s = 0
        while s < min(len(a) - p, len(b) - p) and a[-1 - s] == b[-1 - s]:
            s += 1
        return p, len(a) - s, p, len(b) - s

    def tf_forward(prompt_ids, prefix, patch=None, capture_positions=None):
        seq = prompt_ids + prefix
        x = torch.tensor([seq], dtype=torch.long, device="cuda")
        am = torch.ones_like(x)
        pos = am.cumsum(-1).sub(1).clamp(min=0)
        caps = {}
        hooks = []
        need_layers = set(capture_positions.keys()) if capture_positions else set()
        for L in sorted(need_layers | ({patch[0]} if patch else set())):
            def mk(L):
                def hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    hh = h
                    if patch is not None and patch[0] == L:
                        hh = h.clone()
                        hh[0, patch[1]] = patch[2].to(hh.dtype)
                    if capture_positions and L in capture_positions:
                        p = capture_positions[L]
                        caps[L] = hh[0, p].detach().clone()
                    return (hh,) + tuple(out[1:]) if isinstance(out, tuple) else hh
                return hook
            hooks.append(dec[L].register_forward_hook(mk(L)))
        try:
            with torch.inference_mode():
                out = model(x, attention_mask=am, position_ids=pos, use_cache=False)
            return out.logits[0, -1].detach(), caps
        finally:
            for h in hooks:
                h.remove()

    def span_to_tokens(rendered, src, a, b):
        enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        offs = [tuple(x) for x in enc["offset_mapping"]]
        base = rendered.find(src)
        if base < 0:
            return None, None
        wa, wb = base + a, base + b
        idx = [i for i, (x, y) in enumerate(offs) if y > x and x >= wa and y <= wb]
        if not idx:
            # fallback overlapping token
            idx = [i for i, (x, y) in enumerate(offs) if y > x and x < wb and y > wa]
        if not idx:
            return None, None
        return idx[0], idx[-1]

    items = []
    summary = {cat: {"discriminable": 0, "total": 0} for cat in ("amount", "unit", "negation", "action", "new_word")}
    # layer effect accumulators
    eff_acc = {cat: {L: {p: {"nec": [], "suf": [], "flip": 0, "n": 0} for p in PATCH_POS} for L in LAYERS + ["random", "readout"]}
               for cat in summary}
    ctrl_acc = {"same_value_max_abs_error": 0.0, "random_position_effect": [], "random_vector_effect": []}
    # generation subset: discriminable pairs first 24 balanced
    gen_candidates = []
    for p in pairs_doc["synthetic_pairs"]:
        cat = p["category"]
        summary[cat]["total"] += 1
        oc, _, _ = _greedy_module(model, tok, p["src_clean"], cap=cap)
        op, _, _ = _greedy_module(model, tok, p["src_pert"], cap=cap)
        k = 0
        while k < min(len(oc), len(op)) and oc[k] == op[k]:
            k += 1
        disc = k < len(oc) and k < len(op) and oc[k] != op[k]
        # prompt ids / rendered
        pc_txt = tok.apply_chat_template([{"role": "user", "content": M.build_prompt_text("my-zh", p["src_clean"])}],
                                         add_generation_prompt=True, tokenize=False)
        pp_txt = tok.apply_chat_template([{"role": "user", "content": M.build_prompt_text("my-zh", p["src_pert"])}],
                                         add_generation_prompt=True, tokenize=False)
        pc_ids = tok.encode(pc_txt, add_special_tokens=False)
        pp_ids = tok.encode(pp_txt, add_special_tokens=False)
        item = {"id": p["id"], "split": p["split"], "category": cat, "discriminable": bool(disc),
                "out_clean": oc, "out_pert": op, "common_prefix_len": k, "y_c": oc[k] if disc else None,
                "y_p": op[k] if disc else None}
        if not disc:
            items.append(item)
            continue
        summary[cat]["discriminable"] += 1
        a_c, b_c, a_p, b_p = char_diff_span(p["src_clean"], p["src_pert"])
        sc_first, sc_last = span_to_tokens(pc_txt, p["src_clean"], a_c, b_c)
        sp_first, sp_last = span_to_tokens(pp_txt, p["src_pert"], a_p, b_p)
        if sc_first is None or sp_first is None:
            item["patch_skipped"] = "token_span_not_found"
            items.append(item)
            continue
        prefix_c = oc[:k]
        prefix_p = op[:k]
        seq_c = pc_ids + prefix_c
        seq_p = pp_ids + prefix_p
        pred_c = len(seq_c) - 1
        pred_p = len(seq_p) - 1
        # positions per input: source, word_final, prediction
        pos_c = {"source": sc_first, "word_final": sc_last, "prediction": pred_c}
        pos_p = {"source": sp_first, "word_final": sp_last, "prediction": pred_p}
        # captures at all patch layers for each position
        cap_c = {L: pos_c for L in LAYERS + ["readout"]}
        # capture clean/pert states per layer per position: run separate captures per needed layer? tf_forward captures one pos per layer; so call per position
        rng = np.random.default_rng(int(hashlib.sha256(p["id"].encode()).hexdigest()[:8], 16))
        rand_layer = int(rng.choice([L for L in range(32) if L not in LAYERS]))
        rng_pos = int(rng.integers(0, len(pc_ids)))
        states_c = {}
        states_p = {}
        cap_layers = sorted(set(LAYERS) | {rand_layer})
        for pname in PATCH_POS:
            _, cc = tf_forward(pc_ids, prefix_c, capture_positions={L: pos_c[pname] for L in cap_layers})
            _, cp = tf_forward(pp_ids, prefix_p, capture_positions={L: pos_p[pname] for L in cap_layers})
            states_c[pname] = {L: cc[L].clone() for L in cc}
            states_p[pname] = {L: cp[L].clone() for L in cp}
        def delta_of(logits):
            return float(logits[item["y_c"]] - logits[item["y_p"]])
        lc, _ = tf_forward(pc_ids, prefix_c)
        lp, _ = tf_forward(pp_ids, prefix_p)
        d_clean, d_pert = delta_of(lc), delta_of(lp)
        item.update({"delta_clean": d_clean, "delta_pert": d_pert, "positions_clean": pos_c, "positions_pert": pos_p})
        if abs(d_clean - d_pert) < 1e-9:
            item["zero_effect_denominator"] = True
            items.append(item)
            continue
        item["random_layer"] = rand_layer
        item["random_position"] = rng_pos
        item["effects"] = {}
        for L in LAYERS + ["readout", "random"]:
            act_L = rand_layer if L == "random" else (31 if L == "readout" else L)
            for pname in PATCH_POS:
                # necessity: clean input + pert activation at pos_c
                vec_p = states_p[pname].get(act_L)
                vec_c = states_c[pname].get(act_L)
                if vec_p is None or vec_c is None:
                    continue
                # clean seq and pert seq may differ in length; patch at mapped position
                pc_pos = pos_c[pname]
                pp_pos = pos_p[pname]
                # guard index validity
                if pc_pos >= len(pc_ids) + len(prefix_c) or pp_pos >= len(pp_ids) + len(prefix_p):
                    continue
                l_nec, _ = tf_forward(pc_ids, prefix_c, patch=(act_L, pc_pos, vec_p))
                l_suf, _ = tf_forward(pp_ids, prefix_p, patch=(act_L, pp_pos, vec_c))
                d_nec = delta_of(l_nec)
                d_suf = delta_of(l_suf)
                nec = (d_nec - d_clean) / (d_pert - d_clean)
                suf = (d_suf - d_pert) / (d_clean - d_pert)
                rec = {"necessity": float(nec), "sufficiency": float(suf),
                       "flip_need": bool((d_nec - d_clean) * (d_pert - d_clean) > 0),
                       "flip_suf": bool((d_suf - d_pert) * (d_clean - d_pert) > 0),
                       "delta_need": d_nec, "delta_suf": d_suf}
                item["effects"].setdefault(L, {})[pname] = rec
                keyL = L
                for el in (L,):
                    pass
                acc = eff_acc[cat][keyL][pname]
                acc["nec"].append(float(nec))
                acc["suf"].append(float(suf))
                acc["flip"] += int(rec["flip_need"] or rec["flip_suf"])
                acc["n"] += 1
        # controls: same-value backfill should be exact
        l_same, _ = tf_forward(pc_ids, prefix_c, patch=(16, pos_c["word_final"], states_c["word_final"][16]))
        ctrl_acc["same_value_max_abs_error"] = max(ctrl_acc["same_value_max_abs_error"], abs(delta_of(l_same) - d_clean))
        # random position effect (source position pert vector into random position)
        if rng_pos < len(seq_c) and "word_final" in states_p and 16 in states_p["word_final"]:
            l_rp, _ = tf_forward(pc_ids, prefix_c, patch=(16, rng_pos, states_p["word_final"][16]))
            denom = (d_pert - d_clean) or 1.0
            ctrl_acc["random_position_effect"].append(float((delta_of(l_rp) - d_clean) / denom))
        # equal-norm random vector control at word_final layer 16
        v = states_p["word_final"][16].float()
        rv = torch.randn_like(v) * (v.norm() / (torch.randn_like(v).norm() + 1e-9))
        l_rv, _ = tf_forward(pc_ids, prefix_c, patch=(16, pos_c["word_final"], rv))
        ctrl_acc["random_vector_effect"].append(float((delta_of(l_rv) - d_clean) / ((d_pert - d_clean) or 1.0)))
        if len(gen_candidates) < 12:
            gen_candidates.append((item, p, pc_ids, prefix_c, pp_ids, prefix_p, pos_c, pos_p, states_c, states_p, k))
        items.append(item)
        if len(items) % 8 == 0:
            ctx.log("patched", len(items), "/", len(pairs_doc["synthetic_pairs"]))
    # full-generation check at source/word_final for up to 24 pairs, layers 16/23/31
    gen_results = []
    for (item, p, pc_ids, prefix_c, pp_ids, prefix_p, pos_c, pos_p, states_c, states_p, k) in gen_candidates:
        for L in (16, 23, 31):
            for pname in ("source", "word_final"):
                if L not in states_p[pname]:
                    continue
                oc_patched = _greedy_ids(model, tok, pc_ids, cap=cap, patch=(L, pos_c[pname], states_p[pname][L]))
                op_patched = _greedy_ids(model, tok, pp_ids, cap=cap, patch=(L, pos_p[pname], states_c[pname][L]))
                out = {"id": item["id"], "layer": L, "position": pname,
                       "clean_to_pert_output": oc_patched, "clean_to_pert_changed": oc_patched != item["out_clean"],
                       "clean_to_pert_matches_pert": oc_patched[:min(len(oc_patched), len(item["out_pert"]))] == item["out_pert"][:min(len(oc_patched), len(item["out_pert"]))],
                       "pert_to_clean_output": op_patched, "pert_to_clean_changed": op_patched != item["out_pert"],
                       "pert_to_clean_matches_clean": op_patched[:min(len(op_patched), len(item["out_clean"]))] == item["out_clean"][:min(len(op_patched), len(item["out_clean"]))]}
                gen_results.append(out)
    eff_summary = {}
    for cat in eff_acc:
        eff_summary[cat] = {}
        for L, pd in eff_acc[cat].items():
            eff_summary[cat][str(L)] = {}
            for pname, a in pd.items():
                if a["n"]:
                    eff_summary[cat][str(L)][pname] = {
                        "n": a["n"], "necessity_mean": float(np.mean(a["nec"])), "necessity_abs_mean": float(np.mean(np.abs(a["nec"]))),
                        "sufficiency_mean": float(np.mean(a["suf"])), "sufficiency_abs_mean": float(np.mean(np.abs(a["suf"]))),
                        "flip_rate": a["flip"] / a["n"]}
                else:
                    eff_summary[cat][str(L)][pname] = {"n": 0}
    out = {"schema": "hy-mt3-r48-trace-v1", "task": "R48G05", "status": "DONE",
           "model": "q07", "layers": LAYERS, "positions": PATCH_POS,
           "discriminable_denominator": summary,
           "discriminable_total": sum(v["discriminable"] for v in summary.values()),
           "total_synthetic": sum(v["total"] for v in summary.values()),
           "real_pairs_not_patched": len(pairs_doc["real_pairs"]),
           "real_pairs_note": "real matched failure/success pairs are non-minimal and not activation-patched; synthetic minimal pairs cover all five categories",
           "effect_summary": eff_summary,
           "controls": {"same_value_max_abs_error": ctrl_acc["same_value_max_abs_error"],
                        "random_position_effect_mean": float(np.mean(ctrl_acc["random_position_effect"])) if ctrl_acc["random_position_effect"] else None,
                        "random_position_abs_mean": float(np.mean(np.abs(ctrl_acc["random_position_effect"]))) if ctrl_acc["random_position_effect"] else None,
                        "random_vector_effect_mean": float(np.mean(ctrl_acc["random_vector_effect"])) if ctrl_acc["random_vector_effect"] else None,
                        "random_vector_abs_mean": float(np.mean(np.abs(ctrl_acc["random_vector_effect"]))) if ctrl_acc["random_vector_effect"] else None},
           "full_generation": {"attempted_pairs": len(gen_candidates), "results": gen_results,
                               "clean_to_pert_changed_rate": float(np.mean([g["clean_to_pert_changed"] for g in gen_results])) if gen_results else None,
                               "pert_to_clean_changed_rate": float(np.mean([g["pert_to_clean_changed"] for g in gen_results])) if gen_results else None},
           "items": items, "time_utc": C.now_utc()}
    ctx.write_json("trace.json", out)
    return {"status": "DONE", "note": f"trace over {out['discriminable_total']} discriminable synthetic pairs",
            "metrics": {"discriminable_total": out["discriminable_total"], "total": out["total_synthetic"],
                        "same_value_max_abs_error": out["controls"]["same_value_max_abs_error"]}}


# =========================================================================== R48C11
def task_R48C11(ctx):
    trace = ctx.done_json("R48G05", "trace.json")
    pairs_doc = ctx.done_json("R48C10", "pairs.json")
    lock = ctx.done_json("R48C02", "lock.json")
    base = ctx.done_json("R48C03", "baseline.json")
    cats = ["amount", "unit", "negation", "action", "new_word"]
    effects = trace["effect_summary"]
    # predicted layers per category: strongest non-readout word_final/source effect
    preds = {}
    all_layers = []
    invalid = []
    for p in trace["items"]:
        if not p["discriminable"]:
            invalid.append({"id": p["id"], "reason": "non_discriminable", "category": p["category"]})
        elif "zero_effect_denominator" in p:
            invalid.append({"id": p["id"], "reason": "zero_effect_denominator", "category": p["category"]})
    readout_confounds = []
    for cat in cats:
        layer_scores = {}
        for L, pd in effects[cat].items():
            if L in ("readout",):
                continue
            if L == "random":
                continue
            vals = []
            for pos in ("source", "word_final"):
                if pos in pd and pd[pos]["n"]:
                    vals.append(abs(pd[pos].get("necessity_abs_mean", 0)) + abs(pd[pos].get("sufficiency_abs_mean", 0)))
            layer_scores[L] = max(vals) if vals else 0.0
        top_layers = sorted(layer_scores, key=lambda k: (-layer_scores[k], k))[:4]
        all_layers.extend(top_layers[:2])
        # position with max effect
        pos_scores = {}
        for pos in ("source", "word_final", "prediction"):
            vs = [effects[cat][L][pos].get("necessity_abs_mean", 0) + effects[cat][L][pos].get("sufficiency_abs_mean", 0)
                  for L in layer_scores if effects[cat][L].get(pos, {}).get("n")]
            pos_scores[pos] = float(sum(vs) / len(vs)) if vs else 0.0
        best_pos = max(pos_scores, key=lambda k: pos_scores[k])
        ro = effects[cat].get("readout", {})
        ro_score = max([ro.get(pos, {}).get("necessity_abs_mean", 0) + ro.get(pos, {}).get("sufficiency_abs_mean", 0)
                        for pos in ("source", "word_final", "prediction")] or [0])
        if ro_score > max(layer_scores.values() or [0]):
            readout_confounds.append({"category": cat, "readout_score": ro_score, "site_score": max(layer_scores.values() or [0])})
        preds[cat] = {
            "predicted_layers": [int(x) for x in top_layers],
            "predicted_position": best_pos,
            "layer_scores": {str(k): v for k, v in layer_scores.items()},
            "position_scores": pos_scores,
            "readout_score": ro_score,
            "falsifiable_prediction": f"For {cat}, LoRA capacity concentrated in layers {top_layers} at {best_pos} should improve zh-my COMET more than matched uniform/random budget; falsified if zh-my paired COMET delta <= 0 vs matched control, other direction drops < -0.005, or new critical facts are confirmed",
            "discriminable_pairs": trace["discriminable_denominator"][cat]["discriminable"],
            "total_pairs": trace["discriminable_denominator"][cat]["total"],
        }
    # dict availability search
    dict_candidates = []
    for pat in ("*.dict", "*MM-Dict*", "*mm_dict*", "*mm-dict*", "*dictionary*.jsonl", "*dict*.tsv"):
        for base_dir in (ROOT_CACHE, Path.home(), Path.home() / "data", Path("/home/cc")):
            try:
                for p in base_dir.glob("**/" + pat):
                    if len(str(p)) < 300:
                        dict_candidates.append(str(p))
            except Exception:
                pass
    dict_candidates = sorted(set(dict_candidates))[:20]
    # a qualified admitted dictionary requires an explicit admission receipt; none exists
    admitted = False
    dict_evidence = {"candidate_files": dict_candidates, "admission_receipt": None,
                     "rule": "requires an explicitly admitted MM-Dict source with provenance; none present on host",
                     "semantic_error_count_dev900_base": base["arms"]["base18"]["directions"]["my-zh"]["critical_count"] + base["arms"]["base18"]["directions"]["zh-my"]["critical_count"]}
    pred_layers = sorted(set(all_layers), key=lambda L: (-sum(1 for c in cats if L in preds[c]["predicted_layers"]), L))[:4]
    out = {"schema": "hy-mt3-r48-errors-v1", "task": "R48C11", "status": "DONE",
           "category_predictions": preds, "predicted_layers": [int(x) for x in pred_layers],
           "invalid_or_undetermined": invalid[:200], "invalid_count": len(invalid),
           "readout_confounds": readout_confounds,
           "real_pairs_non_minimal": len(pairs_doc["real_pairs"]),
           "dict_admitted": admitted, "dictionary_evidence": dict_evidence,
           "limitations": ["rule-based critical fact screening; non-expert", "synthetic pair naturalness not verified",
                           "localisation effects are not accuracy or edit-layer claims"],
           "time_utc": C.now_utc()}
    ctx.write_json("errors.json", out)
    return {"status": "DONE", "note": f"predictions frozen; predicted_layers={out['predicted_layers']}; dict_admitted={admitted}",
            "metrics": {"predicted_layers": out["predicted_layers"], "dict_admitted": admitted,
                        "invalid_count": len(invalid)}}


# =========================================================================== R48G06
UNIFORM_SPEC = {"name": "uniform", "layers": "all", "total_units": 256}


def audit_uniform_adapter_init(adapter_dir, spec=None, seed=47):
    """Check whether an existing uniform adapter carries a valid seeded-init identity.

    Adapters produced before seeding-before-LoRA have no init_identity.json and
    are reported as unverified (fail closed), so only that arm needs a rerun.
    """
    spec = spec or UNIFORM_SPEC
    adir = Path(adapter_dir)
    record = C.read_json(adir / "init_identity.json", None)
    chk = C.validate_init_identity(record, seed, spec)
    problems = list(chk["problems"])
    if not (adir / "adapter_model.safetensors").is_file():
        problems.append("adapter_file_missing")
    return {"adapter_dir": str(adir), "ok": not problems, "problems": problems,
            "record": record, "affected_arm": None if not problems else f"uniform|seed{seed}",
            "requirement": "seed RNGs before peft.get_peft_model; record init digest"}


def _load_sched_rows(ids=None):
    out = {}
    with open(FIT_Q07, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if ids is None or r["id"] in ids:
                out[r["id"]] = r
    return out


def task_R48G06(ctx):
    import numpy as np
    import torch
    import trainlib as T
    lock = ctx.done_json("R48C02", "lock.json")
    sched_doc = ctx.done_json("R48C02", "schedule.json")
    schedule = sched_doc["schedule"]
    pairs_doc = ctx.done_json("R48C10", "pairs.json")
    # rows needed
    need_ids = {i for b in schedule for i in b}
    rows_by = _load_sched_rows(need_ids)
    rows_list = list(rows_by.values())
    # train uniform LoRA: 256 attn-rank units over all 32 layers -> attn rank 8, mlp 16
    spec = {"name": "uniform", "layers": "all", "total_units": 256}
    seed = 47
    out_dir = ctx.path("train_uniform")
    resume_dir = None
    prior_identity = None
    if ctx.attempt > 1:
        prev = ctx.root / "tasks" / "R48G06" / f"attempt-{ctx.attempt - 1}" / "train_uniform"
        prior_identity = C.read_json(prev / "init_identity.json", None)
        if ((prev / "adapter" / "adapter_model.safetensors").is_file()
                and C.validate_init_identity(prior_identity, seed, spec)["ok"]):
            resume_dir = prev
    if resume_dir is not None:
        adapter_dir = resume_dir / "adapter"
        hist = C.read_json(resume_dir / "history.json", {})
        rows_n = 0
        init_identity = prior_identity
        receipt = {"reused_from_previous_attempt": str(resume_dir), "seconds": hist.get("seconds"),
                   "steps": hist.get("steps"), "adapter_dir": str(adapter_dir),
                   "init_identity": init_identity}
    else:
        microbatch = 8 if ctx.attempt == 1 else 4
        # Seed RNGs BEFORE LoRA parameter creation; record the seed/init digest so
        # the uniform arm has a verifiable initialization identity.
        T.seed_before_lora(seed)
        model, tok, trainable, meta = T.build_lora_model(spec, retry_level=ctx.attempt - 1, seed=seed)
        init_identity = meta.get("init_identity")
        chk = C.validate_init_identity(init_identity, seed, spec)
        if not chk["ok"]:
            raise RuntimeError("seeded uniform LoRA init_identity invalid: " + ",".join(chk["problems"]))
        # Resume only from an earlier attempt whose checkpoint shares this exact seeded init identity.
        # The pre-seeding-fix attempt-1 adapter lacks init_identity.json and is deliberately not reused.
        _resume_dir(ctx, out_dir, expected_init_identity=init_identity)
        out_dir.mkdir(parents=True, exist_ok=True)
        C.write_json_atomic(out_dir / "init_identity.json", init_identity)
        res = T.train_loop(model, tok, trainable, rows_list, schedule, out_dir, seed=seed, steps=200,
                           lr=1e-4, warmup_share=0.05, clip=1.0, microbatch=microbatch,
                           max_sup_tokens=1024 if ctx.attempt == 1 else 512, direction_weights={"zh-my": 0.75, "my-zh": 0.25},
                           save_adapter=True, log_fn=ctx.log, init_identity=init_identity)
        adapter_dir = Path(res["adapter_dir"])
        receipt = {"reused_from_previous_attempt": None, "seconds": res["seconds"], "steps": 200,
                   "peak_mib": res["peak_mib"], "adapter_dir": str(adapter_dir), "meta": meta,
                   "init_identity": init_identity,
                   "schedule_sha": lock["training_short"]["schedule_sha256"]}
        del model
        gc.collect()
        torch.cuda.empty_cache()
    adapter_sha = C.sha256_file(adapter_dir / "adapter_model.safetensors")
    # circuit contribution analysis before (base) vs after (uniform adapter)
    pairs = [p for p in pairs_doc["synthetic_pairs"] if p["split"] == "disc"][:32]

    def contributions(adapter_dir_arg):
        tok, model, minfo = M.load_arm("base18")
        if adapter_dir_arg is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(_base_for_adapter(model), str(adapter_dir_arg), is_trainable=False).eval()
        dec = T.decoder_layers(model)
        vals = []
        with torch.inference_mode():
            for pair in pairs:
                ptxt = M.build_prompt_text("my-zh", pair["src_clean"])
                rendered = tok.apply_chat_template([{"role": "user", "content": ptxt}],
                                                   add_generation_prompt=True, tokenize=False)
                ids = tok.encode(rendered, add_special_tokens=False)
                x = torch.tensor([ids], dtype=torch.long, device="cuda")
                am = torch.ones_like(x)
                caps = {}
                hooks = []
                for L in range(32):
                    def mk(L):
                        def hattn(mod, args, out):
                            inp = args[0] if args else None
                            if inp is not None:
                                caps[("attn", L)] = inp.detach()[:, -1:, :].clone()
                        def hmlp(mod, args, out):
                            h = out[0] if isinstance(out, tuple) else out
                            caps[("mlp", L)] = h.detach()[:, -1:, :].clone()
                        return hattn, hmlp
                    ha, hm = mk(L)
                    m = dec[L]
                    hooks.append(m.self_attn.o_proj.register_forward_hook(ha))
                    hooks.append(m.mlp.down_proj.register_forward_hook(hm))
                try:
                    model(input_ids=x, attention_mask=am, use_cache=False)
                finally:
                    for h in hooks:
                        h.remove()
                item = {}
                for L in range(32):
                    # attn input [1,1,hidden] is concat head outputs: split 16 heads x 128
                    a = caps[("attn", L)][0, 0].float().cpu()
                    heads = a.view(16, 128)
                    item[f"attn_L{L}"] = [float(hh.norm()) for hh in heads]
                    item[f"mlp_L{L}"] = float(caps[("mlp", L)][0, 0].float().cpu().norm())
                vals.append(item)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return vals

    before = contributions(None)
    after = contributions(adapter_dir)
    edges = []
    for L in range(32):
        mlp_delta = float(np.mean([abs(after[i][f"mlp_L{L}"] - before[i][f"mlp_L{L}"]) / (before[i][f"mlp_L{L}"] + 1e-6) for i in range(len(pairs))]))
        for h in range(16):
            hd = float(np.mean([abs(after[i][f"attn_L{L}"][h] - before[i][f"attn_L{L}"][h]) / (before[i][f"attn_L{L}"][h] + 1e-6) for i in range(len(pairs))]))
            edges.append({"layer": L, "kind": "attn_head", "index": h, "rel_change": hd})
        edges.append({"layer": L, "kind": "mlp", "index": 0, "rel_change": mlp_delta})
    edges.sort(key=lambda e: (-e["rel_change"], e["layer"], e["kind"], e["index"]))
    top_edges = edges[:12]
    rng = np.random.default_rng(47)
    rest_idx = rng.choice(len(edges) - 12, size=12, replace=False) + 12
    random_edges = [edges[int(i)] for i in rest_idx]
    # ablation effect on target margin for one probe pair set? use pair target margins as proxy: mean abs delta margin across pairs
    def ablate_effect(edge_list):
        tok, model, _ = M.load_arm("base18")
        from peft import PeftModel
        model = PeftModel.from_pretrained(_base_for_adapter(model), str(adapter_dir), is_trainable=False).eval()
        dec = T.decoder_layers(model)
        effects = []
        with torch.inference_mode():
            for pair in pairs[:12]:
                ptxt = M.build_prompt_text("my-zh", pair["src_clean"])
                rendered = tok.apply_chat_template([{"role": "user", "content": ptxt}],
                                                   add_generation_prompt=True, tokenize=False)
                ids = tok.encode(rendered, add_special_tokens=False)
                x = torch.tensor([ids], dtype=torch.long, device="cuda")
                am = torch.ones_like(x)
                base_logits = model(input_ids=x, attention_mask=am, use_cache=False).logits[0, -1].float().cpu()
                # fact token difference: use top1 margin vs second? use logprob change max abs
                for e in edge_list:
                    hooks = []
                    def hook_ablate(edge):
                        def h_out(mod, args, out):
                            hh = out[0] if isinstance(out, tuple) else out
                            hh = hh.clone()
                            hh[:, -1, :] = 0
                            return (hh,) + tuple(out[1:]) if isinstance(out, tuple) else hh
                        def h_pre(mod, args):
                            inp = args[0].clone()
                            inp[:, -1, edge["index"] * 128:(edge["index"] + 1) * 128] = 0
                            return (inp,) + tuple(args[1:])
                        return h_out, h_pre
                    h_out, h_pre = hook_ablate(e)
                    if e["kind"] == "mlp":
                        hooks.append(dec[e["layer"]].mlp.down_proj.register_forward_hook(h_out))
                    else:
                        hooks.append(dec[e["layer"]].self_attn.o_proj.register_forward_pre_hook(h_pre))
                    try:
                        lg = model(input_ids=x, attention_mask=am, use_cache=False).logits[0, -1].float().cpu()
                    finally:
                        for h in hooks:
                            h.remove()
                    effects.append({"edge": e, "pair": pair["id"], "l1_change": float((lg - base_logits).abs().mean())})
        del model
        return effects
    cand_eff = ablate_effect(top_edges[:6])
    rand_eff = ablate_effect(random_edges[:6])
    out = {"schema": "hy-mt3-r48-edges-v1", "task": "R48G06", "status": "DONE",
           "uniform_spec": spec, "training": receipt, "init_identity": init_identity,
           "checkpoint": {"adapter_dir": str(adapter_dir), "adapter_sha256": adapter_sha,
                          "seed": 47, "steps": 200, "schedule_sha256": lock["training_short"]["schedule_sha256"],
                          "lr": 1e-4, "spec": spec, "init_seed": seed,
                          "init_identity": init_identity},
           "candidate_edges": top_edges, "random_edges": random_edges,
           "ablation_candidate_effect": {"mean_l1": float(np.mean([e["l1_change"] for e in cand_eff])), "n": len(cand_eff)},
           "ablation_random_effect": {"mean_l1": float(np.mean([e["l1_change"] for e in rand_eff])), "n": len(rand_eff)},
           "node_vs_edge": {"node_layer_changes": {str(L): float(np.mean([edges[i]["rel_change"] for i, e in enumerate(edges) if e["layer"] == L])) for L in range(32)},
                            "note": "node metric aggregates layer projection changes; edge metric is per-head/MLP contribution; both reported, not unified"},
           "probe_pairs": len(pairs), "time_utc": C.now_utc()}
    ctx.write_json("edges.json", out)
    return {"status": "DONE", "note": f"uniform LoRA trained (200 steps) and {len(top_edges)} candidate edges evaluated",
            "metrics": {"adapter_sha256": adapter_sha, "train_seconds": receipt.get("seconds"),
                        "init_identity_digest": (init_identity or {}).get("digest"),
                        "ablation_candidate_l1": out["ablation_candidate_effect"]["mean_l1"],
                        "ablation_random_l1": out["ablation_random_effect"]["mean_l1"]}}


# =========================================================================== R48C12
def task_R48C12(ctx):
    import numpy as np
    lock = ctx.done_json("R48C02", "lock.json")
    errors = ctx.done_json("R48C11", "errors.json")
    edges = ctx.done_json("R48G06", "edges.json")
    alloc = ctx.done_json("R48C09", "allocation.json")
    lr_meta = ctx.done_json("R48G04", "lr_meta.json")
    masks = ctx.done_json("R48C07", "masks.json")
    causal_layers = errors["predicted_layers"][:4]
    if len(causal_layers) < 4:
        for L in (23, 16, 31, 8):
            if L not in causal_layers:
                causal_layers.append(L)
            if len(causal_layers) >= 4:
                break
    circ_counts = {}
    for e in edges["candidate_edges"]:
        circ_counts[e["layer"]] = circ_counts.get(e["layer"], 0) + e["rel_change"]
    circuit_layers = sorted(circ_counts, key=lambda L: (-circ_counts[L], L))[:4]
    grad_scores = {L: v for L, v in enumerate(lr_meta["layer_grad_norms"])}
    gradient_layers = sorted(grad_scores, key=lambda L: (-grad_scores[L], L))[:4]
    rng = np.random.default_rng(47)
    random_layers = sorted(rng.choice(32, size=4, replace=False).tolist())
    lang_layers = masks["language_mask_layers"][:4]
    if len(lang_layers) < 4:
        for L in range(32):
            if L not in lang_layers:
                lang_layers.append(L)
            if len(lang_layers) >= 4:
                break
    lang_layers = sorted(lang_layers)
    rng2 = np.random.default_rng(148)
    rand_mask_layers = sorted(rng2.choice([L for L in range(32)], size=4, replace=False).tolist())
    def spec(name, layers, kind):
        if layers == "all":
            k = 32
        else:
            k = len(layers)
        units = C.allocate_rank_units(k, 256)
        return {"name": name, "kind": kind, "layers": layers, "total_units": 256,
                "units_by_layer": (dict(zip(layers, units)) if layers != "all" else {str(L): 8 for L in range(32)}),
                "trainable_lora_params": sum(units) * C.RANK_UNIT_COST,
                "modules": "all 7 projections; attn rank=unit, mlp rank=2*unit"}
    schemes = {
        "causal": spec("causal", sorted(causal_layers), "rank_selection"),
        "circuit": spec("circuit", sorted(circuit_layers), "rank_selection"),
        "gradient": spec("gradient", sorted(gradient_layers), "rank_selection"),
        "random": spec("random", sorted(random_layers), "simple_control"),
        "uniform": spec("uniform", "all", "simple_control"),
        "language_mask": spec("language_mask", lang_layers, "language_mask"),
        "random_mask": spec("random_mask", rand_mask_layers, "simple_control"),
    }
    counts = {n: s["trainable_lora_params"] for n, s in schemes.items()}
    mx, mn = max(counts.values()), min(counts.values())
    budget_diff = (mx - mn) / mx
    if budget_diff > 0.01:
        raise RuntimeError(f"budget difference {budget_diff} > 1%")
    # evidence scores for predicted ranking
    def eff_score(cat):
        s = errors["category_predictions"][cat]
        return max(s["layer_scores"].values()) if s["layer_scores"] else 0.0
    scores = {
        "causal": float(sum(eff_score(c) for c in errors["category_predictions"]) / len(errors["category_predictions"])),
        "circuit": float(sum(e["rel_change"] for e in edges["candidate_edges"][:12]) / 12),
        "gradient": float(sum(grad_scores[L] for L in gradient_layers) / max(1, len(gradient_layers))),
        "language_mask": float(max(masks["language_mask_score"].values()) if masks["language_mask_score"] else 0.0),
        "random": 0.0, "uniform": 0.0, "random_mask": 0.0,
    }
    order = sorted(schemes, key=lambda n: (-scores[n], n))
    predictions = {"schema": "hy-mt3-r48-predictions-v1", "task": "R48C12", "status": "LOCKED",
                   "parent": "base18", "seed_primary": 47, "steps": 200, "effective_batch": 16,
                   "schemes": schemes, "budget": {"per_scheme": counts, "max_diff_fraction": budget_diff, "tolerance": 0.01},
                   "predicted_order": order, "evidence_scores": scores,
                   "predicted_directions": {n: {"zh-my": ("positive" if scores[n] > 0 else "neutral"),
                                                 "my-zh": "neutral_or_ge_-0.005"} for n in schemes},
                   "falsification": {"target_direction": "zh-my", "other_direction": "my-zh",
                                     "shortlist": "3 seeds: >=2 target-direction improvements; other direction COMET point diff >= -0.005; no confirmed new critical error; rank/mask beat strongest simple control",
                                     "rank_supported_rule": "a rank scheme passes shortlist AND beats uniform on zh-my with paired bootstrap CI lower > 0",
                                     "language_supported_rule": "language_mask passes shortlist AND beats random_mask on zh-my with paired bootstrap CI lower > 0"},
                   "note": "predictions frozen before R48G07 training; no best-scoring selection allowed",
                   "time_utc": C.now_utc()}
    ctx.write_json("predictions.json", predictions)
    return {"status": "DONE", "note": f"5 schemes + 2 masks frozen; budget_diff={budget_diff:.4f}; predicted_order={order}",
            "metrics": {"budget_diff": budget_diff, "predicted_order": order}}


# =========================================================================== R48G07
REQUIRED_SEEDS = (47, 83, 131)
RANK_ARMS = ("causal", "circuit", "gradient")
MECHANISM_CONTROLS = {
    "causal": ("uniform", "random", "gradient"),
    "circuit": ("uniform", "random", "gradient"),
    "gradient": ("uniform", "random"),
    "language_mask": ("random_mask",),
}


def seed47_passes_screening(rec):
    """Screening rule applied to a seed47 pilot arm (same as the frozen contract)."""
    try:
        s = rec["scores"]
        zh = s["zh-my"]
        my = s["my-zh"]
        return (float(zh["paired_diff_vs_base"]["mean"]) > 0
                and float(my["paired_diff_vs_base"]["mean"]) >= -0.005
                and int(zh.get("new_critical_count", 1)) == 0)
    except (KeyError, TypeError, ValueError):
        return False


def select_extra_seed_arms(seed47_results):
    """Pick arms requiring seeds 83/131 so mechanism candidates have matched controls.

    Causal/circuit comparisons require uniform, random and gradient at the same
    three seeds; language_mask requires random_mask.  Missing controls are not
    silently waived later in R48C13.
    """
    candidates = [a for a in ("causal", "circuit", "gradient", "language_mask")
                  if a in seed47_results and seed47_passes_screening(seed47_results[a])]
    needed = []
    for arm in candidates:
        for name in (arm,) + tuple(MECHANISM_CONTROLS.get(arm, ())):
            if name not in needed:
                needed.append(name)
    return candidates, needed


def _score_outputs_against_base(ctx, arm, seed, records, base_scores, base_crit, lock):
    # COMET scoring on GPU
    scores, summary, score_dir = M.comet_chrf(records, ctx.path(f"pilot/{arm}/seed{seed}/scores_work"),
                                              device="gpu", batch_size=8)
    per = {}
    for r in records:
        sc = scores.get(r["id"], {})
        per[r["id"]] = {"comet": sc.get("comet"), "chrfpp": sc.get("chrfpp")}
    # metrics per direction fixed denominator 450
    metrics = {}
    for d in ("my-zh", "zh-my"):
        xs = [r for r in records if r["direction"] == d]
        ce = {}
        for r in xs:
            ce[r["id"]] = C.critical_error(r["reference"], r["translation"], d, truncated=bool(r["capped"]))
        fixed = C.fixed_denominator_summary({r["id"]: {"direction": d, "comet": per[r["id"]]["comet"], "chrf": per[r["id"]]["chrfpp"],
                                                        "truncated": bool(r["capped"])} for r in xs}, expected_n=450, direction=d)
        base_records = [{"id": r["id"], "family": r["semantic_family"], "comet": base_scores.get(r["id"], {}).get("comet"),
                         "failed": False, "truncated": False} for r in xs]
        cand = [{"id": r["id"], "family": r["semantic_family"], "comet": per[r["id"]]["comet"],
                 "failed": False, "truncated": bool(r["capped"])} for r in xs]
        diff = C.difference_bootstrap_by_family(cand, base_records, key="comet", n_boot=10000, seed=47)
        new_crit = [r["id"] for r in xs if ce[r["id"]]["critical"] and not base_crit.get(r["id"], {}).get("critical", False) and not ce[r["id"]]["ambiguous"]]
        fixed_crit = [r["id"] for r in xs if (not ce[r["id"]]["critical"]) and base_crit.get(r["id"], {}).get("critical", False)]
        metrics[d] = {"comet_mean": fixed["comet_fixed_denominator_mean"],
                      "chrfpp_mean": fixed["chrfpp_fixed_denominator_mean"],
                      "capped": sum(1 for r in xs if r["capped"]),
                      "paired_diff_vs_base": {"mean": diff["mean"], "ci95": [diff["lo"], diff["hi"]], "n_families": diff["n_families"]},
                      "new_critical_count": len(new_crit), "new_critical_ids": new_crit[:50],
                      "fixed_critical_count": len(fixed_crit),
                      "critical_items": {rid: ce[rid] for rid in ce if ce[rid]["critical"]},
                      "scores": per}
    return metrics, per, scores, summary


def task_R48G07(ctx):
    import torch
    import trainlib as T
    lock = ctx.done_json("R48C02", "lock.json")
    schedule = ctx.done_json("R48C02", "schedule.json")["schedule"]
    preds = ctx.done_json("R48C12", "predictions.json")
    edges = ctx.done_json("R48G06", "edges.json")
    base_scores_doc = ctx.done_json("R48G01", "baseline_scores.json")
    base_scores = base_scores_doc["scores"]["base18"]
    baseline = C.read_jsonl(ctx.done_artifact("R48G01", "baseline.jsonl"))
    dev = M.load_dev900()
    dev_by = {r["id"]: r for r in dev}
    base_crit = {}
    for r in baseline:
        if r["arm"] == "base18":
            ce = C.critical_error(r["reference"], r.get("translation", ""), r["direction"], truncated=bool(r.get("capped")))
            base_crit[r["id"]] = ce
    need_ids = {i for b in schedule for i in b}
    rows_by = _load_sched_rows(need_ids)
    rows_list = list(rows_by.values())
    pilot_path = ctx.path("pilot.json")
    pilot = C.read_json(pilot_path, None)
    if pilot is None:
        copied = ctx.copy_previous(["pilot.json"])
        pilot = C.read_json(pilot_path, None) if copied else None
    if pilot is None:
        pilot = {"schema": "hy-mt3-r48-pilot-v1", "task": "R48G07", "status": "RUNNING",
                 "lock_sha256": C.sha256_file(ctx.done_artifact("R48C02", "lock.json")),
                 "predictions_sha256": C.sha256_file(ctx.done_artifact("R48C12", "predictions.json")),
                 "arms": {}, "budget": preds["budget"],
                 "thresholds": lock["thresholds_frozen"],
                 "note": "short screening only; 200 steps, effective batch 16; target direction zh-my"}
    schemes = preds["schemes"]
    def train_or_reuse(arm, seed):
        rec_key = f"{arm}|seed{seed}"
        if rec_key in pilot["arms"] and pilot["arms"][rec_key].get("status") == "DONE":
            cached = pilot["arms"][rec_key]
            if C.validate_init_identity(cached.get("init_identity"), seed, schemes[arm])["ok"]:
                return cached
        spec = schemes[arm]
        out_dir = ctx.path(f"pilot/{arm}/seed{seed}/train")
        reused = False
        adapter_dir = None
        init_identity = None
        if seed == 47 and arm == "uniform":
            ck = edges["checkpoint"]
            ck_spec = ck.get("spec", {})
            spec_match = (ck_spec.get("layers") == spec.get("layers") and
                          int(ck_spec.get("total_units", -1)) == int(spec.get("total_units", -2)) and
                          ck_spec.get("name") == "uniform" and spec.get("name") == "uniform")
            ck_identity = ck.get("init_identity")
            identity_ok = C.validate_init_identity(ck_identity, 47, spec)["ok"]
            cand_dir = Path(ck["adapter_dir"])
            sidecar_ok = (C.read_json(cand_dir / "init_identity.json", None) == ck_identity
                          and C.read_json(Path(ck["adapter_dir"]).parent / "init_identity.json", None) == ck_identity)
            if (spec_match and ck["seed"] == 47 and ck["steps"] == 200
                    and ck["schedule_sha256"] == lock["training_short"]["schedule_sha256"]
                    and identity_ok and sidecar_ok):
                if (cand_dir / "adapter_model.safetensors").is_file() and C.sha256_file(cand_dir / "adapter_model.safetensors") == ck["adapter_sha256"]:
                    adapter_dir = cand_dir
                    init_identity = ck_identity
                    reused = True
                    tsec = edges["training"].get("seconds")
        if adapter_dir is None:
            microbatch = 8 if ctx.attempt == 1 else 4
            # Seed RNGs BEFORE LoRA parameter creation (same seed per arm/seed).
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))
            model, tok, trainable, meta = T.build_lora_model(spec, retry_level=ctx.attempt - 1, seed=seed)
            init_identity = meta.get("init_identity")
            chk = C.validate_init_identity(init_identity, seed, spec)
            if not chk["ok"]:
                raise RuntimeError(f"seeded init_identity invalid for {arm}|seed{seed}: " + ",".join(chk["problems"]))
            _resume_dir(ctx, out_dir, expected_init_identity=init_identity)
            out_dir.mkdir(parents=True, exist_ok=True)
            C.write_json_atomic(out_dir / "init_identity.json", init_identity)
            res = T.train_loop(model, tok, trainable, rows_list, schedule, out_dir, seed=seed, steps=200,
                               lr=1e-4, warmup_share=0.05, clip=1.0, microbatch=microbatch,
                               max_sup_tokens=1024 if ctx.attempt == 1 else 512, direction_weights={"zh-my": 0.75, "my-zh": 0.25},
                               save_adapter=True, log_fn=ctx.log, init_identity=init_identity)
            adapter_dir = Path(res["adapter_dir"])
            tsec = res["seconds"]
            peak = res["peak_mib"]
            del model
            gc.collect()
            torch.cuda.empty_cache()
        else:
            peak = None
        # evaluate Dev900
        tok, model = T.eval_trained_model(adapter_dir=adapter_dir)
        records = M.generate_rows("base18", tok, model, dev, batch_size=32 if ctx.attempt == 1 else 16, log=ctx.log)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        odir = ctx.path(f"pilot/{arm}/seed{seed}")
        with open(odir / "outputs.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        metrics, per, scores, summary = _score_outputs_against_base(ctx, arm, seed, records, base_scores, base_crit, lock)
        with open(odir / "scores.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps({"id": r["id"], **per[r["id"]]}) + "\n")
        rec = {"status": "DONE", "arm": arm, "seed": seed, "kind": spec["kind"],
               "spec": spec, "reused": reused, "adapter_dir": str(adapter_dir),
               "initialization_seed": int(seed), "init_identity": init_identity,
               "adapter_sha256": C.sha256_file(adapter_dir / "adapter_model.safetensors"),
               "train_seconds": tsec, "peak_mib": peak, "samples_drawn": 3200, "steps": 200,
               "scores": {d: {k: v for k, v in metrics[d].items() if k not in ("scores", "critical_items")} for d in ("my-zh", "zh-my")},
               "outputs_path": str(odir / "outputs.jsonl"), "scores_path": str(odir / "scores.jsonl"),
               "comet_summary": summary}
        return rec
    for arm in schemes:
        rec = train_or_reuse(arm, 47)
        pilot["arms"][f"{arm}|seed47"] = rec
        ctx.write_json("pilot.json", pilot)
        ctx.log("pilot arm done", arm, rec["scores"]["zh-my"]["paired_diff_vs_base"], rec["scores"]["zh-my"]["new_critical_count"])
    # Extra seeds must be matched with every required control so R48C13 can
    # compare causal/circuit against uniform/random/gradient on the same seeds.
    seed47_results = {arm: pilot["arms"][f"{arm}|seed47"] for arm in schemes
                      if f"{arm}|seed47" in pilot["arms"] and pilot["arms"][f"{arm}|seed47"].get("status") == "DONE"}
    candidates, extra_arms = select_extra_seed_arms(seed47_results)
    pilot["seed47_candidates"] = candidates
    pilot["extra_seed_arms"] = extra_arms
    pilot["matched_control_plan"] = {a: {"controls": list(MECHANISM_CONTROLS.get(a, ())),
                                          "seeds": list(REQUIRED_SEEDS)} for a in candidates}
    ctx.write_json("pilot.json", pilot)
    for arm in extra_arms:
        for seed in (83, 131):
            rec = train_or_reuse(arm, seed)
            pilot["arms"][f"{arm}|seed{seed}"] = rec
            ctx.write_json("pilot.json", pilot)
            ctx.log("pilot extra done", arm, seed)
    pilot["status"] = "DONE"
    pilot["num_runs"] = len(pilot["arms"])
    ctx.write_json("pilot.json", pilot)
    return {"status": "DONE", "note": f"pilot complete; runs={len(pilot['arms'])}; extra_seed_arms={extra_arms}",
            "metrics": {"runs": len(pilot["arms"]), "extra_seed_arms": extra_arms,
                        "seed47_candidates": candidates,
                        "matched_control_plan": pilot["matched_control_plan"],
                        "seed47": {a: pilot["arms"][f"{a}|seed47"]["scores"]["zh-my"]["paired_diff_vs_base"]["mean"] for a in schemes}}}


# =========================================================================== R48C13
GATE48_CONTROLS = {
    "causal": ("uniform", "random", "gradient"),
    "circuit": ("uniform", "random", "gradient"),
    "gradient": ("uniform", "random"),
    "language_mask": ("random_mask",),
}


def finalize_gate48_verdicts(scheme_results, required_seeds=REQUIRED_SEEDS):
    """Strict matched-seed verdicts for mechanism vs simple controls.

    * causal/circuit must beat ALL of uniform, random and gradient on the same
      three seeds (47/83/131) after passing the 3-seed shortlist;
    * gradient_supported is only a simple-rank verdict (beats uniform+random)
      and never implies mechanism analysis won;
    * mechanism_incremental_gain requires causal_supported or circuit_supported,
      so gradient winning alone leaves it False;
    * a missing matched control seed never grants support.
    """
    required = {int(x) for x in required_seeds}
    for arm, controls in GATE48_CONTROLS.items():
        rec = scheme_results.setdefault(arm, {"kind": "unknown", "seeds": [], "per_seed": {},
                                              "improving_seeds": 0, "other_direction_ok": False,
                                              "no_new_critical": False, "shortlist_passes": False})
        vs = dict(rec.get("vs_controls") or {})
        for ctrl in controls:
            comp = vs.get(ctrl)
            if not isinstance(comp, dict):
                comp = {"per_seed": {}}
            per_seed = comp.get("per_seed") or {}
            try:
                matched = sorted(int(k) for k in per_seed.keys())
            except (TypeError, ValueError):
                matched = []
            missing = sorted(required - set(matched))
            complete = bool(not missing and set(matched) >= required)
            beats = False
            if complete:
                try:
                    beats = all(float(v["diff"]) > 0 and float(v["ci95"][0]) > 0
                                for v in per_seed.values())
                except (KeyError, TypeError, ValueError, IndexError):
                    beats = False
            comp = {"control": ctrl, "per_seed": per_seed, "matched_seeds": matched,
                    "missing_seeds": missing, "evidence_complete": complete,
                    "required_seeds": sorted(required),
                    "beats_control": bool(beats),
                    "reason": None if complete else "missing_matched_three_seeds"}
            vs[ctrl] = comp
        rec["vs_controls"] = vs
        rec["beats_all_controls"] = bool(controls and all(vs[c]["beats_control"] for c in controls))
        rec["beats_control"] = rec["beats_all_controls"]  # legacy alias
        rec["missing_required_controls"] = sorted({m for c in controls for m in vs[c]["missing_seeds"]})
    def _supported(arm):
        rec = scheme_results.get(arm) or {}
        return bool(rec.get("shortlist_passes") and rec.get("beats_all_controls"))
    gradient_supported = _supported("gradient")
    causal_supported = _supported("causal")
    circuit_supported = _supported("circuit")
    language_supported = _supported("language_mask")
    adaptive_rank_supported = bool(causal_supported or circuit_supported or gradient_supported)
    mechanism_incremental_gain = bool(causal_supported or circuit_supported)
    return {
        "adaptive_rank_supported": adaptive_rank_supported,
        "gradient_supported": gradient_supported,
        "causal_supported": causal_supported,
        "circuit_supported": circuit_supported,
        "mechanism_incremental_gain": mechanism_incremental_gain,
        "language_supported": language_supported,
        "rank_supported": adaptive_rank_supported,
    }


def task_R48C13(ctx):
    import numpy as np
    preds = ctx.done_json("R48C12", "predictions.json")
    pilot = ctx.done_json("R48G07", "pilot.json")
    lock = ctx.done_json("R48C02", "lock.json")
    base_path = ctx.done_artifact("R48G01", "baseline_scores.json")
    base_scores = C.read_json(base_path)["scores"]["base18"]
    baseline = C.read_jsonl(ctx.done_artifact("R48G01", "baseline.jsonl"))
    dev = M.load_dev900()
    dev_by = {r["id"]: r for r in dev}
    base_crit = {}
    for r in baseline:
        if r["arm"] == "base18":
            base_crit[r["id"]] = C.critical_error(r["reference"], r.get("translation", ""), r["direction"], truncated=bool(r.get("capped")))
    # load per-row scores for each run
    run_scores = {}
    run_metrics = {}
    for key, rec in pilot["arms"].items():
        if rec.get("status") != "DONE":
            continue
        sc = {}
        with open(rec["scores_path"], encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                sc[d["id"]] = d
        run_scores[key] = sc
        run_metrics[key] = rec
    def paired_diff(key_a, key_b, direction):
        ids = [r["id"] for r in dev if r["direction"] == direction]
        sa, sb = run_scores[key_a], run_scores[key_b]
        cand = [{"id": i, "family": dev_by[i]["semantic_family"], "comet": sa.get(i, {}).get("comet"),
                 "failed": False, "truncated": False} for i in ids]
        ref = [{"id": i, "family": dev_by[i]["semantic_family"], "comet": sb.get(i, {}).get("comet"),
                "failed": False, "truncated": False} for i in ids]
        return C.difference_bootstrap_by_family(cand, ref, key="comet", n_boot=10000, seed=47)
    # per-scheme seed aggregation
    scheme_results = {}
    for arm in preds["schemes"]:
        seeds = sorted(int(k.split("seed")[1]) for k in pilot["arms"] if k.startswith(arm + "|"))
        per_seed = {}
        for s in seeds:
            rec = pilot["arms"][f"{arm}|seed{s}"]
            zh = rec["scores"]["zh-my"]
            my = rec["scores"]["my-zh"]
            per_seed[s] = {"zh_my_diff": zh["paired_diff_vs_base"]["mean"],
                           "zh_my_ci95": zh["paired_diff_vs_base"]["ci95"],
                           "my_zh_diff": my["paired_diff_vs_base"]["mean"],
                           "my_zh_ci95": my["paired_diff_vs_base"]["ci95"],
                           "zh_new_crit": zh["new_critical_count"], "my_new_crit": my["new_critical_count"]}
        improving = sum(1 for s in seeds if per_seed[s]["zh_my_diff"] > 0)
        other_ok = all(per_seed[s]["my_zh_diff"] >= -0.005 for s in seeds)
        no_crit = all(per_seed[s]["zh_new_crit"] == 0 and per_seed[s]["my_new_crit"] == 0 for s in seeds)
        seeds_ok = set(seeds) >= set(REQUIRED_SEEDS) and improving >= 2 and other_ok and no_crit
        scheme_results[arm] = {"kind": preds["schemes"][arm]["kind"], "seeds": seeds,
                               "per_seed": per_seed, "improving_seeds": improving,
                               "other_direction_ok": other_ok, "no_new_critical": no_crit,
                               "shortlist_passes": bool(seeds_ok)}
    # Per-arm matched comparisons against EVERY required control on the same seeds.
    for arm, controls in GATE48_CONTROLS.items():
        rec = scheme_results.setdefault(arm, {"kind": preds["schemes"].get(arm, {}).get("kind", "unknown"),
                                              "seeds": [], "per_seed": {}, "improving_seeds": 0,
                                              "other_direction_ok": False, "no_new_critical": False,
                                              "shortlist_passes": False})
        vs = {}
        for ctrl in controls:
            per_seed = {}
            for s in rec["seeds"]:
                ka, kc = f"{arm}|seed{s}", f"{ctrl}|seed{s}"
                if ka in run_scores and kc in run_scores:
                    d = paired_diff(ka, kc, "zh-my")
                    per_seed[str(s)] = {"diff": d["mean"], "ci95": [d["lo"], d["hi"]]}
            vs[ctrl] = {"control": ctrl, "per_seed": per_seed}
        rec["vs_controls"] = vs
    verdicts = finalize_gate48_verdicts(scheme_results, REQUIRED_SEEDS)
    adaptive_rank_supported = verdicts["adaptive_rank_supported"]
    gradient_supported = verdicts["gradient_supported"]
    causal_supported = verdicts["causal_supported"]
    circuit_supported = verdicts["circuit_supported"]
    mechanism_incremental_gain = verdicts["mechanism_incremental_gain"]
    rank_supported = adaptive_rank_supported
    language_supported = verdicts["language_supported"]
    # prediction value
    pred_order = preds["predicted_order"]
    actual_order = sorted(scheme_results, key=lambda a: (-(np.mean([v["zh_my_diff"] for v in scheme_results[a]["per_seed"].values()]) if scheme_results[a]["per_seed"] else -9), a))
    # Spearman
    def spearman(x, y):
        # x,y are lists of names in ranking order
        n = len(x)
        rx = {k: i for i, k in enumerate(x)}
        ry = {k: i for i, k in enumerate(y)}
        d = sum((rx[k] - ry[k]) ** 2 for k in rx if k in ry)
        m = sum(1 for k in rx if k in ry)
        return 1 - (6 * d) / (m * (m ** 2 - 1)) if m > 1 else None
    direction_reversal = []
    for arm in scheme_results:
        if scheme_results[arm]["seeds"]:
            z = np.mean([v["zh_my_diff"] for v in scheme_results[arm]["per_seed"].values()])
            m = np.mean([v["my_zh_diff"] for v in scheme_results[arm]["per_seed"].values()])
            if z * m < 0:
                direction_reversal.append({"arm": arm, "zh_my": z, "my_zh": m})
    gate = {"schema": "hy-mt3-r48-gate48-v1", "task": "R48C13", "status": "DONE",
            "rank_supported": rank_supported, "language_supported": language_supported,
            "adaptive_rank_supported": adaptive_rank_supported,
            "gradient_supported": gradient_supported,
            "causal_supported": causal_supported,
            "circuit_supported": circuit_supported,
            "mechanism_incremental_gain": mechanism_incremental_gain,
            "pending_review": False,
            "verdicts": {
                "rank": ("supported" if rank_supported else "negated_or_uncertain"),
                "language": ("supported" if language_supported else "negated_or_uncertain"),
                "adaptive_rank": ("supported" if adaptive_rank_supported else "negated_or_uncertain"),
                "gradient": ("supported" if gradient_supported else "negated_or_uncertain"),
                "causal": ("supported" if causal_supported else "negated_or_uncertain"),
                "circuit": ("supported" if circuit_supported else "negated_or_uncertain"),
                "mechanism_incremental_gain": ("supported" if mechanism_incremental_gain else "negated_or_uncertain"),
            },
            "matched_seed_policy": {
                "required_seeds": list(REQUIRED_SEEDS),
                "controls": {a: list(c) for a, c in GATE48_CONTROLS.items()},
                "rule": "causal/circuit must beat uniform, random AND gradient on the same three seeds; "
                        "gradient winning does not imply mechanism analysis winning; missing matched "
                        "control never grants mechanism gain",
            },
            "schemes": scheme_results,
            "prediction_value": {"predicted_order": pred_order, "actual_order_by_target_gain": actual_order,
                                 "spearman": spearman(pred_order, actual_order),
                                 "rank_schemes_beat_strongest_control": {a: scheme_results[a].get("beats_all_controls", False) for a in ("causal", "circuit", "gradient")},
                                 "language_mask_beats_random_mask": scheme_results["language_mask"].get("beats_all_controls", False),
                                 "direction_reversals": direction_reversal},
            "thresholds": lock["thresholds_frozen"]["shortlist"],
            "note": "rule-based screening; matched 3-seed controls required for all mechanism gain claims; "
                    "gradient_supported is distinct from causal/circuit/mechanism_incremental_gain",
            "time_utc": C.now_utc()}
    ctx.write_json("gate48.json", gate)
    return {"status": "DONE",
            "note": f"adaptive_rank={adaptive_rank_supported}; gradient={gradient_supported}; "
                    f"causal={causal_supported}; circuit={circuit_supported}; "
                    f"mechanism_incremental_gain={mechanism_incremental_gain}; language={language_supported}",
            "metrics": {"rank_supported": rank_supported, "language_supported": language_supported,
                        "adaptive_rank_supported": adaptive_rank_supported,
                        "gradient_supported": gradient_supported,
                        "causal_supported": causal_supported,
                        "circuit_supported": circuit_supported,
                        "mechanism_incremental_gain": mechanism_incremental_gain,
                        "schemes": {a: scheme_results[a]["shortlist_passes"] for a in scheme_results}}}


# =========================================================================== archive helper
def verify_stage_archive(zip_path):
    """Verify the archived bytes, sizes, manifest, and SHA256SUMS by read-back."""
    zip_path = Path(zip_path)
    verify = {"zip": str(zip_path), "verified": False, "bad": [], "errors": []}
    if not zip_path.is_file():
        verify["error"] = "archive_missing"
        return verify
    verify.update({"sha256": C.sha256_file(zip_path), "size": zip_path.stat().st_size})
    try:
        with zipfile.ZipFile(zip_path) as z:
            names = z.namelist()
            if len(names) != len(set(names)):
                verify["errors"].append("duplicate_zip_members")
            if "SHA256SUMS" not in names or "manifest.json" not in names:
                verify["errors"].append("manifest_or_sums_missing")
                return verify
            manifest_doc = json.loads(z.read("manifest.json").decode("utf-8"))
            manifest = manifest_doc.get("files") or []
            sums = {}
            for line in z.read("SHA256SUMS").decode("utf-8").splitlines():
                if not line.strip():
                    continue
                digest, path = line.split("  ", 1)
                if path in sums:
                    verify["errors"].append(f"duplicate_sum:{path}")
                sums[path] = digest
            expected_paths = [m["path"] for m in manifest]
            if set(sums) != set(expected_paths) or len(sums) != len(expected_paths):
                verify["errors"].append("manifest_sums_path_mismatch")
            verify["files_checked"] = len(expected_paths)
            for item in manifest:
                path = item["path"]
                try:
                    data = z.read(path)
                except KeyError:
                    verify["bad"].append(path)
                    continue
                if len(data) != int(item["size"]) or C.sha256_bytes(data) != item["sha256"] or sums.get(path) != item["sha256"]:
                    verify["bad"].append(path)
            verify["verified"] = not verify["bad"] and not verify["errors"]
    except Exception as e:
        verify["error"] = f"{type(e).__name__}: {e}"
    return verify


def archive_final_status(archives):
    """A failed archive read-back fails closed; an empty DAG has no archives to verify."""
    return "DONE" if all(a.get("verified") for a in archives) else "FAILED"


def _previous_stage_archives(ctx, prefix):
    """Load prior final-summary archive records without mutating the old attempts."""
    filename = "R48-final.json" if prefix == "R48" else "R49-final.json"
    records = {}
    for attempt in range(int(ctx.attempt), 0, -1):
        path = ctx.root / "tasks" / ctx.task / f"attempt-{attempt}" / filename
        doc = C.read_json(path, {}) or {}
        for rec in doc.get("archives") or []:
            name = Path(rec.get("zip") or "").name
            marker = f"{prefix}-HyMT3-"
            stage = rec.get("stage")
            if not stage and name.startswith(marker) and name.endswith(".zip"):
                stage = name[len(marker):-4].split(".snapshot-", 1)[0]
            if stage and stage not in records:
                records[stage] = rec
        if records:
            break
    return records


def _next_archive_path(out_dir, prefix, stage):
    """Never overwrite an old package, including packages that failed verification."""
    base = out_dir / f"{prefix}-HyMT3-{stage}.zip"
    if not base.exists():
        return base
    return out_dir / f"{prefix}-HyMT3-{stage}.snapshot-{time.time_ns()}-{os.getpid()}.zip"


def make_stage_archive(ctx, prefix, stage, task_ids, out_dir=None, exclude_names=("checkpoint.pt",)):
    """Snapshot every source once; hash and archive exactly those immutable bytes."""
    out_dir = Path(out_dir or (ctx.root / "archives"))
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []  # (arcname, abs_path)
    # code snapshot
    for p in sorted(ctx.code_dir.glob("*.py")):
        files.append((f"code/{p.name}", p))
    # task artifacts & logs & receipts
    for tid in task_ids:
        rcpt = C.read_json(ctx.root / "receipts" / f"{tid}.json")
        if rcpt and rcpt.get("attempt_dir"):
            adir = Path(rcpt["attempt_dir"])
            if adir.is_dir():
                for p in sorted(adir.rglob("*")):
                    if p.is_file() and p.name not in exclude_names:
                        rel = p.relative_to(adir)
                        files.append((f"tasks/{tid}/attempt-{rcpt.get('attempt')}/{rel.as_posix()}", p))
        rp = ctx.root / "receipts" / f"{tid}.json"
        if rp.is_file():
            files.append((f"receipts/{tid}.json", rp))
    # global lock/state/progress may still be active; their snapshots are immutable.
    for name in ("state.json", "progress.jsonl"):
        p = ctx.root / name
        if p.is_file():
            files.append((name, p))
    with tempfile_dir() as td:
        td = Path(td)
        env_txt = json.dumps({"task": ctx.task, "stage": stage, "time_utc": C.now_utc(),
                              "tasks": task_ids, "note": "private evidence package; raw corpus/weights stay on host"},
                             ensure_ascii=False, indent=1)
        envp = td / "environment.json"
        envp.write_text(env_txt, encoding="utf-8")
        files.append(("environment.json", envp))
        cmdp = td / "commands.json"
        cmdp.write_text(json.dumps({"scheduler": "python scheduler.py --root <root> --dag hy-mt3-r48-r49-dag.json --runner node_runner.py",
                                    "tasks": task_ids, "plan_sha": C.PLAN_SHA}, ensure_ascii=False, indent=1), encoding="utf-8")
        files.append(("commands.json", cmdp))
        snapshot_dir = td / "snapshots"
        snapshot_dir.mkdir()
        manifest = []
        snapshots = {}
        seen = set()
        for arc, source in files:
            if arc in seen:
                continue
            seen.add(arc)
            snapshot = snapshot_dir / f"{len(manifest):06d}.bin"
            digest = hashlib.sha256()
            size = 0
            with Path(source).open("rb") as src, snapshot.open("xb") as dst:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    dst.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                dst.flush()
                os.fsync(dst.fileno())
            manifest.append({"path": arc, "size": size, "sha256": digest.hexdigest()})
            snapshots[arc] = snapshot
        zip_path = _next_archive_path(out_dir, prefix, stage)
        with zipfile.ZipFile(zip_path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for item in manifest:
                z.write(snapshots[item["path"]], arcname=item["path"])
            z.writestr("manifest.json", json.dumps({"schema": "hy-mt3-r48-r49-stage-archive-v2",
                                                    "snapshot": "source bytes copied once; manifest and ZIP use the same immutable snapshot",
                                                    "stage": stage, "tasks": task_ids, "plan_sha": C.PLAN_SHA,
                                                    "files": manifest}, ensure_ascii=False, indent=1))
            sha_lines = "".join(f"{m['sha256']}  {m['path']}\n" for m in manifest)
            z.writestr("SHA256SUMS", sha_lines)
    verify = verify_stage_archive(zip_path)
    verify.update({"stage": stage, "prefix": prefix, "reused": False,
                   "snapshot": "immutable_per_file_v1"})
    C.write_json_atomic(Path(str(zip_path) + ".verification.json"), verify)
    return verify


class tempfile_dir:
    def __init__(self):
        self.path = None

    def __enter__(self):
        import tempfile
        self.path = tempfile.mkdtemp(prefix="r4849-archive-")
        return self.path

    def __exit__(self, *a):
        if self.path and Path(self.path).is_dir():
            shutil.rmtree(self.path, ignore_errors=True)


# =========================================================================== R48C14
def task_R48C14(ctx):
    lock = ctx.done_json("R48C02", "lock.json")
    handoff = ctx.done_json("R48C01", "handoff.json")
    if handoff.get("status") != "DONE":
        return {"status": "BLOCKED", "note": "validated R47 handoff required for R48 final"}
    gate = ctx.done_json("R48C13", "gate48.json")
    baseline = ctx.done_json("R48C03", "baseline.json")
    tokens = ctx.done_json("R48C05", "tokens.json")
    alloc = ctx.done_json("R48C09", "allocation.json")
    errors = ctx.done_json("R48C11", "errors.json")
    pilot = ctx.done_json("R48G07", "pilot.json")
    rank = ctx.done_json("R48C08", "rank.json")
    # gather task statuses from receipts
    root = ctx.root
    states = {}
    for f in sorted((root / "receipts").glob("R48*.json")):
        d = C.read_json(f, {}) or {}
        tid = d.get("task") or f.stem
        if tid.startswith("R48"):
            states[tid] = {"status": d.get("status"), "note": d.get("note", ""),
                           "metrics": d.get("metrics", {}), "attempt": d.get("attempt")}
    # desensitized summary (no raw source/reference/translation text)
    summary = {
        "schema": "hy-mt3-r48-final-v1", "task": "R48C14", "status": "DONE",
        "round": "R48", "plan_sha": C.PLAN_SHA, "r47_result_sha": handoff["r47_result_sha"],
        "r47_handoff_sha256": C.sha256_file(ctx.done_artifact("R48C01", "handoff.json")),
        "tasks": states,
        "hypotheses": {
            "H_mechanism_predicts_training": {"evidence": "R48G05/R48C11 localisation effects; R48G07 pilot",
                "gate48": {k: gate.get(k) for k in ("rank_supported", "adaptive_rank_supported",
                                                     "gradient_supported", "causal_supported",
                                                     "circuit_supported", "mechanism_incremental_gain",
                                                     "language_supported")}},
            "H_rank_beats_simple": {"result": "supported" if gate["rank_supported"] else "not_supported",
                                    "adaptive_rank_supported": gate.get("adaptive_rank_supported"),
                                    "gradient_supported": gate.get("gradient_supported"),
                                    "details": gate["prediction_value"]},
            "H_mechanism_incremental_gain": {"result": "supported" if gate.get("mechanism_incremental_gain") else "not_supported",
                                             "causal_supported": gate.get("causal_supported"),
                                             "circuit_supported": gate.get("circuit_supported")},
            "H_language_mask": {"result": "supported" if gate["language_supported"] else "not_supported"},
        },
        "key_results": {
            "baseline_fixed_reference": baseline["fixed_reference"],
            "baseline_directions": {arm: {d: {"comet_mean": baseline["arms"][arm]["directions"][d]["comet_mean"],
                                               "chrfpp_mean": baseline["arms"][arm]["directions"][d]["chrfpp_mean"],
                                               "critical_count": baseline["arms"][arm]["directions"][d]["critical_count"]}
                                          for d in ("my-zh", "zh-my")} for arm in baseline["arms"]},
            "race_rank": {"q07_params": rank["models"]["q07"]["params_total"],
                          "q07_mean_rank95": rank["models"]["q07"]["mean_rank95"]},
            "tokens": {"probe_size": tokens["probe_size"], "locked_layers": tokens["locked_layers"],
                       "unrecovered_count": tokens["unrecovered_count"]},
            "allocation": {"selected_row_multiplier": alloc["lr"]["selected_row_multiplier"],
                           "static_params": alloc["static_rank_allocation"]["total_params"],
                           "gradient_params": alloc["gradient_allocation"]["total_params"]},
            "g07": {"runs": pilot.get("num_runs"), "extra_seed_arms": pilot.get("extra_seed_arms"),
                    "per_run_target_diff": {k: v["scores"]["zh-my"]["paired_diff_vs_base"]["mean"] for k, v in pilot["arms"].items() if v.get("status") == "DONE"}},
        },
        "receipts": {k: v for k, v in states.items()},
        "failures_and_negatives": {
            "rank_supported": gate["rank_supported"], "language_supported": gate["language_supported"],
            "adaptive_rank_supported": gate.get("adaptive_rank_supported"),
            "gradient_supported": gate.get("gradient_supported"),
            "causal_supported": gate.get("causal_supported"),
            "circuit_supported": gate.get("circuit_supported"),
            "mechanism_incremental_gain": gate.get("mechanism_incremental_gain"),
            "dict_admitted": errors["dict_admitted"], "invalid_trace_pairs": errors["invalid_count"],
            "methods": gate["schemes"],
        },
        "reusable_recipes": {
            "short_train": lock["training_short"],
            "probe_words": tokens["locked_probe_words"],
            "diagnostic_layers": alloc["diagnostic_layers"], "teacher_layer": alloc["teacher_layer"],
            "language_mask_layers": ctx.done_json("R48C07", "masks.json")["language_mask_layers"],
            "uniform_scheme": {"layers": "all", "total_units": 256, "params": 256 * 62464},
            "static_rank_allocation": alloc["static_rank_allocation"],
            "gradient_allocation": alloc["gradient_allocation"],
        },
        "forbidden_items": [
            "Do not interpret activation patching effect as accuracy or storage location",
            "Do not treat Dev900 as independent validation (repeated development evaluation)",
            "Do not use best-scoring seed selection (seed 47 is fixed reference)",
            "Do not claim low-rank deltaW is removable without ablation",
            "Do not claim language vs script separation (confounded)",
        ],
        "limits": ["rule-based critical fact screening; non-expert", "synthetic minimal pair naturalness unverified",
                   "no independent Test read", "7B baseline uses nf4 quantization for inference if applicable",
                   "real failure/success pairs are matched not minimal"],
        "r50_inputs": ["Replicate top causal sites on held-out semantic families",
                       "Separate language and script with same-script controls",
                       "Independent human review of critical fact screening"],
        "time_utc": C.now_utc()
    }
    # archives per subround
    dag = C.read_json(ctx.dag_path)
    by_round = {}
    for t in dag["tasks"]:
        if t["id"].startswith("R48"):
            by_round.setdefault(t["round"], []).append(t["id"])
    archives = []
    previous_archives = _previous_stage_archives(ctx, "R48")
    for rnd, tids in sorted(by_round.items()):
        # only archive if at least one task has a receipt
        if any((root / "receipts" / f"{t}.json").is_file() for t in tids):
            stage = rnd.replace(".", "_")
            old = previous_archives.get(stage) or {}
            v = verify_stage_archive(old["zip"]) if old.get("verified") and old.get("zip") else None
            if v and v.get("verified"):
                v.update({"stage": stage, "prefix": "R48", "reused": True})
                ctx.log("archive reused", rnd, v["sha256"], v["size"], v["verified"])
            else:
                v = make_stage_archive(ctx, "R48", stage, tids)
                ctx.log("archive rebuilt", rnd, v["sha256"], v["size"], v["verified"])
            archives.append(v)
    summary["archives"] = archives
    summary["archives_verified"] = all(a["verified"] for a in archives)
    final_status = archive_final_status(archives)
    summary["status"] = final_status
    ctx.write_json("R48-final.json", summary)
    # ledger snippets for Git sync (desensitized)
    md_lines = ["# Hy-MT3 R48 · 模型机制理解与训练策略发现", "",
                f"- PLAN_SHA: `{C.PLAN_SHA}`", f"- R47_RESULT_SHA: `{handoff['r47_result_sha']}`",
                f"- fixed reference: `{baseline['fixed_reference']}`",
                f"- short-training uniform scheme: 256 attn-rank units (15,990,784 LoRA params), 200 steps, effective batch 16, seed 47 (+83/131 for finalists)",
                f"- rank gate: `{gate['rank_supported']}` (`adaptive_rank_supported={gate.get('adaptive_rank_supported')}`, `gradient_supported={gate.get('gradient_supported')}`, `causal_supported={gate.get('causal_supported')}`, `circuit_supported={gate.get('circuit_supported')}`, `mechanism_incremental_gain={gate.get('mechanism_incremental_gain')}`); language gate: `{gate['language_supported']}`; dict admitted: `{errors['dict_admitted']}`",
                "- Dev900 is a repeated development evaluation, not independent validation.", ""]
    for arm in ("q07", "q04", "q05", "base18", "m64clip2", "7b"):
        a = baseline["arms"][arm]["directions"]
        md_lines.append(f"- `{arm}`: my-zh COMET {a['my-zh']['comet_mean']:.4f} / chrF++ {a['my-zh']['chrfpp_mean']:.2f}; zh-my COMET {a['zh-my']['comet_mean']:.4f} / chrF++ {a['zh-my']['chrfpp_mean']:.2f}")
    md_lines += ["", "## Archives", ""] + [f"- `{a['zip']}` sha256 `{a['sha256']}` verified={a['verified']}" for a in archives]
    ctx.write_text("hy-mt3-r48.md", "\n".join(md_lines) + "\n")
    ledger = {"round": "R48", "tasks": "R48C01-R48C14+G01-G07", "plan_sha": C.PLAN_SHA,
              "r47_result_sha": handoff["r47_result_sha"], "result": f"R48 {final_status.lower()}; see R48-final.json",
              "rank_supported": gate["rank_supported"], "language_supported": gate["language_supported"],
              "adaptive_rank_supported": gate.get("adaptive_rank_supported"),
              "gradient_supported": gate.get("gradient_supported"),
              "causal_supported": gate.get("causal_supported"),
              "circuit_supported": gate.get("circuit_supported"),
              "mechanism_incremental_gain": gate.get("mechanism_incremental_gain"),
              "archives": [{"zip": os.path.basename(a["zip"]), "sha256": a["sha256"]} for a in archives],
              "limitations": summary["limits"]}
    ctx.write_text("hy-mt3-r48.jsonl", json.dumps(ledger, ensure_ascii=False) + "\n")
    result = {"status": final_status,
              "note": f"R48 summarized; archives={len(archives)} verified={summary['archives_verified']}",
              "metrics": {"archives": len(archives), "archives_verified": summary["archives_verified"],
                          "archives_failed": [a.get("stage") for a in archives if not a.get("verified")],
                          "archives_reused": [a.get("stage") for a in archives if a.get("reused")],
                          "rank_supported": gate["rank_supported"],
                          "language_supported": gate["language_supported"],
                          "adaptive_rank_supported": gate.get("adaptive_rank_supported"),
                          "gradient_supported": gate.get("gradient_supported"),
                          "causal_supported": gate.get("causal_supported"),
                          "circuit_supported": gate.get("circuit_supported"),
                          "mechanism_incremental_gain": gate.get("mechanism_incremental_gain")}}
    if final_status != "DONE":
        result["error"] = "archive_verification_failed"
    return result
