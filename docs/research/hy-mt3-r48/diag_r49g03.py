#!/usr/bin/env python3
"""Read-only functional diagnostics for R49G03 (new-token rows).

This module never edits historical task attempts, scores, or receipts and
never runs an optimizer step.  It only reads existing artifacts/checkpoints
and performs CPU/GPU forward passes (plus two no-step forward+backward passes
for gradient path attribution).

Stages are runnable separately so the V100 GPU work can be split/retried:
  --stage cpu      CPU: 9-run row diff, label coverage, history/Adam proxy,
                         free generation summaries, input SHA manifest.
  --stage binding  GPU: shared Parameter / 1024-row reload / row-logit binding.
  --stage teacher  GPU: teacher-forced target logit/prob/rank/competition.
  --stage grad     GPU: init/final no-step forward+backward path attribution.
  --stage compose  Merge stage parts and write the final report.
  --stage all      Run all stages in one process and write the final report.

Pure helpers (label coverage, free generation summary, verdict/schema logic,
receipt attempt resolution, dynamic-NTP equivalence) are stdlib-only so they
can be unit-tested without torch/transformers.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import modeling as M  # noqa: E402

ORIG_VOCAB = int(getattr(M, "ORIG_VOCAB", 120818))
ARMS = ("ntp_mean", "pure_td", "td_plus_ntp_dynamic")
SEEDS = (47, 83, 131)
REQUIRED_BINDING_RUNS = ("ntp_mean|seed47", "pure_td|seed47")
REQUIRED_TEACHER_VARIANTS = (
    "base18", "q07", "q04", "init_rows",
    "ntp_mean|seed47", "pure_td|seed47", "td_plus_ntp_dynamic|seed47",
    "g01_orig1024|seed47",
)
SCHEMA = "hy-mt3-r49g03-functional-diagnostics-v1"
MYANMAR_RE = re.compile(r"[\u1000-\u109f]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


# --------------------------------------------------------------------------- pure helpers
def rnd(x, nd=6):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _percentile_sorted(xs, q):
    if not xs:
        return None
    if len(xs) == 1:
        return float(xs[0])
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    w = pos - lo
    return float(xs[lo] * (1 - w) + xs[hi] * w)


def summarize_numbers(values, nd=6):
    xs = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not xs:
        return {"n": 0, "min": None, "p10": None, "median": None, "mean": None,
                "p90": None, "max": None}
    return {
        "n": len(xs),
        "min": rnd(xs[0], nd),
        "p10": rnd(_percentile_sorted(xs, 0.10), nd),
        "median": rnd(statistics.median(xs), nd),
        "mean": rnd(sum(xs) / len(xs), nd),
        "p90": rnd(_percentile_sorted(xs, 0.90), nd),
        "max": rnd(xs[-1], nd),
    }


def classify_token_occurrence(prompt_ids, response_ids, orig_vocab=ORIG_VOCAB):
    """Return {token_index: 'both'|'prompt_only'|'response_only'} for observed new ids."""
    p = {int(x) - orig_vocab for x in prompt_ids if int(x) >= orig_vocab}
    r = {int(x) - orig_vocab for x in response_ids if int(x) >= orig_vocab}
    out = {}
    for i in p | r:
        if i in p and i in r:
            out[i] = "both"
        elif i in p:
            out[i] = "prompt_only"
        else:
            out[i] = "response_only"
    return out


def new_token_coverage(rows, orig_vocab=ORIG_VOCAB, n_new=1024):
    """Count new-token prompt/response coverage and 1024-row occurrence classes."""
    rows = list(rows)
    prompt_ids = set()
    response_ids = set()
    by_dir = {}

    def _blank():
        return {
            "rows": 0, "prompt_rows_with_new": 0, "prompt_tokens": 0, "prompt_new_tokens": 0,
            "response_rows_with_new": 0, "response_tokens": 0, "response_new_tokens": 0,
            "first_response_new_rows": 0, "first_response_rows": 0,
        }

    overall = _blank()
    for r in rows:
        d = str(r.get("direction", "unknown"))
        if d not in by_dir:
            by_dir[d] = _blank()
        p = [int(x) for x in r.get("prompt_ids", [])]
        q = [int(x) for x in r.get("response_ids", [])]
        pn = [x for x in p if x >= orig_vocab]
        rn = [x for x in q if x >= orig_vocab]
        prompt_ids.update(x - orig_vocab for x in pn)
        response_ids.update(x - orig_vocab for x in rn)
        for bucket in (overall, by_dir[d]):
            bucket["rows"] += 1
            bucket["prompt_tokens"] += len(p)
            bucket["prompt_new_tokens"] += len(pn)
            bucket["prompt_rows_with_new"] += int(bool(pn))
            bucket["response_tokens"] += len(q)
            bucket["response_new_tokens"] += len(rn)
            bucket["response_rows_with_new"] += int(bool(rn))
            if q:
                bucket["first_response_rows"] += 1
                bucket["first_response_new_rows"] += int(q[0] >= orig_vocab)
    class_counts = {"both": 0, "prompt_only": 0, "response_only": 0, "neither": 0}
    class_ids = {k: [] for k in class_counts}
    for i in range(int(n_new)):
        if i in prompt_ids and i in response_ids:
            cls = "both"
        elif i in prompt_ids:
            cls = "prompt_only"
        elif i in response_ids:
            cls = "response_only"
        else:
            cls = "neither"
        class_counts[cls] += 1
        class_ids[cls].append(i)
    return {
        "overall": overall,
        "directions": by_dir,
        "distinct": {
            "prompt": len(prompt_ids), "response": len(response_ids),
            "both": len(prompt_ids & response_ids),
            "prompt_only": len(prompt_ids - response_ids),
            "response_only": len(response_ids - prompt_ids),
            "union": len(prompt_ids | response_ids),
            "neither_in_n_new": int(n_new) - len(prompt_ids | response_ids),
        },
        "occurrence_classes": class_counts,
        "occurrence_token_ids": class_ids,
        "n_new": int(n_new),
    }


def schedule_coverage(rows, schedule, orig_vocab=ORIG_VOCAB, tok_limit=2048):
    """Verify frozen schedule coverage and max supervised token counts."""
    if isinstance(rows, dict):
        by_id = rows
    else:
        by_id = {r["id"]: r for r in rows}
    counts = {}
    resp_sums = []
    max_len = 0
    missing = []
    for batch in schedule:
        total = 0
        for rid in batch:
            counts[rid] = counts.get(rid, 0) + 1
            row = by_id.get(rid)
            if row is None:
                missing.append(rid)
                continue
            total += len(row.get("response_ids", []))
            max_len = max(max_len, len(row.get("prompt_ids", [])) + len(row.get("response_ids", [])))
        resp_sums.append(total)
    return {
        "steps": len(schedule),
        "batch_sizes": sorted(set(len(b) for b in schedule)),
        "total_slots": sum(len(b) for b in schedule),
        "unique_ids": len(counts),
        "min_occurrences": min(counts.values()) if counts else 0,
        "max_occurrences": max(counts.values()) if counts else 0,
        "repeated_ids": sorted(k for k, v in counts.items() if v > 1)[:20],
        "missing_ids": missing[:20],
        "response_token_sum_per_step": summarize_numbers(resp_sums),
        "steps_over_tok_limit": sum(1 for x in resp_sums if x > int(tok_limit)),
        "max_prompt_plus_response_len": max_len,
    }


def free_generation_summary(records, orig_vocab=ORIG_VOCAB):
    """Summarize free-generation outputs.jsonl records."""
    records = list(records)
    by_dir = {}
    all_translations = []
    distinct_ids = set()

    def _blank():
        return {
            "rows": 0, "new_rows": 0, "new_ids": 0, "capped_rows": 0,
            "empty_rows": 0, "myanmar_rows": 0, "cjk_rows": 0,
            "generated": [], "_translations": [],
        }

    overall = _blank()
    for r in records:
        d = str(r.get("direction", "unknown"))
        if d not in by_dir:
            by_dir[d] = _blank()
        new_ids = int(r.get("new_ids", 0) or 0)
        new_tok_ids = [int(x) for x in (r.get("new_token_ids") or [])]
        distinct_ids.update(new_tok_ids)
        text = str(r.get("translation", "") or "")
        all_translations.append(text)
        for bucket in (overall, by_dir[d]):
            bucket["rows"] += 1
            bucket["new_rows"] += int(new_ids > 0)
            bucket["new_ids"] += new_ids
            bucket["capped_rows"] += int(bool(r.get("capped")))
            bucket["empty_rows"] += int(not text.strip())
            bucket["myanmar_rows"] += int(bool(MYANMAR_RE.search(text)))
            bucket["cjk_rows"] += int(bool(CJK_RE.search(text)))
            if r.get("generated") is not None:
                bucket["generated"].append(float(r["generated"]))
            bucket["_translations"].append(text)
    out_dirs = {}
    for d, b in sorted(by_dir.items()):
        out_dirs[d] = {
            "rows": b["rows"], "new_rows": b["new_rows"], "new_ids": b["new_ids"],
            "capped_rows": b["capped_rows"], "empty_rows": b["empty_rows"],
            "myanmar_rows": b["myanmar_rows"], "cjk_rows": b["cjk_rows"],
            "generated": summarize_numbers(b["generated"]),
            "translation_sha256": hashlib.sha256("\n".join(b["_translations"]).encode("utf-8")).hexdigest(),
        }
    return {
        "rows": overall["rows"],
        "new_rows_total": sum(v["new_rows"] for v in out_dirs.values()),
        "new_ids_total": sum(v["new_ids"] for v in out_dirs.values()),
        "distinct_new_token_ids": sorted(distinct_ids),
        "distinct_new_token_id_count": len(distinct_ids),
        "capped_rows": overall["capped_rows"],
        "translation_sha256": hashlib.sha256("\n".join(all_translations).encode("utf-8")).hexdigest(),
        "directions": out_dirs,
    }


def dynamic_ntp_grad_ratios(ntp_history, dyn_history):
    """Compare dynamic-NTP arm against NTP arm using recorded scalars only."""
    ratios = []
    implied_diffs = []
    n = min(len(ntp_history), len(dyn_history))
    for i in range(n):
        a = ntp_history[i]
        b = dyn_history[i]
        w = float(b.get("ntp_weight", 1.0))
        if w <= 0:
            continue
        ga = float(a.get("grad_norm", 0.0))
        gb = float(b.get("grad_norm", 0.0))
        if ga > 0:
            ratios.append(gb / (ga * w))
        implied = (float(b.get("loss", 0.0)) - float(b.get("td_loss", 0.0) or 0.0)) / w
        implied_diffs.append(implied - float(a.get("loss", 0.0)))
    return {
        "steps_compared": n,
        "grad_ratio_vs_ntp_times_weight": summarize_numbers(ratios, nd=7),
        "implied_ntp_loss_abs_diff": summarize_numbers([abs(x) for x in implied_diffs], nd=7),
        "ntp_loss_implied_max_abs_diff": rnd(max((abs(x) for x in implied_diffs), default=0.0), 7),
        "grad_ratio_min": rnd(min(ratios) if ratios else None, 7),
        "grad_ratio_max": rnd(max(ratios) if ratios else None, 7),
    }


def resolve_attempt_from_receipt(receipt_path, task_dir=None):
    """Resolve the canonical attempt directory from a receipt (does not guess attempts)."""
    rp = Path(receipt_path)
    receipt = json.loads(rp.read_text(encoding="utf-8"))
    attempt = int(receipt["attempt"])
    attempt_dir = receipt.get("attempt_dir")
    if attempt_dir is None:
        if task_dir is None:
            raise ValueError(f"receipt {rp} has no attempt_dir and task_dir not provided")
        attempt_dir = str(Path(task_dir) / f"attempt-{attempt}")
    return {
        "receipt_path": str(rp),
        "attempt": attempt,
        "attempt_dir": str(attempt_dir),
        "status": receipt.get("status"),
        "adopted_orphan_result": receipt.get("adopted_orphan_result"),
        "receipt_artifact_keys": sorted((receipt.get("artifacts") or {}).keys())[:5],
    }


def compute_verdict(binding, stability_checks, free_generation, teacher_forcing,
                    required_binding=REQUIRED_BINDING_RUNS):
    """Independent binding / stability / effectiveness verdicts."""
    breasons = []
    binding = binding or {}
    for key in required_binding:
        if key not in binding:
            breasons.append(f"missing_binding:{key}")
        elif not binding[key].get("binding_ok"):
            breasons.append(f"binding_failed:{key}")
    for key, val in binding.items():
        if key not in required_binding and not val.get("binding_ok"):
            breasons.append(f"binding_failed:{key}")
    binding_ok = bool(binding) and not breasons

    sreasons = []
    stability_checks = stability_checks or {}
    for key, ok in sorted(stability_checks.items()):
        if not ok:
            sreasons.append(f"stability_check_failed:{key}")
    stability_ok = bool(stability_checks) and not sreasons

    zh_rows = 0
    zh_ids = 0
    my_corrupt = 0
    g03_runs = 0
    for key, fg in (free_generation or {}).items():
        if fg.get("source_task") != "R49G03":
            continue
        g03_runs += 1
        d = (fg.get("directions") or {}).get("zh-my") or {}
        zh_rows += int(d.get("new_rows", 0) or 0)
        zh_ids += int(d.get("new_ids", 0) or 0)
        md = (fg.get("directions") or {}).get("my-zh") or {}
        my_corrupt += int(md.get("myanmar_rows", 0) or 0)
    tf = (teacher_forcing or {}).get("ntp_mean|seed47") or {}
    agg = (tf.get("aggregates") or {}).get("new_token_targets") or {}
    tf_top1 = int(agg.get("top1_count", 0) or 0)
    eff_ok = bool(zh_rows > 0 and tf_top1 > 0)
    ereasons = []
    if zh_rows <= 0:
        ereasons.append("g03_zh_my_new_token_rows_total==0")
    if tf_top1 <= 0:
        ereasons.append("ntp_mean_teacher_forced_new_token_top1_count==0")
    if not teacher_forcing:
        ereasons.append("teacher_forcing_missing")
    return {
        "binding_ok": bool(binding_ok),
        "stability_ok": bool(stability_ok),
        "effectiveness_ok": bool(eff_ok),
        "binding_reasons": breasons,
        "stability_reasons": sreasons,
        "effectiveness_reasons": ereasons,
        "evidence": {
            "g03_runs_summarized": g03_runs,
            "g03_zh_my_new_rows_total": zh_rows,
            "g03_zh_my_new_ids_total": zh_ids,
            "g03_my_zh_myanmar_rows_total": my_corrupt,
            "ntp_mean_teacher_new_token_top1_count": tf_top1,
        },
    }


def _compact_tf(tf):
    agg = (tf or {}).get("aggregates") or {}
    new = agg.get("new_token_targets") or {}
    first_new = agg.get("first_target_new") or {}
    return {
        "rows": (tf or {}).get("rows"),
        "new_targets": new.get("n"),
        "new_top1_count": new.get("top1_count"),
        "new_top1_accuracy": new.get("top1_accuracy"),
        "new_rank": new.get("rank"),
        "new_prob": new.get("prob"),
        "new_margin_vs_best_old": new.get("margin_vs_best_old"),
        "first_target_new_top1_accuracy": first_new.get("top1_accuracy"),
        "first_target_new_mean_rank": (first_new.get("rank") or {}).get("mean"),
    }


def _compact_fg(fg):
    fg = fg or {}
    dirs = fg.get("directions") or {}
    return {
        "source_task": fg.get("source_task"),
        "arm": fg.get("arm"),
        "seed": fg.get("seed"),
        "new_rows_total": fg.get("new_rows_total"),
        "new_ids_total": fg.get("new_ids_total"),
        "zh_my": dirs.get("zh-my"),
        "my_zh": dirs.get("my-zh"),
    }


def build_runs_index(binding, teacher_forcing, free_generation):
    """Index each run/variant with explicit binding/teacher_forcing/free_generation fields."""
    ids = []
    for src in (binding or {}, teacher_forcing or {}, free_generation or {}):
        for k in src:
            if k not in ids:
                ids.append(k)
    index = {}
    for key in sorted(ids):
        b = (binding or {}).get(key)
        tf = (teacher_forcing or {}).get(key)
        fg = (free_generation or {}).get(key)
        entry = {
            "run_id": key,
            "binding": (
                {"status": "checked", "key": key, "binding_ok": bool(b.get("binding_ok")),
                 "checks": b.get("checks")}
                if b is not None else
                {"status": "not_checked_separately", "key": key,
                 "variant_load_binding": (tf or {}).get("binding")}
            ),
            "teacher_forcing": (
                {"key": key, "present": True, "summary": _compact_tf(tf)}
                if tf is not None else {"key": None, "present": False}
            ),
            "free_generation": (
                {"key": key, "present": True, "summary": _compact_fg(fg)}
                if fg is not None else {"key": None, "present": False}
            ),
        }
        index[key] = entry
    return index


def build_g04_g05_recommendations(cpu_analysis, free_generation, teacher_forcing, gradient_attribution):
    """Derive G04/G05 adjustment judgment from measured evidence."""
    free_generation = free_generation or {}
    cpu_analysis = cpu_analysis or {}
    g03 = {k: v for k, v in free_generation.items() if v.get("source_task") == "R49G03"}
    zh_rows = sum(int(((v.get("directions") or {}).get("zh-my") or {}).get("new_rows", 0) or 0)
                  for v in g03.values())
    my_corrupt = sum(int(((v.get("directions") or {}).get("my-zh") or {}).get("myanmar_rows", 0) or 0)
                     for v in g03.values())
    dyn = cpu_analysis.get("dynamic_ntp_equivalence") or {}
    dyn_dup = bool(dyn.get("likely_duplicate", False))
    g01_fg = free_generation.get("g01_orig1024|seed47") or {}
    g01_zh_rows = int(((g01_fg.get("directions") or {}).get("zh-my") or {}).get("new_rows", 0) or 0)
    g01_zh_new = int(((g01_fg.get("directions") or {}).get("zh-my") or {}).get("new_ids", 0) or 0)
    g01_ok = bool(g01_zh_rows > 0)
    def _metric_comet(fg):
        m = (fg or {}).get("metrics") or {}
        def _get(direction):
            for container in (m.get("directions"), m, m.get("comet")):
                if not isinstance(container, dict):
                    continue
                v = container.get(direction)
                if isinstance(v, dict):
                    val = v.get("comet_mean", v.get("comet"))
                    if val is not None:
                        return val
                elif v is not None:
                    return v
            return None
        return {"zh_my_comet": _get("zh-my"), "my_zh_comet": _get("my-zh")}
    g01_abs = _metric_comet(g01_fg)
    base_abs = _metric_comet(free_generation.get("base18") or {})
    g04 = {
        "should_adjust": True,
        "evidence": {
            "g03_zh_my_new_rows_total": zh_rows,
            "g03_my_zh_myanmar_rows_total": my_corrupt,
            "dynamic_ntp_likely_duplicate_of_ntp_mean": dyn_dup,
            "dynamic_grad_ratio_mean": (dyn.get("grad_ratio_vs_ntp_times_weight") or {}).get("mean"),
            "dynamic_rows_rel_diff": dyn.get("rows_delta_relative_norm"),
        },
        "recommendations": [
            "Do not read C02 stable_arms as expansion success; add separate effectiveness gate (zh-my new-token generation and teacher-forced target competition).",
            "Upgrade reload_consistency to per-row tensor/shared-Parameter/logit binding checks (binding stage output), keep 16-row translation equality only as secondary.",
            "ntp_decay is expected to duplicate ntp_mean because AdamW cancels scalar nt_weight; skip it or label it as non-independent.",
        ],
    }
    g05 = {
        "should_adjust": True,
        "evidence": {
            "g01_orig1024_positive_control_new_tokens_zh_my": g01_zh_new,
            "g01_orig1024_positive_control_new_rows_zh_my": g01_zh_rows,
            "g01_orig1024_metrics": g01_abs,
            "base18_metrics": base_abs,
            "g01_attempt_dir_used": (cpu_analysis.get("controls") or {}).get("g01_attempt_dir"),
        },
        "recommendations": [
            "Reuse G03 ntp_mean per-seed runs as new_rows_only control after identity check (same data/schedule/init/lr/steps/td_config); avoid retraining duplicate control.",
            "Prefer reusing G01 attempt-2 orig1024 seed runs for all_lora or use it as positive control; verify identity first.",
            "Add absolute floors vs base18/Q07 and new-token teacher-forced efficacy; avoiding selection merely because an arm beats a failing new_rows_only control.",
            "Keep the matched layer LoRA arms (first2/first_last2/diagnostic_lora): they test body adaptation directly and their LoRA init varies by seed.",
        ],
    }
    return {"g04": g04, "g05": g05}


def compose_report(parts, meta=None):
    """Merge stage results into the final report with the stable top-level schema."""
    meta = dict(meta or {})
    cpu_part = parts.get("cpu") or {}
    binding_part = parts.get("binding") or {}
    teacher_part = parts.get("teacher") or {}
    grad_part = parts.get("grad") or {}
    binding = binding_part.get("binding") if "binding" in binding_part else binding_part
    teacher = teacher_part.get("teacher_forcing") if "teacher_forcing" in teacher_part else teacher_part
    grad = grad_part.get("gradient_attribution") if "gradient_attribution" in grad_part else grad_part
    free_generation = cpu_part.get("free_generation") or {}
    inputs = cpu_part.get("inputs") or meta.get("inputs") or {}
    stability_checks = cpu_part.get("stability_checks") or {}
    cpu = cpu_part.get("cpu") or cpu_part.get("cpu_analysis") or {}
    verdict = compute_verdict(binding, stability_checks, free_generation, teacher)
    report = {
        "schema": SCHEMA,
        "task": "R49G03",
        "generated_at": meta.get("generated_at") or cpu_part.get("generated_at") or C.now_utc(),
        "host": meta.get("host") or cpu_part.get("host"),
        "inputs": inputs,
        "verdict": verdict,
        "binding": binding or {},
        "teacher_forcing": teacher or {},
        "free_generation": free_generation,
        "gradient_attribution": grad or {},
        "runs": build_runs_index(binding or {}, teacher or {}, free_generation),
        "cpu": cpu,
        "g04_g05_recommendations": build_g04_g05_recommendations(
            cpu, free_generation, teacher or {}, grad or {}),
        "invariants": {
            "read_only_historical": True,
            "optimizer_steps_taken": 0,
            "training_runs_started": 0,
            "scheduler_started": False,
            "notes": "No historical attempt/score/receipt was modified; all diagnostics are forward passes and two no-step backward passes.",
        },
    }
    return report


def validate_report_schema(report):
    """Return missing/invalid top-level fields (empty list == valid)."""
    missing = []
    for key in ("schema", "verdict", "inputs", "binding", "teacher_forcing",
                "free_generation", "runs", "gradient_attribution", "cpu"):
        if key not in report:
            missing.append(key)
    v = report.get("verdict")
    if not isinstance(v, dict):
        missing.append("verdict")
    else:
        for key in ("binding_ok", "stability_ok", "effectiveness_ok"):
            if key not in v or not isinstance(v[key], bool):
                missing.append(f"verdict.{key}")
    if report.get("schema") != SCHEMA:
        missing.append("schema.value")
    inputs = report.get("inputs")
    if isinstance(inputs, dict) and not (inputs.get("sha256") or inputs.get("files")):
        missing.append("inputs.sha256")
    return missing


def host_metadata(root):
    import platform
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "root": str(root),
        "argv": sys.argv,
    }


# --------------------------------------------------------------------------- roots / paths
def resolve_roots(root=None, cache_root=None):
    root = Path(root) if root else Path(os.environ.get(
        "R48R49_ROOT", Path.home() / ".cache/mt-pruning/r48-r49-v1"))
    cache_root = Path(cache_root) if cache_root else root.parent
    tasks = root / "tasks"
    g01_receipt = root / "receipts" / "R49G01.json"
    g01 = resolve_attempt_from_receipt(g01_receipt, tasks / "R49G01")
    g01_dir = Path(g01["attempt_dir"])
    return {
        "root": root,
        "cache_root": cache_root,
        "tasks": tasks,
        "g02": tasks / "R49G02" / "attempt-1",
        "g03": tasks / "R49G03" / "attempt-1",
        "r48c02": tasks / "R48C02" / "attempt-1",
        "r49c01": tasks / "R49C01" / "attempt-1",
        "r49c02": tasks / "R49C02" / "attempt-1",
        "r48g01": tasks / "R48G01" / "attempt-1",
        "g01_receipt": g01_receipt,
        "g01": g01_dir,
        "g01_meta": g01,
        "q04_dir": cache_root / "r469-v1" / "Q04",
        "q04_init": cache_root / "r469-v1" / "Q04" / "init.safetensors",
        "q07_dir": cache_root / "r469-v1" / "Q07",
        "base18": cache_root / "r39-r1-hf" / "hy-mt3-1.8b",
        "dev900": cache_root / "r468-v1" / "dev900.jsonl",
    }


def _add_manifest_file(files, key, path):
    p = Path(path)
    entry = {"path": str(p)}
    if p.is_file():
        entry["sha256"] = C.sha256_file(p)
        entry["bytes"] = p.stat().st_size
    else:
        entry["missing"] = True
        entry["sha256"] = None
    files[key] = entry


def collect_input_manifest(roots, td):
    files = {}
    add = lambda k, p: _add_manifest_file(files, k, p)
    add("r49g03_td_json", roots["g03"] / "td.json")
    add("r49g03_result_json", roots["g03"] / "result.json")
    add("r49g03_environment_json", roots["g03"] / "environment.json")
    add("r49g03_node_log", roots["g03"] / "node.log")
    add("r49g02_student_rows_q04", roots["g02"] / "student_rows_q04.jsonl")
    add("r49g02_teacher_json", roots["g02"] / "teacher.json")
    add("r48c02_lock_json", roots["r48c02"] / "lock.json")
    add("r48c02_schedule_json", roots["r48c02"] / "schedule.json")
    add("r49c01_vocab_json", roots["r49c01"] / "vocab.json")
    add("r49c02_stability_json", roots["r49c02"] / "stability.json")
    add("r48g01_baseline_jsonl", roots["r48g01"] / "baseline.jsonl")
    add("r48g01_baseline_scores_json", roots["r48g01"] / "baseline_scores.json")
    add("r48g01_baseline_meta_json", roots["r48g01"] / "baseline_meta.json")
    add("r49g01_receipt", roots["g01_receipt"])
    add("r49g01_selection_json", roots["g01"] / "selection.json")
    add("q04_init_safetensors", roots["q04_init"])
    add("q04_tokenizer_json", roots["q04_dir"] / "tokenizer.json")
    add("q04_tokenizer_config_json", roots["q04_dir"] / "tokenizer_config.json")
    add("q04_pilot_rows_safetensors", roots["q04_dir"] / "pilot" / "out" / "rows.safetensors")
    add("q04_adapter_model_safetensors", roots["q04_dir"] / "pilot" / "out" / "adapter" / "adapter_model.safetensors")
    add("q04_adapter_config_json", roots["q04_dir"] / "pilot" / "out" / "adapter" / "adapter_config.json")
    add("q07_adapter_model_safetensors", roots["q07_dir"] / "pilot" / "out" / "adapter" / "adapter_model.safetensors")
    add("q07_adapter_config_json", roots["q07_dir"] / "pilot" / "out" / "adapter" / "adapter_config.json")
    add("base18_tokenizer_json", roots["base18"] / "tokenizer.json")
    add("base18_config_json", roots["base18"] / "config.json")
    add("base18_tokenizer_config_json", roots["base18"] / "tokenizer_config.json")
    add("base18_generation_config_json", roots["base18"] / "generation_config.json")

    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}|seed{seed}"
            rec = (td.get("runs") or {}).get(key) or {}
            for fname in ("rows.safetensors", "checkpoint.pt", "history.json", "steps.jsonl",
                          "train_spec.json"):
                add(f"g03/{key}/{fname}", roots["g03"] / "train" / arm / f"seed{seed}" / fname)
            if rec.get("outputs_path"):
                add(f"g03/{key}/outputs.jsonl", rec["outputs_path"])
                add(f"g03/{key}/scores.jsonl", rec["scores_path"])
    for seed in SEEDS:
        base = roots["g01"] / "train" / "orig1024" / f"seed{seed}"
        for fname in ("rows.safetensors", "checkpoint.pt", "history.json", "steps.jsonl", "train_spec.json"):
            add(f"g01_orig1024|seed{seed}/{fname}", base / fname)
        add(f"g01_orig1024|seed{seed}/adapter_model.safetensors", base / "adapter" / "adapter_model.safetensors")
        add(f"g01_orig1024|seed{seed}/adapter_config.json", base / "adapter" / "adapter_config.json")
        add(f"g01_orig1024|seed{seed}/outputs.jsonl", roots["g01"] / f"eval_orig1024_seed{seed}" / "outputs.jsonl")
        add(f"g01_orig1024|seed{seed}/scores.jsonl", roots["g01"] / f"eval_orig1024_seed{seed}" / "scores.jsonl")
    sha = {k: v["sha256"] for k, v in files.items() if v.get("sha256")}
    return {
        "root": str(roots["root"]),
        "paths": {
            "g02": str(roots["g02"]), "g03": str(roots["g03"]),
            "r48c02": str(roots["r48c02"]), "r49c01": str(roots["r49c01"]),
            "r49c02": str(roots["r49c02"]), "r48g01": str(roots["r48g01"]),
            "r49g01_attempt_dir": str(roots["g01"]), "r49g01_receipt": str(roots["g01_receipt"]),
            "q04_dir": str(roots["q04_dir"]), "q07_dir": str(roots["q07_dir"]),
            "base18": str(roots["base18"]), "dev900": str(roots["dev900"]),
        },
        "r49g01_receipt_attempt": roots["g01_meta"].get("attempt"),
        "r49g01_receipt_status": roots["g01_meta"].get("status"),
        "r49g01_attempt_dir": str(roots["g01"]),
        "files": files,
        "sha256": sha,
    }


# --------------------------------------------------------------------------- CPU stage
def _read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def _torch():
    import torch
    return torch


def _analyze_embedding_diff(roots, td, student_rows):
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    init = load_file(str(roots["q04_init"]))["rows"].float()
    cov = new_token_coverage(student_rows, ORIG_VOCAB, 1024)
    classes = cov["occurrence_token_ids"]
    out = {}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}|seed{seed}"
            rec = td["runs"][key]
            rows_path = Path(rec["rows_path"])
            final = load_file(str(rows_path))["rows"].float()
            ck = torch.load(rec["checkpoint_path"], map_location="cpu")
            ck_rows = ck["rows"].float()
            ck_model_rows = None
            for mk, mv in (ck.get("model") or {}).items():
                if mk.endswith("rows"):
                    ck_model_rows = mv.float()
                    break
            delta = final - init
            dn = delta.norm(dim=1)
            inorm = init.norm(dim=1)
            fnorm = final.norm(dim=1)
            cos = F.cosine_similarity(init, final, dim=1)
            zero_idx = [int(i) for i in (dn < 1e-12).nonzero().flatten().tolist()]
            class_stats = {}
            for cls, ids in classes.items():
                if not ids:
                    class_stats[cls] = {"n": 0}
                    continue
                idx = torch.tensor(ids, dtype=torch.long)
                class_stats[cls] = {
                    "n": len(ids),
                    "delta_norm": summarize_numbers(dn[idx].tolist()),
                    "cos": summarize_numbers(cos[idx].tolist()),
                }
            top = torch.topk(dn, k=min(10, dn.numel()))
            top_rows = []
            for val, idx in zip(top.values.tolist(), top.indices.tolist()):
                top_rows.append({
                    "token_index": int(idx), "token_id": ORIG_VOCAB + int(idx),
                    "delta_norm": rnd(val), "cos": rnd(float(cos[idx])),
                    "final_norm": rnd(float(fnorm[idx])),
                })
            out[key] = {
                "arm": arm, "seed": seed,
                "rows_path": str(rows_path), "rows_sha256": rec.get("rows_sha256"),
                "rows_sha_matches_actual": C.sha256_file(rows_path) == rec.get("rows_sha256"),
                "checkpoint_rows_equal_safetensors": bool(torch.equal(ck_rows, final)),
                "checkpoint_model_rows_equal_safetensors": bool(ck_model_rows is not None and torch.equal(ck_model_rows, final)),
                "init_norm": summarize_numbers(inorm.tolist()),
                "final_norm": summarize_numbers(fnorm.tolist()),
                "delta_norm": summarize_numbers(dn.tolist()),
                "cos_init_final": summarize_numbers(cos.tolist()),
                "unchanged_rows_count": len(zero_idx),
                "unchanged_rows_are_response_absent": sorted(zero_idx) == sorted(
                    classes["prompt_only"] + classes["neither"]) if arm == "pure_td" else None,
                "class_stats": class_stats,
                "top_delta_rows": top_rows,
                "per_row": {
                    "delta_norm": [rnd(x) for x in dn.tolist()],
                    "cos_init_final": [rnd(x) for x in cos.tolist()],
                    "final_norm": [rnd(x) for x in fnorm.tolist()],
                },
            }
    return out


def _analyze_history_adam(roots, td, student_rows):
    import torch
    from safetensors.torch import load_file
    cov = new_token_coverage(student_rows, ORIG_VOCAB, 1024)
    classes = cov["occurrence_token_ids"]
    init = load_file(str(roots["q04_init"]))["rows"].float()
    out = {}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}|seed{seed}"
            rec = td["runs"][key]
            hp = Path(rec["checkpoint_path"]).parent
            hist = json.loads((hp / "history.json").read_text(encoding="utf-8"))["history"]
            steps = _read_jsonl(hp / "steps.jsonl")
            ck = torch.load(rec["checkpoint_path"], map_location="cpu")
            ck_hist = ck.get("history") or []
            gn = [float(x["grad_norm"]) for x in hist]
            losses = [float(x["loss"]) for x in hist]
            lrs = [float(x["lr"]) for x in hist]
            opt = ck.get("opt") or {}
            groups = opt.get("param_groups") or []
            st = opt.get("state") or {}
            row_state = None
            for _, v in st.items():
                ea = v.get("exp_avg")
                if ea is not None and tuple(ea.shape) == (1024, 2048):
                    row_state = v
                    break
            adam = {"available": row_state is not None}
            if row_state is not None:
                t = int(row_state["step"]) if "step" in row_state else len(hist)
                b1, b2 = 0.9, 0.999
                cm = 1.0 - b1 ** t
                cv = 1.0 - b2 ** t
                m = row_state["exp_avg"].float() / cm
                v = row_state["exp_avg_sq"].float() / cv
                gproxy = v.sqrt()
                per_row = gproxy.norm(dim=1)
                coh = (m.abs() / (gproxy + 1e-12)).mean(dim=1)
                total_gproxy = float(gproxy.norm())
                total_m = float(m.norm())
                class_g = {}
                for cls, ids in classes.items():
                    if not ids:
                        class_g[cls] = {"n": 0}
                        continue
                    idx = torch.tensor(ids, dtype=torch.long)
                    class_g[cls] = {
                        "n": len(ids),
                        "grad_proxy_norm": summarize_numbers(per_row[idx].tolist()),
                        "coherence": summarize_numbers(coh[idx].tolist()),
                    }
                adam = {
                    "available": True, "step": t,
                    "param_groups": [{k: v for k, v in g.items() if k != "params"} for g in groups],
                    "bias_corrections": {"m": rnd(cm, 9), "v": rnd(cv, 9)},
                    "grad_proxy_global_l2": rnd(total_gproxy),
                    "m_global_l2": rnd(total_m),
                    "per_row_grad_proxy_l2": summarize_numbers(per_row.tolist()),
                    "per_row_coherence": summarize_numbers(coh.tolist()),
                    "zero_grad_rows_count": int((per_row <= 1e-12).sum()),
                    "class_stats": class_g,
                    "per_row": {
                        "grad_proxy_l2": [rnd(x) for x in per_row.tolist()],
                        "coherence": [rnd(x) for x in coh.tolist()],
                    },
                }
            out[key] = {
                "arm": arm, "seed": seed,
                "history_len": len(hist),
                "steps_len": len(steps),
                "history_json_equals_steps_jsonl": hist == steps,
                "checkpoint_history_equals_history_json": ck_hist == hist,
                "checkpoint_step": int(ck.get("step", -1)),
                "loss": summarize_numbers(losses),
                "grad_norm": summarize_numbers(gn),
                "grad_norm_first": rnd(gn[0]) if gn else None,
                "grad_norm_last": rnd(gn[-1]) if gn else None,
                "lr_sum": rnd(sum(lrs), 9),
                "clip_threshold": rec.get("clip"),
                "steps_grad_norm_clipped": sum(1 for x in gn if rec.get("clip") is not None and x > float(rec["clip"])),
                "ntp_weight": summarize_numbers([float(x.get("ntp_weight", 0.0)) for x in hist]),
                "td_loss": summarize_numbers([float(x.get("td_loss", 0.0)) for x in hist]),
                "scaler": {k: (float(v) if not isinstance(v, (list, tuple)) else len(v))
                           for k, v in (ck.get("scaler") or {}).items()},
                "finite_loss_and_grad": bool(all(math.isfinite(x) for x in losses + gn)),
                "checkpoint_rows_equal_safetensors": bool(torch.equal(ck["rows"].float(),
                                                                       load_file(rec["rows_path"])["rows"].float())),
                "adam": adam,
            }
    return out


def _analyze_dynamic_equivalence(roots, td):
    from safetensors.torch import load_file
    pn = roots["g03"] / "train" / "ntp_mean" / "seed47"
    pd = roots["g03"] / "train" / "td_plus_ntp_dynamic" / "seed47"
    hn = json.loads((pn / "history.json").read_text(encoding="utf-8"))["history"]
    hd = json.loads((pd / "history.json").read_text(encoding="utf-8"))["history"]
    ratios = dynamic_ntp_grad_ratios(hn, hd)
    rn = load_file(str(pn / "rows.safetensors"))["rows"].float()
    rd = load_file(str(pd / "rows.safetensors"))["rows"].float()
    init = load_file(str(roots["q04_init"]))["rows"].float()
    diff = (rn - rd).abs()
    rel = float(diff.norm() / max(1e-12, (rn - init).norm()))
    out = dict(ratios)
    out.update({
        "rows_max_abs_diff": rnd(float(diff.max())),
        "rows_mean_abs_diff": rnd(float(diff.mean())),
        "rows_delta_relative_norm": rnd(rel),
        "likely_duplicate": bool(
            (ratios.get("grad_ratio_vs_ntp_times_weight") or {}).get("mean") is not None
            and abs(float(ratios["grad_ratio_vs_ntp_times_weight"]["mean"]) - 1.0) < 0.02
            and rel < 0.05),
    })
    return out


def _analyze_teacher_cache(roots):
    tp = roots["g02"] / "teacher.json"
    if not tp.is_file():
        return {"missing": True}
    t = json.loads(tp.read_text(encoding="utf-8"))
    idx = t.get("rows_index") or []
    npos = [int(x.get("n_positions", 0)) for x in idx]
    chunks = t.get("chunks") or []
    return {
        "layer": t.get("layer"), "rows": t.get("rows"),
        "rows_with_targets": t.get("rows_with_targets"),
        "total_target_positions": t.get("total_target_positions"),
        "target_definition": t.get("target_definition"),
        "n_channels": len(chunks),
        "chunks_exist": all(Path(ch.get("path", "")).is_file() for ch in chunks),
        "n_positions_stats": summarize_numbers(npos),
        "spot_check_max_abs_diff": t.get("max_spot_abs_diff"),
        "cache_bytes": t.get("disk_bytes"),
    }


def _tokenizer_dev_coverage(roots):
    from transformers import AutoTokenizer
    base_tok = AutoTokenizer.from_pretrained(str(roots["base18"]), local_files_only=True)
    q4 = AutoTokenizer.from_pretrained(str(roots["q04_dir"]), local_files_only=True)
    dev = _read_jsonl(roots["dev900"])
    out = {"q04_vocab_len": len(q4), "base_vocab_len": len(base_tok), "orig_vocab": ORIG_VOCAB}

    def _count(texts, use_prompt_template, direction):
        rows_hit = 0
        new = 0
        total = 0
        first_new = 0
        first_rows = 0
        distinct = set()
        for r in texts:
            if use_prompt_template:
                rendered = base_tok.apply_chat_template(
                    [{"role": "user", "content": M.build_prompt_text(direction, r["source"])}],
                    add_generation_prompt=True, tokenize=False)
                ids = q4.encode(rendered, add_special_tokens=False)
            else:
                ids = q4.encode(r["reference"], add_special_tokens=False)
            nh = [x for x in ids if x >= ORIG_VOCAB]
            if nh:
                rows_hit += 1
                distinct.update(x - ORIG_VOCAB for x in nh)
            new += len(nh)
            total += len(ids)
            if ids:
                first_rows += 1
                if ids[0] >= ORIG_VOCAB:
                    first_new += 1
        return {
            "rows": len(texts), "rows_with_new": rows_hit,
            "new_tokens": new, "total_tokens": total,
            "new_fraction": rnd(new / max(1, total)),
            "first_token_new_rows": first_new, "first_token_rows": first_rows,
            "distinct_new_ids": len(distinct),
        }

    zh = [r for r in dev if r.get("direction") == "zh-my"]
    my = [r for r in dev if r.get("direction") == "my-zh"]
    out["zh_my_reference_free_text"] = _count(zh, False, "zh-my")
    out["zh_my_prompt_template"] = _count(zh, True, "zh-my")
    out["my_zh_source_prompt_template"] = _count(my, True, "my-zh")
    return out


def _free_generation_metrics(td, roots):
    free = {}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}|seed{seed}"
            rec = td["runs"][key]
            rows = _read_jsonl(rec["outputs_path"])
            summary = free_generation_summary(rows, ORIG_VOCAB)
            summary.update({
                "source_task": "R49G03", "arm": arm, "seed": seed, "is_g03_run": True,
                "outputs_path": rec["outputs_path"],
                "outputs_sha256": C.sha256_file(rec["outputs_path"]),
                "metrics": {
                    "comet": {d: rec["metrics"]["directions"][d]["comet_mean"] for d in ("my-zh", "zh-my")},
                    "chrfpp": {d: rec["metrics"]["directions"][d]["chrfpp_mean"] for d in ("my-zh", "zh-my")},
                    "critical": {d: rec["metrics"]["directions"][d]["critical_count"] for d in ("my-zh", "zh-my")},
                    "capped": {d: rec["metrics"]["directions"][d]["capped"] for d in ("my-zh", "zh-my")},
                },
            })
            free[key] = summary
    sel_path = roots["g01"] / "selection.json"
    sel = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.is_file() else {}
    for seed in SEEDS:
        ep = roots["g01"] / f"eval_orig1024_seed{seed}" / "outputs.jsonl"
        if not ep.is_file():
            continue
        rows = _read_jsonl(ep)
        summary = free_generation_summary(rows, ORIG_VOCAB)
        arm_rec = (sel.get("arms") or {}).get("orig1024") or {}
        # selection top-level mirrors seed 47; per_seed holds all seeds
        per_seed = arm_rec.get("per_seed") or {}
        seed_rec = per_seed.get(str(seed)) or (arm_rec if seed == 47 else {})
        metrics = seed_rec.get("metrics") or {}
        mdirs = metrics.get("directions") or {}
        summary.update({
            "source_task": "R49G01", "arm": "orig1024", "seed": seed,
            "positive_control": seed == 47, "is_g03_run": False,
            "outputs_path": str(ep), "outputs_sha256": C.sha256_file(ep),
            "metrics": {
                "comet": {d: (mdirs.get(d) or {}).get("comet_mean") for d in ("my-zh", "zh-my")},
                "chrfpp": {d: (mdirs.get(d) or {}).get("chrfpp_mean") for d in ("my-zh", "zh-my")},
                "critical": {d: (mdirs.get(d) or {}).get("critical_count") for d in ("my-zh", "zh-my")},
                "capped": {d: (mdirs.get(d) or {}).get("capped") for d in ("my-zh", "zh-my")},
            },
        })
        free[f"g01_orig1024|seed{seed}"] = summary
    try:
        baseline_rows = _read_jsonl(roots["r48g01"] / "baseline.jsonl")
        baseline_scores = json.loads((roots["r48g01"] / "baseline_scores.json").read_text(encoding="utf-8"))
        scores_by_arm = baseline_scores.get("scores") or {}
        for arm in ("base18", "q04", "q07"):
            rows = [r for r in baseline_rows if r.get("arm") == arm]
            if not rows:
                continue
            summary = free_generation_summary(rows, ORIG_VOCAB)
            sc = scores_by_arm.get(arm) or {}
            comet = {"my-zh": [], "zh-my": []}
            chrf = {"my-zh": [], "zh-my": []}
            for r in rows:
                d = r.get("direction")
                if d in comet and r["id"] in sc:
                    comet[d].append(float(sc[r["id"]].get("comet") or 0.0))
                    chrf[d].append(float(sc[r["id"]].get("chrfpp") or 0.0))
            summary.update({
                "source_task": "R48G01", "arm": arm, "seed": None, "is_g03_run": False,
                "metrics": {
                    "comet": {d: (sum(v) / len(v) if v else None) for d, v in comet.items()},
                    "chrfpp": {d: (sum(v) / len(v) if v else None) for d, v in chrf.items()},
                },
            })
            free[arm] = summary
    except Exception as e:
        free["_baseline_error"] = str(e)
    return free


def _integrity_checks(roots, td, result_doc):
    checks = {}
    mismatches = []
    for key, rec in (td.get("runs") or {}).items():
        for fname, sha_key, path_key in (
            ("rows.safetensors", "rows_sha256", "rows_path"),
            ("checkpoint.pt", "checkpoint_sha256", "checkpoint_path"),
            ("outputs.jsonl", "outputs_sha256", "outputs_path"),
            ("scores.jsonl", "scores_sha256", "scores_path"),
        ):
            p = Path(rec.get(path_key) or "")
            actual = C.sha256_file(p) if p.is_file() else None
            ok = bool(actual is not None and actual == rec.get(sha_key))
            checks[f"{key}:{fname}_sha_matches_run_record"] = ok
            if not ok:
                mismatches.append(f"{key}:{fname}")
    result_mismatches = []
    result_nonlog_mismatches = []
    for key, rec in (result_doc.get("artifacts") or {}).items():
        p = roots["g03"] / key
        if p.is_file():
            actual = C.sha256_file(p)
            if actual != rec:
                mismatches.append(f"result_artifact:{key}")
                result_mismatches.append(key)
                if not key.endswith(".log"):
                    result_nonlog_mismatches.append(key)
    checks["g03_result_artifacts_sha_match"] = bool(not result_mismatches)
    checks["g03_result_nonlog_artifacts_sha_match"] = bool(not result_nonlog_mismatches)
    checks["g03_result_nonlog_mismatch_keys"] = result_nonlog_mismatches
    checks["g03_result_nonlog_mismatches_empty"] = bool(not result_nonlog_mismatches)
    receipt = json.loads(roots["g01_receipt"].read_text(encoding="utf-8"))
    g01_ok = True
    for key in sorted((receipt.get("artifacts") or {})):
        if not (key == "selection.json" or "orig1024/seed47" in key or key.startswith("eval_orig1024_seed47/")):
            continue
        p = roots["g01"] / key
        actual = C.sha256_file(p) if p.is_file() else None
        if actual != receipt["artifacts"][key]:
            g01_ok = False
            mismatches.append(f"g01_receipt_artifact:{key}")
    checks["g01_receipt_attempt2_artifacts_match"] = bool(g01_ok)
    checks["g01_receipt_attempt_is_2"] = bool(roots["g01_meta"].get("attempt") == 2)
    return checks, mismatches


def _stability_checks(roots, td, history_adam, embedding_diff, integrity_checks, stability_doc):
    checks = {}
    checks["all_9_histories_finite"] = bool(all(v["finite_loss_and_grad"] for v in history_adam.values()))
    checks["all_9_checkpoint_rows_equal_safetensors"] = bool(
        all(v["checkpoint_rows_equal_safetensors"] for v in history_adam.values()))
    checks["all_9_rows_sha_match"] = bool(all(v["rows_sha_matches_actual"] for v in embedding_diff.values()))
    checks["all_9_history_files_consistent"] = bool(all(
        v["history_json_equals_steps_jsonl"] and v["checkpoint_history_equals_history_json"]
        for v in history_adam.values()))
    checks["all_9_scaler_scales_finite"] = bool(all(
        float(v["scaler"].get("scale", 0.0)) > 0.0 and math.isfinite(float(v["scaler"].get("scale", 0.0)))
        for v in history_adam.values()))
    checks["all_old_rows_unchanged_recorded"] = bool(all(
        td["runs"][k].get("old_rows_unchanged") is True for k in td["runs"]))
    checks["all_arms_stable_in_c02"] = bool(
        set((stability_doc.get("stable_arms") or [])) >= set(ARMS))
    checks["c02_eliminated_arms_empty"] = bool(not (stability_doc.get("eliminated_arms") or []))
    checks["all_norm_outliers_absent"] = bool(all(
        not (v.get("norm_outlier_token_indices") or []) for v in (stability_doc.get("anomalies") or {}).values()))
    checks["all_duplicate_rows_absent"] = bool(all(
        not (v.get("duplicate_cos_gt_0.999_rows") or []) for v in (stability_doc.get("anomalies") or {}).values()))
    checks["all_9_g03_integrity_ok"] = bool(
        all(v for k, v in integrity_checks.items() if k.startswith(("ntp_mean|", "pure_td|", "td_plus_ntp_dynamic|"))))
    checks["g03_result_nonlog_artifacts_match"] = bool(integrity_checks.get("g03_result_nonlog_artifacts_sha_match"))
    return checks


def run_cpu_stage(roots):
    t0 = time.time()
    import torch  # noqa: F401
    td = json.loads((roots["g03"] / "td.json").read_text(encoding="utf-8"))
    result_doc = json.loads((roots["g03"] / "result.json").read_text(encoding="utf-8"))
    student_rows = _read_jsonl(roots["g02"] / "student_rows_q04.jsonl")
    schedule = json.loads((roots["r48c02"] / "schedule.json").read_text(encoding="utf-8"))["schedule"]
    stability_doc = json.loads((roots["r49c02"] / "stability.json").read_text(encoding="utf-8"))
    manifest = collect_input_manifest(roots, td)
    print("[cpu] manifest files", len(manifest["files"]), flush=True)
    embedding_diff = _analyze_embedding_diff(roots, td, student_rows)
    print("[cpu] embedding_diff done", flush=True)
    coverage = new_token_coverage(student_rows, ORIG_VOCAB, 1024)
    sched_cov = schedule_coverage(student_rows, schedule, ORIG_VOCAB)
    print("[cpu] coverage done", flush=True)
    history_adam = _analyze_history_adam(roots, td, student_rows)
    print("[cpu] history/adam done", flush=True)
    dyn_eq = _analyze_dynamic_equivalence(roots, td)
    teacher_cache = _analyze_teacher_cache(roots)
    tok_cov = _tokenizer_dev_coverage(roots)
    print("[cpu] tokenizer dev coverage done", flush=True)
    free_gen = _free_generation_metrics(td, roots)
    print("[cpu] free generation summaries done", flush=True)
    integrity_checks, integrity_mismatches = _integrity_checks(roots, td, result_doc)
    stability_checks = _stability_checks(roots, td, history_adam, embedding_diff, integrity_checks, stability_doc)
    g01_train_spec = json.loads((roots["g01"] / "train" / "orig1024" / "seed47" / "train_spec.json").read_text(encoding="utf-8"))
    g01_rows = __import__("safetensors.torch", fromlist=["load_file"]).load_file(
        str(roots["g01"] / "train" / "orig1024" / "seed47" / "rows.safetensors"))["rows"].float()
    init_rows = __import__("safetensors.torch", fromlist=["load_file"]).load_file(str(roots["q04_init"]))["rows"].float()
    g01_h = json.loads((roots["g01"] / "train" / "orig1024" / "seed47" / "history.json").read_text(encoding="utf-8"))["history"]
    g01_delta = (g01_rows - init_rows).norm(dim=1)
    controls = {
        "g01_attempt": roots["g01_meta"].get("attempt"),
        "g01_attempt_dir": str(roots["g01"]),
        "g01_receipt_artifacts_checked": integrity_checks.get("g01_receipt_attempt2_artifacts_match"),
        "g01_orig1024_seed47_train_spec": g01_train_spec.get("payload"),
        "g03_ntp_mean_seed47_data_sha_matches_g01_orig1024": bool(
            g01_train_spec.get("payload", {}).get("data_sha256")
            == td["runs"]["ntp_mean|seed47"].get("data_sha256")),
        "g01_orig1024_seed47_history_loss_first_last": [rnd(g01_h[0]["loss"]), rnd(g01_h[-1]["loss"])],
        "g01_orig1024_seed47_grad_norm_first_last": [rnd(g01_h[0]["grad_norm"]), rnd(g01_h[-1]["grad_norm"])],
        "g01_orig1024_seed47_delta_norm": summarize_numbers(g01_delta.tolist()),
        "q04_init_rows_sha256": manifest["sha256"].get("q04_init_safetensors"),
        "g03_init_equals_q04_init": td.get("init"),
        "g03_teacher_layer": td.get("teacher_layer"),
    }
    cpu = {
        "embedding_diff": embedding_diff,
        "label_coverage": coverage,
        "schedule_coverage": sched_cov,
        "history_adam": history_adam,
        "dynamic_ntp_equivalence": dyn_eq,
        "teacher_cache_summary": teacher_cache,
        "tokenizer_dev_expected_coverage": tok_cov,
        "controls": controls,
        "integrity": {
            "checks_count": len(integrity_checks),
            "all_ok": bool(all(integrity_checks.values())),
            "mismatches": integrity_mismatches,
            "checks": integrity_checks,
        },
    }
    return {
        "_stage": "cpu",
        "generated_at": C.now_utc(),
        "host": host_metadata(roots["root"]),
        "duration_s": round(time.time() - t0, 2),
        "inputs": manifest,
        "free_generation": free_gen,
        "stability_checks": stability_checks,
        "cpu": cpu,
    }


# --------------------------------------------------------------------------- GPU binding stage
def _requires_grad_rows_summary(model):
    try:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        ie = base.get_input_embeddings()
        oe = base.get_output_embeddings()
        ri = getattr(ie, "rows", None)
        ro = getattr(oe, "rows", None)
        out = {
            "input_module": type(ie).__name__,
            "output_module": type(oe).__name__,
            "input_vocab": int(ie.weight.shape[0]) if hasattr(ie, "weight") else None,
            "output_vocab": int(oe.weight.shape[0]) if hasattr(oe, "weight") else None,
            "rows_parameter": ri is not None,
            "rows_shape": list(ri.shape) if ri is not None else None,
            "input_output_shared_parameter": bool(ri is not None and ri is ro),
            "input_output_same_data_ptr": bool(ri is not None and ro is not None and ri.data_ptr() == ro.data_ptr()),
            "old_input_output_tied": bool(
                ri is not None and ro is not None
                and ie.old.weight.data_ptr() == oe.old.weight.data_ptr()),
        }
        if ri is None:
            out["full_embedding_input_output_same_data_ptr"] = bool(
                hasattr(ie, "weight") and hasattr(oe, "weight")
                and ie.weight.data_ptr() == oe.weight.data_ptr())
        return out
    except Exception as e:
        return {"error": str(e)[:300]}


def _binding_for_run(roots, td, arm, seed, vocab):
    import torch
    import trainlib as T
    from safetensors.torch import load_file
    key = f"{arm}|seed{seed}"
    rec = td["runs"][key]
    rows_path = Path(rec["rows_path"])
    ckpt_path = Path(rec["checkpoint_path"])
    rows_sf = load_file(str(rows_path))["rows"].float()
    ck = torch.load(str(ckpt_path), map_location="cpu")
    ck_rows = ck["rows"].float()
    model_rows_key = None
    model_rows_ok = None
    for mk, mv in (ck.get("model") or {}).items():
        if mk.endswith("rows"):
            model_rows_key = mk
            model_rows_ok = bool(torch.equal(mv.float().cpu(), ck_rows))
            break
    mapping = vocab.get("original_1024_mapping") or []
    tok_map_ok = True
    tok_map_mismatches = []
    load_results = []
    saved_logits = []
    saved_new_cols = []
    # fixed dev zh-my rows for deterministic logits comparison
    dev = [r for r in _read_jsonl(roots["dev900"]) if r.get("direction") == "zh-my"][:4]
    from transformers import AutoTokenizer
    base_tok = AutoTokenizer.from_pretrained(str(roots["base18"]), local_files_only=True)
    for load_idx in (1, 2):
        tok, model = T.eval_trained_model(rows_path=str(rows_path), n_new=1024, tok_dir=str(roots["q04_dir"]))
        model.eval()
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        ie = base.get_input_embeddings()
        oe = base.get_output_embeddings()
        ri = getattr(ie, "rows", None)
        ro = getattr(oe, "rows", None)
        checks = {
            "rows_parameter_present": bool(ri is not None and ro is not None),
            "shared_parameter_identity": bool(ri is not None and ri is ro),
            "shared_data_ptr": bool(ri is not None and ro is not None and ri.data_ptr() == ro.data_ptr()),
            "old_input_output_tied": bool(
                ri is not None and ro is not None
                and ie.old.weight.data_ptr() == oe.old.weight.data_ptr()),
            "tokenizer_len_121842": bool(len(tok) == ORIG_VOCAB + 1024),
            "tokenizer_old_first_last_unchanged": bool(
                tok.convert_ids_to_tokens(0) == base_tok.convert_ids_to_tokens(0)
                and tok.convert_ids_to_tokens(ORIG_VOCAB - 1) == base_tok.convert_ids_to_tokens(ORIG_VOCAB - 1)),
        }
        if load_idx == 1:
            tok_map_ok = bool(len(mapping) == 1024 and len(tok) == ORIG_VOCAB + 1024)
            for i in range(1024):
                tid = ORIG_VOCAB + i
                s_vocab = (mapping[i] or {}).get("string")
                s_tok = tok.convert_ids_to_tokens(tid)
                try:
                    back = tok.convert_tokens_to_ids(s_tok)
                except Exception:
                    back = None
                if not (s_vocab == s_tok and back == tid and int((mapping[i] or {}).get("new_id", -1)) == tid):
                    tok_map_ok = False
                    if len(tok_map_mismatches) < 10:
                        tok_map_mismatches.append({"i": i, "id": tid, "vocab": s_vocab,
                                                   "tok": s_tok, "back": back})
        rows_i = ri.detach().float().cpu() if ri is not None else None
        row_exact = None
        max_diff = None
        per_row_max = None
        if rows_i is not None:
            diff = (rows_i - ck_rows).abs()
            row_exact = bool(torch.equal(rows_i, ck_rows))
            max_diff = float(diff.max()) if diff.numel() else 0.0
            per_row_max = diff.max(dim=1).values.tolist() if diff.numel() else []
        checks["all_1024_rows_exact_equal_to_checkpoint"] = bool(row_exact)
        # forward binding on fixed prompts
        model_forward_diffs = []
        matmul_diffs = []
        per_row_col_match = []
        last_new_cols = []
        for r in dev:
            pids = M.prepare_prompt_ids(tok, base_tok, r)
            x = torch.tensor([pids], dtype=torch.long, device="cuda")
            am = torch.ones_like(x)
            with torch.inference_mode():
                full = model(input_ids=x, attention_mask=am, use_cache=False).logits[0, -1].float()
                causal, inner, head = T.inner_and_head(model)
                out_in = inner(input_ids=x, attention_mask=am, use_cache=False)
                hidden = out_in.last_hidden_state if hasattr(out_in, "last_hidden_state") else out_in[0]
                h_last = hidden[0, -1:]
                manual = head(h_last)[0].float()
                model_forward_diffs.append(float((full - manual).abs().max()))
                new_cols = manual[ORIG_VOCAB:]
                rows_mat = ri.detach().float()
                expect = h_last.float() @ rows_mat.T
                d = (new_cols.unsqueeze(0) - expect).abs()
                matmul_diffs.append(float(d.max()))
                per_row_col_match.append(bool(d.max() <= 0.1))
                # check row index mapping for this hidden against all 1024 rows
                last_new_cols.append(new_cols.cpu())
        checks["forward_uses_split_output_new_cols"] = bool(
            all(x <= 0.05 for x in model_forward_diffs))
        checks["row_logit_equals_h_dot_rows_all_1024"] = bool(
            all(x <= 0.1 for x in matmul_diffs) and len(matmul_diffs) > 0)
        checks["full_logits_shape_121842"] = bool(full.shape[-1] == ORIG_VOCAB + 1024)
        checks["rows_reload_exact"] = bool(row_exact)
        load_results.append({
            "load": load_idx,
            "checks": checks,
            "rows_max_abs_diff_vs_checkpoint": rnd(max_diff),
            "rows_per_row_max_abs_diff": [rnd(x) for x in (per_row_max or [])],
            "model_forward_vs_manual_head_max_abs_diff": [rnd(x) for x in model_forward_diffs],
            "new_cols_vs_h_dot_rows_max_abs_diff": [rnd(x) for x in matmul_diffs],
            "new_cols_match_tolerance_0.1": per_row_col_match,
        })
        saved_logits.append(full.cpu().float())
        saved_new_cols.append(torch.stack(last_new_cols))
        del model, tok, ie, oe, ri, ro
        gc.collect()
        torch.cuda.empty_cache()
    # compare two loads
    reload_logit_diff = max(float((a - b).abs().max()) for a, b in zip(saved_logits[0], saved_logits[1]))
    reload_cols_diff = max(float((a - b).abs().max()) for a, b in zip(saved_new_cols[0], saved_new_cols[1]))
    row_cols_diff = float((saved_new_cols[0] - saved_new_cols[1]).abs().max())
    checks_all = {}
    for lr in load_results:
        for k, v in lr["checks"].items():
            checks_all[k] = bool(checks_all.get(k, True) and v)
    checks_all["token_id_row_mapping_all_1024"] = bool(tok_map_ok)
    checks_all["reload2_logits_identical"] = bool(reload_logit_diff <= 0.05)
    checks_all["reload2_new_cols_identical"] = bool(reload_cols_diff <= 0.1)
    checks_all["rows_sha_matches_record"] = bool(C.sha256_file(rows_path) == rec.get("rows_sha256"))
    checks_all["checkpoint_rows_equal_safetensors"] = bool(torch.equal(ck_rows, rows_sf))
    checks_all["checkpoint_model_rows_equal"] = bool(model_rows_ok is not False)
    checks_all["old_rows_unchanged_recorded"] = bool(rec.get("old_rows_unchanged") is True)
    binding_ok = bool(all(checks_all.values()))
    return {
        "run_id": key, "arm": arm, "seed": seed,
        "rows_path": str(rows_path), "rows_sha256": rec.get("rows_sha256"),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": rec.get("checkpoint_sha256"),
        "checkpoint_model_rows_key": model_rows_key,
        "all_1024_rows_checked": True,
        "rows_verified_per_row": 1024,
        "token_mapping_mismatches": tok_map_mismatches[:10],
        "checks": checks_all,
        "binding_ok": binding_ok,
        "reload2_logits_max_abs_diff": rnd(reload_logit_diff),
        "reload2_new_cols_max_abs_diff": rnd(reload_cols_diff),
        "loads": load_results,
        "old_rows_unchanged_recorded": bool(rec.get("old_rows_unchanged") is True),
        "old_embedding_sha_before": rec.get("old_embedding_sha_before"),
        "old_embedding_sha_after": rec.get("old_embedding_sha_after"),
        "old_rows_sha_matches_before_after": bool(
            rec.get("old_embedding_sha_before") == rec.get("old_embedding_sha_after")),
    }


def run_binding_stage(roots):
    t0 = time.time()
    import torch
    td = json.loads((roots["g03"] / "td.json").read_text(encoding="utf-8"))
    vocab = json.loads((roots["r49c01"] / "vocab.json").read_text(encoding="utf-8"))
    out = {}
    for key in REQUIRED_BINDING_RUNS:
        arm, seed_s = key.split("|seed")
        print(f"[binding] {key}", flush=True)
        res = _binding_for_run(roots, td, arm, int(seed_s), vocab)
        out[key] = res
        print(f"[binding] {key} ok={res['binding_ok']}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    return {"_stage": "binding", "generated_at": C.now_utc(),
            "duration_s": round(time.time() - t0, 2), "binding": out}


# --------------------------------------------------------------------------- GPU teacher stage
def _load_variant(roots, variant):
    import torch
    import trainlib as T
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from safetensors.torch import load_file
    if variant == "base18":
        tok = AutoTokenizer.from_pretrained(str(roots["base18"]), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(roots["base18"]), local_files_only=True, dtype=torch.float16, device_map={"": 0})
        return tok, model.eval(), {"kind": "base18"}
    if variant == "q07":
        tok, model, meta = M.load_arm("q07")
        return tok, model.eval(), dict(meta)
    if variant == "q04":
        tok, model, meta = M.load_arm("q04")
        return tok, model.eval(), dict(meta)
    if variant == "init_rows":
        tok = AutoTokenizer.from_pretrained(str(roots["q04_dir"]), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(roots["base18"]), local_files_only=True, dtype=torch.float16, device_map={"": 0})
        model.requires_grad_(False)
        rows = load_file(str(roots["q04_init"]))["rows"]
        T.attach_rows(model, rows)
        model.config.vocab_size = ORIG_VOCAB + rows.shape[0]
        return tok, model.eval(), {"kind": "base18+Q04_init_rows", "rows_path": str(roots["q04_init"])}
    if variant.startswith("g01_orig1024|seed"):
        seed = int(variant.split("seed")[1])
        base = roots["g01"] / "train" / "orig1024" / f"seed{seed}"
        tok, model = T.eval_trained_model(
            adapter_dir=str(base / "adapter"), rows_path=str(base / "rows.safetensors"),
            n_new=1024, tok_dir=str(roots["q04_dir"]))
        return tok, model.eval(), {"kind": "rows+LoRA+g01_orig1024", "adapter": str(base / "adapter"),
                                   "rows": str(base / "rows.safetensors"), "seed": seed}
    if "|seed" in variant:
        arm, seed_s = variant.split("|seed")
        seed = int(seed_s)
        base = roots["g03"] / "train" / arm / f"seed{seed}"
        tok, model = T.eval_trained_model(
            rows_path=str(base / "rows.safetensors"), n_new=1024, tok_dir=str(roots["q04_dir"]))
        return tok, model.eval(), {"kind": "rows_only", "arm": arm, "seed": seed,
                                   "rows": str(base / "rows.safetensors")}
    raise ValueError(f"unknown teacher variant {variant}")


def _targets_from_logits_row(torch_mod, logits_f, labels, tok, orig_vocab, eos_id, row_id):
    """Compute target-position metrics for one row; logits_f [L, V] float32 on device."""
    V = logits_f.shape[-1]
    n = len(labels)
    y = torch_mod.tensor(labels, dtype=torch_mod.long, device=logits_f.device)
    logp = torch_mod.log_softmax(logits_f, dim=-1)
    probs = logp.exp()
    tgt_logit = logits_f.gather(1, y[:, None]).squeeze(1)
    tgt_logp = logp.gather(1, y[:, None]).squeeze(1)
    tgt_prob = probs.gather(1, y[:, None]).squeeze(1)
    top1_logit, top1_idx = logits_f.max(dim=-1)
    top1_prob = probs.max(dim=-1).values
    old_logits = logits_f[:, :orig_vocab]
    top_old_logit, top_old_idx = old_logits.max(dim=-1)
    top_old_prob = probs.gather(1, top_old_idx[:, None]).squeeze(1)
    if V > orig_vocab:
        new_logits = logits_f[:, orig_vocab:]
        max_new_logit, max_new_idx_rel = new_logits.max(dim=-1)
        max_new_prob = probs[:, orig_vocab:].max(dim=-1).values
        sum_new_prob = probs[:, orig_vocab:].sum(dim=-1)
        rank = (logits_f > tgt_logit[:, None]).sum(dim=-1) + 1
        rank_new = (new_logits > tgt_logit[:, None]).sum(dim=-1) + 1
        max_new_idx = max_new_idx_rel + orig_vocab
    else:
        max_new_logit = torch_mod.full_like(tgt_logit, float("-inf"))
        max_new_idx = torch_mod.full_like(top1_idx, -1)
        max_new_prob = torch_mod.zeros_like(tgt_logit)
        sum_new_prob = torch_mod.zeros_like(tgt_logit)
        rank = (logits_f > tgt_logit[:, None]).sum(dim=-1) + 1
        rank_new = torch_mod.ones_like(rank)
    # move scalars to CPU lists
    cols = {
        "logit": tgt_logit.cpu().tolist(), "logp": tgt_logp.cpu().tolist(),
        "prob": tgt_prob.cpu().tolist(), "rank": rank.cpu().tolist(),
        "rank_new": rank_new.cpu().tolist(),
        "top1_id": top1_idx.cpu().tolist(), "top1_logit": top1_logit.cpu().tolist(),
        "top1_prob": top1_prob.cpu().tolist(),
        "top_old_id": top_old_idx.cpu().tolist(), "top_old_logit": top_old_logit.cpu().tolist(),
        "top_old_prob": top_old_prob.cpu().tolist(),
        "max_new_id": max_new_idx.cpu().tolist(), "max_new_logit": max_new_logit.cpu().tolist(),
        "max_new_prob": max_new_prob.cpu().tolist(), "sum_new_prob": sum_new_prob.cpu().tolist(),
    }
    targets = []
    for t in range(n):
        lbl = int(labels[t])
        is_new = bool(lbl >= orig_vocab)
        is_eos = bool(lbl == eos_id)
        top1_id = int(cols["top1_id"][t])
        top_old_id = int(cols["top_old_id"][t])
        max_new_id = int(cols["max_new_id"][t])
        margin_old = float(cols["logit"][t] - cols["top_old_logit"][t])
        margin_new = float(cols["logit"][t] - cols["max_new_logit"][t]) if V > orig_vocab else None
        rec = {
            "pos": t, "label_id": lbl, "is_new": is_new, "is_eos": is_eos,
            "is_first": t == 0,
            "logit": rnd(cols["logit"][t]), "logp": rnd(cols["logp"][t]),
            "prob": rnd(cols["prob"][t]), "rank": int(cols["rank"][t]),
            "rank_within_new": int(cols["rank_new"][t]) if is_new else None,
            "top1_id": top1_id, "top1_is_new": bool(top1_id >= orig_vocab),
            "top1_prob": rnd(cols["top1_prob"][t]),
            "top_old_id": top_old_id, "top_old_prob": rnd(cols["top_old_prob"][t]),
            "top_old_logit": rnd(cols["top_old_logit"][t]),
            "max_new_id": max_new_id if V > orig_vocab else None,
            "max_new_prob": rnd(cols["max_new_prob"][t]),
            "max_new_logit": rnd(cols["max_new_logit"][t]) if V > orig_vocab else None,
            "sum_new_prob": rnd(cols["sum_new_prob"][t]),
            "margin_vs_best_old": rnd(margin_old),
            "margin_vs_best_new": rnd(margin_new),
        }
        if t == 0:
            rec["label_string"] = tok.convert_ids_to_tokens(lbl) if 0 <= lbl < len(tok) else None
            rec["top_old_string"] = tok.convert_ids_to_tokens(top_old_id) if 0 <= top_old_id < len(tok) else None
            rec["top1_string"] = tok.convert_ids_to_tokens(top1_id) if 0 <= top1_id < len(tok) else None
            rec["max_new_string"] = (
                tok.convert_ids_to_tokens(max_new_id) if 0 <= max_new_id < len(tok) else None)
        targets.append(rec)
    return targets


def _aggregate_targets(targets, eos_id):
    def _bucket(ts):
        new = [x for x in ts if x["is_new"]]
        old = [x for x in ts if (not x["is_new"]) and (not x["is_eos"])]
        non_eos = [x for x in ts if not x["is_eos"]]
        out = {
            "n_targets": len(ts),
            "n_new": len(new),
            "n_old": len(old),
            "n_eos": sum(1 for x in ts if x["is_eos"]),
            "ce_mean": rnd(sum(-x["logp"] for x in ts if x["logp"] is not None) / max(1, sum(1 for x in ts if x["logp"] is not None))),
            "top1_count": sum(1 for x in non_eos if x["top1_id"] == x["label_id"]),
            "top1_accuracy": rnd(sum(1 for x in non_eos if x["top1_id"] == x["label_id"]) / max(1, len(non_eos))),
        }
        if new:
            pos_margin = sum(1 for x in new if (x["margin_vs_best_old"] or 0) > 0)
            out["new_token_targets"] = {
                "n": len(new),
                "top1_count": sum(1 for x in new if x["top1_id"] == x["label_id"]),
                "top1_accuracy": rnd(sum(1 for x in new if x["top1_id"] == x["label_id"]) / len(new)),
                "top5_count": sum(1 for x in new if x["rank"] <= 5),
                "top10_count": sum(1 for x in new if x["rank"] <= 10),
                "top20_count": sum(1 for x in new if x["rank"] <= 20),
                "top50_count": sum(1 for x in new if x["rank"] <= 50),
                "prob": summarize_numbers([x["prob"] for x in new]),
                "logit": summarize_numbers([x["logit"] for x in new]),
                "rank": summarize_numbers([x["rank"] for x in new]),
                "rank_within_new": summarize_numbers([x["rank_within_new"] for x in new]),
                "margin_vs_best_old": summarize_numbers([x["margin_vs_best_old"] for x in new]),
                "margin_positive_count": pos_margin,
                "margin_positive_fraction": rnd(pos_margin / len(new)),
                "top1_is_new_count": sum(1 for x in new if x["top1_is_new"]),
                "top1_is_new_fraction": rnd(sum(1 for x in new if x["top1_is_new"]) / len(new)),
                "max_new_prob": summarize_numbers([x["max_new_prob"] for x in new]),
                "sum_new_prob": summarize_numbers([x["sum_new_prob"] for x in new]),
                "ce_mean": rnd(sum(-x["logp"] for x in new) / len(new)),
            }
            out["new_token_targets"]["top1_count"] = int(out["new_token_targets"]["top1_count"])
        else:
            out["new_token_targets"] = {"n": 0, "top1_count": 0, "top1_accuracy": None}
        if old:
            out["old_token_targets"] = {
                "n": len(old),
                "top1_count": sum(1 for x in old if x["top1_id"] == x["label_id"]),
                "top1_accuracy": rnd(sum(1 for x in old if x["top1_id"] == x["label_id"]) / len(old)),
                "top1_is_new_count": sum(1 for x in old if x["top1_is_new"]),
                "top1_is_new_fraction": rnd(sum(1 for x in old if x["top1_is_new"]) / len(old)),
                "sum_new_prob": summarize_numbers([x["sum_new_prob"] for x in old]),
                "max_new_prob": summarize_numbers([x["max_new_prob"] for x in old]),
            }
        return out

    first = [x for x in targets if x["is_first"]]
    first_new = [x for x in first if x["is_new"]]
    first_old = [x for x in first if (not x["is_new"]) and not x["is_eos"]]
    out = _bucket(targets)
    out["first_target"] = _bucket(first)
    out["first_target_new"] = _bucket(first_new)
    out["first_target_old"] = _bucket(first_old)
    # merge nested new token metrics from first_target_new into flat if needed
    return out


def _teacher_for_variant(roots, variant, tok, model, dev_rows, base_tok, batch_size=16, max_rows=None):
    import torch
    import trainlib as T
    rows = dev_rows if max_rows is None else dev_rows[:int(max_rows)]
    records = []
    for r in rows:
        pids = M.prepare_prompt_ids(tok, base_tok, r)
        ref = tok.encode(r["reference"], add_special_tokens=False)
        labels = list(ref) + [int(tok.eos_token_id)]
        inp = list(pids) + list(ref)
        records.append({"row": r, "prompt_ids": pids, "ref_ids": ref, "labels": labels,
                        "input_ids": inp, "positions": list(range(len(pids) - 1, len(pids) + len(ref)))})
    # sort by length for efficient batching, retaining row order in output by id
    records_sorted = sorted(records, key=lambda x: len(x["input_ids"]))
    per_row = []
    all_targets = []
    causal, inner, head = T.inner_and_head(model)
    for k in range(0, len(records_sorted), batch_size):
        batch = records_sorted[k:k + batch_size]
        width = max(len(x["input_ids"]) for x in batch)
        pad = int(tok.eos_token_id)
        inp = torch.full((len(batch), width), pad, dtype=torch.long, device="cuda")
        am = torch.zeros((len(batch), width), dtype=torch.long, device="cuda")
        for j, x in enumerate(batch):
            L = len(x["input_ids"])
            inp[j, :L] = torch.tensor(x["input_ids"], dtype=torch.long, device="cuda")
            am[j, :L] = 1
        with torch.inference_mode():
            out_in = inner(input_ids=inp, attention_mask=am, use_cache=False)
            hidden = out_in.last_hidden_state if hasattr(out_in, "last_hidden_state") else out_in[0]
            sels = []
            meta = []
            for j, x in enumerate(batch):
                pos = torch.tensor(x["positions"], dtype=torch.long, device="cuda")
                h = hidden[j].index_select(0, pos)
                sels.append(h)
                meta.append((j, x, len(x["positions"])))
            sel = torch.cat(sels, dim=0)
            logits_sel = head(sel)  # fp16 [total_targets, V]
            off = 0
            for j, x, npos in meta:
                lf = logits_sel[off:off + npos].float()
                off += npos
                targets = _targets_from_logits_row(
                    torch, lf, x["labels"], tok, ORIG_VOCAB, int(tok.eos_token_id), x["row"]["id"])
                all_targets.extend(targets)
                row_new = [t for t in targets if t["is_new"]]
                per_row.append({
                    "id": x["row"]["id"],
                    "n_targets": len(targets),
                    "n_new_targets": len(row_new),
                    "n_old_targets": sum(1 for t in targets if (not t["is_new"]) and not t["is_eos"]),
                    "ce_mean": rnd(sum(-t["logp"] for t in targets) / max(1, len(targets))),
                    "top1_accuracy": rnd(sum(1 for t in targets if (not t["is_eos"]) and t["top1_id"] == t["label_id"]) / max(1, sum(1 for t in targets if not t["is_eos"]))),
                    "new_top1_accuracy": rnd(sum(1 for t in row_new if t["top1_id"] == t["label_id"]) / len(row_new)) if row_new else None,
                    "new_mean_rank": rnd(sum(t["rank"] for t in row_new) / len(row_new)) if row_new else None,
                    "new_mean_prob": rnd(sum(t["prob"] for t in row_new) / len(row_new)) if row_new else None,
                    "new_mean_margin_vs_best_old": rnd(sum(t["margin_vs_best_old"] for t in row_new) / len(row_new)) if row_new else None,
                    "first_target": next(({k: v for k, v in t.items() if k != "is_first"}
                                          for t in targets if t["is_first"]), None),
                })
    aggregates = _aggregate_targets(all_targets, int(tok.eos_token_id))
    return {
        "rows": len(rows),
        "batch_size": batch_size,
        "target_definition": "zh-my Dev450 reference tokens + EOS under each variant tokenizer; logits at teacher-forced positions",
        "aggregates": aggregates,
        "per_row": per_row,
    }


def run_teacher_stage(roots, variants=None, batch_size=16, max_rows=None):
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer
    variants = tuple(variants) if variants else REQUIRED_TEACHER_VARIANTS
    dev = [r for r in _read_jsonl(roots["dev900"]) if r.get("direction") == "zh-my"]
    base_tok = AutoTokenizer.from_pretrained(str(roots["base18"]), local_files_only=True)
    out = {}
    for variant in variants:
        t1 = time.time()
        print(f"[teacher] loading {variant}", flush=True)
        tok, model, meta = _load_variant(roots, variant)
        binding_summary = _requires_grad_rows_summary(model)
        binding_summary["tokenizer_len"] = len(tok)
        print(f"[teacher] running {variant} rows={len(dev) if max_rows is None else max_rows}", flush=True)
        res = _teacher_for_variant(
            roots, variant, tok, model, dev, base_tok,
            batch_size=batch_size, max_rows=max_rows)
        res.update({
            "variant": variant,
            "source_meta": meta,
            "binding": binding_summary,
            "duration_s": round(time.time() - t1, 2),
        })
        out[variant] = res
        print(f"[teacher] done {variant} in {res['duration_s']}s "
              f"new_top1={res['aggregates']['new_token_targets'].get('top1_count')}", flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    return {"_stage": "teacher", "generated_at": C.now_utc(),
            "duration_s": round(time.time() - t0, 2), "teacher_forcing": out}


# --------------------------------------------------------------------------- GPU gradient stage
def _no_step_grad_for_state(roots, rows_tensor, step_index, expected_history, rows_by_id, schedule, tok):
    """One forward + one backward (no optimizer, no step); split input/output path grads."""
    import torch
    import torch.nn.functional as F
    import trainlib as T
    pad = int(tok.eos_token_id)
    model, _tok2, rows_param, meta = T.build_rows_base_model(
        1024, rows_tensor, tok_dir=str(roots["q04_dir"]), retry_level=0)
    model.train()
    emb = model.get_input_embeddings()
    head = model.get_output_embeddings()
    captured = {"emb_ids": [], "emb_grad": [], "head_x": [], "head_grad_new": []}

    def emb_pre(mod, args):
        captured["emb_ids"].append(args[0].detach())

    def emb_bwd(mod, grad_in, grad_out):
        captured["emb_grad"].append(grad_out[0].detach())

    def head_pre(mod, args):
        captured["head_x"].append(args[0].detach())

    def head_bwd(mod, grad_in, grad_out):
        captured["head_grad_new"].append(grad_out[0][:, ORIG_VOCAB:].detach())

    hooks = [
        emb.register_forward_pre_hook(emb_pre),
        emb.register_full_backward_hook(emb_bwd),
        head.register_forward_pre_hook(head_pre),
        head.register_full_backward_hook(head_bwd),
    ]
    batch_ids = schedule[int(step_index)]
    comb_rows = sorted([rows_by_id[rid] for rid in batch_ids],
                       key=lambda r: len(r["prompt_ids"]) + len(r["response_ids"]))
    # partition exactly as trainlib.train_loop comb_mode (mb_limit=16, tok_limit=2048)
    parts, part, tok_c = [], [], 0
    for row in comb_rows:
        n = len(row["response_ids"])
        if part and (len(part) >= 16 or tok_c + n > 2048):
            parts.append(part)
            part, tok_c = [], 0
        part.append(row)
        tok_c += n
    if part:
        parts.append(part)
    dw = {"zh-my": 0.75, "my-zh": 0.25}
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    scale = float(scaler.get_scale())
    loss_sum = torch.zeros((), device="cuda", dtype=torch.float32)
    causal, inner_model, head_mod = T.inner_and_head(model)
    try:
        for part in parts:
            vals = T.collate(part, pad)
            tensors = {k: torch.tensor(v, dtype=torch.long, device="cuda") for k, v in vals.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                out_in = inner_model(input_ids=tensors["input_ids"],
                                     attention_mask=tensors["attention_mask"], use_cache=False)
                hidden_all = out_in.last_hidden_state if hasattr(out_in, "last_hidden_state") else out_in[0]
                labels_ = tensors["labels"]
                shifted = labels_[:, 1:]
                mask_ = shifted.ne(-100)
                counts = mask_.sum(dim=1).float()
                sel_h = hidden_all[:, :-1, :][mask_]
                logits_sel = head_mod(sel_h)
                ce = F.cross_entropy(logits_sel.float(), shifted[mask_], reduction="none")
                row_ids = mask_.nonzero()[:, 0]
                sums = hidden_all.new_zeros((hidden_all.shape[0],), dtype=torch.float32).index_add_(0, row_ids, ce)
                sent = sums / counts.clamp(min=1)
                dcnt = {}
                for rr in part:
                    dcnt[rr["direction"]] = dcnt.get(rr["direction"], 0) + 1
                w_rows = torch.tensor(
                    [dw[rr["direction"]] / max(1, dcnt[rr["direction"]]) for rr in part],
                    dtype=torch.float32, device="cuda")
                ntp_loss = (sent * w_rows).sum()
                loss = ntp_loss * 1.0
            scaler.scale(loss).backward()
            loss_sum += loss.detach().float()
    finally:
        for h in hooks:
            h.remove()
    loss_val = float(loss_sum.cpu())
    total_grad = rows_param.grad.detach().float() / scale
    # Input-path contribution: scatter embedding backward grad for new-token input positions.
    inp_grad = torch.zeros_like(total_grad)
    if captured["emb_grad"]:
        for ids, go in zip(captured["emb_ids"], captured["emb_grad"]):
            gof = go.float() / scale  # [B,T,H]
            new_mask = ids >= ORIG_VOCAB
            if bool(new_mask.any()):
                ridx = (ids[new_mask] - ORIG_VOCAB).reshape(-1)
                vals = gof[new_mask]  # [n,H]
                inp_grad.index_add_(0, ridx, vals)
    out_grad = torch.zeros_like(total_grad)
    if captured["head_grad_new"]:
        for x, gnew in zip(captured["head_x"], captured["head_grad_new"]):
            xf = x.float()
            gf = gnew.float() / scale  # [N,1024]
            out_grad.add_(gf.T @ xf)
    residual = total_grad - (inp_grad + out_grad)
    total_norm = total_grad.norm(dim=1)
    inp_norm = inp_grad.norm(dim=1)
    out_norm = out_grad.norm(dim=1)
    tr = total_norm.tolist()
    ir = inp_norm.tolist()
    orr = out_norm.tolist()
    # class breakdown
    cov = new_token_coverage(list(rows_by_id.values()), ORIG_VOCAB, 1024)
    classes = cov["occurrence_token_ids"]
    class_stats = {}
    for cls, ids in classes.items():
        if not ids:
            class_stats[cls] = {"n": 0}
            continue
        idx = torch.tensor(ids, dtype=torch.long)
        class_stats[cls] = {
            "n": len(ids),
            "total_norm": summarize_numbers(total_norm[idx].tolist()),
            "input_norm": summarize_numbers(inp_norm[idx].tolist()),
            "output_norm": summarize_numbers(out_norm[idx].tolist()),
            "output_fraction": summarize_numbers((out_norm[idx] / (total_norm[idx] + 1e-12)).tolist()),
        }
    top = torch.topk(total_norm, k=min(10, total_norm.numel()))
    top_rows = []
    for val, idx in zip(top.values.tolist(), top.indices.tolist()):
        top_rows.append({"token_index": int(idx), "token_id": ORIG_VOCAB + int(idx),
                         "total_norm": rnd(val), "input_norm": rnd(float(inp_norm[idx])),
                         "output_norm": rnd(float(out_norm[idx]))})
    hist = expected_history
    res = {
        "step_index": int(step_index),
        "batch_ids": list(batch_ids),
        "recomputed_loss": rnd(loss_val),
        "expected_history_loss": rnd(hist.get("loss")),
        "loss_abs_diff": rnd(abs(loss_val - float(hist.get("loss", 0.0)))),
        "recomputed_grad_norm": rnd(float(total_norm.norm())),
        "expected_history_grad_norm": rnd(hist.get("grad_norm")),
        "grad_norm_rel_diff": rnd(abs(float(total_norm.norm()) - float(hist.get("grad_norm", 0.0)))
                                  / max(1e-12, float(hist.get("grad_norm", 0.0)))),
        "expected_history_grad_norm_raw": hist.get("grad_norm"),
        "gradient_decomposition": {
            "method": "single forward+backward; SplitEmbedding backward hook scatter (input path); SplitOutput grad_new.T @ x (output path); residual = total - (input+output)",
            "total_global_l2": rnd(float(total_grad.norm())),
            "input_path_global_l2": rnd(float(inp_grad.norm())),
            "output_path_global_l2": rnd(float(out_grad.norm())),
            "residual_global_l2": rnd(float(residual.norm())),
            "residual_relative_to_total": rnd(float(residual.norm()) / max(1e-12, float(total_grad.norm()))),
            "per_row_total_norm": summarize_numbers(tr),
            "per_row_input_norm": summarize_numbers(ir),
            "per_row_output_norm": summarize_numbers(orr),
            "per_row_output_fraction": summarize_numbers(
                [o / (t + 1e-12) for t, o in zip(tr, orr)]),
            "class_stats": class_stats,
            "top_total_rows": top_rows,
            "per_row": {"total_norm": [rnd(x) for x in tr],
                        "input_norm": [rnd(x) for x in ir],
                        "output_norm": [rnd(x) for x in orr]},
            "output_grad_from_scale": scale,
        },
    }
    del model, rows_param
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_grad_stage(roots):
    t0 = time.time()
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    schedule = json.loads((roots["r48c02"] / "schedule.json").read_text(encoding="utf-8"))["schedule"]
    student_rows = _read_jsonl(roots["g02"] / "student_rows_q04.jsonl")
    rows_by_id = {r["id"]: r for r in student_rows}
    tok = AutoTokenizer.from_pretrained(str(roots["q04_dir"]), local_files_only=True)
    ntp_train = roots["g03"] / "train" / "ntp_mean" / "seed47"
    hist = json.loads((ntp_train / "history.json").read_text(encoding="utf-8"))["history"]
    init_rows = load_file(str(roots["q04_init"]))["rows"].float()
    final_rows = load_file(str(ntp_train / "rows.safetensors"))["rows"].float()
    print("[grad] init rows step 0", flush=True)
    init_res = _no_step_grad_for_state(
        roots, init_rows, 0, hist[0], rows_by_id, schedule, tok)
    print("[grad] final rows step 199", flush=True)
    final_res = _no_step_grad_for_state(
        roots, final_rows, 199, hist[199], rows_by_id, schedule, tok)
    # compare
    init_tot = torch.tensor([x for x in init_res["gradient_decomposition"]["per_row"]["total_norm"]])
    final_tot = torch.tensor([x for x in final_res["gradient_decomposition"]["per_row"]["total_norm"]])
    comparison = {
        "total_grad_norm_init_vs_expected": init_res["grad_norm_rel_diff"],
        "total_grad_norm_final_vs_expected": final_res["grad_norm_rel_diff"],
        "loss_init_vs_expected": init_res["loss_abs_diff"],
        "loss_final_vs_expected": final_res["loss_abs_diff"],
        "per_row_total_norm_ratio_final_over_init": summarize_numbers(
            (final_tot / (init_tot + 1e-12)).tolist()),
        "input_output_global_l2_init": {
            "input": init_res["gradient_decomposition"]["input_path_global_l2"],
            "output": init_res["gradient_decomposition"]["output_path_global_l2"],
        },
        "input_output_global_l2_final": {
            "input": final_res["gradient_decomposition"]["input_path_global_l2"],
            "output": final_res["gradient_decomposition"]["output_path_global_l2"],
        },
    }
    out = {
        "ntp_mean|seed47": {
            "init": init_res,
            "final": final_res,
            "comparison": comparison,
        }
    }
    return {"_stage": "grad", "generated_at": C.now_utc(),
            "duration_s": round(time.time() - t0, 2), "gradient_attribution": out}


# --------------------------------------------------------------------------- stage IO / CLI
def _write_stage(path, obj):
    C.write_json_atomic(path, obj)
    print(f"wrote {path}", flush=True)


def _read_stage(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_compose(parts_dir, output_path, parts=None):
    parts_dir = Path(parts_dir)
    if parts is None:
        parts = {}
        for stage in ("cpu", "binding", "teacher", "grad"):
            p = parts_dir / f"{stage}.json"
            if not p.is_file():
                raise FileNotFoundError(f"missing stage part {p}")
            parts[stage] = _read_stage(p)
    cpu_part = parts.get("cpu") or {}
    meta = {
        "generated_at": C.now_utc(),
        "host": {"compose": host_metadata(cpu_part.get("inputs", {}).get("root", ""))},
    }
    # keep cpu stage host/receipt metadata if present
    if cpu_part.get("host"):
        meta["host"] = cpu_part["host"]
    report = compose_report(parts, meta)
    missing = validate_report_schema(report)
    if missing:
        raise RuntimeError(f"report schema invalid: {missing}")
    C.write_json_atomic(output_path, report)
    print(f"wrote final report {output_path}", flush=True)
    print(json.dumps({"schema": report["schema"], "verdict": report["verdict"]}, ensure_ascii=False), flush=True)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=None)
    ap.add_argument("--cache-root", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--parts-dir", default=None)
    ap.add_argument("--stage", choices=("cpu", "binding", "teacher", "grad", "compose", "all"),
                    default="all")
    ap.add_argument("--variants", default=None, help="comma-separated teacher variants")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args(argv)
    roots = resolve_roots(args.root, args.cache_root)
    output = Path(args.output) if args.output else (
        roots["root"] / "analysis" / "R49G03" / "functional-diagnostics-v1.json")
    parts_dir = Path(args.parts_dir) if args.parts_dir else output.parent
    parts_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    variants = tuple(v.strip() for v in args.variants.split(",") if v.strip()) if args.variants else None
    if args.stage == "cpu":
        obj = run_cpu_stage(roots)
        _write_stage(parts_dir / "cpu.json", obj)
        return obj
    if args.stage == "binding":
        obj = run_binding_stage(roots)
        _write_stage(parts_dir / "binding.json", obj)
        return obj
    if args.stage == "teacher":
        obj = run_teacher_stage(roots, variants=variants, batch_size=args.batch_size,
                                max_rows=args.max_rows)
        _write_stage(parts_dir / "teacher.json", obj)
        return obj
    if args.stage == "grad":
        obj = run_grad_stage(roots)
        _write_stage(parts_dir / "grad.json", obj)
        return obj
    if args.stage == "compose":
        return run_compose(parts_dir, output)
    # all
    parts = {}
    if args.cpu_only:
        parts["cpu"] = run_cpu_stage(roots)
        _write_stage(parts_dir / "cpu.json", parts["cpu"])
        return parts["cpu"]
    parts["cpu"] = run_cpu_stage(roots)
    _write_stage(parts_dir / "cpu.json", parts["cpu"])
    parts["binding"] = run_binding_stage(roots)
    _write_stage(parts_dir / "binding.json", parts["binding"])
    parts["teacher"] = run_teacher_stage(roots, variants=variants, batch_size=args.batch_size,
                                         max_rows=args.max_rows)
    _write_stage(parts_dir / "teacher.json", parts["teacher"])
    parts["grad"] = run_grad_stage(roots)
    _write_stage(parts_dir / "grad.json", parts["grad"])
    return run_compose(parts_dir, output, parts=parts)


if __name__ == "__main__":
    main()
