#!/usr/bin/env python3
"""Read-only post-processing for R49G01 (attempt-2).

Adds non-admission diagnostics on top of sealed R49G01 artifacts without modifying
selection.json, result.json, scores/outputs, receipts, vocab.json, lock.json, or any
frozen scoring code:
  * per-seed rep256 vs freq256 paired CIs (frozen FD COMET, raw COMET, chrF++,
    truncation-rate diff, fact-only critical-fact rate diff)
  * per-arm per-seed per-direction truncation, screen-critical, ambiguous, and
    fact-only critical-fact rates
  * Dev900 intrinsic source/reference token compression (vs base18 and orig1024)
    reported separately from realized `generated` token counts
  * hash-verified replay of R48C05 rep_rank, emitting rep512 and an explicit-tail
    1024 candidate ordering (candidate_only, formal_recipe_unchanged)

Pure helpers take injected modules/callables so unit tests run with stdlib only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

DEFAULT_ARMS = ("orig1024", "rep256", "freq256")
REQUIRED_SEEDS = (47, 83, 131)
DEFAULT_PAIRS = (("rep256", "freq256"),)
DEFAULT_OUTPUT_REL = ("analysis", "R49G01", "attempt-2", "postprocess-v1.json")
ORIG_VOCAB = 120818
Q04_NEW_UNIVERSE = 1024

CANDIDATE_FLAGS = {
    "candidate_only": True,
    "formal_recipe_unchanged": True,
    "replaces_vocab_json": False,
    "replaces_frozen_scoring": False,
}


class InputVerificationError(RuntimeError):
    """Raised when sealed input, receipt, hash, or fixed-Dev identity checks fail."""


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _scores_map(scores):
    if scores is None:
        return {}
    if isinstance(scores, dict):
        return scores
    return {x["id"]: x for x in scores}


def _chrf_of(sc):
    v = sc.get("chrfpp", sc.get("chrf"))
    return v if _num(v) else None


def _direction_order(dev_rows, lock):
    thr = (lock or {}).get("thresholds_frozen", {}) or {}
    dirs = []
    for d in (thr.get("target_direction", "zh-my"), thr.get("other_direction", "my-zh")):
        if d and d not in dirs:
            dirs.append(d)
    for r in dev_rows:
        if r.get("direction") not in dirs:
            dirs.append(r["direction"])
    return dirs


# --------------------------------------------------------------------------- project imports
def _load_project_deps(code_dir=None):
    """Import frozen project modules lazily; optionally pin exact code_dir on sys.path."""
    if code_dir is not None:
        cd = str(Path(code_dir).resolve())
        if not Path(cd).is_dir():
            raise InputVerificationError(f"code_dir not a directory: {cd}")
        if not sys.path or sys.path[0] != cd:
            if cd in sys.path:
                sys.path.remove(cd)
            sys.path.insert(0, cd)
    import common as C  # noqa: E402
    import modeling as M  # noqa: E402
    import handlers_r49 as H49  # noqa: E402
    if code_dir is not None:
        cdir = Path(code_dir).resolve()
        for mod in (C, M, H49, sys.modules.get("handlers_r48")):
            if mod is not None and Path(mod.__file__).resolve().parent != cdir:
                raise InputVerificationError(f"module {mod.__name__} loaded from unexpected path {mod.__file__}, expected {cdir}")
    return C, M, H49


def _module_identity(mod, C):
    p = Path(mod.__file__).resolve()
    return {"path": str(p), "sha256": C.sha256_file(p)}


# --------------------------------------------------------------------------- pure paired CIs
def paired_diff_ci(pairs, C, n_boot, seed):
    """Cluster bootstrap of precomputed paired differences.

    pairs: iterable of (family, diff_float_or_None). None diffs are omitted; caller
    marks computable=False when fixed-denominator inputs are incomplete.
    """
    groups = {}
    for fam, val in pairs:
        if val is not None:
            groups.setdefault(fam, []).append(float(val))
    groups = {k: v for k, v in sorted(groups.items()) if v}
    if not groups:
        return {"computable": False, "diff": None, "boot_mean": None, "ci95": [None, None],
                "n_families": 0, "n_items": 0, "n_boot": int(n_boot)}
    b = C.paired_bootstrap_family(groups, n_boot=int(n_boot), seed=int(seed))
    flat = [v for xs in groups.values() for v in xs]
    return {"computable": True, "diff": sum(flat) / len(flat), "boot_mean": b["mean"],
            "ci95": [b["lo"], b["hi"]], "n_families": b["n_families"],
            "n_items": b["n_items"], "n_boot": b["n_boot"]}


def _non_computable_ci(n_boot, expected_n):
    return {"computable": False, "diff": None, "boot_mean": None, "ci95": [None, None],
            "n_families": 0, "n_items": 0, "n_boot": int(n_boot), "expected_n": expected_n}


# --------------------------------------------------------------------------- per-arm rates
def arm_direction_stats(outputs, scores, dev_rows_d, direction, expected_n, C,
                        recorded_metrics=None, expected_total=None):
    """Fixed-denominator per-arm/per-seed/per-direction rates from raw JSONL records.

    reference facts come from locked dev_rows_d; truncation comes from output `capped`
    (or `truncated`). `screen_critical` includes truncated items and ambiguous refs per
    rule_based_screening_v1; `fact_only_critical` uses truncated=False.
    """
    outputs = list(outputs or [])
    smap = _scores_map(scores)
    expected_ids = [r["id"] for r in dev_rows_d]
    eset = set(expected_ids)
    dev_by = {r["id"]: r for r in dev_rows_d}
    d_items = [o for o in outputs if o.get("direction") == direction]
    d_ids = [o.get("id") for o in d_items]
    omap = {o["id"]: o for o in d_items if "id" in o}

    missing_or_failed = 0
    missing_id = 0
    bad_comet = 0
    bad_chrf = 0
    non_bool_capped = 0
    truncated_field_count = 0
    capped_count = 0
    screen_crit = screen_amb = screen_nonamb = 0
    ft_crit = ft_amb = ft_nonamb = 0
    issue_counts, ft_issue_counts = {}, {}
    comet_vals, chrf_vals, noncap_comet_vals = [], [], []

    for rid in expected_ids:
        o = omap.get(rid) or {}
        sc = smap.get(rid) or {}
        is_missing = rid not in omap
        if is_missing:
            missing_id += 1
        if is_missing or o.get("missing") or o.get("failed"):
            missing_or_failed += 1
        cap = bool(o.get("capped") or o.get("truncated")) if not is_missing else False
        if o.get("truncated"):
            truncated_field_count += 1
        if not is_missing and not isinstance(o.get("capped"), bool):
            non_bool_capped += 1
        capped_count += int(cap)

        cv, hv = sc.get("comet"), _chrf_of(sc)
        if _num(cv):
            comet_vals.append(float(cv))
            if not cap:
                noncap_comet_vals.append(float(cv))
        else:
            bad_comet += 1
        if hv is not None:
            chrf_vals.append(float(hv))
        else:
            bad_chrf += 1

        ref_text = (dev_by.get(rid) or {}).get("reference", "")
        hyp_text = o.get("translation", "") if isinstance(o.get("translation", ""), str) else ""
        ce_s = C.critical_error(ref_text, hyp_text, direction, truncated=cap)
        ce_f = C.critical_error(ref_text, hyp_text, direction, truncated=False)
        if ce_s["critical"]:
            screen_crit += 1
            if ce_s["ambiguous"]:
                screen_amb += 1
            else:
                screen_nonamb += 1
            for iss in ce_s["issues"]:
                issue_counts[iss] = issue_counts.get(iss, 0) + 1
        if ce_f["critical"]:
            ft_crit += 1
            if ce_f["ambiguous"]:
                ft_amb += 1
            else:
                ft_nonamb += 1
            for iss in ce_f["issues"]:
                ft_issue_counts[iss] = ft_issue_counts.get(iss, 0) + 1

    extra_dir_rows = sum(1 for o in outputs if o.get("direction") != direction and o.get("id") in eset)
    out_of_expected_ids = sum(1 for i in set(d_ids) if i not in eset)
    exact_dir_ids = (len(d_ids) == len(expected_ids) and set(d_ids) == eset)
    reasons = []
    if missing_id:
        reasons.append("missing_expected_ids")
    if missing_or_failed:
        reasons.append("missing_or_failed_flags")
    if not exact_dir_ids:
        reasons.append("direction_id_set_or_count_mismatch")
    if bad_comet:
        reasons.append("non_finite_or_missing_comet")
    if bad_chrf:
        reasons.append("non_finite_or_missing_chrfpp")
    if non_bool_capped:
        reasons.append("non_bool_capped_field")
    if extra_dir_rows:
        reasons.append("direction_label_mismatch_on_expected_ids")
    if out_of_expected_ids:
        reasons.append("unexpected_ids_in_direction")
    if expected_total is not None and len(outputs) != int(expected_total):
        reasons.append("total_output_row_count_mismatch")

    def rate(n):
        return (n / expected_n) if expected_n else None

    comet_raw_mean = (sum(comet_vals) / expected_n) if (len(comet_vals) == len(expected_ids) and expected_n) else None
    chrf_raw_mean = (sum(chrf_vals) / expected_n) if (len(chrf_vals) == len(expected_ids) and expected_n) else None
    rec_check = None
    if recorded_metrics is not None:
        rec_cap = recorded_metrics.get("capped")
        rec_cc = recorded_metrics.get("critical_count")
        rec_cm = recorded_metrics.get("comet_mean")
        rec_ch = recorded_metrics.get("chrfpp_mean")
        rec_check = {
            "capped_match": rec_cap == capped_count,
            "critical_count_match": rec_cc == screen_crit,
            "comet_mean_match": (_num(rec_cm) and comet_raw_mean is not None and abs(float(rec_cm) - comet_raw_mean) <= 1e-12),
            "chrfpp_mean_match": (_num(rec_ch) and chrf_raw_mean is not None and abs(float(rec_ch) - chrf_raw_mean) <= 1e-12),
        }
        rec_check["all_match"] = all(rec_check.values())

    return {
        "direction": direction,
        "expected_n": int(expected_n),
        "present_direction_rows": len(d_items),
        "total_output_rows_in_run": len(outputs),
        "complete": not reasons,
        "incomplete_reasons": sorted(set(reasons)),
        "missing_id_count": missing_id,
        "missing_or_failed_count": missing_or_failed,
        "capped_count": capped_count,
        "truncation_rate": rate(capped_count),
        "truncated_field_count": truncated_field_count,
        "non_bool_capped_field_count": non_bool_capped,
        "comet_raw_mean": comet_raw_mean,
        "chrfpp_raw_mean": chrf_raw_mean,
        "comet_noncapped_mean": (sum(noncap_comet_vals) / len(noncap_comet_vals)) if noncap_comet_vals else None,
        "noncapped_scored_count": len(noncap_comet_vals),
        "screen_critical_count": screen_crit,
        "screen_critical_rate": rate(screen_crit),
        "screen_critical_ambiguous_count": screen_amb,
        "screen_critical_non_ambiguous_count": screen_nonamb,
        "fact_only_critical_count": ft_crit,
        "fact_only_critical_rate": rate(ft_crit),
        "fact_only_critical_ambiguous_count": ft_amb,
        "fact_only_critical_non_ambiguous_count": ft_nonamb,
        "issue_counts_screen_incl_trunc": dict(sorted(issue_counts.items())),
        "fact_only_issue_counts": dict(sorted(ft_issue_counts.items())),
        "critical_method": "rule_based_screening_v1",
        "non_expert_screening": True,
        "denominator_convention": "fixed expected_n per direction; missing/failed never shrink denominator",
        "recorded_metrics_cross_check": rec_check,
    }


# --------------------------------------------------------------------------- paired comparison
def _extract_fd_comet(fx):
    return {
        "cand_mean": fx["comet_mean_cand"], "ref_mean": fx["comet_mean_ref"],
        "diff": fx["comet_diff"], "boot_mean": fx["comet_diff_bootstrap_mean"],
        "ci95": list(fx["ci95"]) if fx.get("ci95") is not None else [None, None],
        "n_families": fx["n_families"], "n_boot": fx["n_boot"], "expected_n": fx["expected_n"],
        "complete": fx["complete"],
        "convention": "frozen fixed_denominator_summary: truncated/failed/missing numerator=0 divided by expected_n",
    }


def compare_pair_seed(cand_run, ref_run, dev_rows, lock, *, C, H49, n_boot=None, boot_seed=None):
    """Per-seed paired comparison for one candidate/reference run pair.

    Embeds verbatim frozen H49._compare_run_records output and adds raw COMET/chrF++,
    FD/raw chrF++, truncation-rate, and fact-only critical-fact paired family CIs.
    """
    boot_cfg = (lock.get("scoring", {}) or {}).get("bootstrap", {}) or {}
    nb = int(n_boot or boot_cfg.get("n_boot", 10000))
    bseed = int(boot_cfg.get("seed", 47) if boot_seed is None else boot_seed)
    frozen = H49._compare_run_records(cand_run, ref_run, dev_rows, lock, n_boot=nb)
    co, cs = H49._run_outputs_and_scores(cand_run)
    ro, rs = H49._run_outputs_and_scores(ref_run)
    co = list(co or [])
    ro = list(ro or [])
    csc = _scores_map(cs)
    rsc = _scores_map(rs)
    dirs = _direction_order(dev_rows, lock)
    out_dirs = {}
    all_ok = bool(frozen.get("complete"))

    for d in dirs:
        drows = [r for r in dev_rows if r["direction"] == d]
        n = len(drows)
        dev_by = {r["id"]: r for r in drows}
        eset = set(dev_by)
        cmap = {o["id"]: o for o in co if o.get("direction") == d and "id" in o}
        rmap = {o["id"]: o for o in ro if o.get("direction") == d and "id" in o}
        c_d_ids = {o.get("id") for o in co if o.get("direction") == d}
        r_d_ids = {o.get("id") for o in ro if o.get("direction") == d}
        ids_ok = (len(c_d_ids) == n and len(r_d_ids) == n and c_d_ids == eset and r_d_ids == eset
                  and len(co) == len(dev_rows) and len(ro) == len(dev_rows))
        fx = frozen["directions"][d]

        raw_comet_pairs, raw_chrf_pairs, fd_chrf_pairs = [], [], []
        cap_pairs, fact_pairs = [], []
        cc_raw, rc_raw, cc_ch, rc_ch = [], [], [], []
        c_cap_n = r_cap_n = c_ft_n = r_ft_n = 0
        ft_new = ft_fixed = 0
        raw_comet_ok = ids_ok and fx["complete"]
        raw_chrf_ok = ids_ok
        cap_ok = ids_ok

        for rid in sorted(eset):
            r = dev_by[rid]
            fam = r.get("semantic_family") or r.get("family") or rid
            o_c = cmap.get(rid) or {}
            o_r = rmap.get(rid) or {}
            s_c = csc.get(rid) or {}
            s_r = rsc.get(rid) or {}
            c_missing = (rid not in cmap) or bool(o_c.get("missing") or o_c.get("failed"))
            r_missing = (rid not in rmap) or bool(o_r.get("missing") or o_r.get("failed"))
            c_cap = bool(o_c.get("capped") or o_c.get("truncated")) if not c_missing else False
            r_cap = bool(o_r.get("capped") or o_r.get("truncated")) if not r_missing else False
            c_com, r_com = s_c.get("comet"), s_r.get("comet")
            c_ch, r_ch = _chrf_of(s_c), _chrf_of(s_r)
            if c_missing or r_missing or not (_num(c_com) and _num(r_com)):
                raw_comet_ok = False
            if c_missing or r_missing or (c_ch is None or r_ch is None):
                raw_chrf_ok = False
            if c_missing or r_missing:
                cap_ok = False
            if not c_missing and not r_missing:
                if _num(c_com):
                    cc_raw.append(float(c_com))
                if _num(r_com):
                    rc_raw.append(float(r_com))
                if c_ch is not None:
                    cc_ch.append(float(c_ch))
                if r_ch is not None:
                    rc_ch.append(float(r_ch))
                raw_comet_pairs.append((fam, (float(c_com) - float(r_com)) if (_num(c_com) and _num(r_com)) else None))
                raw_chrf_pairs.append((fam, (float(c_ch) - float(r_ch)) if (c_ch is not None and r_ch is not None) else None))
                fd_chrf_pairs.append((fam, (0.0 if c_cap else float(c_ch)) - (0.0 if r_cap else float(r_ch))
                                      if (c_ch is not None and r_ch is not None) else None))
                c_cap_n += int(c_cap)
                r_cap_n += int(r_cap)
                cap_pairs.append((fam, float(c_cap) - float(r_cap)))
                ce_c = C.critical_error(r.get("reference", ""), o_c.get("translation", "") if isinstance(o_c.get("translation", ""), str) else "", d, truncated=False)
                ce_r = C.critical_error(r.get("reference", ""), o_r.get("translation", "") if isinstance(o_r.get("translation", ""), str) else "", d, truncated=False)
                cf, rf = bool(ce_c["critical"]), bool(ce_r["critical"])
                c_ft_n += int(cf)
                r_ft_n += int(rf)
                fact_pairs.append((fam, float(cf) - float(rf)))
                ft_new += int(cf and not rf)
                ft_fixed += int((not cf) and rf)
            else:
                for plist in (raw_comet_pairs, raw_chrf_pairs, fd_chrf_pairs, cap_pairs, fact_pairs):
                    plist.append((fam, None))

        def with_means(ci_dict, cm, rm, convention, extra=None):
            ci_dict = dict(ci_dict)
            ci_dict["cand_mean"] = cm
            ci_dict["ref_mean"] = rm
            ci_dict["convention"] = convention
            ci_dict["expected_n"] = n
            if extra:
                ci_dict.update(extra)
            return ci_dict

        raw_ok = bool(raw_comet_ok and len(cc_raw) == n and n)
        r_ch_ok = bool(raw_chrf_ok and len(cc_ch) == n and n)
        out_dirs[d] = {
            "complete": bool(fx["complete"]),
            "fd_comet": _extract_fd_comet(fx),
            "raw_comet": (with_means(paired_diff_ci(raw_comet_pairs, C, nb, bseed), sum(cc_raw) / n, sum(rc_raw) / n,
                                      "raw uncensored COMET paired diff (capped scores retained) over fixed expected_n")
                          if raw_ok else _non_computable_ci(nb, n)),
            "fd_chrfpp": (with_means(paired_diff_ci(fd_chrf_pairs, C, nb, bseed), fx["chrfpp_mean_cand"], fx["chrfpp_mean_ref"],
                                     "fixed-denominator chrF++ (truncated/failed/missing side scored 0 over expected_n)")
                          if r_ch_ok else _non_computable_ci(nb, n)),
            "raw_chrfpp": (with_means(paired_diff_ci(raw_chrf_pairs, C, nb, bseed), sum(cc_ch) / n, sum(rc_ch) / n,
                                      "raw uncensored chrF++ paired diff (capped scores retained) over fixed expected_n")
                           if r_ch_ok else _non_computable_ci(nb, n)),
            "truncation_rate_diff": (with_means(paired_diff_ci(cap_pairs, C, nb, bseed),
                                               (c_cap_n / n) if n else None, (r_cap_n / n) if n else None,
                                               "paired difference of capped indicators (cand - ref) with fixed denominator",
                                               {"cand_count": c_cap_n, "ref_count": r_cap_n})
                                     if (cap_ok and n) else _non_computable_ci(nb, n)),
            "fact_only_critical_diff": (with_means(paired_diff_ci(fact_pairs, C, nb, bseed),
                                                   (c_ft_n / n) if n else None, (r_ft_n / n) if n else None,
                                                   "paired difference of rule_based_screening_v1 critical with truncated=False",
                                                   {"cand_count": c_ft_n, "ref_count": r_ft_n,
                                                    "fact_only_new_count": ft_new, "fact_only_fixed_count": ft_fixed,
                                                    "method": "rule_based_screening_v1", "non_expert_screening": True})
                                        if (cap_ok and n) else _non_computable_ci(nb, n)),
            "frozen_screen_critical_transitions": fx.get("critical"),
        }
        for k in ("raw_comet", "fd_chrfpp", "raw_chrfpp", "truncation_rate_diff", "fact_only_critical_diff"):
            if not out_dirs[d][k].get("computable"):
                all_ok = False
        if not out_dirs[d]["fd_comet"]["complete"]:
            all_ok = False

    return {
        "complete": bool(all_ok),
        "n_boot": nb,
        "boot_seed": bseed,
        "frozen_compare": frozen,
        "directions": out_dirs,
    }


# --------------------------------------------------------------------------- token compression
def _count_encodings(tokenizers, texts):
    return {name: sum(len(tok.encode(t, add_special_tokens=False)) for t in texts)
            for name, tok in tokenizers.items()}


def _compression_block(counts, *, n_source_texts, n_reference_texts, definition, base_name, ctrl_name):
    def _rate(num, den):
        return (1.0 - (num / den)) if den else None

    b_den = counts.get(base_name) or 0
    c_den = counts.get(ctrl_name) or 0
    rates_b = {k: _rate(v, b_den) for k, v in counts.items()}
    rates_c = {k: _rate(v, c_den) for k, v in counts.items()}
    ratios_b = {k: ((v / b_den) if b_den else None) for k, v in counts.items()}
    rep_vs_freq = None
    if counts.get("freq256") and "rep256" in counts:
        rep_vs_freq = 1.0 - counts["rep256"] / counts["freq256"]
    return {
        "n_source_texts": n_source_texts,
        "n_reference_texts": n_reference_texts,
        "definition": definition,
        "token_counts": dict(counts),
        "compression_rate_vs_base18": rates_b,
        "compression_rate_vs_orig1024": rates_c,
        "token_ratio_vs_base18": ratios_b,
        "rep256_compression_rate_vs_freq256": rep_vs_freq,
        "denominator_fields": {"base_name": base_name, "control_name": ctrl_name},
    }


def compute_intrinsic_token_compression(dev_rows, tokenizers, directions=("zh-my", "my-zh"),
                                       base_name="base18", ctrl_name="orig1024"):
    """Fixed-text Dev900 intrinsic token compression per direction and pooled.

    `source` and `reference` are encoded separately with add_special_tokens=False.
    `source_plus_reference` sums the two separately encoded counts (never concatenates
    strings before encoding).
    """
    out_dirs = {}
    pooled_src = {k: 0 for k in tokenizers}
    pooled_ref = {k: 0 for k in tokenizers}
    n_src_tot = n_ref_tot = 0

    for d in directions:
        sub = [r for r in dev_rows if r.get("direction") == d]
        src_texts = [r["source"] for r in sub]
        ref_texts = [r["reference"] for r in sub]
        sc = _count_encodings(tokenizers, src_texts)
        rc = _count_encodings(tokenizers, ref_texts)
        comb = {k: sc[k] + rc[k] for k in counts_keys(sc, rc)}
        for k in pooled_src:
            pooled_src[k] += sc.get(k, 0)
            pooled_ref[k] += rc.get(k, 0)
        n_src_tot += len(src_texts)
        n_ref_tot += len(ref_texts)
        out_dirs[d] = {
            "source": _compression_block(sc, n_source_texts=len(src_texts), n_reference_texts=0,
                                         definition="source text only: sum len(tok.encode(source, add_special_tokens=False))",
                                         base_name=base_name, ctrl_name=ctrl_name),
            "reference": _compression_block(rc, n_source_texts=0, n_reference_texts=len(ref_texts),
                                            definition="reference translation text only: sum len(tok.encode(reference, add_special_tokens=False))",
                                            base_name=base_name, ctrl_name=ctrl_name),
            "source_plus_reference": _compression_block(comb, n_source_texts=len(src_texts), n_reference_texts=len(ref_texts),
                                                        definition="source token sum + separately encoded reference token sum per fixed item set",
                                                        base_name=base_name, ctrl_name=ctrl_name),
        }
    comb_all = {k: pooled_src.get(k, 0) + pooled_ref.get(k, 0) for k in tokenizers}
    return {
        "convention": "intrinsic fixed-text tokenizer compression on locked Dev900 texts; identical texts across arms/seeds",
        "encoding_rule": "tok.encode(text, add_special_tokens=False); no BOS/EOS/chat template; all 450 items/direction retained",
        "rate_formula": "compression_rate_vs_ref = 1 - N_cand / N_ref_tokenizer (pooled sum-of-tokens ratio, positive = fewer tokens)",
        "baseline_note": "base18 is unexpanded tokenizer (120818 vocab); orig1024 is conventional 1024-token expansion (121842 vocab). rep256/freq256 vs orig1024 is normally negative because orig1024 compresses more.",
        "directions": out_dirs,
        "pooled_across_directions": {
            "source": _compression_block(pooled_src, n_source_texts=n_src_tot, n_reference_texts=0,
                                         definition="source texts pooled across both directions",
                                         base_name=base_name, ctrl_name=ctrl_name),
            "reference": _compression_block(pooled_ref, n_source_texts=0, n_reference_texts=n_ref_tot,
                                            definition="reference texts pooled across both directions",
                                            base_name=base_name, ctrl_name=ctrl_name),
            "source_plus_reference": _compression_block(comb_all, n_source_texts=n_src_tot, n_reference_texts=n_ref_tot,
                                                        definition="source + separately encoded reference summed across both directions",
                                                        base_name=base_name, ctrl_name=ctrl_name),
        },
    }


def counts_keys(a, b):
    keys = list(a.keys())
    for k in b:
        if k not in keys:
            keys.append(k)
    return keys


def compute_realized_generated(outputs_by_arm_seed, dev_rows, directions, expected_per_direction):
    """Realized generation token sums from `generated` field, separate from intrinsic compression."""
    per_arm = {}
    gen_sums = {}
    for arm, by_seed in outputs_by_arm_seed.items():
        per_arm[arm] = {}
        gen_sums[arm] = {}
        for seed_key, outs in by_seed.items():
            per_arm[arm][str(seed_key)] = {}
            gen_sums[arm][str(seed_key)] = {}
            omap = {o["id"]: o for o in outs}
            for d in directions:
                ids = [r["id"] for r in dev_rows if r.get("direction") == d]
                vals = [int(omap[i]["generated"]) for i in ids if i in omap and _num(omap[i].get("generated"))]
                cap_n = sum(1 for i in ids if i in omap and bool(omap[i].get("capped")))
                gsum = sum(vals) if len(vals) == len(ids) else None
                exp_n = int(expected_per_direction[d]) if isinstance(expected_per_direction, dict) else int(expected_per_direction)
                per_arm[arm][str(seed_key)][d] = {
                    "expected_n": exp_n,
                    "generated_tokens_sum": gsum,
                    "generated_mean_per_fixed_item": (gsum / exp_n) if (gsum is not None and exp_n) else None,
                    "capped_count": cap_n,
                    "complete": len(vals) == len(ids) == exp_n,
                }
                gen_sums[arm][str(seed_key)][d] = gsum

    vs_ctrl = {}
    for arm in outputs_by_arm_seed:
        vs_ctrl[arm] = {}
        for skey in per_arm[arm]:
            ctrl_map = gen_sums.get("orig1024", {}).get(skey, {})
            per_d = {}
            tot_a = tot_c = 0
            pooled_ok = True
            for d in directions:
                a_g = gen_sums[arm][skey].get(d)
                c_g = ctrl_map.get(d)
                per_d[d] = (1.0 - a_g / c_g) if (a_g is not None and c_g) else None
                if a_g is None or c_g is None:
                    pooled_ok = False
                else:
                    tot_a += a_g
                    tot_c += c_g
            vs_ctrl[arm][skey] = {
                "directions": per_d,
                "both_directions_pooled": ((1.0 - tot_a / tot_c) if (pooled_ok and tot_c) else None),
            }
    return {
        "scope": "realized model generation token counts from outputs.jsonl `generated` field; reflects output length/quality/truncation differences, NOT pure tokenizer compression",
        "field_rule": "sum of row['generated'] over fixed 450 expected Dev900 ids per direction (capped rows retained in denominator)",
        "per_arm_per_seed": per_arm,
        "generated_reduction_vs_orig1024_same_seed": {
            "formula": "1 - G_arm / G_orig1024 (positive = fewer generated tokens than matched orig1024 arm)",
            "values": vs_ctrl,
        },
    }


# --------------------------------------------------------------------------- R48C05 rank replay
def load_word_best_from_lexical_npz(path):
    import numpy as np
    z = np.load(str(path), allow_pickle=True)
    words = [str(x) for x in z["words"]]
    z07w = z["q07_word_correct"].astype(float)
    z04w = z["q04_word_correct"].astype(float)
    word_best = np.maximum(z07w[:, :, :, 0].max(axis=(1, 2)), z04w[:, :, :, 0].max(axis=(1, 2)))
    return words, word_best


def load_ftable_from_offsets_npz(path):
    import numpy as np
    offz = np.load(str(path), allow_pickle=True)
    return {int(k): int(v) for k, v in offz["new_tok_freq"].tolist()}


def replay_rep_rank(words, word_best, ftable, encode_fn, orig_vocab=ORIG_VOCAB):
    """Exact pure replay of handlers_r48.task_R48C05 ranking rule."""
    ftable_i = {int(k): int(v) for k, v in dict(ftable).items()}
    tok_score = {}
    for i, w in enumerate(words):
        new_ids = [int(x) for x in encode_fn(w) if int(x) >= int(orig_vocab)]
        for x in new_ids:
            tok_score.setdefault(x, []).append(float(word_best[i]))
    all_new = sorted(set(ftable_i) | set(tok_score))

    def rep_score(t):
        xs = tok_score.get(t)
        return (sum(xs) / len(xs)) if xs else 0.0

    rep_scores = {t: rep_score(t) for t in all_new}
    rep_rank = sorted(all_new, key=lambda t: (-rep_scores[t], -ftable_i.get(t, 0), t))
    freq_rank = sorted(all_new, key=lambda t: (-ftable_i.get(t, 0), -rep_scores[t], t))
    return {
        "words": list(words),
        "rep_rank": rep_rank,
        "freq_rank": freq_rank,
        "rep_scores": rep_scores,
        "ftable": ftable_i,
        "all_new": all_new,
        "n_rep_score_positive": sum(1 for t in all_new if rep_scores[t] > 0.0),
        "n_rep_score_zero": sum(1 for t in all_new if rep_scores[t] == 0.0),
        "n_tok_score_tokens": len(tok_score),
    }


def _make_candidate_item(idx, qid, *, replay_index, is_ext, rep_scores, ftable, id_to_string,
                         rep256_set, freq256_set, orig_vocab):
    return {
        "candidate_index": int(idx),
        "replay_rank_index": (int(replay_index) if replay_index is not None else None),
        "is_extension_tail": bool(is_ext),
        "q04_token_id": int(qid),
        "q04_row_index": int(qid) - int(orig_vocab),
        "string": id_to_string(int(qid)),
        "rep_score": float(rep_scores.get(int(qid), 0.0)),
        "freq": int(ftable.get(int(qid), 0)),
        "in_rep256": int(qid) in rep256_set,
        "in_freq256": int(qid) in freq256_set,
    }


def _finalize_candidate_block(block, items, C, *, extra=None):
    ids = [it["q04_token_id"] for it in items]
    req = int(block["size_requested"])
    out = dict(block)
    out.update(CANDIDATE_FLAGS)
    out.update({
        "size_actual": len(ids),
        "complete_size": len(ids) == req,
        "sha256_obj": C.sha256_obj(ids),
        "q04_token_ids": ids,
        "items": items,
        "overlap_rep256_count": sum(1 for it in items if it["in_rep256"]),
        "overlap_freq256_count": sum(1 for it in items if it["in_freq256"]),
        "n_rep_score_positive_items": sum(1 for it in items if it["rep_score"] > 0.0),
        "n_zero_rep_score_items": sum(1 for it in items if it["rep_score"] == 0.0),
        "min_rep_score": (min(it["rep_score"] for it in items) if items else None),
        "last_item_rep_score": (items[-1]["rep_score"] if items else None),
        "id_space_contract": {
            "stored_id": "q04_token_id = original Q04 added-token id in [120818, 121841]",
            "q04_row_index_rule": "q04_row_index = q04_token_id - 120818 (row index into Q04/init.safetensors rows)",
            "future_compact_token_id_rule": "if built in this order via build_vocab_tokenizer, token receives compact id 120818 + candidate_index; run selection_ids stores q04_token_id in candidate_index order",
            "selection_ids_semantics": "selection_ids in R49G01 run records are Q04 original ids ordered by compact position; outputs.jsonl new_token_ids are compact arm-local ids",
        },
        "init_row_source": "Q04/init.safetensors rows[q04_token_id - 120818]",
        "ordering_key": "(-rep_score(t), -ftable.get(t, 0), t)",
    })
    if extra:
        out.update(extra)
    return out


def build_candidate_outputs(tokens_json, replay, id_to_string, C, *, orig_vocab=ORIG_VOCAB, n_new_universe=Q04_NEW_UNIVERSE):
    """Verify replay SHA/prefixes against tokens.json, then emit rep512 and explicit-tail rep1024.

    Fail-closed on candidate emission: if any replay verification check fails,
    rep512/rep1024 are None.
    """
    nts = (tokens_json or {}).get("new_token_selection") or {}
    rep_rank = replay["rep_rank"]
    freq_rank = replay["freq_rank"]
    rep_scores = replay["rep_scores"]
    ftable = replay["ftable"]
    exp_rep_sha = nts.get("rep_score_rank_sha256")
    exp_freq_sha = nts.get("freq_rank_sha256")
    rep_sha = C.sha256_obj(rep_rank)
    freq_sha = C.sha256_obj(freq_rank)
    checks = {
        "rep_rank_sha256": rep_sha,
        "expected_rep_score_rank_sha256": exp_rep_sha,
        "rep_score_rank_sha256_match": bool(exp_rep_sha and rep_sha == exp_rep_sha),
        "freq_rank_sha256": freq_sha,
        "expected_freq_rank_sha256": exp_freq_sha,
        "freq_rank_sha256_match": bool(exp_freq_sha and freq_sha == exp_freq_sha),
        "rep256_prefix_match": bool(nts.get("rep256") is not None and rep_rank[:256] == list(nts.get("rep256") or [])),
        "freq256_prefix_match": bool(nts.get("freq256") is not None and freq_rank[:256] == list(nts.get("freq256") or [])),
        "locked_probe_words_match": (list(tokens_json.get("locked_probe_words")) == list(replay["words"])
                                     if tokens_json.get("locked_probe_words") is not None else True),
    }
    verified = all(bool(v) for k, v in checks.items() if k.endswith("_match"))
    base_out = {
        **CANDIDATE_FLAGS,
        "replay_verified": verified,
        "replay_verification": {**checks, "replay_rank_length": len(rep_rank), "pool_size": len(replay["all_new"])},
    }
    if not verified:
        return {**base_out, "rep512": None, "rep1024": None}

    rep256_list = list(nts["rep256"])
    freq256_list = list(nts["freq256"])
    rep256_set = set(rep256_list)
    freq256_set = set(freq256_list)
    pool_size = len(replay["all_new"])

    r512_ids = rep_rank[:512]
    items512 = [
        _make_candidate_item(i, q, replay_index=i, is_ext=False, rep_scores=rep_scores, ftable=ftable,
                             id_to_string=id_to_string, rep256_set=rep256_set, freq256_set=freq256_set,
                             orig_vocab=orig_vocab)
        for i, q in enumerate(r512_ids)
    ]
    rep512 = _finalize_candidate_block({
        "list_kind": "frozen_replay_rep_rank_prefix_512",
        "size_requested": 512,
        "rank_source": "replay_rep_rank_prefix",
        "pool_size": pool_size,
        "boundary_notes": [
            "rep_score > 0 exists for only a finite subset of the replay pool; positions beyond the last positive rep_score have rep_score=0 and are ordered by -ftable frequency tie-break.",
        ],
        "contains_entire_rep256": rep256_set.issubset(set(r512_ids)),
        "contains_entire_freq256": freq256_set.issubset(set(r512_ids)),
    }, items512, C)

    universe = list(range(int(orig_vocab), int(orig_vocab) + int(n_new_universe)))
    universe_set = set(universe)
    missing_ids = sorted(universe_set - set(rep_rank))
    ordered_all = list(rep_rank) + missing_ids
    r1024_ids = ordered_all[:int(n_new_universe)]
    tail_start = min(len(rep_rank), int(n_new_universe))
    ext_ids = r1024_ids[tail_start:]
    items1024 = []
    for i, q in enumerate(r1024_ids):
        is_ext = i >= tail_start
        items1024.append(_make_candidate_item(
            i, q, replay_index=(None if is_ext else i), is_ext=is_ext,
            rep_scores=rep_scores, ftable=ftable, id_to_string=id_to_string,
            rep256_set=rep256_set, freq256_set=freq256_set, orig_vocab=orig_vocab))
    ext_all_zero_freq = all(ftable.get(q, 0) == 0 for q in ext_ids)
    set_eq = (len(r1024_ids) == int(n_new_universe) and len(set(r1024_ids)) == int(n_new_universe)
              and set(r1024_ids) == universe_set)
    rep1024 = _finalize_candidate_block({
        "list_kind": "explicit_tail_extended_1024_candidate_order",
        "size_requested": int(n_new_universe),
        "rank_source": "replay_rep_rank_plus_explicit_tail_extension",
        "pool_size": pool_size,
        "replay_rank_length": len(rep_rank),
        "extension_count": len(ext_ids),
        "extension_rule": "explicit_tail_append_missing_q04_universe_ids_sorted_by_token_id_after_all_replayed_rep_rank_items",
        "extension_q04_token_ids": ext_ids,
        "extension_all_zero_freq": ext_all_zero_freq,
        "set_equals_full_q04_new_universe": set_eq,
        "contains_entire_rep256": rep256_set.issubset(set(r1024_ids)),
        "contains_entire_freq256": freq256_set.issubset(set(r1024_ids)),
        "set_note": ("If interpreted as a 1024-token vocabulary subset of Q04's existing 1024 new tokens, "
                     "1024 distinct IDs are the ENTIRE orig1024 token set (only ordering/compact ID layout differs). "
                     "This list is an explicit ordered candidate list for progressive budgets, NOT a distinct 1024 subset selection."),
    }, items1024, C)

    rank_stats = {
        "pool_size": pool_size,
        "replay_rank_length": len(rep_rank),
        "q04_new_universe_size": len(universe),
        "unranked_q04_ids_count": len(missing_ids),
        "n_rep_score_positive": replay["n_rep_score_positive"],
        "n_rep_score_zero": replay["n_rep_score_zero"],
        "n_tok_score_tokens": replay["n_tok_score_tokens"],
        "rep256_subset_of_rep512": rep256_set.issubset(set(r512_ids)),
        "freq256_subset_of_rep512": freq256_set.issubset(set(r512_ids)),
        "rep512_overlap_freq256": len(set(r512_ids) & freq256_set),
        "rep256_overlap_freq256": len(rep256_set & freq256_set),
        "boundary_rep_score_at_rank_255_256_257": [
            rep_scores.get(rep_rank[i]) for i in (254, 255, 256) if i < len(rep_rank)
        ],
        "boundary_rep_score_at_rank_511_512": [rep_scores.get(rep_rank[i]) for i in (510, 511) if i < len(rep_rank)],
    }
    return {
        **base_out,
        "rank_stats": rank_stats,
        "rep256_reference_sha256_obj": C.sha256_obj(rep256_list),
        "freq256_reference_sha256_obj": C.sha256_obj(freq256_list),
        "rep512": rep512,
        "rep1024": rep1024,
    }


# --------------------------------------------------------------------------- strict verification & run
def _require(cond, msg):
    if not cond:
        raise InputVerificationError(msg)


def _receipt_attempt_dir(root, task_id, C, input_hashes, label_prefix):
    rp = Path(root) / "receipts" / f"{task_id}.json"
    _require(rp.is_file(), f"missing receipt {rp}")
    rec = C.read_json(rp)
    _require(isinstance(rec, dict) and rec.get("status") == "DONE", f"receipt {task_id} not DONE: {rec and rec.get('status')}")
    att = rec.get("attempt")
    _require(isinstance(att, int) and not isinstance(att, bool) and att >= 1, f"invalid attempt in receipt {task_id}: {att}")
    expected_dir = (Path(root) / "tasks" / task_id / f"attempt-{att}").resolve()
    adir = Path(rec.get("attempt_dir") or "").resolve()
    _require(adir == expected_dir and adir.is_dir(), f"receipt attempt_dir mismatch for {task_id}: {adir} != {expected_dir}")
    input_hashes[f"receipt:{task_id}"] = {"path": str(rp), "sha256": C.sha256_file(rp)}
    return rec, adir


def load_and_verify_inputs(root, C, M, H49):
    """Strictly verify receipts, sealed hashes, fixed Dev IDs, tokenizers and upstream files."""
    root = Path(root).resolve()
    input_hashes = {}

    def record(label, p):
        p = Path(p)
        _require(p.is_file(), f"required input file missing: {p} ({label})")
        input_hashes[label] = {"path": str(p.resolve()), "sha256": C.sha256_file(p)}
        return input_hashes[label]["sha256"]

    g01_rec, attempt_dir = _receipt_attempt_dir(root, "R49G01", C, input_hashes, "R49G01")
    _require(g01_rec["attempt"] == 2 and attempt_dir.name == "attempt-2",
             f"R49G01 receipt must point to attempt-2, got {attempt_dir}")

    result_p = attempt_dir / "result.json"
    record("R49G01:result.json", result_p)
    res = C.read_json(result_p)
    _require(res.get("status") == "DONE" and res.get("task") == "R49G01" and res.get("attempt") == 2,
             "result.json identity/status mismatch")
    artifacts = res.get("artifacts") or {}
    sel_p = attempt_dir / "selection.json"
    sel_sha = record("R49G01:selection.json", sel_p)
    _require(artifacts.get("selection.json") == sel_sha, "selection.json sha256 mismatch vs result.json")
    sel = C.read_json(sel_p)
    _require(sel.get("status") == "DONE" and sel.get("task") == "R49G01" and list(sel.get("seeds")) == list(REQUIRED_SEEDS),
             "selection.json top-level identity mismatch")

    # Upstream receipts and locked inputs
    c02_rec, c02_dir = _receipt_attempt_dir(root, "R48C02", C, input_hashes, "R48C02")
    lock_p = c02_dir / "lock.json"
    record("R48C02:lock.json", lock_p)
    lock = C.read_json(lock_p)
    c05_rec, c05_dir = _receipt_attempt_dir(root, "R48C05", C, input_hashes, "R48C05")
    tok_json_p = c05_dir / "tokens.json"
    tok_json_sha = record("R48C05:tokens.json", tok_json_p)
    c05_res = C.read_json(c05_dir / "result.json")
    _require((c05_res.get("artifacts") or {}).get("tokens.json") == tok_json_sha, "tokens.json sha mismatch vs R48C05 result.json")
    tokens_json = C.read_json(tok_json_p)

    vocab_rec, vocab_dir = _receipt_attempt_dir(root, "R49C01", C, input_hashes, "R49C01")
    vocab_p = vocab_dir / "vocab.json"
    vocab_sha = record("R49C01:vocab.json", vocab_p)
    vocab_res = C.read_json(vocab_dir / "result.json")
    _require((vocab_res.get("artifacts") or {}).get("vocab.json") == vocab_sha, "vocab.json sha mismatch vs R49C01 result.json")
    vocab_json = C.read_json(vocab_p)

    g02_rec, g02_dir = _receipt_attempt_dir(root, "R48G02", C, input_hashes, "R48G02")
    lex_p = g02_dir / "lexical.npz"
    record("R48G02:lexical.npz", lex_p)
    c04_rec, c04_dir = _receipt_attempt_dir(root, "R48C04", C, input_hashes, "R48C04")
    off_p = c04_dir / "offsets.npz"
    off_sha = record("R48C04:offsets.npz", off_p)
    c04_res = C.read_json(c04_dir / "result.json")
    _require((c04_res.get("artifacts") or {}).get("offsets.npz") == off_sha, "offsets.npz sha mismatch vs R48C04 result.json")

    # Dev900 and lock identities
    dev_p = Path(M.DEV900_PATH)
    bud_p = Path(M.BUDGETS_PATH)
    dev_sha = record("dev900", dev_p)
    bud_sha = record("budgets", bud_p)
    ident = lock.get("identities") or {}
    _require(ident.get("dev900") == dev_sha, "dev900 sha256 mismatch vs lock.identities.dev900")
    _require(ident.get("budgets") == bud_sha, "budgets sha256 mismatch vs lock.identities.budgets")
    dev_eval = lock.get("dev_eval") or {}
    per_dir = int(dev_eval.get("per_direction", 450))
    total_rows = int(dev_eval.get("rows", 900))
    _require(per_dir == 450 and total_rows == 900, f"unexpected frozen Dev size: per_dir={per_dir}, rows={total_rows}")

    dev = M.load_dev900()
    _require(len(dev) == total_rows and len({r["id"] for r in dev}) == total_rows, "Dev900 row/id uniqueness check failed")
    dev_dir_by_id = {}
    expected_ids_by_dir = {}
    directions = _direction_order(dev, lock)
    for d in directions:
        ids = [r["id"] for r in dev if r.get("direction") == d]
        _require(len(ids) == per_dir, f"Dev direction {d} has {len(ids)} rows, expected {per_dir}")
        expected_ids_by_dir[d] = ids
    for r in dev:
        d = r.get("direction")
        _require(d in expected_ids_by_dir, f"unexpected Dev direction {d}")
        dev_dir_by_id[r["id"]] = d
    dev_id_set = set(dev_dir_by_id)

    # Tokenizer identity hashes (base18 and Q04)
    base_tok_p = Path(M.BASE18) / "tokenizer.json"
    q04_tok_p = Path(M.Q04_DIR) / "tokenizer.json"
    b_sha = record("tokenizer:base18/tokenizer.json", base_tok_p)
    q_sha = record("tokenizer:Q04/tokenizer.json", q04_tok_p)
    _require(ident.get("base_tokenizer") == b_sha, "base tokenizer sha mismatch vs lock.identities.base_tokenizer")
    _require(ident.get("q04_tokenizer") == q_sha, "Q04 tokenizer sha mismatch vs lock.identities.q04_tokenizer")

    # Per-arm per-seed strict run and JSONL checks
    runs = {arm: {} for arm in DEFAULT_ARMS}
    outputs_by_arm_seed = {arm: {} for arm in DEFAULT_ARMS}
    selection_ids_by_arm = {}
    tok_dir_by_arm = {}
    tok_files_sha_by_arm = {}
    for arm in DEFAULT_ARMS:
        arec = (sel.get("arms") or {}).get(arm)
        _require(isinstance(arec, dict), f"missing arm {arm} in selection.json")
        ps = arec.get("per_seed") or {}
        _require(set(ps.keys()) == {str(s) for s in REQUIRED_SEEDS}, f"{arm} per_seed keys mismatch: {sorted(ps)}")
        sel_ids_set = []
        tdirs, tshas = set(), set()
        for s in REQUIRED_SEEDS:
            r = ps[str(s)]
            _require(isinstance(r, dict) and r.get("status") == "DONE", f"{arm} seed {s} not DONE")
            _require(r.get("seed") == s and r.get("arm") == arm, f"{arm} seed {s} seed/arm field mismatch")
            exp_n_new = 1024 if arm == "orig1024" else 256
            _require(int(r.get("n_new")) == exp_n_new, f"{arm} seed {s} n_new mismatch: {r.get('n_new')}")

            exp_op = (attempt_dir / f"eval_{arm}_seed{s}" / "outputs.jsonl").resolve()
            exp_sp = (attempt_dir / f"eval_{arm}_seed{s}" / "scores.jsonl").resolve()
            op = Path(r.get("outputs_path") or "").resolve()
            sp = Path(r.get("scores_path") or "").resolve()
            _require(op == exp_op and sp == exp_sp, f"{arm} seed {s} outputs/scores paths not canonical attempt-2 paths: {op}, {sp}")
            rel_o = f"eval_{arm}_seed{s}/outputs.jsonl"
            rel_s = f"eval_{arm}_seed{s}/scores.jsonl"
            o_sha = record(f"{rel_o}", op)
            s_sha = record(f"{rel_s}", sp)
            _require(o_sha == r.get("outputs_sha256") == artifacts.get(rel_o), f"{rel_o} sha256 mismatch (run vs result.json)")
            _require(s_sha == r.get("scores_sha256") == artifacts.get(rel_s), f"{rel_s} sha256 mismatch (run vs result.json)")

            outs = C.read_jsonl(op)
            scs = C.read_jsonl(sp)
            _require(len(outs) == total_rows and len(scs) == total_rows, f"{arm} seed {s} row count != {total_rows}")
            oids = [x.get("id") for x in outs]
            sids = [x.get("id") for x in scs]
            _require(len(set(oids)) == total_rows and len(set(sids)) == total_rows, f"{arm} seed {s} duplicate ids")
            _require(set(oids) == dev_id_set and set(sids) == dev_id_set, f"{arm} seed {s} ID set != fixed Dev900 ID set")
            for x in outs:
                _require(x.get("direction") == dev_dir_by_id[x["id"]], f"{arm} seed {s} direction mismatch on {x.get('id')}")
                _require(isinstance(x.get("capped"), bool), f"{arm} seed {s} capped not bool on {x.get('id')}")
                _require(_num(x.get("generated")), f"{arm} seed {s} generated non-finite on {x.get('id')}")
            for x in scs:
                _require(x.get("direction") == dev_dir_by_id[x["id"]], f"{arm} seed {s} score direction mismatch on {x.get('id')}")
                _require(_num(x.get("comet")) and _num(_chrf_of(x)), f"{arm} seed {s} non-finite score on {x.get('id')}")

            tok_files_disk = H49.tokenizer_file_hashes(r.get("tok_dir"))
            _require(tok_files_disk == r.get("tokenizer_files") and tok_files_disk, f"{arm} seed {s} tokenizer files hash map mismatch")
            _require(C.sha256_obj(tok_files_disk) == r.get("tokenizer_files_sha256"), f"{arm} seed {s} tokenizer_files_sha256 mismatch")
            _require(tok_files_disk.get("tokenizer.json") == r.get("tokenizer_json_sha256"), f"{arm} seed {s} tokenizer_json_sha256 mismatch")
            for fn, fsha in tok_files_disk.items():
                input_hashes.setdefault(f"tokenizer_files:{r['tok_dir']}/{fn}", {"path": str((Path(r["tok_dir"]) / fn).resolve()), "sha256": fsha})

            ok_short, why_short = H49._seed_eval_valid(r, s, lock)
            _require(ok_short, f"{arm} seed {s} failed frozen short contract: {why_short}")

            sel_ids_set.append(tuple(r.get("selection_ids") or []))
            tdirs.add(str(Path(r["tok_dir"]).resolve()))
            tshas.add(r["tokenizer_files_sha256"])
            runs[arm][s] = r
            outputs_by_arm_seed[arm][str(s)] = outs
        _require(len(set(sel_ids_set)) == 1 and len(tdirs) == 1 and len(tshas) == 1,
                 f"{arm} selection_ids / tok_dir / tokenizer identity not identical across seeds")
        selection_ids_by_arm[arm] = list(sel_ids_set[0])
        tok_dir_by_arm[arm] = sorted(tdirs)[0]
        tok_files_sha_by_arm[arm] = sorted(tshas)[0]
        if arm in ("rep256", "freq256"):
            _require(selection_ids_by_arm[arm] == list(vocab_json["selection"][arm]),
                     f"{arm} selection_ids mismatch vs R49C01 vocab.json")
            _require(len(selection_ids_by_arm[arm]) == 256, f"{arm} selection_ids length != 256")

    # Load scores once from disk for cross-check and cache (already hash-verified above)
    scores_by_arm_seed = {}
    for arm in DEFAULT_ARMS:
        scores_by_arm_seed[arm] = {}
        for s in REQUIRED_SEEDS:
            scs = C.read_jsonl(runs[arm][s]["scores_path"])
            scores_by_arm_seed[arm][str(s)] = {x["id"]: x for x in scs}
            for d in directions:
                sub = [x for x in dev if x["direction"] == d]
                st = arm_direction_stats(outputs_by_arm_seed[arm][str(s)], scores_by_arm_seed[arm][str(s)], sub,
                                         d, per_dir, C, recorded_metrics=runs[arm][s]["metrics"]["directions"][d],
                                         expected_total=total_rows)
                _require(st["complete"] and st["recorded_metrics_cross_check"]["all_match"],
                         f"{arm} seed {s} direction {d} metrics cross-check failed: {st}")

    upstream_receipts = {k: v for k, v in input_hashes.items() if k.startswith("receipt:")}
    verification = {
        "all_passed": True,
        "receipt_attempt_dir": str(attempt_dir),
        "receipt_status": g01_rec.get("status"),
        "receipt_attempt": g01_rec.get("attempt"),
        "selection_sha256_matches_result_json": True,
        "jsonl_files_verified_sha256_and_fixed_dev_ids": 18,
        "outputs_and_scores_sha256_verified_against_both_run_and_result_json": True,
        "dev900_rows": len(dev),
        "per_direction_expected_n": per_dir,
        "directions": directions,
        "dev900_and_budgets_sha256_match_lock_identities": True,
        "all_9_runs_done_and_pass_frozen_short_contract": True,
        "tokenizer_files_and_aggregate_sha256_match_run_records": True,
        "selection_ids_match_across_seeds_and_r49c01_vocab": True,
        "recorded_metrics_recomputed_from_jsonl_all_match": True,
        "upstream_artifact_hashes_verified": {
            "tokens.json_sha256": tok_json_sha,
            "vocab.json_sha256": vocab_sha,
            "offsets.npz_sha256": off_sha,
            "lock.json_sha256": input_hashes["R48C02:lock.json"]["sha256"],
            "lexical.npz_sha256": input_hashes["R48G02:lexical.npz"]["sha256"],
            "base18_tokenizer_json_sha256": b_sha,
            "q04_tokenizer_json_sha256": q_sha,
        },
    }

    return {
        "root": root, "attempt_dir": attempt_dir, "input_hashes": input_hashes,
        "sel": sel, "res": res, "lock": lock, "tokens_json": tokens_json, "vocab_json": vocab_json,
        "dev": dev, "directions": directions, "per_dir": per_dir, "total_rows": total_rows,
        "runs": runs, "outputs_by_arm_seed": outputs_by_arm_seed, "scores_by_arm_seed": scores_by_arm_seed,
        "selection_ids_by_arm": selection_ids_by_arm, "tok_dir_by_arm": tok_dir_by_arm,
        "tok_files_sha_by_arm": tok_files_sha_by_arm, "lexical_npz_path": lex_p, "offsets_npz_path": off_p,
        "tokens_json_path": tok_json_p, "lock_path": lock_p, "vocab_json_path": vocab_p,
        "verification": verification,
    }


def _validate_out_path(out_path, root, ctx):
    out = Path(out_path).resolve()
    attempt_dir = ctx["attempt_dir"].resolve()
    receipts_dir = (Path(root) / "receipts").resolve()
    if out == attempt_dir or attempt_dir in out.parents:
        raise ValueError(f"refusing to write post-processing output inside sealed attempt dir: {out}")
    if out == receipts_dir or receipts_dir in out.parents:
        raise ValueError(f"refusing to write post-processing output under receipts dir: {out}")
    protected = {str(Path(v["path"]).resolve()) for v in ctx["input_hashes"].values()}
    if str(out) in protected:
        raise ValueError(f"refusing to overwrite protected input path: {out}")
    return out


def _snapshot_hashes(input_hashes, C):
    snap = {}
    for label, info in input_hashes.items():
        p = Path(info["path"])
        _require(p.is_file(), f"input disappeared during postprocess: {p}")
        sha = C.sha256_file(p)
        _require(sha == info["sha256"], f"input hash changed during postprocess: {p}")
        snap[label] = sha
    return snap


def run_postprocess(root, out_path=None, code_dir=None, pairs=None, n_boot=None):
    C, M, H49 = _load_project_deps(code_dir)
    ctx = load_and_verify_inputs(root, C, M, H49)
    out = _validate_out_path(out_path or (ctx["root"].joinpath(*DEFAULT_OUTPUT_REL)), ctx["root"], ctx)
    before_snap = _snapshot_hashes(ctx["input_hashes"], C)

    from transformers import AutoTokenizer

    tok_base = AutoTokenizer.from_pretrained(str(M.BASE18), local_files_only=True)
    tok_q4 = AutoTokenizer.from_pretrained(str(M.Q04_DIR), local_files_only=True)
    tok_rep = AutoTokenizer.from_pretrained(ctx["tok_dir_by_arm"]["rep256"], local_files_only=True)
    tok_freq = AutoTokenizer.from_pretrained(ctx["tok_dir_by_arm"]["freq256"], local_files_only=True)
    tokenizers = {"base18": tok_base, "orig1024": tok_q4, "rep256": tok_rep, "freq256": tok_freq}

    # Cross-check Q04 strings against R49C01 mapping for 256-token selections
    by_id_map = {int(m["new_id"]): m for m in ctx["vocab_json"]["original_1024_mapping"]}
    for arm in ("rep256", "freq256"):
        for qid in ctx["selection_ids_by_arm"][arm]:
            _require(tok_q4.convert_ids_to_tokens(int(qid)) == by_id_map[int(qid)]["string"],
                     f"Q04 string mapping mismatch for {arm} qid {qid}")
    ctx["verification"]["q04_strings_match_r49c01_mapping_for_256_arms"] = True

    # Per-arm per-seed per-direction stats
    per_arm_per_seed = {}
    for arm in DEFAULT_ARMS:
        per_arm_per_seed[arm] = {}
        for s in REQUIRED_SEEDS:
            r = ctx["runs"][arm][s]
            dirs_stats = {}
            for d in ctx["directions"]:
                sub = [x for x in ctx["dev"] if x["direction"] == d]
                st = arm_direction_stats(ctx["outputs_by_arm_seed"][arm][str(s)],
                                         ctx["scores_by_arm_seed"][arm][str(s)], sub, d, ctx["per_dir"], C,
                                         recorded_metrics=r["metrics"]["directions"][d], expected_total=ctx["total_rows"])
                _require(st["complete"] and st["recorded_metrics_cross_check"]["all_match"],
                         f"per-arm stats incomplete/cross-check failed for {arm} seed {s} {d}")
                dirs_stats[d] = st
            per_arm_per_seed[arm][str(s)] = {
                "arm": arm, "seed": s, "n_new": int(r["n_new"]), "vocab_size": int(r["vocab_size"]),
                "tok_dir": r["tok_dir"], "tokenizer_json_sha256": r["tokenizer_json_sha256"],
                "tokenizer_files_sha256": r["tokenizer_files_sha256"],
                "outputs_sha256": r["outputs_sha256"], "scores_sha256": r["scores_sha256"],
                "selection_ids_sha256": C.sha256_obj(r.get("selection_ids") or []),
                "directions": dirs_stats,
            }

    # Paired comparisons
    pair_list = list(pairs or DEFAULT_PAIRS)
    comparisons = {}
    for cand_arm, ref_arm in pair_list:
        per_seed = {}
        for s in REQUIRED_SEEDS:
            cmp_s = compare_pair_seed(ctx["runs"][cand_arm][s], ctx["runs"][ref_arm][s], ctx["dev"], ctx["lock"],
                                      C=C, H49=H49, n_boot=n_boot)
            _require(cmp_s["complete"], f"paired comparison incomplete for {cand_arm} vs {ref_arm} seed {s}")
            per_seed[str(s)] = cmp_s
        comparisons[f"{cand_arm}_vs_{ref_arm}"] = {
            "cand_arm": cand_arm, "ref_arm": ref_arm,
            "sign_convention": f"{cand_arm} minus {ref_arm}; positive COMET/fact-rate values: positive diff favors cand for scores, favors ref for error/truncation rates",
            "non_admission_diagnostic": True,
            "formal_recipe_unchanged": True,
            "formal_control_note": "rep256 vs freq256 isolates selection rule at equal 256-token budget; formal vocab admission control remains orig1024 per task_R49C05.",
            "per_seed": per_seed,
        }

    intrinsic = compute_intrinsic_token_compression(ctx["dev"], tokenizers, ctx["directions"],
                                                    base_name="base18", ctrl_name="orig1024")
    realized = compute_realized_generated(ctx["outputs_by_arm_seed"], ctx["dev"], ctx["directions"],
                                          {d: ctx["per_dir"] for d in ctx["directions"]})

    # Candidate rank replay and candidate lists (pure CPU)
    words, word_best = load_word_best_from_lexical_npz(ctx["lexical_npz_path"])
    ftable = load_ftable_from_offsets_npz(ctx["offsets_npz_path"])
    replay = replay_rep_rank(words, word_best, ftable,
                             encode_fn=lambda w: tok_q4.encode(w, add_special_tokens=False), orig_vocab=ORIG_VOCAB)
    cand = build_candidate_outputs(ctx["tokens_json"], replay, lambda i: tok_q4.convert_ids_to_tokens(int(i)), C,
                                   orig_vocab=ORIG_VOCAB, n_new_universe=Q04_NEW_UNIVERSE)
    cand["replay_source_provenance"] = {
        "tokens_json_path": str(ctx["tokens_json_path"]),
        "tokens_json_sha256": ctx["input_hashes"]["R48C05:tokens.json"]["sha256"],
        "lexical_npz_path": str(ctx["lexical_npz_path"]),
        "lexical_npz_sha256": ctx["input_hashes"]["R48G02:lexical.npz"]["sha256"],
        "lexical_npz_registered_in_R48G02_result_json": False,
        "lexical_npz_integrity_anchor": "verified by matching rep_score_rank_sha256, freq_rank_sha256 and top-256 lists in hash-bound R48C05 tokens.json",
        "offsets_npz_path": str(ctx["offsets_npz_path"]),
        "offsets_npz_sha256": ctx["input_hashes"]["R48C04:offsets.npz"]["sha256"],
        "offsets_npz_verified_against_R48C04_result_json": True,
        "q04_tokenizer_json_sha256": ctx["input_hashes"]["tokenizer:Q04/tokenizer.json"]["sha256"],
    }
    _require(cand["replay_verified"] and cand["rep512"] and cand["rep512"]["complete_size"]
             and cand["rep1024"] and cand["rep1024"]["complete_size"],
             f"candidate list replay verification failed: {cand.get('replay_verification')}")

    after_snap = _snapshot_hashes(ctx["input_hashes"], C)
    _require(after_snap == before_snap, "input hashes changed during postprocess")

    code_identity = {
        "common.py": _module_identity(C, C),
        "modeling.py": _module_identity(M, C),
        "handlers_r49.py": _module_identity(H49, C),
    }
    h48_mod = sys.modules.get("handlers_r48")
    if h48_mod is not None:
        code_identity["handlers_r48.py"] = _module_identity(h48_mod, C)
    script_p = Path(__file__).resolve()

    doc = {
        "schema": "hy-mt3-r49g01-postprocess-v1",
        "status": "DONE",
        "task": "R49G01",
        "attempt": 2,
        "time_utc": C.now_utc(),
        "read_only_postprocess": True,
        "replaces_frozen_scoring": False,
        "formal_recipe_unchanged": True,
        "candidate_only": True,
        "non_admission_diagnostic": True,
        "notes": [
            "All original selection.json/result.json/scores/receipts/vocab/lock files remain byte-identical (input_hashes before == after verified).",
            "Frozen FD metrics penalize truncated/failed items with numerator 0 over fixed expected_n; raw COMET/chrF++ sensitivity keeps capped scores. Both are labeled.",
            "Critical fact metrics are rule_based_screening_v1 non-expert screening; screen_critical includes truncation and ambiguous references, fact_only uses truncated=False.",
            "Dev900 is a repeated development set (lock.dev_eval.status = repeated_development_evaluation_NOT_INDEPENDENT), not an independent test set.",
            "candidate_only lists do not build tokenizers, do not train, and do not replace formal vocab recipes.",
        ],
        "provenance": {
            "root": str(ctx["root"]),
            "attempt_dir": str(ctx["attempt_dir"]),
            "code_dir": str(Path(code_dir).resolve()) if code_dir else None,
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "script": {"path": str(script_p), "sha256": C.sha256_file(script_p)},
            "modules": code_identity,
            "bootstrap": {"n_boot": int(n_boot or (ctx["lock"].get("scoring", {}).get("bootstrap", {}).get("n_boot", 10000))),
                          "seed": int((ctx["lock"].get("scoring", {}).get("bootstrap", {}) or {}).get("seed", 47)),
                          "unit": "semantic_family"},
            "tokenizer_identity": {
                name: {"vocab_len": len(t), "source": {"base18": str(M.BASE18), "orig1024": str(M.Q04_DIR)}.get(name)}
                for name, t in tokenizers.items()
            },
            "tokenizer_run_dirs": ctx["tok_dir_by_arm"],
            "tokenizer_files_sha256": ctx["tok_files_sha_by_arm"],
        },
        "verification": {**ctx["verification"], "input_hashes_unchanged_during_run": True},
        "input_hashes_before": before_snap,
        "input_hashes_after": after_snap,
        "input_hashes_manifest": ctx["input_hashes"],
        "input_hashes_bundle_sha256": C.sha256_obj(before_snap),
        "per_arm_per_seed": per_arm_per_seed,
        "comparisons": comparisons,
        "token_compression": {
            "intrinsic_dev900_source_reference": intrinsic,
            "realized_generated_tokens": realized,
        },
        "candidate_lists": cand,
    }
    # Final pre-write check that no input moved during serialization build
    _snapshot_hashes(ctx["input_hashes"], C)
    out_sha = C.write_json_atomic(out, doc)
    # Post-write read-only proof
    post_snap = _snapshot_hashes(ctx["input_hashes"], C)
    _require(post_snap == before_snap, "input hashes changed after writing output")
    return {
        "out_path": str(out), "out_sha256": out_sha,
        "input_hashes_bundle_sha256": C.sha256_obj(before_snap),
        "input_hashes_unchanged": True, "n_input_files_tracked": len(before_snap),
        "doc": doc,
    }


def parse_pairs(specs):
    if not specs:
        return list(DEFAULT_PAIRS)
    out = []
    for s in specs:
        if ":" not in s:
            raise argparse.ArgumentTypeError(f"pair must be cand:ref, got {s!r}")
        a, b = s.split(":", 1)
        out.append((a.strip(), b.strip()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(Path.home() / ".cache" / "mt-pruning" / "r48-r49-v1"),
                    help="R48/R49 private cache root (default: ~/.cache/mt-pruning/r48-r49-v1)")
    ap.add_argument("--out", default=None, help="Output JSON path (default: <root>/analysis/R49G01/attempt-2/postprocess-v1.json)")
    ap.add_argument("--code-dir", default=None, help="Pin frozen executed code directory on sys.path (recommended on LAN200)")
    ap.add_argument("--pair", action="append", dest="pairs", default=None,
                    help="Comparison cand:ref (repeatable; default: rep256:freq256)")
    ap.add_argument("--n-boot", type=int, default=None, help="Override bootstrap replicates (default: lock value 10000)")
    args = ap.parse_args(argv)
    res = run_postprocess(Path(args.root), out_path=args.out, code_dir=args.code_dir,
                          pairs=parse_pairs(args.pairs), n_boot=args.n_boot)
    summary = {"out_path": res["out_path"], "out_sha256": res["out_sha256"],
               "input_hashes_unchanged": res["input_hashes_unchanged"],
               "n_input_files_tracked": res["n_input_files_tracked"],
               "input_hashes_bundle_sha256": res["input_hashes_bundle_sha256"]}
    doc = res["doc"]
    for cname, cobj in doc["comparisons"].items():
        summary[cname] = {
            s: {d: {"fd_comet_diff": x["fd_comet"]["diff"], "fd_comet_ci95": x["fd_comet"]["ci95"],
                    "raw_comet_diff": x["raw_comet"]["diff"], "raw_comet_ci95": x["raw_comet"]["ci95"]}
                for d, x in per["directions"].items()}
            for s, per in cobj["per_seed"].items()
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
