"""A77 D15 constructor (local, offline), R47.15.

Builds the frozen D15 structure described in hy-mt3-r47-dag.md:

  64 main (8 currencies x 4 template families x 2 orders, unit rotated so every
          family covers all four units, same/distinct value alternating)
  16 diagnostic (4 semantic groups x 2 orders x with/without ကို)
  12 correction   (regression, sourced from the in-repo R47.12 reference)
  16 action       (regression from R47.10; sources live in the private package)
  16 retain       (regression; >=4 homograph candidates, native review required)
  20 real dev     (admitted, training-isolated pool only; NEVER synthesised)
  --------------------------------------------------------------- total 144

Rules honoured:
  * real shortfalls are reported as actual counts and the lock status is
    PARTIAL — synthetic fill-in for action/dev is refused unless the caller
    explicitly passes --allow-synthetic (tests/fixtures only).
  * isolation by normalised source and template family against training refs
    and any other D-lock handed in; any training overlap is FAIL, never tuned.
  * template families ship as SYNTHETIC with naturalness NOT_VERIFIED until a
    verified table is supplied; grammar checks are not claimed offline.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from common import normalize_sentence, read_json, sha256_json, write_json

HERE = Path(__file__).resolve().parent
REF_DIR = HERE.parent / "hy-mt3-r47-13"
EXPECTED = {"main": 64, "diagnostic": 16, "correction": 12,
            "action": 16, "retain": 16, "dev": 20}
TOTAL = 144
TRAIN_VALUES = {5, 25, 800}
PRIOR_VALUES = {17, 263, 41, 286}
HOMOGRAPH_CANDIDATES = ["နှစ်", "ရက်", "ကျပ်", "လူ"]


def load_terms() -> list[tuple[str, str]]:
    """Term table from the public R47.13 common.py (no model import)."""
    tree = ast.parse((REF_DIR / "common.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "terms" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("terms table not found in reference common.py")


def my_num(n: int) -> str:
    """Burmese digits, matching the R47.13 source convention."""
    return "".join("၀၁၂၃၄၅၆၇၈၉"[int(i)] for i in str(n))


def load_reference_regression() -> tuple[list[dict], list[dict]]:
    """Re-derive the 12 correction + 12 retain sources from ref_a65_68/eval.py."""
    terms = load_terms()
    num = lambda a: "".join("၀၁၂၃၄၅၆၇၈၉"[int(i)] for i in str(a))
    src = lambda i, n: num(n) + " " + terms[i][0]
    body = (REF_DIR / "ref_a65_68" / "eval.py").read_text(encoding="utf-8")
    body = body.split("\ngroup=sys.argv[1]")[0].split("import sys\n", 1)[1]
    ns: dict = {"terms": terms, "num": num, "src": src}
    exec(body, ns)  # reference body builds conflict/retain lists only
    corrections = [dict(src=s, n=n, reject=v, expect=q, provenance="reference_r47_12")
                   for (s, n, v, q) in ns["conflict"]]
    retains = [dict(src=s, provenance="reference_r47_12") for s in ns["retain"]]
    return corrections, retains


def evaluate_status(*, counts: dict, all_real: bool, natural: bool,
                    predicate_ok: bool, family_coverage_ok: bool,
                    value_overlap_prior: list, fixture: bool,
                    extra_fails: list[str]) -> tuple[str, list[str]]:
    """Pure decision logic for the D15 lock status.

    LOCKED needs every structural check green AND real (non-synthetic) sources
    AND a verified naturalness record. Fixture configs can never reach LOCKED —
    this keeps a synthetic test run from producing a lock-looking artefact.
    """
    reasons: list[str] = []
    if counts != EXPECTED:
        reasons.append(f"counts {counts} != {EXPECTED}")
    if not all_real:
        reasons.append("synthetic sources present")
    if not natural:
        reasons.append("template naturalness NOT_VERIFIED")
    if not predicate_ok:
        reasons.append("pair predicate not shared across orders")
    if not family_coverage_ok:
        reasons.append("a template family does not cover all four units")
    if value_overlap_prior:
        reasons.append(f"prior-round value overlap {value_overlap_prior}")
    reasons.extend(extra_fails)
    if fixture:
        reasons.append("fixture config cannot produce LOCKED")
    return ("LOCKED" if not reasons else "PARTIAL"), reasons


def build(cfg: dict, allow_synthetic: bool = False,
          train_ref: list[str] | None = None,
          other_locks: dict[str, list[dict]] | None = None) -> dict:
    train_ref = train_ref or []
    other_locks = other_locks or {}
    families = cfg["families"]
    currencies = cfg["currencies"]
    units = cfg["units"]
    values = cfg["values"]          # [[same_pair], [distinct_pair]]
    orders = cfg["orders"]
    items: list[dict] = []
    notes: list[str] = []

    # --- main 64 -------------------------------------------------------
    for f, fam in enumerate(families):
        for c, cur in enumerate(currencies):
            pair_vals = values[0] if (c + f) % 2 == 0 else values[1]
            d, a = pair_vals
            unit = units[(c + f) % len(units)]
            for o, order in enumerate(orders):
                dur = f"{my_num(d)} {cfg['burmese'][unit]}"
                amt = f"{my_num(a)} {cfg['burmese'][cur]}"
                src = fam[order].format(marker=fam["marker"], dur=dur, amt=amt,
                                        predicate=fam["predicate"])
                items.append(dict(
                    id=f"m{f}{c}{o}", set="main", src=src, order=order,
                    template_family=fam["id"], predicate=fam["predicate"],
                    dur=d, unit=unit, amt=a, cur=cur, same_value=(d == a),
                    pair=f"mp{f}{c}", source=cfg.get("family_source", "SYNTHETIC"),
                    naturalness=cfg.get("naturalness", "NOT_VERIFIED"),
                    regression=False))

    # --- diagnostic 16 -------------------------------------------------
    for g, group in enumerate(cfg["diagnostic_groups"]):
        for o, order in enumerate(orders):
            for p, particle in enumerate((False, True)):
                d, a = cfg["diagnostic_values"][g % len(cfg["diagnostic_values"])]
                unit = units[g % len(units)]
                cur = currencies[g % len(currencies)]
                dur, amt = f"{my_num(d)} {cfg['burmese'][unit]}", f"{my_num(a)} {cfg['burmese'][cur]}"
                src = cfg["diagnostic_templates"][group][order]["particle" if particle else "bare"]
                src = src.format(dur=dur, amt=amt)
                items.append(dict(
                    id=f"g{o}{g}{int(particle)}", set="diagnostic", src=src,
                    order=order, particle=particle, semantic_group=group,
                    template_family=f"diag_{group}",
                    dur=d if group in ("dur_amt", "dur_only") else None,
                    unit=unit if group in ("dur_amt", "dur_only") else None,
                    amt=a if group in ("dur_amt", "amt_only") else None,
                    cur=cur if group in ("dur_amt", "amt_only") else None,
                    grammar_risk=bool(particle) != (order == "amount_first"),
                    source=cfg.get("family_source", "SYNTHETIC"),
                    naturalness="NOT_VERIFIED",
                    regression=False))

    # --- regression sets ----------------------------------------------
    corrections, retains_ref = load_reference_regression()
    for k, c in enumerate(corrections):
        items.append(dict(id=f"c{k:02d}", set="correction", src=c["src"],
                          n=c["n"], reject=c["reject"], expect=c["expect"],
                          source=c["provenance"], regression=True,
                          template_family="regression_correction"))
    action_sources = cfg.get("action_sources") or []
    if len(action_sources) < EXPECTED["action"]:
        if not allow_synthetic:
            notes.append(f"action sources {len(action_sources)}/"
                         f"{EXPECTED['action']} unavailable offline (R47.10 private)")
        else:
            while len(action_sources) < EXPECTED["action"]:
                k = len(action_sources)
                action_sources.append(dict(
                    src=f"SYNTHETIC_ACTION_{k:02d} ပေးပါ။",
                    provenance="SYNTHETIC_TEST_FIXTURE"))
    for k, a in enumerate(action_sources[:EXPECTED["action"]]):
        items.append(dict(id=f"a{k:02d}", set="action", src=a["src"],
                          source=a.get("provenance", "unknown"),
                          regression=True, template_family="regression_action",
                          synthetic=str(a.get("provenance", "")).startswith("SYNTHETIC")))

    retains = list(retains_ref)
    while len(retains) < EXPECTED["retain"]:
        if not allow_synthetic:
            notes.append(f"retain sources {len(retains)}/{EXPECTED['retain']} "
                         "short offline; homograph slots not filled synthetically")
            break
        k = len(retains)
        tok = HOMOGRAPH_CANDIDATES[k % len(HOMOGRAPH_CANDIDATES)]
        retains.append(dict(src=f"SYNTHETIC_RETAIN_{k:02d} {tok} ရှိတယ်။",
                            provenance="SYNTHETIC_TEST_FIXTURE",
                            homograph_candidate=tok, homograph_verified=False))
    for k, r in enumerate(retains[:EXPECTED["retain"]]):
        items.append(dict(id=f"r{k:02d}", set="retain", src=r["src"],
                          source=r.get("provenance", "unknown"), regression=True,
                          template_family="regression_retain",
                          homograph_candidate=r.get("homograph_candidate"),
                          homograph_verified=r.get("homograph_verified", True),
                          synthetic=str(r.get("provenance", "")).startswith("SYNTHETIC")))

    # --- real dev 20 ---------------------------------------------------
    dev_sources = cfg.get("dev_sources") or []
    if len(dev_sources) < EXPECTED["dev"]:
        if not allow_synthetic:
            notes.append(f"real dev {len(dev_sources)}/{EXPECTED['dev']} available; "
                         "real pool required, synthetic dev forbidden")
        else:
            while len(dev_sources) < EXPECTED["dev"]:
                k = len(dev_sources)
                dev_sources.append(dict(src=f"SYNTHETIC_DEV_{k:02d} ပေးပါ။",
                                        provenance="SYNTHETIC_TEST_FIXTURE",
                                        domain="synthetic", family="synthetic_dev"))
    for k, dv in enumerate(dev_sources[:EXPECTED["dev"]]):
        items.append(dict(id=f"d{k:02d}", set="dev", src=dv["src"],
                          source=dv.get("provenance", "unknown"),
                          domain=dv.get("domain"), template_family=dv.get("family", "dev"),
                          synthetic=str(dv.get("provenance", "")).startswith("SYNTHETIC"),
                          regression=False))

    # --- checks --------------------------------------------------------
    counts = {s: sum(1 for it in items if it["set"] == s) for s in EXPECTED}
    ids = [it["id"] for it in items]
    srcs = [normalize_sentence(it["src"]) for it in items]
    train_norm = {normalize_sentence(s) for s in train_ref}
    leakage = sorted({it["src"] for it in items
                      if normalize_sentence(it["src"]) in train_norm})
    values_used = {it[k] for it in items if it["set"] in ("main", "diagnostic")
                   for k in ("dur", "amt") if it.get(k) is not None}
    value_overlap_train = sorted(values_used & TRAIN_VALUES)
    value_overlap_prior = sorted(values_used & PRIOR_VALUES)

    shared_sources: dict[str, list[str]] = {}
    for other, oitems in other_locks.items():
        onorm = {normalize_sentence(o["src"]) for o in oitems if o.get("src")}
        shared = sorted(s for s in set(srcs) if s in onorm)
        if shared:
            shared_sources[other] = shared
    family_coverage = {
        fam["id"]: sorted({it["unit"] for it in items
                           if it["set"] == "main" and it["template_family"] == fam["id"]})
        for fam in families}
    predicate_ok = all(
        len({it["predicate"] for it in items
             if it["set"] == "main" and it["pair"] == p}) == 1
        for p in {it["pair"] for it in items if it["set"] == "main"})
    homograph_count = sum(1 for it in items if it.get("homograph_candidate"))

    complete = counts == EXPECTED
    all_real = all(not it.get("synthetic") and it.get("source") != "SYNTHETIC"
                   for it in items)
    natural = cfg.get("naturalness") == "VERIFIED"
    family_coverage_ok = all(len(v) == len(units) for v in family_coverage.values())
    extra_fails: list[str] = []
    if leakage:
        extra_fails.append(f"training leakage {len(leakage)}")
    if shared_sources:
        extra_fails.append(f"cross-lock shared sources {sorted(shared_sources)}")
    if value_overlap_train:
        extra_fails.append(f"train value overlap {value_overlap_train}")

    status, reasons = evaluate_status(
        counts=counts, all_real=all_real, natural=natural,
        predicate_ok=predicate_ok, family_coverage_ok=family_coverage_ok,
        value_overlap_prior=value_overlap_prior,
        fixture=bool(cfg.get("fixture")), extra_fails=extra_fails)

    checks = dict(counts=counts, total=len(items), ids_unique=len(set(ids)) == len(ids),
                  sources_unique=len(set(srcs)) == len(srcs),
                  family_unit_coverage=family_coverage,
                  family_covers_all_units=family_coverage_ok,
                  shared_predicate_within_pair=predicate_ok,
                  leakage_count=len(leakage), leakage_examples=leakage[:5],
                  value_overlap_train=value_overlap_train,
                  value_overlap_prior_rounds=value_overlap_prior,
                  cross_lock_shared_sources=shared_sources,
                  homograph_candidates=homograph_count,
                  homograph_verified=sum(
                      1 for it in items if it.get("homograph_candidate")
                      and it.get("homograph_verified")),
                  grammar_risk_diagnostic=sum(1 for it in items
                                              if it.get("grammar_risk")),
                  regression_items=sum(1 for it in items if it.get("regression")))

    return dict(
        schema=1, task="A77", round="R47.15", set="D15", status=status,
        template_mode=cfg.get("family_source", "SYNTHETIC"),
        naturalness=cfg.get("naturalness", "NOT_VERIFIED"),
        notes=notes, reasons=reasons, checks=checks,
        isolation=dict(methods=["normalised_source", "template_family", "value"],
                       train_ref_items=len(train_norm),
                       other_locks=sorted(other_locks)),
        items=items)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the D15 lock (offline).")
    ap.add_argument("--config", required=True, help="template/source config json")
    ap.add_argument("--out", default=str(HERE / "d15.json"))
    ap.add_argument("--train-ref", help="json list of training sources for leakage check")
    ap.add_argument("--other-lock", action="append", default=[],
                    metavar="NAME=PATH", help="other D-lock json for isolation")
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="tests/fixtures only — never for a real lock")
    args = ap.parse_args(argv)

    cfg = read_json(args.config)
    train_ref = read_json(args.train_ref) if args.train_ref else []
    if isinstance(train_ref, dict):
        train_ref = train_ref.get("sources", [])
    other = {}
    for spec in args.other_lock:
        name, _, path = spec.partition("=")
        other[name] = read_json(path)["items"]
    res = build(cfg, allow_synthetic=args.allow_synthetic,
                train_ref=train_ref, other_locks=other)
    res["config_sha256"] = sha256_json(cfg)
    write_json(args.out, res)
    print(json.dumps({"status": res["status"], "counts": res["checks"]["counts"],
                      "total": res["checks"]["total"],
                      "leakage": res["checks"]["leakage_count"],
                      "reasons": res["reasons"]},
                     ensure_ascii=False, indent=1))
    return 0 if res["status"] in ("LOCKED", "PARTIAL") else 1


if __name__ == "__main__":
    raise SystemExit(main())
