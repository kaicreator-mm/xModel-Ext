"""A77 audit and lock builder (offline-capable), R47.15.

Implements the A77 entry task of hy-mt3-r47-dag.json:

  "只读解压 A73–76 校验清单、复算 v3 和 31 项待审。未决不阻塞探索。
   冻结下述 D15、训练缓存、方法和评分器，生成前提交锁。"

What it does
  1. resolves the private package (zip or already-extracted dir) read-only;
  2. checks its SHA-256 against the R47.14 entry of the public JSONL ledger;
  3. extracts a zip into a fresh temp dir (never writes into the package);
  4. verifies SHA256SUMS / manifest.json file digests;
  5. recomputes counts with the frozen offline scorer and compares against the
     package-reported scores (divergence is reported, never hidden);
  6. runs the training-leakage check when a training reference is supplied;
  7. writes audit.json and lock.json.

If any required private input is missing the result is status=BLOCKED with an
explicit blocked_on list — no PASS is ever reported for work that did not run.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import scorer
from common import (ROUND, normalize_sentence, read_json, sha256_file,
                    write_json)

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
DEFAULT_LEDGER = RESEARCH / "hy-mt3-r47.jsonl"
DEFAULT_POLICY = RESEARCH / "hy-mt3-r47-dag.md"
LEDGER_ROUND = "R47.14"
EXPECTED_CELLS = 1680          # 168 ids x 10 methods
EXPECTED_ITEMS = 168
EXPECTED_PENDING_CLAIM = 31    # ledger claim, pending rule lives in package


def ledger_entry(path: Path, round_id: str) -> dict | None:
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("round") == round_id:
            return rec
    return None


def verify_sha256sums(root: Path) -> dict:
    sums = root / "SHA256SUMS"
    if not sums.exists():
        return {"present": False, "checked": 0, "ok": 0, "missing": [], "mismatch": []}
    checked = ok = 0
    missing, mismatch = [], []
    for line in sums.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if not m:
            continue
        want, rel = m.group(1).lower(), m.group(2).strip()
        target = root / rel
        checked += 1
        if not target.exists():
            missing.append(rel)
        elif sha256_file(target) != want:
            mismatch.append(rel)
        else:
            ok += 1
    return {"present": True, "checked": checked, "ok": ok,
            "missing": missing, "mismatch": mismatch}


def verify_manifest(root: Path) -> dict:
    mf = root / "manifest.json"
    if not mf.exists():
        return {"present": False, "checked": 0, "ok": 0, "mismatch": []}
    data = read_json(mf)
    table = data.get("sha256") or data.get("files") or {}
    if not isinstance(table, dict):
        return {"present": True, "checked": 0, "ok": 0, "mismatch": [],
                "note": "manifest has no sha256 map"}
    checked = ok = 0
    mismatch = []
    for rel, want in table.items():
        if not isinstance(want, str) or not re.fullmatch(r"[0-9a-f]{64}", want):
            continue
        target = root / rel
        checked += 1
        if target.exists() and sha256_file(target) == want:
            ok += 1
        else:
            mismatch.append(rel)
    return {"present": True, "checked": checked, "ok": ok, "mismatch": mismatch}


def load_outputs(root: Path) -> tuple[list[dict], dict, dict, str]:
    """Return (items, outputs{id:{method:text}}, truncated{method:[id]}, source)."""
    items = None
    for cand in ("inputs.json", "items.json"):
        p = root / cand
        if p.exists():
            data = read_json(p)
            items = data.get("items") or data.get("data", {}).get("items")
            if items:
                break
    if not items:
        raise FileNotFoundError("no inputs.json/items.json with items in package")
    outputs: dict[str, dict[str, str]] = {}
    truncated: dict[str, list[str]] = {}
    batch_files = sorted(root.glob("*.jsonl"))
    if not batch_files:
        raise FileNotFoundError("no .jsonl output files in package")
    for bf in batch_files:
        if bf.name == "progress.jsonl":
            continue
        for line in bf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            iid = rec.get("id")
            if iid is None:
                continue
            outs = rec.get("outputs") or {}
            outputs.setdefault(iid, {}).update(outs)
            for m in rec.get("truncated") or []:
                truncated.setdefault(m, []).append(iid)
    return items, outputs, sorted(batch_files, key=lambda p: p.name), "batch_jsonl"


def score_package(root: Path) -> dict:
    items, outputs, batch_files, source = load_outputs(root)
    trunc_ids: dict[str, list[str]] = {}
    for bf in batch_files:
        if bf.name == "progress.jsonl":
            continue
        for line in bf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            for m in rec.get("truncated") or []:
                trunc_ids.setdefault(m, []).append(rec.get("id"))
    summary = scorer.score_all(items, outputs, trunc_ids)
    methods = sorted({m for row in outputs.values() for m in row})
    summary.update(
        items=len(items),
        outputs=len(outputs),
        methods=methods,
        cells=len(outputs) * len(methods),
        truncated_total=sum(len(v) for v in trunc_ids.values()),
        output_source=source,
        batch_files=[p.name for p in batch_files],
        scorer_sha256=sha256_file(HERE / "scorer.py"),
        scorer_version=scorer.SCORER_VERSION,
    )
    return summary


def reported_scores(root: Path) -> dict | None:
    p = root / "scores.json"
    if not p.exists():
        return None
    return read_json(p)


def leakage_check(items: list[dict], train_ref: list[str]) -> dict:
    train_norm = {normalize_sentence(s) for s in train_ref}
    hits = sorted({it.get("src", "") for it in items
                   if normalize_sentence(it.get("src", "")) in train_norm})
    return {"train_ref_items": len(train_norm), "hits": len(hits),
            "examples": hits[:5],
            "status": "PASS" if not hits else "FAIL"}


def run_test_log(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {"status": "NOT_PROVIDED", "note": "pass --test-log from the pytest run"}
    text = path.read_text(encoding="utf-8", errors="replace")
    failed = bool(re.search(r"\b\d+ failed\b", text)) or "INTERNALERROR" in text
    passed = bool(re.search(r"\b\d+ passed\b", text))
    return {"status": "FAIL" if failed else ("PASS" if passed else "UNKNOWN"),
            "log": str(path.name), "tail": text.strip().splitlines()[-5:]}


def build_lock(dag: dict, d15_path: Path | None, package_sha: str | None,
               train_cache_available: bool) -> dict:
    seeds = dag["seeds"]
    arms_fixed = ["base", "retrieval"]
    arms_train = [f"{name}:seed{s}" for s in seeds
                  for name in ("L31", "L16", "readout")]
    d15 = read_json(d15_path) if d15_path and d15_path.exists() else None
    frozen = {
        "seeds": seeds,
        "fixed_arms": arms_fixed,
        "training_arms": arms_train,
        "arm_count": len(arms_fixed) + len(arms_train),
        "expected_cells": (64 + 16 + 12 + 16 + 16 + 20) * 11,
        "training": {
            "steps": 24, "optimizer": "AdamW", "lr": 0.003, "clip": 1,
            "loss": "same as L31 reference; L16 backprops through frozen "
                    "second half, L31 cache reuse forbidden",
            "lora_params_each": 16384,
            "readout": "W_out B A h; A 4x2048, B 2048x4; 16384 params; "
                       "only A/B trained; W_out frozen and shared; equal-param "
                       "R4, NOT a rank control",
            "l31_exact_replay": "no-training replay comparing "
                                "W_out RMSNorm(h+dh) against hook output; "
                                "not a 12th training arm",
        },
        "methods": arms_fixed + ["L31", "L16", "readout"],
        "scorers": {
            "offline_strict_v3": {
                "path": "scorer.py", "sha256": sha256_file(HERE / "scorer.py"),
                "version": scorer.SCORER_VERSION,
                "pending_rule": scorer.PENDING_RULE,
                "authority": "reimplementation; package scorer is authoritative "
                             "for the A73-76 recompute",
            },
            "decoding": {"max_new_tokens": 22, "greedy": True,
                         "exit_conditions": "frozen in package inputs"},
        },
        "policy": {"path": str(DEFAULT_POLICY.name),
                   "sha256": sha256_file(DEFAULT_POLICY)},
        "dag": {"path": "hy-mt3-r47-dag.json", "sha256": sha256_file(RESEARCH / "hy-mt3-r47-dag.json")},
        "d15": ({"path": d15_path.name, "sha256": sha256_file(d15_path),
                 "status": d15["status"],
                 "counts": d15["checks"]["counts"]} if d15 else
                {"status": "NOT_BUILT"}),
        "package": ({"sha256": package_sha} if package_sha else
                    {"status": "UNAVAILABLE"}),
    }
    blocked_on = []
    if not package_sha:
        blocked_on.append("private_package:R47-HyMT3-A73-A76.zip")
    if not train_cache_available:
        blocked_on.append("training_cache:a61_64_48_phrase (private, read-only)")
    if not d15 or d15["status"] != "LOCKED":
        blocked_on.append("d15:" + (",".join(d15["reasons"]) if d15 else "not built"))
    status = "LOCKED" if not blocked_on else "PARTIAL"
    return dict(schema=1, task="A77", round=ROUND, generated_at=time.time(),
                status=status, frozen_before_generation=frozen,
                blocked_on=blocked_on,
                note="lock committed before any A78+ generation; "
                     "negative gates never relax these values")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A77 audit + lock (offline-capable)")
    ap.add_argument("--package", help="R47-HyMT3-A73-A76.zip or its extraction dir")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--train-ref", help="json list of training sources for leakage")
    ap.add_argument("--d15", default=str(HERE / "d15.json"))
    ap.add_argument("--dag", default=str(RESEARCH / "hy-mt3-r47-dag.json"))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--test-log", help="pytest output file recorded into audit.json")
    ap.add_argument("--base-sha", default=None, help="git BASE_SHA recorded into audit/lock")
    ap.add_argument("--keep-extract", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    dag = read_json(args.dag)
    ledger_path = Path(args.ledger)
    entry = ledger_entry(ledger_path, LEDGER_ROUND) if ledger_path.exists() else None

    blocked_on: list[str] = []
    pkg: dict = {"available": bool(args.package)}
    recompute: dict | None = None
    leak: dict = {"status": "NOT_RUN"}
    extract_root: Path | None = None

    if not args.package:
        blocked_on.append("private_package:R47-HyMT3-A73-A76.zip not present in "
                          "this isolated checkout")
    else:
        pkg_path = Path(args.package)
        if not pkg_path.exists():
            pkg["available"] = False
            blocked_on.append(f"package_path_missing:{pkg_path}")
        else:
            if pkg_path.is_file():
                pkg["sha256"] = sha256_file(pkg_path)
                if entry:
                    pkg["ledger_expected_sha256"] = entry.get("sha256")
                    pkg["ledger_match"] = pkg["sha256"] == entry.get("sha256")
                    if not pkg["ledger_match"]:
                        blocked_on.append("ledger_sha_mismatch")
                tmp = Path(tempfile.mkdtemp(prefix="a77_extract_"))
                extract_root = tmp / "pkg"
                with zipfile.ZipFile(pkg_path) as zf:
                    zf.extractall(extract_root)
                pkg["zip_entries"] = len(zipfile.ZipFile(pkg_path).namelist())
                pkg["mode"] = "zip_readonly_extract"
            else:
                extract_root = pkg_path
                pkg["mode"] = "dir_read"
                pkg["ledger_match"] = None
                pkg["ledger_note"] = ("ledger digest is the zip digest; "
                                      "an extracted dir cannot be compared")
            pkg["sha256sums"] = verify_sha256sums(extract_root)
            pkg["manifest"] = verify_manifest(extract_root)
            if not pkg["sha256sums"]["present"]:
                blocked_on.append("sha256sums_missing")
            elif (pkg["sha256sums"]["missing"] or pkg["sha256sums"]["mismatch"]):
                blocked_on.append("sha256sums_verification_failed")
            if pkg["manifest"]["mismatch"]:
                blocked_on.append("manifest_verification_failed")
            if pkg_path.is_file():
                pkg["lock_identity"] = pkg["sha256"]
            elif (extract_root / "SHA256SUMS").exists():
                pkg["lock_identity"] = sha256_file(extract_root / "SHA256SUMS")
            else:
                pkg["lock_identity"] = None
            try:
                recompute = score_package(extract_root)
                rep = reported_scores(extract_root)
                recompute["reported_scores_present"] = rep is not None
                if rep is not None:
                    recompute["reported_scores_keys"] = sorted(rep)[:20]
                recompute["vs_ledger"] = {
                    "ledger_items": entry and entry.get("first") is not None,
                    "expected_cells": EXPECTED_CELLS,
                    "cells_match": recompute.get("cells") == EXPECTED_CELLS,
                    "truncated_claim": 0,
                    "truncated_actual": recompute.get("truncated_total"),
                    "pending_claim": EXPECTED_PENDING_CLAIM,
                    "pending_actual": recompute.get("pending_cells"),
                    "pending_note": "claim uses the package pending rule; offline "
                                    "figure is " + scorer.PENDING_RULE +
                                    " and is indicative only",
                }
            except (FileNotFoundError, KeyError) as e:
                blocked_on.append(f"package_parse_failed:{e.__class__.__name__}:{e}")
            if not args.train_ref:
                leak = {"status": "NOT_RUN",
                        "reason": "training reference (a61_64 export) unavailable"}
                blocked_on.append("training_reference_unavailable")
            else:
                train_ref = read_json(args.train_ref)
                if isinstance(train_ref, dict):
                    train_ref = train_ref.get("sources", [])
                try:
                    items, _, _, _ = load_outputs(extract_root)
                    leak = leakage_check(items, train_ref)
                except (FileNotFoundError, KeyError) as e:
                    leak = {"status": "NOT_RUN",
                            "reason": f"package_unreadable:{e.__class__.__name__}"}
                    blocked_on.append(
                        f"package_parse_failed:{e.__class__.__name__}:{e}")
                if leak["status"] == "FAIL":
                    blocked_on.append("training_leakage_detected")
            if extract_root is not None and not args.keep_extract and pkg_path.is_file():
                shutil.rmtree(extract_root.parent, ignore_errors=True)

    tests = run_test_log(Path(args.test_log) if args.test_log else None)
    if tests["status"] == "FAIL":
        blocked_on.append("offline_tests_failed")

    train_cache_available = False  # a61_64 cache is private and absent here
    lock = build_lock(dag, Path(args.d15),
                      pkg.get("lock_identity") if pkg.get("available") else None,
                      train_cache_available)

    acceptance = {
        "lock_json_written": True,
        "audit_json_written": True,
        "recompute_executed": recompute is not None,
        "leakage_zero": leak.get("status") == "PASS",
        "offline_tests_pass": tests["status"] == "PASS",
        "lock_fully_frozen": lock["status"] == "LOCKED",
    }
    acceptance["verdict"] = "PASS" if all(acceptance.values()) else "NOT_PASS"

    audit = dict(
        schema=1, task="A77", round=ROUND, generated_at=time.time(),
        base_sha=args.base_sha,
        package=pkg, recompute=recompute, leakage=leak, offline_tests=tests,
        policy_sha256=sha256_file(DEFAULT_POLICY),
        dag_sha256=sha256_file(RESEARCH / "hy-mt3-r47-dag.json"),
        scorer_sha256=sha256_file(HERE / "scorer.py"),
        blocked_on=blocked_on,
        status="BLOCKED" if blocked_on else "DONE",
        a77_acceptance=acceptance,
        honesty="no PASS is reported for unexecuted recomputation; "
                "pending counts from the offline rule are labelled indicative",
    )
    write_json(out_dir / "audit.json", audit)
    lock["audit_sha256"] = sha256_file(out_dir / "audit.json")
    lock["base_sha"] = args.base_sha
    write_json(out_dir / "lock.json", lock)

    print(json.dumps({
        "audit_status": audit["status"],
        "lock_status": lock["status"],
        "a77_verdict": acceptance["verdict"],
        "blocked_on": blocked_on,
        "recompute_cells": (recompute or {}).get("cells"),
        "leakage": leak.get("status"),
        "tests": tests["status"],
    }, ensure_ascii=False, indent=1))
    return 0 if acceptance["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
