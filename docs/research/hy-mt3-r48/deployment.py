#!/usr/bin/env python3
"""R49 deployment research paths: dictionary injection (R49C04/R49G08),
whole-model Q4_K_M quantization (R49G11) and target-device acceptance (R49C07).

Import-light on purpose: torch / transformers / peft / safetensors and adb /
llama.cpp are loaded lazily inside the real execution adapters.  Every task
handler exposes pure planning / verification helpers and accepts dependency
injection through ``ctx`` attributes (or environment variables) so local CPU
tests exercise the full orchestration without a GPU, a model, or a phone:

  ctx.dict_manifest               explicit local admission manifest path/dict
  ctx.dictionary_engine           object implementing available/base_state_digest/generate/sft/unload
  R48C01 handoff.json + archived a81_84 sites.json (validated, required for R49G08 local intervention)
  ctx.quant_pipeline              object implementing export_model/convert_and_quantize/reload_gguf/generate_dev_*
  ctx.quant_tools                 discovered llama.cpp tool dict (ready flag honoured only after real use)
  ctx.dev_rows / ctx.dev_scorer   Dev rows and scorer callable for Q4 regression / device facts
  ctx.device_discovery            dict/callable from discover_target_device()
  ctx.device_probe / ctx.adb_runner
  ctx.device_runner / ctx.cpu_proxy_runner
  ctx.float_baseline_records      float baseline records for device critical-fact comparison
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import modeling as M  # noqa: E402

# --------------------------------------------------------------------------- constants
DICTIONARY_SCHEMA = "hy-mt3-r49-dictionary-v1"
DICT_ADMISSION_SCHEMA = "hy-mt3-dict-admission-v1"
TERMS_SCHEMA = "hy-mt3-r49-terms-v1"
Q4_SCHEMA = "hy-mt3-r49-q4-v1"
DEVICE_SCHEMA = "hy-mt3-r49-device-v1"

DICT_ALLOWED_LICENSES = {
    "CC0-1.0", "CC-BY-3.0", "CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-NC-4.0",
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "MPL-2.0",
    "LGPL-3.0", "GPL-3.0",
}
DICT_REQUIRED_CATEGORIES = ("polysemy", "loanword", "homograph_conflict", "no_trigger")
DICT_KIND_ALIASES = {
    "polysemy": "polysemy", "polysemous": "polysemy", "multi_sense": "polysemy",
    "multisense": "polysemy", "sense": "polysemy",
    "loanword": "loanword", "loan": "loanword", "foreign": "loanword",
    "foreign_word": "loanword", "transliteration": "loanword",
    "homograph": "homograph_conflict", "homograph_conflict": "homograph_conflict",
    "conflict": "homograph_conflict", "same_form": "homograph_conflict",
    "no_trigger": "no_trigger", "nontrigger": "no_trigger", "retain": "no_trigger",
    "negative": "no_trigger", "must_not_trigger": "no_trigger",
    "general": "general", "": "general",
}
TERMS_ARMS = ("no_intervention", "retrieval", "sft", "local_intervention")
REQUIRED_DEV_FACT_CATEGORIES = ("numbers", "currency", "unit", "negation")

Q4_THRESHOLDS = {
    "comet_min_delta": -0.005,
    "chrfpp_min_delta": -1.0,
    "require_no_new_critical": True,
    "require_full_denominator": True,
}


# --------------------------------------------------------------------------- ctx helpers
def _ctx_root(ctx) -> Path:
    root = getattr(ctx, "root", None)
    return Path(root) if root is not None else Path(".")


def _work_path(ctx, name: str) -> Path:
    fn = getattr(ctx, "path", None)
    if callable(fn):
        return Path(fn(name))
    base = getattr(ctx, "attempt_dir", None) or _ctx_root(ctx)
    return Path(base) / name


def _register_file(ctx, path, name=None):
    fn = getattr(ctx, "register_file", None)
    if not callable(fn):
        return None
    try:
        return fn(name, str(path)) if name else fn(str(path))
    except TypeError:
        return fn(str(path))


def _ctx_log(ctx, *args):
    fn = getattr(ctx, "log", None)
    if callable(fn):
        fn(*args)


def _safe_done_json(ctx, task: str, name: str):
    try:
        return ctx.done_json(task, name), None
    except FileNotFoundError as exc:
        return None, f"required upstream artifact missing: {task}/{name} ({exc})"
    except Exception as exc:  # malformed JSON etc. must block, not crash into a fake pass
        return None, f"upstream artifact unreadable: {task}/{name} ({type(exc).__name__}: {exc})"


def _safe_done_artifact(ctx, task: str, name: str):
    try:
        fn = getattr(ctx, "done_artifact", None)
        if not callable(fn):
            return None
        return fn(task, name)
    except Exception:
        return None


def _write_jsonl(path: Path, records) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return C.sha256_file(path)


def _finite_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _normalize_text(s) -> str:
    if s is None:
        return ""
    text = unicodedata.normalize("NFC", str(s))
    return re.sub(r"\s+", " ", text).strip()


def _has_myanmar(s) -> bool:
    return bool(re.search(r"[\u1000-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]", str(s or "")))


def _has_cjk(s) -> bool:
    return bool(re.search(r"[\u3400-\u4DBF\u4E00-\u9FFF]", str(s or "")))


def _is_admitted_status(manifest: dict):
    status = str(manifest.get("status") or manifest.get("decision") or manifest.get("admission_status") or "").upper()
    admitted = manifest.get("admitted")
    if admitted is False:
        return False, status
    if admitted is True:
        return True, status or "ADMITTED"
    if status in {"ADMITTED", "APPROVED", "ACCEPTED", "ADMITTED_LOCAL", "LOCAL_ADMITTED"}:
        return True, status
    return False, status or "MISSING"


# =========================================================================== dictionary admission
def verify_dictionary_admission(manifest, *, manifest_dir=None, manifest_path=None, explicit_source_path=None,
                                expected_sha256=None) -> dict:
    """Verify an explicitly admitted local MM-Dict manifest: decision, provenance, license and SHA-256."""
    out = {"ok": False, "problems": [], "manifest": manifest if isinstance(manifest, dict) else None,
           "manifest_path": str(manifest_path) if manifest_path else None,
           "manifest_sha256": None, "source_path": None, "source_sha256": None,
           "expected_sha256": expected_sha256, "license": None, "license_evidence": None,
           "provenance": None, "source_identity": None}
    if not isinstance(manifest, dict):
        out["problems"].append("manifest_invalid")
        return out
    if manifest_path:
        mp = Path(manifest_path)
        out["manifest_sha256"] = C.sha256_file(mp) if mp.is_file() else None
        manifest_dir = Path(manifest_dir) if manifest_dir else mp.parent
    else:
        out["manifest_sha256"] = C.sha256_obj(manifest)
        manifest_dir = Path(manifest_dir) if manifest_dir else Path(".")
    admitted, status = _is_admitted_status(manifest)
    out["admission_status"] = status
    if not admitted:
        out["problems"].append("not_admitted")
        return out

    # source identity: must be an MM-Dict source (or explicitly reference MM-Dict provenance)
    blob_parts = []
    for key in ("source_name", "source_id", "dataset", "dataset_name", "name", "source", "title"):
        if manifest.get(key) is not None:
            blob_parts.append(str(manifest.get(key)))
    prov = manifest.get("provenance")
    if isinstance(prov, dict):
        for v in prov.values():
            if isinstance(v, (str, int, float)):
                blob_parts.append(str(v))
    elif prov:
        blob_parts.append(str(prov))
    blob = " ".join(blob_parts)
    out["source_identity"] = blob[:300]
    if not re.search(r"mm[ _-]?dict", blob, re.I):
        out["problems"].append("source_identity_not_mm_dict")

    # admission provenance: require explicit local admission attribution
    provenance = {
        "admitted_by": manifest.get("admitted_by") or manifest.get("admission_authority") or manifest.get("reviewer"),
        "admitted_at": manifest.get("admitted_at") or manifest.get("reviewed_at"),
        "local_admission_basis": manifest.get("local_admission_basis") or manifest.get("admission_basis")
        or manifest.get("basis"),
        "origin": (prov or {}).get("origin") if isinstance(prov, dict) else manifest.get("origin"),
        "source_url": manifest.get("source_url") or (prov or {}).get("url") if isinstance(prov, dict) else manifest.get("source_url"),
    }
    out["provenance"] = provenance
    if not any(provenance.get(k) for k in ("admitted_by", "local_admission_basis", "origin", "source_url")):
        out["problems"].append("admission_provenance_missing")

    # source path + SHA-256
    src_raw = explicit_source_path or manifest.get("source_path") or manifest.get("path") or manifest.get("file")
    if src_raw is None:
        out["problems"].append("source_path_missing")
    else:
        src = Path(src_raw)
        if not src.is_absolute():
            src = manifest_dir / src
        out["source_path"] = str(src)
        if not src.is_file():
            out["problems"].append("source_missing")
        else:
            actual = C.sha256_file(src)
            out["source_sha256"] = actual
            exp = expected_sha256 or manifest.get("sha256") or manifest.get("source_sha256")
            out["expected_sha256"] = exp
            if not isinstance(exp, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", exp):
                out["problems"].append("sha256_missing_or_invalid")
            elif actual.lower() != exp.lower():
                out["problems"].append("sha256_mismatch")

    # license: open license allowlist or explicitly reviewed local admission with evidence
    lic = manifest.get("license")
    if lic is None:
        lic = manifest.get("license_id") or manifest.get("license_spdx")
    spdx = ""
    lic_file = None
    lic_sha = None
    lic_url = None
    lic_text = None
    reviewed = bool(manifest.get("license_reviewed"))
    if isinstance(lic, dict):
        spdx = str(lic.get("spdx") or lic.get("id") or lic.get("name") or "").strip()
        lic_file = lic.get("license_file") or lic.get("file")
        lic_sha = lic.get("license_sha256") or lic.get("sha256")
        lic_url = lic.get("url")
        lic_text = lic.get("text")
        reviewed = reviewed or bool(lic.get("reviewed"))
    elif lic is not None:
        spdx = str(lic).strip()
    lic_file = lic_file or manifest.get("license_file")
    lic_sha = lic_sha or manifest.get("license_sha256")
    lic_url = lic_url or manifest.get("license_url")
    lic_text = lic_text or manifest.get("license_text")
    lic_norm = spdx
    if lic_norm.upper() in {x.upper() for x in DICT_ALLOWED_LICENSES}:
        lic_norm = next(x for x in DICT_ALLOWED_LICENSES if x.upper() == lic_norm.upper())
    is_license_ref = lic_norm.lower().startswith("licenseref")
    allowlisted = (lic_norm in DICT_ALLOWED_LICENSES) and not is_license_ref
    lic_ev = {"spdx": spdx or None, "license_file": None, "license_file_sha256": None,
              "declared_sha256": lic_sha, "url": lic_url, "reviewed": reviewed,
              "allowed_license": allowlisted, "license_ref": is_license_ref,
              "local_admission_accepted": False, "text_sha256": None}
    if not spdx:
        out["problems"].append("license_missing")
    else:
        if lic_file:
            lp = Path(lic_file)
            if not lp.is_absolute():
                lp = manifest_dir / lp
            lic_ev["license_file"] = str(lp)
            if not lp.is_file():
                out["problems"].append("license_file_missing")
            else:
                actual_lic_sha = C.sha256_file(lp)
                lic_ev["license_file_sha256"] = actual_lic_sha
                if lic_sha:
                    if str(lic_sha).lower() != actual_lic_sha.lower():
                        out["problems"].append("license_sha256_mismatch")
                    lic_ev["declared_sha256"] = lic_sha
        elif lic_sha and not lic_text:
            out["problems"].append("license_evidence_missing")
        if lic_text:
            lic_ev["text_sha256"] = C.sha256_bytes(str(lic_text).encode("utf-8"))
        if not allowlisted:
            # LicenseRef-* (including LicenseRef-Admitted) and any non-allowlisted license
            # require explicit review + local admission basis + verifiable license evidence.
            local_basis = provenance.get("local_admission_basis") or provenance.get("admitted_by")
            has_evidence = bool(lic_ev.get("license_file_sha256") or lic_ev.get("text_sha256") or lic_url)
            accepted = bool(reviewed and local_basis and has_evidence)
            lic_ev["local_admission_accepted"] = accepted
            if not accepted:
                out["problems"].append("license_not_allowed")
    out["license"] = lic_norm or None
    out["license_evidence"] = lic_ev
    out["ok"] = not out["problems"]
    return out


def _load_manifest_candidate(candidate, base_dir):
    """Return (manifest_dict, manifest_path_or_None, manifest_dir, error)."""
    if candidate is None:
        return None, None, None, "empty"
    if isinstance(candidate, (str, Path)):
        p = Path(candidate)
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        if not p.is_file():
            return None, str(p), p.parent, "manifest_path_missing"
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return None, str(p), p.parent, f"manifest_unreadable:{exc}"
        if not isinstance(doc, dict):
            return None, str(p), p.parent, "manifest_not_object"
        return doc, str(p), p.parent, None
    if isinstance(candidate, dict):
        return candidate, candidate.get("manifest_path"), base_dir, None
    return None, None, None, "manifest_invalid"


def _resolve_admission_manifest(errors, ctx, explicit=None, base_dir=None):
    """Locate an explicit admission manifest from DI, env or R48C11 dictionary_evidence."""
    evidence = (errors or {}).get("dictionary_evidence") or {}
    if not isinstance(evidence, dict):
        evidence = {}
    cands = []
    if explicit is not None:
        cands.append(("explicit", explicit))
    for attr in ("dict_manifest", "dict_admission_manifest"):
        val = getattr(ctx, attr, None)
        if val is not None:
            cands.append((attr, val))
    env_val = os.environ.get("R48R49_DICT_ADMISSION_MANIFEST")
    if env_val:
        cands.append(("env:R48R49_DICT_ADMISSION_MANIFEST", env_val))
    for key in ("admission_receipt", "admission_manifest", "manifest", "manifest_path"):
        val = evidence.get(key)
        if val:
            cands.append((f"R48C11.dictionary_evidence.{key}", val))
    if errors and errors.get("dict_admitted") is True and not any(
            k in evidence for k in ("admission_receipt", "admission_manifest", "manifest", "manifest_path")):
        # inline admission evidence carrying source/license/SHA fields directly
        cands.append(("R48C11.dictionary_evidence.inline", evidence))
    if not cands:
        return {"ok": False, "problems": ["no_admission_manifest"], "source": None,
                "dict_admitted": bool((errors or {}).get("dict_admitted")),
                "candidate_files": evidence.get("candidate_files") or []}
    bdir = Path(base_dir) if base_dir else _ctx_root(ctx)
    attempts = []
    for source_name, cand in cands:
        manifest, mpath, mdir, err = _load_manifest_candidate(cand, bdir)
        if manifest is None:
            attempts.append({"source": source_name, "error": err})
            continue
        # follow a one-level manifest pointer (receipt -> manifest)
        follow_keys = ("manifest_path", "admission_manifest", "admission_manifest_path")
        for fk in follow_keys:
            if isinstance(manifest.get(fk), str) and "source_path" not in manifest and "sha256" not in manifest:
                m2, mp2, md2, err2 = _load_manifest_candidate(manifest[fk], Path(mpath).parent if mpath else bdir)
                if m2 is not None:
                    manifest, mpath, mdir = m2, mp2, md2
                else:
                    attempts.append({"source": source_name + "." + fk, "error": err2})
        res = verify_dictionary_admission(manifest, manifest_dir=mdir, manifest_path=mpath)
        if res["ok"]:
            res["source"] = source_name
            res["attempts"] = attempts
            return res
        attempts.append({"source": source_name, "problems": res["problems"], "detail": res})
    last = attempts[-1].get("detail") if attempts and isinstance(attempts[-1].get("detail"), dict) else {}
    return {"ok": False, "problems": last.get("problems") or ["admission_unverified"],
            "attempts": attempts, "dict_admitted": bool((errors or {}).get("dict_admitted")),
            "candidate_files": evidence.get("candidate_files") or [],
            "license": last.get("license"), "license_evidence": last.get("license_evidence"),
            "source_identity": last.get("source_identity"), "manifest_path": last.get("manifest_path"),
            "manifest_sha256": last.get("manifest_sha256"), "source_path": last.get("source_path"),
            "source_sha256": last.get("source_sha256"), "expected_sha256": last.get("expected_sha256")}


# =========================================================================== dictionary parsing
def _read_dictionary_raw(path: Path):
    """Read JSONL / JSON / TSV / CSV dictionary rows."""
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8-sig")
    stripped = text.lstrip()
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        for i, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"jsonl_parse_error:{i}:{exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"jsonl_row_not_object:{i}")
            rows.append(obj)
        return rows
    if suffix == ".json" or stripped.startswith("[") or stripped.startswith("{"):
        obj = json.loads(text)
        if isinstance(obj, dict):
            for key in ("entries", "rows", "items", "data", "dictionary"):
                if isinstance(obj.get(key), list):
                    return obj[key]
            return [obj]
        if isinstance(obj, list):
            return obj
        raise ValueError("json_dictionary_not_list_or_object")
    # TSV / CSV (or extensionless table)
    delimiter = "\t" if suffix == ".tsv" or (suffix not in (".csv",) and "\t" in text.splitlines()[0]) else ","
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("table_header_missing")
    rows = []
    for i, row in enumerate(reader, 1):
        clean = {k.strip(): v for k, v in row.items() if k is not None}
        if any(str(v or "").strip() for v in clean.values()):
            rows.append(clean)
    if not rows:
        raise ValueError("table_empty")
    return rows


def _first_field(d: dict, *names, default=None):
    for k in names:
        if k in d:
            v = d[k]
            if isinstance(v, str):
                v = v.strip()
            if v not in (None, ""):
                return v
    return default


def _norm_kind(raw) -> str:
    key = re.sub(r"[\s-]+", "_", str(raw or "").strip().lower())
    return DICT_KIND_ALIASES.get(key, "general")


def _infer_direction(source: str, direction_raw=None, has_my=True, has_zh=True) -> str:
    d = str(direction_raw or "").strip().lower()
    if d in ("zh-my", "my-zh"):
        return d
    if source:
        my = len(re.findall(r"[\u1000-\u109F\uAA60-\uAA7F]", source))
        zh = len(re.findall(r"[\u3400-\u4DBF\u4E00-\u9FFF]", source))
        if my > zh:
            return "my-zh"
        if zh > my:
            return "zh-my"
    if has_my and not has_zh:
        return "my-zh"
    return "zh-my"


def normalize_dictionary_entries(raw_entries: list[dict]) -> list[dict]:
    """Normalize heterogeneous MM-Dict rows into canonical sense/example records."""
    out = []
    sense_counter = {}
    for idx, row in enumerate(raw_entries):
        if not isinstance(row, dict):
            continue
        example = row.get("example") if isinstance(row.get("example"), dict) else {}
        merged = {**{k: v for k, v in example.items()}, **row}
        raw_term = _first_field(merged, "term", "headword", "source_term", "word", "entry", "surface")
        term_my = _first_field(merged, "term_my", "my_term", "burmese_term", "burmese", "my", "term_mm")
        term_zh = _first_field(merged, "term_zh", "zh_term", "chinese_term", "chinese", "zh")
        translation = _first_field(merged, "translation", "gloss", "target_term", "meaning", "definition",
                                   "zh_gloss", "target")
        if raw_term is not None and not term_my and not term_zh:
            if _has_myanmar(raw_term):
                term_my = raw_term
            elif _has_cjk(raw_term):
                term_zh = raw_term
        if translation is not None:
            if _has_myanmar(translation) and not term_my:
                term_my = translation
            elif not _has_myanmar(translation) and not term_zh:
                term_zh = translation
            if not term_my and _has_myanmar(translation):
                term_my = translation
        if not term_my and raw_term and _has_myanmar(raw_term):
            term_my = raw_term
        if not term_zh and raw_term and not _has_myanmar(raw_term):
            term_zh = raw_term
        if not term_my and translation and _has_myanmar(translation):
            term_my = translation
        if not term_zh and translation and not _has_myanmar(translation):
            term_zh = translation
        source = _first_field(merged, "example_source", "source", "src", "sentence", "source_sentence",
                              "source_text", "prompt")
        reference = _first_field(merged, "example_reference", "reference", "ref", "target_sentence",
                                 "reference_text", "target_text")
        if not source and not term_my and not term_zh:
            continue  # unusable row
        explicit_dir = _first_field(merged, "direction", "lang_pair", "pair")
        direction = _infer_direction(source or "", explicit_dir, bool(term_my), bool(term_zh))
        if direction == "my-zh":
            term = term_my or raw_term or term_zh or ""
            target_term = term_zh or (translation if translation and not _has_myanmar(translation) else None)
        else:
            term = term_zh or raw_term or term_my or ""
            target_term = term_my or (translation if translation and _has_myanmar(translation) else None)
        if not target_term and translation:
            target_term = translation
        word_probe = False
        if not source:
            source = term
            word_probe = True
        if not reference and word_probe:
            reference = target_term
        kind_flag = _norm_kind(_first_field(merged, "kind", "category", "type", "entry_type"))
        is_loan = bool(merged.get("is_loanword")) or str(merged.get("origin") or "").strip().lower() in {
            "loan", "loanword", "foreign", "transliteration"}
        if is_loan and kind_flag == "general":
            kind_flag = "loanword"
        no_trigger_flag = kind_flag == "no_trigger" or merged.get("expected_no_trigger") is True \
            or str(merged.get("should_trigger")).strip().lower() in ("false", "no", "0")
        if no_trigger_flag:
            kind_flag = "no_trigger"
        family_raw = _first_field(merged, "family", "family_id", "term_family", "semantic_family")
        family = _normalize_text(family_raw) if family_raw else _normalize_text(term).lower()
        sense_raw = _first_field(merged, "sense_id", "sense", "meaning_id", "entry_id", "id")
        if sense_raw is None:
            key = (_normalize_text(term), _normalize_text(target_term))
            sense_counter[key] = sense_counter.get(key, 0) + 1
            sense_id = f"{_normalize_text(term)}#{sense_counter[key]}"
        else:
            sense_id = _normalize_text(sense_raw)
        split_raw = _first_field(merged, "split", "partition")
        raw_id = _first_field(merged, "example_id", "id", "uid")
        pos = _first_field(merged, "pos", "part_of_speech")
        row_sha = C.sha256_obj(row)
        ex_id = _normalize_text(raw_id) if raw_id else f"ex-{idx:04d}-{row_sha[:8]}"
        out.append({
            "id": ex_id, "raw_index": idx, "raw_sha256": row_sha,
            "family": family or f"family-{idx}", "split_hint": _normalize_text(split_raw).lower() or None,
            "term": _normalize_text(term), "term_my": _normalize_text(term_my) or None,
            "term_zh": _normalize_text(term_zh) or None, "target_term": _normalize_text(target_term),
            "sense_id": sense_id, "pos": pos, "kind_hint": kind_flag,
            "direction": direction, "source": _normalize_text(source),
            "reference": _normalize_text(reference) or None, "word_probe": bool(word_probe),
            "expected_no_trigger": bool(no_trigger_flag),
        })
    return out


def _shingles(text: str, n: int = 5) -> set:
    t = _normalize_text(text).lower()
    if len(t) < n:
        return {t} if t else set()
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def dedupe_and_isolate_examples(examples: list[dict]) -> dict:
    """Deduplicate examples (exact + near-duplicate) and assign family-isolated splits."""
    dropped_exact = []
    dropped_cross_family = []
    dropped_near = []
    seen_exact = {}
    by_key = []
    # First pass: exact dedupe on (family, direction, term, sense, source, reference)
    for ex in sorted(examples, key=lambda x: (x["family"], x["id"])):
        key = (ex["family"], ex["direction"], _normalize_text(ex["term"]).lower(),
               _normalize_text(ex["sense_id"]), _normalize_text(ex["source"]).lower(),
               _normalize_text(ex.get("reference") or "").lower())
        if key in seen_exact:
            dropped_exact.append({"id": ex["id"], "duplicate_of": seen_exact[key]})
            continue
        seen_exact[key] = ex["id"]
        by_key.append(ex)
    # Second pass: near-duplicate / cross-family source overlap
    kept = []
    source_family = {}
    shingle_cache = {}
    for ex in sorted(by_key, key=lambda x: (x["family"], x["id"])):
        src_norm = _normalize_text(ex["source"]).lower()
        fam = ex["family"]
        conflict = False
        # cross-family source reuse -> keep first family only (deterministic)
        if src_norm:
            prev = source_family.get(src_norm)
            if prev is not None and prev != fam:
                dropped_cross_family.append({"id": ex["id"], "family": fam, "kept_family": prev,
                                             "reason": "same_source_sentence_cross_family"})
                conflict = True
        if not conflict:
            sh = shingle_cache.setdefault(ex["id"], _shingles(ex["source"]))
            for prev in kept:
                prev_fam = prev["family"]
                psrc = _normalize_text(prev["source"]).lower()
                if src_norm == psrc and prev_fam == fam and _normalize_text(prev["sense_id"]) == _normalize_text(ex["sense_id"]):
                    dropped_near.append({"id": ex["id"], "duplicate_of": prev["id"], "reason": "same_source_same_sense"})
                    conflict = True
                    break
                if prev_fam != fam and src_norm and len(src_norm) >= 12:
                    psh = shingle_cache.setdefault(prev["id"], _shingles(prev["source"]))
                    if _jaccard(sh, psh) >= 0.95:
                        dropped_cross_family.append({"id": ex["id"], "family": fam, "kept_family": prev_fam,
                                                     "reason": "near_duplicate_cross_family"})
                        conflict = True
                        break
        if conflict:
            continue
        if src_norm:
            source_family.setdefault(src_norm, fam)
        kept.append(ex)
    # Kind inference after dedupe
    term_groups = {}
    for ex in kept:
        term_groups.setdefault(_normalize_text(ex["term"]).lower(), []).append(ex)
    for term_key, group in term_groups.items():
        targets = {_normalize_text(x["target_term"]).lower() for x in group if x["target_term"]}
        senses = {_normalize_text(x["sense_id"]) for x in group}
        src_to_target = {}
        same_source_conflict = False
        for x in group:
            s = _normalize_text(x["source"]).lower()
            t = _normalize_text(x["target_term"]).lower()
            if s and t:
                if s in src_to_target and src_to_target[s] != t:
                    same_source_conflict = True
                src_to_target[s] = t
        for x in group:
            if x["expected_no_trigger"]:
                x["kind"] = "no_trigger"
            elif x["kind_hint"] != "general":
                x["kind"] = x["kind_hint"]
            elif same_source_conflict:
                x["kind"] = "homograph_conflict"
            elif len(senses) > 1 and len(targets) > 1:
                x["kind"] = "polysemy"
            elif x["kind_hint"] == "loanword":
                x["kind"] = "loanword"
            else:
                x["kind"] = "general"
    # Split assignment by term family (whole family in one split)
    families = {}
    for ex in kept:
        families.setdefault(ex["family"], []).append(ex)
    family_kind = {}
    forced_eval = set()
    for fam, exs in families.items():
        kinds = [e["kind"] for e in exs]
        for k in ("polysemy", "loanword", "homograph_conflict", "general", "no_trigger"):
            if k in kinds:
                family_kind[fam] = k
                break
        if any(e["expected_no_trigger"] for e in exs):
            forced_eval.add(fam)
    split_map = {}
    explicit = {}
    for fam, exs in families.items():
        hints = {e.get("split_hint") for e in exs if e.get("split_hint")}
        if len(hints) == 1:
            h = next(iter(hints))
            if h in ("fit", "train", "sft", "training"):
                explicit[fam] = "fit"
            elif h in ("eval", "holdout", "dev", "test", "validation"):
                explicit[fam] = "eval"
    free = sorted(f for f in families if f not in forced_eval)
    # Keep explicit split when it does not violate no_trigger-in-eval and keeps both splits non-empty
    for fam in free:
        if fam in explicit:
            split_map[fam] = explicit[fam]
    for fam in forced_eval:
        split_map[fam] = "eval"
    remaining = [f for f in free if f not in split_map]
    # balance by family kind and size, deterministic
    counts = {"fit": {"families": 0, "examples": 0}, "eval": {"families": 0, "examples": 0}}
    for fam in list(split_map):
        counts[split_map[fam]]["families"] += 1
        counts[split_map[fam]]["examples"] += len(families[fam])
    remaining.sort(key=lambda f: (-len(families[f]), family_kind.get(f, "general"), f))
    for fam in remaining:
        kind = family_kind.get(fam, "general")
        fit_kind = sum(1 for x in split_map if split_map[x] == "fit" and family_kind.get(x) == kind)
        eval_kind = sum(1 for x in split_map if split_map[x] == "eval" and family_kind.get(x) == kind)
        pick = "fit" if (fit_kind < eval_kind or (fit_kind == eval_kind and counts["fit"]["families"] <= counts["eval"]["families"])) else "eval"
        split_map[fam] = pick
        counts[pick]["families"] += 1
        counts[pick]["examples"] += len(families[fam])
    # guarantee both splits non-empty when >= 2 families
    if len(families) >= 2:
        if not any(s == "fit" for s in split_map.values()):
            movable = [f for f in split_map if f not in forced_eval]
            if movable:
                split_map[sorted(movable)[0]] = "fit"
        if not any(s == "eval" for s in split_map.values()):
            movable = [f for f in split_map if f not in forced_eval]
            if movable:
                split_map[sorted(movable)[-1]] = "eval"
    for ex in kept:
        ex["split"] = split_map.get(ex["family"], "eval")
    # Isolation checks
    family_splits = {}
    for ex in kept:
        family_splits.setdefault(ex["family"], set()).add(ex["split"])
    family_overlap = sorted(f for f, s in family_splits.items() if len(s) > 1)
    split_sources = {"fit": set(), "eval": set()}
    for ex in kept:
        n = _normalize_text(ex["source"]).lower()
        split_sources[ex["split"]].add(n)
    source_overlap = sorted(split_sources["fit"] & split_sources["eval"])
    cross_split_near = 0
    fit_ex = [e for e in kept if e["split"] == "fit" and len(_normalize_text(e["source"])) >= 12]
    eval_ex = [e for e in kept if e["split"] == "eval" and len(_normalize_text(e["source"])) >= 12]
    for a in fit_ex:
        sa = _shingles(a["source"])
        for b in eval_ex:
            if _jaccard(sa, _shingles(b["source"])) >= 0.95:
                cross_split_near += 1
    no_trigger_eval = all(e["split"] == "eval" for e in kept if e["expected_no_trigger"])
    kind_buckets = {}
    for ex in kept:
        kind_buckets.setdefault(ex["kind"], []).append(ex["id"])
    return {
        "examples": kept,
        "duplicates_removed": dropped_exact,
        "cross_family_dropped": dropped_cross_family,
        "near_duplicates_removed": dropped_near,
        "splits": {
            "rule": "term-family isolation: whole family in one split; families with no_trigger examples forced to eval; remaining families balanced by kind and size",
            "families": {f: sorted(v)[0] for f, v in sorted(family_splits.items())},
            "fit_examples": sum(1 for e in kept if e["split"] == "fit"),
            "eval_examples": sum(1 for e in kept if e["split"] == "eval"),
            "no_trigger_examples": sum(1 for e in kept if e["expected_no_trigger"]),
        },
        "isolation": {
            "families_disjoint": not family_overlap,
            "family_overlap": family_overlap,
            "source_overlap_across_splits": source_overlap,
            "near_duplicate_cross_split_pairs": cross_split_near,
            "no_trigger_in_eval": bool(no_trigger_eval),
        },
        "categories": {
            "polysemy": sorted(kind_buckets.get("polysemy", [])),
            "loanword": sorted(kind_buckets.get("loanword", [])),
            "homograph_conflict": sorted(kind_buckets.get("homograph_conflict", [])),
            "no_trigger": sorted(kind_buckets.get("no_trigger", [])),
            "general": sorted(kind_buckets.get("general", [])),
        },
    }


def build_dictionary_dataset(raw_entries: list[dict]) -> dict:
    normalized = normalize_dictionary_entries(raw_entries)
    if not normalized:
        return {"ok": False, "problems": ["no_usable_entries"], "examples": []}
    deduped = dedupe_and_isolate_examples(normalized)
    missing = [k for k in DICT_REQUIRED_CATEGORIES if not deduped["categories"].get(k)]
    iso = deduped["isolation"]
    problems = []
    if missing:
        problems.append("missing_categories:" + ",".join(missing))
    if not iso["families_disjoint"]:
        problems.append("family_split_overlap")
    if iso["source_overlap_across_splits"]:
        problems.append("source_overlap_across_splits")
    if not iso["no_trigger_in_eval"]:
        problems.append("no_trigger_not_isolated_to_eval")
    if deduped["splits"]["fit_examples"] < 1:
        problems.append("no_fit_examples")
    if deduped["splits"]["eval_examples"] < 1:
        problems.append("no_eval_examples")
    if deduped["splits"]["no_trigger_examples"] < 1:
        problems.append("no_no_trigger_examples")
    deduped.update({"ok": not problems, "problems": problems, "missing_categories": missing,
                    "raw_entries": len(raw_entries), "normalized_examples": len(normalized)})
    return deduped


# =========================================================================== R49C04
def task_R49C04(ctx):
    """Prepare family-isolated dictionary examples from an explicitly admitted MM-Dict source."""
    errors, err = _safe_done_json(ctx, "R48C11", "errors.json")
    if errors is None:
        doc = {"schema": DICTIONARY_SCHEMA, "task": "R49C04", "status": "BLOCKED",
               "verification": "UNVERIFIED_MISSING_R48C11_EVIDENCE", "reason": err,
               "passes": False, "time_utc": C.now_utc()}
        ctx.write_json("dictionary.json", doc)
        return {"status": "BLOCKED", "note": err}
    admission = _resolve_admission_manifest(errors, ctx)
    if not admission.get("ok"):
        detail = "UNVERIFIED_NO_ADMITTED_DICTIONARY"
        if admission.get("problems"):
            detail += ":" + ",".join(str(p) for p in admission["problems"])
        doc = {
            "schema": DICTIONARY_SCHEMA, "task": "R49C04", "status": "BLOCKED",
            "verification": detail, "reason": "admitted MM-Dict source/license/SHA not verified",
            "admission": {k: admission.get(k) for k in (
                "source", "problems", "attempts", "dict_admitted", "candidate_files",
                "source_identity", "manifest_path", "manifest_sha256", "source_path",
                "source_sha256", "expected_sha256", "license", "license_evidence")},
            "r48c11_evidence": errors.get("dictionary_evidence"),
            "passes": False, "time_utc": C.now_utc(),
        }
        ctx.write_json("dictionary.json", doc)
        return {"status": "BLOCKED", "note": "dictionary source not admitted: " + detail,
                "metrics": {"admitted": False, "problems": admission.get("problems", [])}}

    source_path = Path(admission["source_path"])
    try:
        raw_entries = _read_dictionary_raw(source_path)
    except Exception as exc:
        doc = {
            "schema": DICTIONARY_SCHEMA, "task": "R49C04", "status": "BLOCKED",
            "verification": "UNVERIFIED_DICTIONARY_PARSE",
            "reason": f"dictionary parse failed: {type(exc).__name__}: {exc}",
            "admission": admission, "passes": False, "time_utc": C.now_utc(),
        }
        ctx.write_json("dictionary.json", doc)
        return {"status": "BLOCKED", "note": "dictionary parse failed: " + str(exc)[:200]}
    dataset = build_dictionary_dataset(raw_entries)
    if not dataset.get("ok"):
        detail = "UNVERIFIED_INCOMPLETE_DICTIONARY:" + ",".join(dataset.get("problems", []))
        doc = {
            "schema": DICTIONARY_SCHEMA, "task": "R49C04", "status": "UNVERIFIED",
            "verification": detail, "reason": "admitted source could not produce complete family-isolated examples",
            "admission": admission, "dataset": {
                "raw_entries": dataset.get("raw_entries"),
                "normalized_examples": dataset.get("normalized_examples"),
                "missing_categories": dataset.get("missing_categories"),
                "splits": dataset.get("splits"), "isolation": dataset.get("isolation"),
                "categories": dataset.get("categories"), "problems": dataset.get("problems"),
            },
            "examples": dataset.get("examples", []), "passes": False, "time_utc": C.now_utc(),
        }
        ctx.write_json("dictionary.json", doc)
        return {"status": "BLOCKED", "note": detail, "metrics": {"admitted": True, "problems": dataset.get("problems", [])}}

    examples = dataset["examples"]
    senses = {}
    for ex in examples:
        key = (ex["sense_id"], ex["direction"], ex["family"])
        rec = senses.setdefault(key, {
            "sense_id": ex["sense_id"], "term": ex["term"], "target_term": ex["target_term"],
            "pos": ex["pos"], "kind": ex["kind"], "family": ex["family"], "direction": ex["direction"],
            "split": ex["split"], "example_ids": [],
        })
        rec["example_ids"].append(ex["id"])
        if rec["target_term"] != ex["target_term"] and ex["target_term"]:
            rec.setdefault("alt_targets", []).append(ex["target_term"])
    doc = {
        "schema": DICTIONARY_SCHEMA, "task": "R49C04", "status": "DONE",
        "verification": "VERIFIED_ADMITTED_MM_DICT_SHA256_AND_LICENSE",
        "reason": "admitted MM-Dict source, license and SHA-256 verified; examples deduped and family-isolated",
        "admission": admission,
        "source": {
            "source_path": admission["source_path"], "source_sha256": admission["source_sha256"],
            "expected_sha256": admission["expected_sha256"], "license": admission["license"],
            "license_evidence": admission["license_evidence"], "provenance": admission["provenance"],
            "source_identity": admission["source_identity"], "manifest_path": admission.get("manifest_path"),
            "manifest_sha256": admission.get("manifest_sha256"),
        },
        "entries": {
            "raw_entries": dataset["raw_entries"], "normalized_examples": dataset["normalized_examples"],
            "kept_examples": len(examples),
            "duplicates_removed": len(dataset["duplicates_removed"]),
            "near_duplicates_removed": len(dataset["near_duplicates_removed"]),
            "cross_family_dropped": len(dataset["cross_family_dropped"]),
            "dedupe_detail": {"exact": dataset["duplicates_removed"][:50],
                              "near": dataset["near_duplicates_removed"][:50],
                              "cross_family": dataset["cross_family_dropped"][:50]},
        },
        "categories": dataset["categories"],
        "required_categories": list(DICT_REQUIRED_CATEGORIES),
        "splits": dataset["splits"],
        "isolation": dataset["isolation"],
        "senses": sorted(senses.values(), key=lambda x: (x["sense_id"], x["direction"], x["family"])),
        "examples": examples,
        "passes": True,
        "time_utc": C.now_utc(),
    }
    ctx.write_json("dictionary.json", doc)
    return {"status": "DONE",
            "note": f"dictionary ready: {len(examples)} examples, {len(senses)} senses, families isolated; categories={ {k: len(v) for k, v in dataset['categories'].items()} }",
            "metrics": {"examples": len(examples), "senses": len(senses),
                        "fit_examples": dataset["splits"]["fit_examples"],
                        "eval_examples": dataset["splits"]["eval_examples"],
                        "duplicates_removed": len(dataset["duplicates_removed"]),
                        "categories": {k: len(v) for k, v in dataset["categories"].items()}}}


# =========================================================================== R47 site evidence
def _validate_g16_entry(entry):
    """Require complete G16 controls, >=3/4 same-direction categories and effect above controls."""
    if not isinstance(entry, dict):
        return False, ["g16_entry_invalid"], None
    problems = []
    if entry.get("readout_only") is not False:
        problems.append("g16_entry_readout_only_or_unflagged")
    lay = entry.get("layer")
    pos = entry.get("pos_type") or entry.get("position")
    if not isinstance(lay, int) or isinstance(lay, bool) or pos not in ("prediction", "prediction_position"):
        problems.append("g16_entry_site_invalid")
    n = entry.get("n")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        problems.append("g16_entry_n_missing")
    nec, suf = entry.get("mean_nec"), entry.get("mean_suf")
    nec_r, suf_r = entry.get("mean_nec_rand"), entry.get("mean_suf_rand")
    if not (_finite_num(nec) and _finite_num(suf) and float(nec) > 0 and float(suf) > 0):
        problems.append("g16_effect_missing")
    if not (_finite_num(nec_r) and _finite_num(suf_r)):
        problems.append("g16_controls_incomplete")
    elif _finite_num(nec) and _finite_num(suf):
        if not (float(nec) > float(nec_r) and float(suf) > float(suf_r)):
            problems.append("g16_effect_not_above_controls")
    by_cat = entry.get("by_cat")
    if not isinstance(by_cat, dict) or len(by_cat) < 4:
        problems.append("g16_by_cat_incomplete")
    else:
        for cat, vals in by_cat.items():
            if not isinstance(vals, dict) or not _finite_num(vals.get("nec")) or not _finite_num(vals.get("suf")):
                problems.append(f"g16_by_cat_incomplete:{cat}")
                break
            if not isinstance(vals.get("n"), int) or isinstance(vals.get("n"), bool) or vals.get("n") <= 0:
                problems.append(f"g16_by_cat_incomplete:{cat}:n")
                break
    sdc = entry.get("same_direction_cats")
    if not isinstance(sdc, int) or isinstance(sdc, bool):
        problems.append("g16_same_direction_cats_missing")
    elif sdc < 3:
        problems.append("g16_same_direction_cats_lt_3")
    elif isinstance(by_cat, dict) and by_cat and sdc * 4 < 3 * len(by_cat):
        problems.append("g16_same_direction_cats_lt_3_of_4")
    if problems:
        return False, problems, None
    return True, [], {
        "layer": lay, "pos_type": "prediction", "mean_nec": float(nec), "mean_suf": float(suf),
        "mean_nec_rand": float(nec_r), "mean_suf_rand": float(suf_r), "n": n,
        "readout_only": False, "same_direction_cats": sdc, "by_cat": by_cat,
    }


def parse_r47_site_evidence(doc) -> dict:
    """Validate R47 gate-passing local-intervention site evidence (G16 SITE_FOUND)."""
    out = {"ok": False, "problems": [], "site": None}
    if isinstance(doc, (str, Path)):
        p = Path(doc)
        if not p.is_file():
            out["problems"].append("site_evidence_missing")
            return out
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            out["problems"].append(f"site_evidence_unreadable:{exc}")
            return out
        out["evidence_path"] = str(p)
        out["evidence_sha256"] = C.sha256_file(p)
    else:
        raw = doc
        if not isinstance(raw, dict):
            out["problems"].append("site_evidence_invalid")
            return out
        out["evidence_sha256"] = C.sha256_obj(raw)
    out["decision"] = raw.get("decision")
    if str(raw.get("decision") or "").upper() != "SITE_FOUND":
        out["problems"].append("g16_not_site_found")
    g16 = raw.get("G16")
    if not isinstance(g16, list):
        g16 = raw.get("g16") if isinstance(raw.get("g16"), list) else []
    unload = raw.get("unload")
    if not isinstance(unload, dict) or unload.get("versions_unchanged") is not True:
        out["problems"].append("unload_versions_unchanged_not_true")
    candidates = []
    for entry in g16:
        if not isinstance(entry, dict) or entry.get("passes") is not True:
            continue
        if entry.get("readout_only") is True:
            continue  # readout-only sites never qualify for local intervention
        ok, probs, cand = _validate_g16_entry(entry)
        if ok:
            candidates.append(cand)
        else:
            prefix = f"g16:{entry.get('layer')}"
            out["problems"].extend(f"{prefix}:{p}" for p in probs)
    if not candidates:
        if not any(p.startswith("g16:") for p in out["problems"]):
            out["problems"].append("no_non_readout_passing_site")
    else:
        candidates.sort(key=lambda x: (-(x["mean_nec"] + x["mean_suf"]), x["layer"]))
        out["site"] = candidates[0]
    out["unload"] = unload if isinstance(unload, dict) else {}
    out["ok"] = not out["problems"]
    return out


def _verify_archive_sites_json(archive, *, base_dir=None):
    problems = []
    out = {"stage": archive.get("stage") if isinstance(archive, dict) else None,
           "path": archive.get("path") if isinstance(archive, dict) else None,
           "sha256": archive.get("sha256") if isinstance(archive, dict) else None,
           "zip_readback_ok": archive.get("zip_readback_ok") if isinstance(archive, dict) else None,
           "actual_sha256": None, "sites_member": None, "sites_sha256": None,
           "sums_verified": False, "sites_doc": None}
    if not isinstance(archive, dict) or archive.get("stage") != "a81_84":
        problems.append("archive_stage_not_a81_84")
        return out, problems
    raw_path = archive.get("path")
    if not isinstance(raw_path, (str, Path)) or not str(raw_path):
        problems.append("archive_path_missing")
        return out, problems
    p = Path(raw_path)
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    out["path"] = str(p)
    if not p.is_file():
        problems.append("archive_missing")
        return out, problems
    actual = C.sha256_file(p)
    out["actual_sha256"] = actual
    declared = archive.get("sha256")
    if not isinstance(declared, str) or not re.fullmatch(r"[0-9a-f]{64}", declared):
        problems.append("archive_sha256_missing")
    elif actual != declared:
        problems.append("archive_sha256_mismatch")
    if archive.get("zip_readback_ok") is not True:
        problems.append("archive_zip_readback_not_ok")
    if problems:
        return out, problems
    try:
        with zipfile.ZipFile(p) as zf:
            if zf.testzip() is not None:
                problems.append("archive_zip_crc_error")
                return out, problems
            names = zf.namelist()
            if len(names) != len(set(names)):
                problems.append("archive_duplicate_member")
                return out, problems
            sites_members = [n for n in names if n == "sites.json" or n.endswith("/sites.json")]
            if len(sites_members) != 1:
                problems.append(f"archive_sites_member_count:{len(sites_members)}")
                return out, problems
            member = sites_members[0]
            sums_members = [n for n in names if n == "SHA256SUMS" or n.endswith("/SHA256SUMS")]
            if len(sums_members) != 1:
                problems.append(f"archive_sha256sums_count:{len(sums_members)}")
                return out, problems
            sites_bytes = zf.read(member)
            sites_sha = C.sha256_bytes(sites_bytes)
            out["sites_member"] = member
            out["sites_sha256"] = sites_sha
            base_member = member.rsplit("/", 1)[-1]
            sums_text = zf.read(sums_members[0]).decode("utf-8")
            matched = False
            for line in sums_text.splitlines():
                if not line.strip():
                    continue
                parts = line.split(None, 1)
                if len(parts) != 2:
                    continue
                digest, listed_name = parts[0].strip(), parts[1].strip()
                listed_norm = listed_name.lstrip("./")
                if listed_norm in (member, base_member) or listed_norm.endswith("/" + base_member):
                    if digest.lower() != sites_sha:
                        problems.append("archive_sites_sha256sums_mismatch")
                        return out, problems
                    matched = True
                    break
            if not matched:
                problems.append("archive_sites_not_in_sha256sums")
                return out, problems
            out["sums_verified"] = True
            try:
                out["sites_doc"] = json.loads(sites_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                problems.append("archive_sites_json_invalid")
                return out, problems
    except (OSError, zipfile.BadZipFile, KeyError, ValueError) as exc:
        problems.append(f"archive_read_error:{type(exc).__name__}:{exc}")
    return out, problems


def validate_archived_sites_handoff(handoff, *, base_dir=None) -> dict:
    """Bind R47 site evidence to the validated R48C01 handoff and its archived a81_84 sites.json."""
    problems = []
    out = {"ok": False, "problems": problems, "source": "R48C01.handoff.json+a81_84_archive",
           "handoff": {}, "archive": None, "parse": None, "site": None,
           "evidence_sha256": None, "evidence_path": None}
    if not isinstance(handoff, dict):
        problems.append("handoff_invalid")
        return out
    if handoff.get("status") != "DONE":
        problems.append("handoff_not_done")
    r47_sha = handoff.get("r47_result_sha")
    if not isinstance(r47_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", r47_sha):
        problems.append("handoff_r47_result_sha_missing")
        r47_sha = None
    out["handoff"] = {"r47_result_sha": r47_sha, "r47_result_ref": handoff.get("r47_result_ref"),
                      "schema": handoff.get("schema"), "status": handoff.get("status")}
    archives = handoff.get("archives")
    if not isinstance(archives, list) or not archives:
        problems.append("handoff_archives_missing")
        return out
    a81 = [a for a in archives if isinstance(a, dict) and a.get("stage") == "a81_84"]
    if len(a81) != 1:
        problems.append(f"handoff_a81_84_archive_count:{len(a81)}")
        return out
    archive = a81[0]
    archive_info, aprobs = _verify_archive_sites_json(archive, base_dir=base_dir)
    problems.extend(aprobs)
    out["archive"] = {k: archive_info.get(k) for k in (
        "stage", "path", "sha256", "actual_sha256", "zip_readback_ok",
        "sites_member", "sites_sha256", "sums_verified")}
    if archive_info.get("sites_doc") is not None:
        parsed = parse_r47_site_evidence(archive_info["sites_doc"])
        out["parse"] = parsed
        out["site"] = parsed.get("site")
        out["unload"] = parsed.get("unload")
        out["evidence_sha256"] = archive_info.get("sites_sha256")
        out["evidence_path"] = f"{archive_info.get('path')}::{archive_info.get('sites_member')}"
        problems.extend(parsed.get("problems", []))
    out["ok"] = not problems
    return out


def resolve_r47_site(ctx) -> dict:
    """Resolve qualified R47 site ONLY from validated R48C01 handoff + archived sites.json."""
    if ctx is None:
        return {"ok": False, "problems": ["missing_r48c01_handoff"], "source": "none"}
    handoff, err = _safe_done_json(ctx, "R48C01", "handoff.json")
    if handoff is None:
        return {"ok": False, "problems": ["r48c01_handoff_missing_or_unreadable"], "reason": err,
                "source": "missing_r48c01_handoff"}
    res = validate_archived_sites_handoff(handoff, base_dir=_ctx_root(ctx))
    res["handoff_sha256"] = C.sha256_obj(handoff)
    artifact = _safe_done_artifact(ctx, "R48C01", "handoff.json")
    if artifact is not None and Path(artifact).is_file():
        res["handoff_sha256"] = C.sha256_file(Path(artifact))
    return res


# =========================================================================== retrieval + scoring helpers
def build_sense_index(dictionary: dict) -> dict:
    """direction -> normalized term -> {term, senses:[{sense_id,target_term,kind,family}]}."""
    index = {}
    for ex in dictionary.get("examples", []):
        d = ex.get("direction")
        term = _normalize_text(ex.get("term"))
        target = _normalize_text(ex.get("target_term"))
        if not d or not term:
            continue
        bucket = index.setdefault(d, {}).setdefault(term.lower(), {"term": term, "senses": []})
        sid = ex.get("sense_id")
        if sid not in [s.get("sense_id") for s in bucket["senses"]]:
            bucket["senses"].append({"sense_id": sid, "target_term": target, "kind": ex.get("kind"),
                                     "family": ex.get("family"), "term": term})
    return index


def retrieval_lookup(source_text: str, index: dict, direction: str, max_hits: int = 8):
    """Longest-first span match with overlap masking (R47 A79 retrieval protocol)."""
    norm = _normalize_text(source_text).lower()
    entries = index.get(direction, {}) if isinstance(index, dict) else {}
    hits = []
    occupied = []
    terms = sorted(entries.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    for term_norm, bucket in terms:
        if not term_norm:
            continue
        start = 0
        while True:
            pos = norm.find(term_norm, start)
            if pos < 0:
                break
            end = pos + len(term_norm)
            overlaps = any(not (end <= a or pos >= b) for a, b in occupied)
            if not overlaps:
                targets = []
                for s in bucket["senses"]:
                    if s.get("target_term") and s["target_term"] not in targets:
                        targets.append(s["target_term"])
                hits.append({
                    "term": bucket["term"], "span": [pos, end],
                    "sense_ids": [s.get("sense_id") for s in bucket["senses"]],
                    "target_terms": targets, "ambiguous_senses": len(bucket["senses"]) > 1,
                })
                occupied.append((pos, end))
                if len(hits) >= max_hits:
                    return hits
            start = end
    return hits


def build_retrieval_hint_lines(matches: list[dict]) -> list[str]:
    lines = []
    for m in matches:
        targets = " / ".join(t for t in m.get("target_terms", []) if t)
        if targets:
            lines.append(f"{m['term']} 翻译成 {targets}")
    if not lines:
        return []
    return ["参考下面的翻译："] + lines


def build_terms_prompt(direction: str, source: str, hint_lines=()) -> str:
    base = M.build_prompt_text(direction, source)
    if hint_lines:
        return "\n".join(hint_lines) + "\n" + base
    return base


def check_sense_output(item: dict, translation: str) -> dict:
    """Check one output against a sense example's expected target term and critical facts."""
    text = _normalize_text(translation)
    target = _normalize_text(item.get("target_term"))
    term = _normalize_text(item.get("term"))
    target_hit = bool(target) and target in text
    crit = None
    issues = []
    ref = item.get("reference")
    if ref and not item.get("expected_no_trigger") and item.get("direction") in ("zh-my", "my-zh"):
        ce = C.critical_error(ref, translation or "", item["direction"], truncated=bool(item.get("_truncated")))
        crit = bool(ce["critical"])
        issues = ce.get("issues", [])
    ok = None if item.get("expected_no_trigger") else bool(target_hit and not crit)
    return {"expected_target": item.get("target_term"), "term": term, "target_hit": target_hit,
            "critical": crit, "critical_issues": issues, "ok": ok,
            "normalized_output": text[:500]}


def build_terms_eval_items(dictionary: dict):
    examples = dictionary.get("examples") or []
    eval_items = [ex for ex in examples if ex.get("split") == "eval"]
    fit_items = [ex for ex in examples if ex.get("split") == "fit" and not ex.get("expected_no_trigger")]
    no_trigger = [ex for ex in eval_items if ex.get("expected_no_trigger")]
    problems = []
    if not eval_items:
        problems.append("no_eval_examples")
    eval_ids = [ex.get("id") for ex in eval_items]
    if len(set(eval_ids)) != len(eval_ids):
        problems.append("duplicate_eval_example_ids")
    if not fit_items:
        problems.append("no_fit_examples_for_sft")
    if not no_trigger:
        problems.append("no_no_trigger_examples")
    if any(ex.get("expected_no_trigger") and ex.get("split") != "eval" for ex in examples):
        problems.append("no_trigger_family_not_isolated_to_eval")
    return {"eval_items": sorted(eval_items, key=lambda x: x["id"]),
            "fit_items": sorted(fit_items, key=lambda x: x["id"]),
            "no_trigger_items": sorted(no_trigger, key=lambda x: x["id"]),
            "problems": problems}


def _output_map(outputs):
    out = {}
    for rec in outputs or []:
        if isinstance(rec, dict) and rec.get("id") is not None:
            out[str(rec["id"])] = rec
    return out


def validate_terms_outputs(eval_items, outputs_by_arm) -> dict:
    """Exact eval-ID equality and complete unique records for all four arms."""
    expected_ids = [str(it["id"]) for it in eval_items]
    expected_set = set(expected_ids)
    arms = {}
    id_sets_equal = True
    all_complete = True
    for arm in TERMS_ARMS:
        recs = outputs_by_arm.get(arm)
        ids = []
        invalid_records = 0
        trans = []
        if isinstance(recs, list):
            for r in recs:
                if not isinstance(r, dict) or r.get("id") is None:
                    invalid_records += 1
                    continue
                rid = str(r["id"])
                ids.append(rid)
                trans.append([rid, r.get("translation")])
        counts = {}
        for rid in ids:
            counts[rid] = counts.get(rid, 0) + 1
        duplicates = sorted(rid for rid, count in counts.items() if count > 1)
        id_set = set(ids)
        missing = [rid for rid in expected_ids if rid not in id_set]
        extra = sorted(rid for rid in id_set if rid not in expected_set)
        set_equal = bool(isinstance(recs, list) and invalid_records == 0
                         and len(ids) == len(expected_ids) and id_set == expected_set and not duplicates)
        complete = bool(set_equal and not missing and not extra and not duplicates)
        if not set_equal:
            id_sets_equal = False
        if not complete:
            all_complete = False
        arms[arm] = {
            "expected_items": len(expected_ids), "records": len(ids) if isinstance(recs, list) else None,
            "unique_ids": len(id_set), "invalid_records": invalid_records,
            "missing_ids": missing, "missing_count": len(missing),
            "extra_ids": extra, "extra_count": len(extra),
            "duplicate_ids": duplicates, "duplicate_count": len(duplicates),
            "id_set_equal": set_equal, "complete": complete,
            "records_sha256": C.sha256_obj(trans),
        }
    same_examples = bool(all_complete and id_sets_equal)
    return {
        "same_examples": same_examples, "all_arms_complete": bool(all_complete),
        "baseline_complete": bool(arms["no_intervention"]["complete"]),
        "expected_items": len(expected_ids), "expected_ids_sha256": C.sha256_obj(expected_ids),
        "arms": arms,
    }


def summarize_terms_arms(eval_items, outputs_by_arm, hint_map=None, retrieval_lookup_map=None):
    """Per-sense, false-trigger and retention evidence for the four dictionary arms."""
    hint_map = hint_map or {}
    lookup_map = retrieval_lookup_map or {}
    validation = validate_terms_outputs(eval_items, outputs_by_arm)
    base_map = _output_map(outputs_by_arm.get("no_intervention"))
    arm_maps = {arm: _output_map(outputs_by_arm.get(arm)) for arm in TERMS_ARMS}
    no_trigger_ids = [it["id"] for it in eval_items if it.get("expected_no_trigger")]
    sense_items = [it for it in eval_items if not it.get("expected_no_trigger")]
    per_sense = []
    senses = {}
    for it in sense_items:
        key = (it.get("sense_id"), it.get("direction"))
        entry = senses.setdefault(key, {"sense_id": it.get("sense_id"), "term": it.get("term"),
                                        "target_term": it.get("target_term"), "kind": it.get("kind"),
                                        "family": it.get("family"), "direction": it.get("direction"),
                                        "split": it.get("split"), "items": []})
        entry["items"].append(it["id"])
    for (sense_id, direction), entry in sorted(senses.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        results = {}
        item_refs = [it for it in sense_items if it.get("sense_id") == sense_id and it.get("direction") == direction]
        for arm in TERMS_ARMS:
            per_item = []
            for it in item_refs:
                rec = arm_maps.get(arm, {}).get(it["id"])
                if rec is None:
                    per_item.append({"item_id": it["id"], "missing": True, "ok": None, "target_hit": False,
                                     "critical": None, "output": None})
                    continue
                chk = check_sense_output({**it, "_truncated": bool(rec.get("capped") or rec.get("truncated"))},
                                         rec.get("translation", ""))
                chk.update({"item_id": it["id"], "output": rec.get("translation", "")})
                per_item.append(chk)
            results[arm] = {
                "pass": bool(per_item) and all(x.get("ok") is True for x in per_item),
                "passed_items": sum(1 for x in per_item if x.get("ok") is True),
                "total_items": len(per_item),
                "items": per_item,
            }
        per_sense.append({**entry, "results": results})

    arm_summary = {}
    for arm in TERMS_ARMS:
        varm = validation["arms"][arm]
        out_map = arm_maps.get(arm, {})
        missing_ids = varm["missing_ids"]
        sense_pass = 0
        sense_total = 0
        new_critical_ids = []
        fixed_critical_ids = []
        baseline_missing_ids = []
        for it in sense_items:
            rec = out_map.get(it["id"])
            if rec is None:
                sense_total += 1
                continue
            chk = check_sense_output({**it, "_truncated": bool(rec.get("capped") or rec.get("truncated"))},
                                     rec.get("translation", ""))
            sense_total += 1
            if chk["ok"]:
                sense_pass += 1
            if arm != "no_intervention":
                base_rec = base_map.get(it["id"])
                if base_rec is None:
                    baseline_missing_ids.append(it["id"])
                    continue
                base_chk = check_sense_output({**it, "_truncated": bool(base_rec.get("capped") or base_rec.get("truncated"))},
                                              base_rec.get("translation", ""))
                base_crit = base_chk["critical"]
                if chk["critical"] and base_crit is False:
                    new_critical_ids.append(it["id"])
                if base_crit is True and chk["critical"] is False:
                    fixed_critical_ids.append(it["id"])
        ft_items = []
        for it in eval_items:
            if it["id"] not in no_trigger_ids:
                continue
            rec = out_map.get(it["id"])
            base_rec = base_map.get(it["id"])
            if rec is None:
                ft_items.append({"item_id": it["id"], "missing": True})
                continue
            if base_rec is None:
                ft_items.append({"item_id": it["id"], "baseline_missing": True})
                continue
            out_text = _normalize_text(rec.get("translation", ""))
            base_text = _normalize_text(base_rec.get("translation", ""))
            changed = bool(out_text != base_text)
            target = _normalize_text(it.get("target_term"))
            term = _normalize_text(it.get("term"))
            injected = bool((target and target in out_text and target not in base_text)
                            or (term and term in out_text and term not in base_text and out_text != base_text))
            ft_items.append({"item_id": it["id"], "changed": changed, "injected": injected,
                             "output": rec.get("translation", ""), "base_output": base_text})
        ft_count = sum(1 for x in ft_items if x.get("changed") or x.get("injected"))
        lookup_on_no_trigger = [it["id"] for it in eval_items
                                if it["id"] in no_trigger_ids and hint_map.get(it["id"])]
        arm_summary[arm] = {
            "items": len(eval_items),
            "records": varm["records"],
            "unique_ids": varm["unique_ids"],
            "missing_items": varm["missing_count"],
            "missing_ids": missing_ids,
            "extra_items": varm["extra_count"],
            "extra_ids": varm["extra_ids"],
            "duplicate_items": varm["duplicate_count"],
            "duplicate_ids": varm["duplicate_ids"],
            "id_set_equal": varm["id_set_equal"],
            "complete": varm["complete"],
            "complete_items": varm["complete"],
            "baseline_missing_ids": baseline_missing_ids,
            "sense_pass": sense_pass,
            "sense_total": sense_total,
            "retention_total": len(no_trigger_ids),
            "retention_unchanged": sum(1 for x in ft_items if not x.get("changed") and not x.get("missing")
                                       and not x.get("baseline_missing")),
            "false_trigger_count": ft_count,
            "false_trigger_items": ft_items,
            "new_critical_ids": new_critical_ids,
            "new_critical_count": len(new_critical_ids),
            "fixed_critical_ids": fixed_critical_ids,
            "degraded_or_missing": bool(not varm["complete"] or baseline_missing_ids),
        }
        if arm == "retrieval":
            arm_summary[arm]["retrieval"] = {
                "hits_total": sum(len(v or []) for v in hint_map.values()),
                "items_with_hits": sum(1 for v in hint_map.values() if v),
                "lookup_on_no_trigger_ids": lookup_on_no_trigger,
                "lookup_hits_on_no_trigger": len(lookup_on_no_trigger),
                "lookup": lookup_map,
            }
    base_pass = arm_summary["no_intervention"]["sense_pass"]
    for arm in TERMS_ARMS:
        if arm == "no_intervention":
            arm_summary[arm]["sense_gain_vs_base"] = 0
        else:
            arm_summary[arm]["sense_gain_vs_base"] = arm_summary[arm]["sense_pass"] - base_pass
        eligible = bool(
            arm in ("retrieval", "sft", "local_intervention")
            and arm_summary[arm]["complete_items"]
            and validation["same_examples"]
            and validation["baseline_complete"]
            and not arm_summary[arm]["baseline_missing_ids"]
            and arm_summary[arm]["sense_gain_vs_base"] > 0
            and arm_summary[arm]["new_critical_count"] == 0
            and arm_summary[arm]["false_trigger_count"] == 0)
        arm_summary[arm]["eligible_knowledge_arm"] = eligible
    return {"per_sense": per_sense, "arms": arm_summary, "output_validation": validation,
            "same_examples": validation["same_examples"],
            "all_arms_complete": validation["all_arms_complete"],
            "baseline_complete": validation["baseline_complete"]}


# =========================================================================== real dictionary engine
class RealDictionaryEngine:
    """Lazy GPU engine for R49G08: base/retrieval/SFT/local-intervention arms with unload checks."""

    def __init__(self, ctx=None, max_new_tokens=None):
        self.ctx = ctx
        self.max_new_tokens = int(max_new_tokens or os.environ.get("R48R49_TERMS_MAX_NEW", "96"))
        self._torch = None
        self._base_tok = None
        self._tok = None
        self._model = None
        self._sft_model = None
        self._hook = None
        self._hook_versions = None
        self._delta = None
        self.last_arm_meta = {}
        self._base_versions = None

    def available(self):
        missing = []
        for mod in ("torch", "transformers"):
            if importlib.util.find_spec(mod) is None:
                missing.append(mod)
        if not (M.BASE18 / "model.safetensors").is_file():
            missing.append("base18_model")
        if not (M.BASE18 / "tokenizer.json").is_file():
            missing.append("base18_tokenizer")
        return {"ok": not missing, "missing": missing}

    def _lazy(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self._torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable_for_dictionary_engine")
        self._base_tok = AutoTokenizer.from_pretrained(str(M.BASE18), local_files_only=True)
        self._tok = self._base_tok
        self._model = AutoModelForCausalLM.from_pretrained(
            str(M.BASE18), local_files_only=True, dtype=torch.float16, device_map={"": 0}).eval()
        self._base_versions = {n: int(p._version) for n, p in self._model.named_parameters()}

    def _prompt_ids(self, tok, direction, source, hint_lines=()):
        content = build_terms_prompt(direction, source, hint_lines)
        messages = [{"role": "user", "content": content}]
        rendered = self._base_tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        ids = tok.encode(rendered, add_special_tokens=False)
        if tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != rendered:
            raise RuntimeError("prompt_roundtrip_mismatch")
        return ids

    def _device(self):
        return "cuda"

    def _generate_ids(self, model, tok, items, hint_map=None, max_new=None):
        torch = self._torch
        hint_map = hint_map or {}
        eos = model.generation_config.eos_token_id
        eos_ids = sorted(set(eos if isinstance(eos, (list, tuple)) else [eos]))
        pad = model.generation_config.pad_token_id
        if pad is None:
            pad = tok.pad_token_id or eos_ids[0]
        out = []
        t0 = time.time()
        with torch.inference_mode():
            for it in items:
                hints = hint_map.get(it["id"]) or []
                ids = self._prompt_ids(tok, it["direction"], it["source"], hints)
                cap = int(max_new or it.get("max_new_tokens") or self.max_new_tokens)
                x = torch.tensor([ids], dtype=torch.long, device=self._device())
                am = torch.ones_like(x)
                gen = model.generate(x, attention_mask=am, max_new_tokens=cap, do_sample=False,
                                     num_beams=1, repetition_penalty=1.0, pad_token_id=pad, eos_token_id=eos_ids)
                toks = [int(v) for v in gen[0, len(ids):].tolist()]
                kept, ended = [], False
                for v in toks:
                    if v in eos_ids:
                        ended = True
                        break
                    if v == pad:
                        continue
                    kept.append(v)
                out.append({"id": it["id"], "translation": tok.decode(kept, skip_special_tokens=True),
                            "generated": len(kept), "capped": (not ended) and len(kept) >= cap,
                            "ended": ended, "tokens": kept[:64], "seconds": round(time.time() - t0, 3)})
        return out

    def base_state_digest(self, probe_items):
        self._lazy()
        if self._hook is not None or self._sft_model is not None:
            raise RuntimeError("intervention_still_loaded_before_state_digest")
        outputs = self._generate_ids(self._model, self._tok, probe_items, max_new=16)
        versions = {n: int(p._version) for n, p in self._model.named_parameters()}
        embed_ptr = int(self._model.get_input_embeddings().weight.data_ptr())
        embed_out_ptr = int(self._model.get_output_embeddings().weight.data_ptr())
        digest_obj = {"outputs": [(r["id"], r["translation"]) for r in outputs],
                      "versions": versions, "embed_ptr": embed_ptr, "out_ptr": embed_out_ptr,
                      "base_model_sha": C.sha256_file(M.BASE18 / "model.safetensors")}
        return {"digest": C.sha256_obj(digest_obj), "versions_unchanged": versions == self._base_versions,
                "tied_embeddings": embed_ptr == embed_out_ptr, "outputs": outputs}

    def _compute_steering_delta(self, site, fit_items, index):
        torch = self._torch
        layer = int(site["layer"])
        dec = __import__("trainlib").decoder_layers(self._model)
        caps = {}
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            caps["h"] = h
        handle = dec[layer - 1].register_forward_hook(hook)
        diffs = []
        try:
            with torch.inference_mode():
                for it in fit_items:
                    matches = retrieval_lookup(it.get("source", ""), index, it.get("direction"))
                    hints = build_retrieval_hint_lines(matches)
                    if not hints:
                        continue
                    plain = self._prompt_ids(self._tok, it["direction"], it["source"], ())
                    hinted = self._prompt_ids(self._tok, it["direction"], it["source"], hints)
                    vecs = []
                    for ids in (plain, hinted):
                        caps.clear()
                        x = torch.tensor([ids], dtype=torch.long, device=self._device())
                        self._model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
                        vecs.append(caps["h"][0, -1].detach().float())
                    diffs.append(vecs[1] - vecs[0])
        finally:
            handle.remove()
        if not diffs:
            return None, {"pairs": 0, "delta_norm": 0.0}
        delta = torch.stack(diffs, dim=0).mean(dim=0)
        return delta, {"pairs": len(diffs), "delta_norm": float(delta.norm())}

    def generate(self, arm, items, hint_map=None, adapter_dir=None, site=None, plan=None):
        self._lazy()
        plan = plan or {}
        self.last_arm_meta = {}
        if arm == "sft":
            if not adapter_dir:
                raise RuntimeError("sft_arm_missing_adapter_dir")
            import trainlib as T
            self._sft_model = T.eval_trained_model(adapter_dir=adapter_dir)[1]
            return self._generate_ids(self._sft_model, self._base_tok, items, hint_map=hint_map)
        if arm == "local_intervention":
            if not site or not isinstance(site.get("layer"), int) or site.get("readout_only"):
                raise RuntimeError("local_intervention_requires_non_readout_site")
            index = build_sense_index(plan.get("dictionary") or {})
            delta, meta = self._compute_steering_delta(site, plan.get("fit_items") or [], index)
            if delta is None:
                raise RuntimeError("local_intervention_no_steering_pairs")
            self._delta = delta
            dec = __import__("trainlib").decoder_layers(self._model)
            layer = int(site["layer"])
            self._hook_versions = {n: int(p._version) for n, p in self._model.named_parameters()}
            def hook(mod, args, out):
                is_tuple = isinstance(out, tuple)
                h = out[0] if is_tuple else out
                h2 = h.clone()
                h2[:, -1, :] = h2[:, -1, :] + self._delta.to(h.dtype)
                return (h2,) + tuple(out[1:]) if is_tuple else h2
            self._hook = dec[layer - 1].register_forward_hook(hook)
            self.last_arm_meta = {"site": {"layer": layer, "pos_type": site.get("pos_type")},
                                  "steering": meta}
            return self._generate_ids(self._model, self._tok, items, hint_map=hint_map)
        return self._generate_ids(self._model, self._tok, items, hint_map=hint_map)

    def sft(self, fit_items, out_dir, plan=None):
        self._lazy()
        torch = self._torch
        import trainlib as T
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for it in fit_items:
            direction = it.get("direction") or "zh-my"
            source = it.get("source") or it.get("term") or ""
            response = it.get("reference") or it.get("target_term") or ""
            if not source or not response:
                continue
            content = build_terms_prompt(direction, source)
            rendered = self._base_tok.apply_chat_template(
                [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
            p_ids = self._base_tok.encode(rendered, add_special_tokens=False)
            r_ids = self._base_tok.encode(response, add_special_tokens=False) + [self._base_tok.eos_token_id]
            rows.append({"id": it["id"], "direction": direction, "prompt_ids": p_ids, "response_ids": r_ids})
        if not rows:
            raise RuntimeError("sft_no_training_rows")
        steps = int(os.environ.get("R48R49_DICT_SFT_STEPS", "24"))
        units = int(os.environ.get("R48R49_DICT_SFT_UNITS", "64"))
        spec = {"name": "uniform", "layers": "all", "total_units": units}
        model, tok, trainable, meta = T.build_lora_model(spec, retry_level=0)
        ids = [r["id"] for r in rows]
        per_step = min(8, len(ids))
        schedule = [[ids[(s * per_step + i) % len(ids)] for i in range(per_step)] for s in range(steps)]
        res = T.train_loop(model, tok, trainable, rows, schedule, out_dir, seed=47, steps=steps,
                           lr=1e-4, warmup_share=0.05, clip=1.0, microbatch=min(8, len(rows)),
                           max_sup_tokens=1024, direction_weights={"zh-my": 0.5, "my-zh": 0.5},
                           save_adapter=True, log_fn=lambda *a: None)
        del model
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        return {"adapter_dir": res["adapter_dir"], "steps": steps, "seconds": res["seconds"],
                "trainable_lora_params": meta.get("trainable_lora_params"), "spec": spec,
                "fit_rows": len(rows)}

    def unload(self, arm):
        self._lazy()
        detail = {"arm": arm, "hooks_removed": True, "adapter_unloaded": True,
                  "model_modified": False, "param_versions_unchanged": True}
        if arm == "local_intervention":
            if self._hook is not None:
                self._hook.remove()
                self._hook = None
            versions = {n: int(p._version) for n, p in self._model.named_parameters()}
            detail["param_versions_unchanged"] = versions == (self._hook_versions or versions)
            detail["model_modified"] = not detail["param_versions_unchanged"]
            self._delta = None
        elif arm == "sft":
            if self._sft_model is not None:
                del self._sft_model
                self._sft_model = None
                try:
                    self._torch.cuda.empty_cache()
                except Exception:
                    pass
        return detail


# =========================================================================== R49G08
def task_R49G08(ctx):
    """Run no-intervention / retrieval / SFT / local-intervention dictionary arms on the same examples."""
    dictionary, err = _safe_done_json(ctx, "R49C04", "dictionary.json")
    if dictionary is None:
        out = {"schema": TERMS_SCHEMA, "task": "R49G08", "status": "BLOCKED",
               "reason": err, "verification": "UNVERIFIED_MISSING_DICTIONARY_ARTIFACT",
               "passes": False, "time_utc": C.now_utc()}
        ctx.write_json("terms.json", out)
        return {"status": "BLOCKED", "note": err}
    if dictionary.get("status") != "DONE":
        out = {"schema": TERMS_SCHEMA, "task": "R49G08", "status": "BLOCKED",
               "reason": "R49C04 dictionary not DONE: " + str(dictionary.get("status")),
               "verification": "UNVERIFIED_DICTIONARY_NOT_READY", "passes": False,
               "time_utc": C.now_utc()}
        ctx.write_json("terms.json", out)
        return {"status": "BLOCKED", "note": "dictionary not ready"}
    admission_ok = (dictionary.get("admission") or {}).get("ok") is True
    if not admission_ok:
        out = {"schema": TERMS_SCHEMA, "task": "R49G08", "status": "BLOCKED",
               "reason": "dictionary admission evidence not verified in R49C04 artifact",
               "verification": "UNVERIFIED_DICTIONARY_ADMISSION", "passes": False,
               "time_utc": C.now_utc()}
        ctx.write_json("terms.json", out)
        return {"status": "BLOCKED", "note": "dictionary admission unverified"}

    plan_items = build_terms_eval_items(dictionary)
    if plan_items["problems"]:
        out = {"schema": TERMS_SCHEMA, "task": "R49G08", "status": "BLOCKED",
               "reason": "evaluation plan incomplete: " + ",".join(plan_items["problems"]),
               "verification": "UNVERIFIED_TERMS_EVAL_PLAN", "passes": False,
               "time_utc": C.now_utc()}
        ctx.write_json("terms.json", out)
        return {"status": "BLOCKED", "note": out["reason"]}

    site = resolve_r47_site(ctx)
    if not site.get("ok"):
        site_problems = list(site.get("problems") or [])
        handoff_invalid = (site.get("source") == "missing_r48c01_handoff"
                           or "r48c01_handoff_missing_or_unreadable" in site_problems
                           or any(str(p).startswith("handoff_") for p in site_problems))
        verification = ("UNVERIFIED_NO_VALIDATED_R48C01_HANDOFF" if handoff_invalid
                        else "UNVERIFIED_NO_QUALIFIED_R47_SITE_EVIDENCE")
        out = {"schema": TERMS_SCHEMA, "task": "R49G08", "status": "BLOCKED",
               "reason": "no qualified R47 local-intervention site from validated R48C01 handoff archive",
               "verification": verification, "site_evidence": site,
               "passes": False, "time_utc": C.now_utc()}
        ctx.write_json("terms.json", out)
        return {"status": "BLOCKED", "note": out["reason"]}

    engine = getattr(ctx, "dictionary_engine", None) or getattr(ctx, "deployment_engine", None)
    if engine is None:
        engine = RealDictionaryEngine(ctx)
    avail_fn = getattr(engine, "available", None)
    if callable(avail_fn):
        avail = avail_fn()
        if isinstance(avail, dict):
            ok = bool(avail.get("ok", avail.get("available", False)))
        else:
            ok = bool(avail)
        if not ok:
            out = {"schema": TERMS_SCHEMA, "task": "R49G08", "status": "BLOCKED",
                   "reason": "dictionary engine unavailable", "verification": "UNVERIFIED_NO_MODEL_RUNTIME",
                   "engine_availability": avail if isinstance(avail, dict) else None,
                   "passes": False, "time_utc": C.now_utc()}
            ctx.write_json("terms.json", out)
            return {"status": "BLOCKED", "note": "dictionary engine unavailable"}
    for method in ("generate", "unload", "base_state_digest", "sft"):
        if not callable(getattr(engine, method, None)):
            out = {"schema": TERMS_SCHEMA, "task": "R49G08", "status": "BLOCKED",
                   "reason": f"dictionary engine missing required method {method}",
                   "verification": "UNVERIFIED_ENGINE_CONTRACT", "passes": False,
                   "time_utc": C.now_utc()}
            ctx.write_json("terms.json", out)
            return {"status": "BLOCKED", "note": out["reason"]}

    eval_items = plan_items["eval_items"]
    fit_items = plan_items["fit_items"]
    index = build_sense_index(dictionary)
    # retrieval planning (same fixed examples as all other arms)
    hint_map = {}
    lookup_map = {}
    for it in eval_items:
        matches = retrieval_lookup(it.get("source", ""), index, it.get("direction"))
        lookup_map[it["id"]] = {
            "hits": matches,
            "matched_terms": [m["term"] for m in matches],
            "no_trigger_item": bool(it.get("expected_no_trigger")),
        }
        hints = build_retrieval_hint_lines(matches)
        if hints:
            hint_map[it["id"]] = hints

    probe_items = [it for it in eval_items[:8]]
    if not probe_items:
        probe_items = eval_items[:1]
    try:
        baseline_state = engine.base_state_digest(probe_items)
        baseline_digest = baseline_state.get("digest") if isinstance(baseline_state, dict) else baseline_state
    except Exception as exc:
        out = {"schema": TERMS_SCHEMA, "task": "R49G08", "status": "BLOCKED",
               "reason": f"engine baseline state digest failed: {type(exc).__name__}: {exc}",
               "verification": "UNVERIFIED_ENGINE_BASELINE", "passes": False, "time_utc": C.now_utc()}
        ctx.write_json("terms.json", out)
        return {"status": "BLOCKED", "note": out["reason"]}

    outputs_by_arm = {}
    arm_meta = {}
    unload_evidence = {}
    evidence_dir = _work_path(ctx, "terms_work")
    evidence_dir.mkdir(parents=True, exist_ok=True)
    try:
        for arm in TERMS_ARMS:
            meta = {}
            if arm == "no_intervention":
                recs = engine.generate(arm, eval_items, hint_map={})
            elif arm == "retrieval":
                recs = engine.generate(arm, eval_items, hint_map=hint_map)
                meta["retrieval"] = {"hint_items": len(hint_map), "hint_lines": sum(len(v) for v in hint_map.values())}
            elif arm == "sft":
                sft_out = engine.sft(fit_items, evidence_dir / "sft", plan={"dictionary": dictionary})
                meta["sft"] = sft_out
                adapter_dir = (sft_out or {}).get("adapter_dir")
                if not adapter_dir:
                    raise RuntimeError("sft_missing_adapter_dir")
                recs = engine.generate(arm, eval_items, adapter_dir=adapter_dir)
            else:
                recs = engine.generate(arm, eval_items, site=site["site"],
                                       plan={"dictionary": dictionary, "fit_items": fit_items})
            last_meta = getattr(engine, "last_arm_meta", None)
            if isinstance(last_meta, dict) and last_meta:
                meta["engine"] = last_meta
            if not isinstance(recs, list):
                raise RuntimeError(f"engine.generate returned non-list for {arm}")
            outputs_by_arm[arm] = recs
            unload = engine.unload(arm)
            post = engine.base_state_digest(probe_items)
            post_digest = post.get("digest") if isinstance(post, dict) else post
            restored = bool(baseline_digest == post_digest)
            detail_ok = True
            if isinstance(unload, dict):
                for k in ("hooks_removed", "adapter_unloaded", "param_versions_unchanged"):
                    if k in unload and unload[k] is False:
                        detail_ok = False
            else:
                detail_ok = False
            unload_evidence[arm] = {
                "before_digest": baseline_digest, "after_digest": post_digest,
                "restored": bool(restored and detail_ok), "detail_ok": detail_ok,
                "detail": unload, "post_state": post if isinstance(post, dict) else None,
            }
            arm_meta[arm] = meta
            if not unload_evidence[arm]["restored"]:
                # stop immediately: an arm that does not unload cannot be trusted
                break
    except Exception as exc:
        out = {"schema": TERMS_SCHEMA, "task": "R49G08", "status": "FAILED",
               "reason": f"dictionary arm execution failed: {type(exc).__name__}: {exc}",
               "arms_completed": sorted(outputs_by_arm), "passes": False, "time_utc": C.now_utc()}
        ctx.write_json("terms.json", out)
        return {"status": "FAILED", "note": out["reason"]}

    unload_failed = [arm for arm, ev in unload_evidence.items() if not ev.get("restored")]
    if unload_failed or len(outputs_by_arm) != len(TERMS_ARMS):
        out = {"schema": TERMS_SCHEMA, "task": "R49G08", "status": "FAILED",
               "reason": "unload restoration failed for arms: " + ",".join(unload_failed),
               "verification": "UNVERIFIED_UNLOAD_RESTORATION", "unload_restoration": unload_evidence,
               "arms_completed": sorted(outputs_by_arm), "passes": False, "time_utc": C.now_utc()}
        ctx.write_json("terms.json", out)
        return {"status": "FAILED", "note": out["reason"]}

    summary = summarize_terms_arms(eval_items, outputs_by_arm, hint_map=hint_map, retrieval_lookup_map=lookup_map)
    out_records = []
    for arm in TERMS_ARMS:
        for rec in outputs_by_arm.get(arm, []):
            out_records.append({**rec, "arm": arm})
    outputs_path = _work_path(ctx, "terms_outputs.jsonl")
    outputs_sha = _write_jsonl(outputs_path, out_records)
    _register_file(ctx, outputs_path, "terms_outputs.jsonl")

    complete_ok = bool(summary["same_examples"] and summary["all_arms_complete"]
                       and summary["baseline_complete"])
    incomplete_arms = {
        arm: {k: summary["arms"][arm].get(k) for k in (
            "records", "unique_ids", "missing_ids", "extra_ids", "duplicate_ids",
            "complete_items", "id_set_equal")}
        for arm in TERMS_ARMS if not summary["arms"][arm].get("complete_items")
    }
    knowledge_arms = ([a for a in TERMS_ARMS if summary["arms"][a].get("eligible_knowledge_arm")]
                      if complete_ok else [])
    passes = bool(complete_ok and knowledge_arms)
    status = "DONE" if complete_ok else "BLOCKED"
    verification = ("VERIFIED_COMPARED_ARMS_PER_SENSE_FALSE_TRIGGER_UNLOAD" if complete_ok
                    else "UNVERIFIED_TERMS_INCOMPLETE_ARM_RECORDS")
    out = {
        "schema": TERMS_SCHEMA, "task": "R49G08", "status": status,
        "verification": verification,
        "reason": ("all four arms cover the exact eval ID set with complete records"
                   if complete_ok else "arm outputs do not cover the exact eval ID set for all four arms"),
        "passes": passes,
        "dictionary": {
            "source_path": (dictionary.get("source") or {}).get("source_path"),
            "source_sha256": (dictionary.get("source") or {}).get("source_sha256"),
            "license": (dictionary.get("source") or {}).get("license"),
            "admission_verified": True,
            "entry_examples": len(dictionary.get("examples") or []),
        },
        "protocol": {
            "examples": len(eval_items), "fit_examples": len(fit_items),
            "sense_items": sum(1 for x in eval_items if not x.get("expected_no_trigger")),
            "no_trigger_items": sum(1 for x in eval_items if x.get("expected_no_trigger")),
            "arms": list(TERMS_ARMS),
            "same_examples_all_arms": summary["same_examples"],
            "expected_ids_sha256": summary["output_validation"]["expected_ids_sha256"],
            "decoding": {"greedy": True, "max_new_tokens": os.environ.get("R48R49_TERMS_MAX_NEW", "96")},
            "retrieval_protocol": "longest-first span match with overlap masking on dictionary source-side terms; hints prepend 参考下面的翻译 lines",
        },
        "local_intervention_site": {
            "site": site.get("site"), "evidence_sha256": site.get("evidence_sha256"),
            "evidence_path": site.get("evidence_path"), "source": site.get("source"),
            "decision": (site.get("parse") or {}).get("decision") or site.get("decision"),
            "unload": site.get("unload"), "handoff": site.get("handoff"),
            "handoff_sha256": site.get("handoff_sha256"), "archive": site.get("archive"),
        },
        "output_validation": summary["output_validation"],
        "same_examples": summary["same_examples"],
        "all_arms_complete": summary["all_arms_complete"],
        "baseline_complete": summary["baseline_complete"],
        "incomplete_arms": incomplete_arms,
        "arms": summary["arms"],
        "per_sense": summary["per_sense"],
        "false_trigger_evidence": {
            arm: {"total_no_trigger": summary["arms"][arm]["retention_total"],
                  "unchanged": summary["arms"][arm]["retention_unchanged"],
                  "false_trigger_count": summary["arms"][arm]["false_trigger_count"],
                  "false_trigger_items": summary["arms"][arm]["false_trigger_items"],
                  **({"retrieval_lookup_hits_on_no_trigger":
                      summary["arms"][arm]["retrieval"]["lookup_hits_on_no_trigger"]}
                     if arm == "retrieval" else {})}
            for arm in TERMS_ARMS
        },
        "unload_restoration": unload_evidence,
        "arm_meta": arm_meta,
        "eligible_knowledge_arms": knowledge_arms,
        "criteria": "pass requires exact eval-ID equality and complete records for all 4 arms (including no_intervention baseline), unload restoration true for every arm, and at least one knowledge arm with sense_gain_vs_base>0, zero new critical errors and zero output false triggers",
        "outputs_path": str(outputs_path), "outputs_sha256": outputs_sha,
        "limitations": ["rule-based critical-fact screening; non-expert", "short screening; not final promotion"],
        "time_utc": C.now_utc(),
    }
    ctx.write_json("terms.json", out)
    if status != "DONE":
        return {"status": "BLOCKED",
                "note": f"incomplete arm records: {sorted(incomplete_arms)}; baseline_complete={summary['baseline_complete']}",
                "metrics": {"passes": False, "same_examples": summary["same_examples"],
                            "baseline_complete": summary["baseline_complete"],
                            "incomplete_arms": sorted(incomplete_arms)}}
    return {"status": "DONE",
            "note": f"4 dictionary arms completed; per-sense={len(summary['per_sense'])}; eligible={knowledge_arms}; unload_restored=True",
            "metrics": {"passes": passes, "eligible_knowledge_arms": knowledge_arms,
                        "per_sense": len(summary["per_sense"]),
                        "same_examples": summary["same_examples"],
                        "false_triggers": {a: summary["arms"][a]["false_trigger_count"] for a in TERMS_ARMS}}}


# =========================================================================== Q4 float identity binding
def _spec_val(spec, *keys):
    for k in keys:
        v = spec.get(k)
        if v not in (None, ""):
            return v
    return None


def _resolve_role_paths(spec, role, lock, ctx):
    spec = dict(spec or {})
    ident = dict((lock or {}).get("identities") or {})
    model_name = _spec_val(spec, "model", "model_name", "name")
    base_dir = _spec_val(spec, "base_dir", "base_model_dir")
    adapter_dir = _spec_val(spec, "adapter_dir", "adapter_path")
    tokenizer_dir = _spec_val(spec, "tokenizer_dir", "tok_dir")
    rows_path = _spec_val(spec, "rows_path", "rows_file")
    if model_name == "Q07_reference":
        base_dir = base_dir or str(M.BASE18)
        adapter_dir = adapter_dir or str(M.Q07_DIR / "pilot/out/adapter")
        tokenizer_dir = tokenizer_dir or str(M.BASE18)
    if base_dir is None:
        base_dir = str(M.BASE18)
    base_is_default = Path(base_dir).resolve() == M.BASE18.resolve()
    if tokenizer_dir is None:
        tokenizer_dir = base_dir
    tok_is_default = Path(tokenizer_dir).resolve() == M.BASE18.resolve()
    q07_adapter_dir = (M.Q07_DIR / "pilot/out/adapter").resolve()
    adapter_is_q07 = bool(adapter_dir) and Path(adapter_dir).resolve() == q07_adapter_dir
    if adapter_is_q07 and ident:
        spec.setdefault("adapter_sha256", ident.get("q07_adapter"))
        spec.setdefault("adapter_config_sha256", ident.get("q07_config"))
    if base_is_default and ident:
        spec.setdefault("base_model_sha256", ident.get("base_model"))
        spec.setdefault("config_sha256", ident.get("base_config"))
        spec.setdefault("generation_config_sha256", ident.get("base_generation_config"))
    if tok_is_default and ident:
        spec.setdefault("tokenizer_sha256", ident.get("base_tokenizer"))
        spec.setdefault("tokenizer_config_sha256", ident.get("base_tokenizer_config"))
        spec.setdefault("chat_template_sha256", ident.get("base_chat_template"))
    vocab = str(_spec_val(spec, "vocab", "vocab_kind") or ("expanded" if rows_path else "original_120818"))
    explicit_paths = bool(_spec_val(spec, "base_dir", "adapter_dir", "tokenizer_dir", "rows_path"))
    return {
        "role": role, "model": model_name, "vocab": vocab, "status": spec.get("status"),
        "base_dir": str(base_dir), "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "tokenizer_dir": str(tokenizer_dir), "rows_path": str(rows_path) if rows_path else None,
        "expected": {
            "base_model_sha256": _spec_val(spec, "base_model_sha256"),
            "config_sha256": _spec_val(spec, "config_sha256"),
            "generation_config_sha256": _spec_val(spec, "generation_config_sha256"),
            "adapter_sha256": _spec_val(spec, "adapter_sha256"),
            "adapter_config_sha256": _spec_val(spec, "adapter_config_sha256"),
            "tokenizer_sha256": _spec_val(spec, "tokenizer_sha256"),
            "tokenizer_config_sha256": _spec_val(spec, "tokenizer_config_sha256"),
            "chat_template_sha256": _spec_val(spec, "chat_template_sha256"),
            "rows_sha256": _spec_val(spec, "rows_sha256"),
        },
        "explicit_paths": explicit_paths,
        "model_name_from_spec": model_name,
    }


def _bind_hash(role, logical, path, expected, problems, files, required=True):
    p = Path(path) if path else None
    rec = {"logical": logical, "path": str(p) if p else None, "expected_sha256": expected,
           "actual_sha256": None, "ok": False, "required": required}
    files[logical] = rec
    if p is not None and p.is_file():
        rec["actual_sha256"] = C.sha256_file(p)
    if not expected:
        rec["reason"] = "hash_not_bound"
        problems.append(f"hash_unbound:{role}:{logical}")
        return rec
    if p is None or not p.is_file():
        rec["reason"] = "missing"
        problems.append(f"missing:{role}:{logical}")
        return rec
    if rec["actual_sha256"].lower() != str(expected).lower():
        rec["reason"] = "sha256_mismatch"
        problems.append(f"sha256_mismatch:{role}:{logical}")
        return rec
    rec["ok"] = True
    return rec


def resolve_float_bindings(fp_gate, lock=None, *, ctx=None) -> dict:
    """Require identity-locked candidate and control; bind model/tokenizer/config/rows/adapter hashes."""
    problems = []
    out = {"ok": False, "problems": problems, "candidate": None, "control": None,
           "lock_identities_present": bool((lock or {}).get("identities"))}
    if not isinstance(fp_gate, dict):
        problems.append("fp_gate_invalid")
        return out
    out["qualified_float_candidate"] = fp_gate.get("qualified_float_candidate")
    if fp_gate.get("qualified_float_candidate") is not True:
        problems.append("candidate_not_qualified")
    cand_raw = fp_gate.get("locked_candidate") or fp_gate.get("candidate")
    ctrl_raw = (fp_gate.get("locked_control") or fp_gate.get("control")
                or fp_gate.get("reference_control") or fp_gate.get("reference"))
    if isinstance(ctrl_raw, str):
        ctrl_raw = {"model": ctrl_raw}
    if not isinstance(cand_raw, dict) or not _spec_val(cand_raw, "model", "model_name", "name"):
        problems.append("candidate_missing")
        cand_raw = None
    if ctrl_raw is None and lock:
        ctrl_raw = {"model": "Q07_reference", "vocab": "original_120818", "status": "LOCKED",
                    "base_dir": str(M.BASE18), "adapter_dir": str(M.Q07_DIR / "pilot/out/adapter"),
                    "tokenizer_dir": str(M.BASE18)}
    if not isinstance(ctrl_raw, dict) or not _spec_val(ctrl_raw, "model", "model_name", "name"):
        problems.append("control_missing")
        ctrl_raw = None
    roles = {}
    for role, raw in (("candidate", cand_raw), ("control", ctrl_raw)):
        if raw is None:
            continue
        spec = _resolve_role_paths(raw, role, lock, ctx)
        st = str(spec.get("status") or "LOCKED").upper()
        if st not in ("LOCKED", "ADMITTED", "FROZEN"):
            problems.append(f"role_not_locked:{role}:{st}")
        files = {}
        spec_problems = []
        base_dir = Path(spec["base_dir"])
        _bind_hash(role, "base_model", base_dir / "model.safetensors",
                   spec["expected"]["base_model_sha256"], spec_problems, files)
        _bind_hash(role, "config", base_dir / "config.json",
                   spec["expected"]["config_sha256"], spec_problems, files)
        gen_cfg = base_dir / "generation_config.json"
        if spec["expected"]["generation_config_sha256"] or gen_cfg.is_file():
            _bind_hash(role, "generation_config", gen_cfg,
                       spec["expected"]["generation_config_sha256"], spec_problems, files,
                       required=bool(spec["expected"]["generation_config_sha256"]))
        if spec["adapter_dir"]:
            ad = Path(spec["adapter_dir"])
            _bind_hash(role, "adapter", ad / "adapter_model.safetensors",
                       spec["expected"]["adapter_sha256"], spec_problems, files)
            _bind_hash(role, "adapter_config", ad / "adapter_config.json",
                       spec["expected"]["adapter_config_sha256"], spec_problems, files)
        elif spec["expected"]["adapter_sha256"]:
            spec_problems.append(f"adapter_path_missing:{role}")
            files["adapter"] = {"logical": "adapter", "path": None, "expected_sha256": spec["expected"]["adapter_sha256"],
                                "actual_sha256": None, "ok": False, "reason": "missing_path"}
        tok_dir = Path(spec["tokenizer_dir"])
        _bind_hash(role, "tokenizer", tok_dir / "tokenizer.json",
                   spec["expected"]["tokenizer_sha256"], spec_problems, files)
        _bind_hash(role, "tokenizer_config", tok_dir / "tokenizer_config.json",
                   spec["expected"]["tokenizer_config_sha256"], spec_problems, files)
        ct = tok_dir / "chat_template.jinja"
        if spec["expected"]["chat_template_sha256"] or ct.is_file():
            _bind_hash(role, "chat_template", ct,
                       spec["expected"]["chat_template_sha256"], spec_problems, files,
                       required=bool(spec["expected"]["chat_template_sha256"]))
        if spec["rows_path"]:
            _bind_hash(role, "rows", Path(spec["rows_path"]),
                       spec["expected"]["rows_sha256"], spec_problems, files)
        elif spec["expected"]["rows_sha256"]:
            spec_problems.append(f"rows_path_missing:{role}")
        elif spec["vocab"] not in ("original_120818", "original", "base"):
            spec_problems.append(f"rows_missing:{role}")
        roles[role] = {**spec, "files": files, "problems": spec_problems}
        problems.extend(spec_problems)
    if cand_raw is not None and ctrl_raw is not None:
        cand_name = roles["candidate"]["model"]
        ctrl_name = roles["control"]["model"]
        if cand_name == ctrl_name:
            problems.append("control_not_distinct")
    out["candidate"] = roles.get("candidate")
    out["control"] = roles.get("control")
    out["ok"] = not problems
    return out


# =========================================================================== Q4 tools / GGUF / regression
def verify_gguf_file(path) -> dict:
    p = Path(path) if path else None
    out = {"path": str(p) if p else None, "exists": bool(p and p.is_file())}
    if not out["exists"]:
        out.update({"ok": False, "reason": "missing"})
        return out
    size = p.stat().st_size
    out["size"] = size
    with open(p, "rb") as f:
        head = f.read(24)
    out["magic"] = head[:4].decode("latin-1")
    out["gguf_magic"] = head[:4] == b"GGUF"
    out["version"] = struct.unpack("<I", head[4:8])[0] if len(head) >= 8 else None
    out["sha256"] = C.sha256_file(p)
    out["ok"] = bool(out["gguf_magic"] and size > 8)
    if not out["ok"]:
        out["reason"] = "not_gguf"
    return out


def build_convert_cmd(python_bin, convert_script, model_dir, out_gguf, out_type="f16"):
    return [str(python_bin), str(convert_script), "--outfile", str(out_gguf),
            "--outtype", str(out_type), str(model_dir)]


def build_quantize_cmd(quantize_bin, in_gguf, out_gguf, quant_type="Q4_K_M"):
    return [str(quantize_bin), str(in_gguf), str(out_gguf), str(quant_type)]


def discover_quant_tools(*, env=None, extra_dirs=None, python_bin=None) -> dict:
    env = os.environ if env is None else env
    roots = []
    env_root = env.get("R48R49_LLAMA_CPP")
    if env_root:
        roots.extend(p for p in env_root.split(os.pathsep) if p)
    elif extra_dirs is not None:
        roots.extend(str(x) for x in extra_dirs)
    else:
        roots += [
            str(Path.home() / ".cache/mt-pruning/r20-r1/llama.cpp"),
            str(Path.home() / ".cache/domain-harness/v01110/m154-minicpm5-runtime"),
            str(Path.home() / "llama.cpp"),
            "/opt/llama.cpp",
            "/usr/local/llama.cpp",
        ]
    found = {"convert_script": None, "quantize_bin": None, "server_bin": None, "cli_bin": None,
             "discovery": {}}
    subdirs = ("", "build/bin", "build-sm70/bin", "build-cpu/bin", "bin")

    def search(names, key):
        if found[key]:
            return
        for r in roots:
            rp = Path(r)
            if not rp.exists():
                continue
            dirs = [rp] if rp.is_file() else [rp / s for s in subdirs] + [rp]
            for d in dirs:
                for n in names:
                    p = d / n
                    if p.is_file():
                        found[key] = str(p)
                        found["discovery"][key] = {"path": str(p), "root": str(r)}
                        return
        for n in names:
            w = shutil.which(n)
            if w:
                found[key] = w
                found["discovery"][key] = {"path": w, "root": "PATH"}
                return

    search(("convert_hf_to_gguf.py",), "convert_script")
    search(("llama-quantize", "llama-quantize.exe"), "quantize_bin")
    search(("llama-server", "llama-server.exe"), "server_bin")
    search(("llama-cli", "llama-cli.exe", "llama-completion", "llama-completion.exe"), "cli_bin")
    llama_cpp = importlib.util.find_spec("llama_cpp") is not None
    reload_backend = ("llama_cpp" if llama_cpp else
                      ("llama-server" if found["server_bin"] else
                       ("llama-cli" if found["cli_bin"] else None)))
    missing = [k for k in ("convert_script", "quantize_bin") if not found[k]]
    if reload_backend is None:
        missing.append("reload_backend")
    return {
        "schema": "hy-mt3-quant-tools-v1", "ready": not missing, "missing": missing,
        "reload_backend": reload_backend, "llama_cpp_available": llama_cpp,
        "python_bin": python_bin or sys.executable, "searched_roots": roots,
        "convert_script": found["convert_script"], "quantize_bin": found["quantize_bin"],
        "server_bin": found["server_bin"], "cli_bin": found["cli_bin"],
        "discovery": found["discovery"],
    }


def _records_map(records):
    if isinstance(records, dict):
        return {str(k): v for k, v in records.items() if isinstance(v, dict)}
    return {str(r.get("id")): r for r in (records or []) if isinstance(r, dict) and r.get("id") is not None}


def _scores_map(scores):
    out = {}
    if isinstance(scores, dict):
        for k, v in scores.items():
            if isinstance(v, dict):
                out[str(k)] = {"comet": v.get("comet"), "chrfpp": v.get("chrfpp")}
            elif _finite_num(v):
                out[str(k)] = {"comet": float(v), "chrfpp": None}
    elif isinstance(scores, list):
        for r in scores:
            if isinstance(r, dict) and r.get("id") is not None:
                out[str(r["id"])] = {"comet": r.get("comet"), "chrfpp": r.get("chrfpp")}
    return out


def _critical_map(records, rows_by_id):
    out = {}
    for rid, row in rows_by_id.items():
        rec = records.get(rid)
        if rec is None:
            out[rid] = None
            continue
        ce = C.critical_error(row["reference"], rec.get("translation", "") or "", row["direction"],
                              truncated=bool(rec.get("capped") or rec.get("truncated")))
        out[rid] = {"critical": bool(ce["critical"]), "issues": ce.get("issues", []),
                    "ambiguous": bool(ce.get("ambiguous")), "truncated": bool(ce.get("truncated"))}
    return out


def _dev_arm_summary(records, scores, rows_by_id, row_ids):
    crit = _critical_map(records, rows_by_id)
    per_dir = {}
    dirs = sorted({rows_by_id[rid]["direction"] for rid in row_ids})
    for d in dirs:
        ids = [rid for rid in row_ids if rows_by_id[rid]["direction"] == d]
        expected = len(ids)
        rec_present = sum(1 for rid in ids if rid in records)
        score_present = sum(1 for rid in ids if rid in scores and _finite_num(scores[rid].get("comet")))
        chrf_present = sum(1 for rid in ids if rid in scores and _finite_num(scores[rid].get("chrfpp")))
        chrf_missing_ids = [rid for rid in ids if rid not in scores or not _finite_num(scores[rid].get("chrfpp"))]
        comet_sum = sum(float(scores[rid]["comet"]) for rid in ids
                        if rid in scores and _finite_num(scores[rid].get("comet")))
        chrf_sum = sum(float(scores[rid]["chrfpp"]) for rid in ids
                       if rid in scores and _finite_num(scores[rid].get("chrfpp")))
        truncated = sum(1 for rid in ids if rid in records
                        and (records[rid].get("capped") or records[rid].get("truncated")))
        crit_ids = [rid for rid in ids if crit.get(rid) and crit[rid]["critical"]]
        amb = sum(1 for rid in ids if crit.get(rid) and crit[rid]["ambiguous"])
        per_dir[d] = {
            "expected": expected, "records_present": rec_present, "missing": expected - rec_present,
            "scores_present": score_present, "chrfpp_scores_present": chrf_present,
            "chrfpp_missing": expected - chrf_present, "chrfpp_missing_ids": chrf_missing_ids[:50],
            "truncated": truncated, "critical_count": len(crit_ids), "critical_ids": crit_ids[:50],
            "ambiguous": amb,
            "comet_fixed_denominator_mean": (comet_sum / expected) if expected else None,
            "chrfpp_fixed_denominator_mean": (chrf_sum / expected) if expected else None,
            "complete": bool(expected > 0 and rec_present == expected and score_present == expected
                             and chrf_present == expected),
        }
    return {"directions": per_dir, "critical": crit}


def compute_dev_regression(role, float_records, q4_records, dev_rows, float_scores, q4_scores,
                           thresholds=None) -> dict:
    """Compare Q4 against float on fixed Dev rows: fixed denominator, critical facts and thresholds."""
    th = dict(Q4_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    rows_by_id = {str(r["id"]): r for r in dev_rows}
    row_ids = [str(r["id"]) for r in dev_rows]
    fmap = _records_map(float_records)
    qmap = _records_map(q4_records)
    fscores = _scores_map(float_scores)
    qscores = _scores_map(q4_scores)
    f_sum = _dev_arm_summary(fmap, fscores, rows_by_id, row_ids)
    q_sum = _dev_arm_summary(qmap, qscores, rows_by_id, row_ids)
    fcrit = f_sum["critical"]
    qcrit = q_sum["critical"]
    new_critical = []
    fixed_critical = []
    for rid in row_ids:
        fc = fcrit.get(rid)
        qc = qcrit.get(rid)
        if fc is None or qc is None:
            continue
        if qc["critical"] and not fc["critical"]:
            new_critical.append(rid)
        if fc["critical"] and not qc["critical"]:
            fixed_critical.append(rid)
    comparisons = {}
    threshold_checks = {}
    problems = []
    dev_dirs = sorted(f_sum["directions"])
    if not dev_dirs:
        problems.append("no_dev_rows")
    for d in dev_dirs:
        fd = f_sum["directions"][d]
        qd = q_sum["directions"][d]
        fc = fd["comet_fixed_denominator_mean"]
        qc = qd["comet_fixed_denominator_mean"]
        fh = fd["chrfpp_fixed_denominator_mean"]
        qh = qd["chrfpp_fixed_denominator_mean"]
        comet_delta = (qc - fc) if (qc is not None and fc is not None) else None
        chrf_delta = (qh - fh) if (qh is not None and fh is not None) else None
        comparisons[d] = {
            "float": fd, "q4": qd, "comet_delta": comet_delta, "chrfpp_delta": chrf_delta,
            "new_critical_ids": new_critical, "fixed_critical_ids": fixed_critical,
        }
        comet_ok = comet_delta is not None and comet_delta >= float(th["comet_min_delta"])
        chrf_ok = chrf_delta is not None and chrf_delta >= float(th["chrfpp_min_delta"])
        chrf_complete = bool(fd["chrfpp_scores_present"] == fd["expected"]
                             and qd["chrfpp_scores_present"] == qd["expected"])
        comet_complete = bool(fd["scores_present"] == fd["expected"]
                              and qd["scores_present"] == qd["expected"])
        threshold_checks[d] = {
            "complete": bool(fd["complete"] and qd["complete"]),
            "comet_scores_complete": comet_complete,
            "chrfpp_scores_complete": chrf_complete,
            "comet_delta_ge_threshold": bool(comet_ok),
            "chrfpp_delta_ge_threshold": bool(chrf_ok),
        }
        if not (fd["complete"] and qd["complete"]):
            problems.append(f"incomplete_denominator:{d}")
        if not chrf_complete:
            problems.append(f"missing_chrfpp_scores:{d}")
        if not comet_ok:
            problems.append(f"comet_delta_below_threshold:{d}")
        if not chrf_ok:
            problems.append(f"chrfpp_delta_below_threshold:{d}")
    full_denominator = all(v["complete"] for v in f_sum["directions"].values()) and \
        all(v["complete"] for v in q_sum["directions"].values()) and bool(dev_dirs)
    if th.get("require_no_new_critical") and new_critical:
        problems.append("new_critical_errors")
    passes = bool(full_denominator and not problems and
                  (not th.get("require_no_new_critical") or not new_critical) and
                  all(all(bool(val) for val in c.values()) for c in threshold_checks.values()))
    return {
        "role": role, "rows": len(dev_rows), "directions": dev_dirs,
        "float": f_sum, "q4": q_sum,
        "comparisons": comparisons, "threshold_checks": threshold_checks,
        "new_critical_ids": new_critical, "new_critical_count": len(new_critical),
        "fixed_critical_ids": fixed_critical, "fixed_critical_count": len(fixed_critical),
        "full_denominator": bool(full_denominator),
        "thresholds": th, "problems": problems, "passes": passes,
    }


# =========================================================================== llama.cpp server runtime
class LlamaServerRuntime:
    """Loopback llama-server runner with real load/first-token/total latency and peak RSS."""

    def __init__(self, server_bin, model_path, *, threads=4, ctx_size=2048, ngl=0,
                 host="127.0.0.1", port=None, startup_timeout=240, env=None):
        self.server_bin = str(server_bin)
        self.model_path = str(model_path)
        self.threads = int(threads)
        self.ctx_size = int(ctx_size)
        self.ngl = int(ngl)
        self.host = host
        self.port = int(port) if port else self._free_port()
        self.startup_timeout = startup_timeout
        self.env = env
        self.proc = None
        self.log_path = None
        self.load_ms = None
        self.peak_mb = None
        self.command = None

    @staticmethod
    def _free_port():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def _url(self, path):
        return f"http://{self.host}:{self.port}{path}"

    def _peak_mb(self):
        if not self.proc:
            return self.peak_mb
        p = Path(f"/proc/{self.proc.pid}/status")
        try:
            for line in p.read_text().splitlines():
                if line.startswith("VmHWM:"):
                    mb = int(line.split()[1]) / 1024.0
                    self.peak_mb = mb if self.peak_mb is None else max(self.peak_mb, mb)
                    return self.peak_mb
        except OSError:
            pass
        return self.peak_mb

    def start(self):
        import tempfile
        cmd = [self.server_bin, "-m", self.model_path, "-ngl", str(self.ngl),
               "-t", str(self.threads), "-c", str(self.ctx_size), "-np", "1",
               "--host", self.host, "--port", str(self.port)]
        self.command = cmd
        log = tempfile.NamedTemporaryFile(prefix="r49-llama-", suffix=".log", delete=False)
        self.log_path = log.name
        t0 = time.monotonic()
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=self.env)
        log.close()
        deadline = t0 + self.startup_timeout
        last_err = None
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited rc={self.proc.returncode}")
            try:
                with urllib.request.urlopen(self._url("/health"), timeout=2) as resp:
                    if resp.status == 200:
                        self.load_ms = (time.monotonic() - t0) * 1000.0
                        self._peak_mb()
                        return {"load_ms": self.load_ms, "port": self.port, "command": cmd}
            except Exception as exc:
                last_err = exc
                time.sleep(0.2)
        self.stop()
        raise RuntimeError(f"llama-server startup timeout: {last_err}")

    def complete(self, prompt, max_tokens, *, stop_on_eos=True):
        body = json.dumps({
            "prompt": prompt, "n_predict": int(max_tokens), "temperature": 0.0, "top_k": 1,
            "repeat_penalty": 1.0, "seed": 47, "cache_prompt": False, "stream": True,
        }).encode("utf-8")
        req = urllib.request.Request(self._url("/completion"), data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.monotonic()
        first_token_ms = None
        chunks = []
        tokens = 0
        stopped = False
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                content = obj.get("content") or ""
                if content and first_token_ms is None:
                    first_token_ms = (time.monotonic() - t0) * 1000.0
                if content:
                    chunks.append(content)
                if obj.get("tokens"):
                    tokens += len(obj["tokens"])
                if obj.get("stop") is True:
                    stopped = bool(obj.get("stopped_eos") or obj.get("stopped_limit") is False)
                    if stop_on_eos and obj.get("stopped_eos"):
                        stopped = True
                    break
        total_ms = (time.monotonic() - t0) * 1000.0
        self._peak_mb()
        text = "".join(chunks)
        return {"text": text, "first_token_ms": first_token_ms or total_ms, "total_ms": total_ms,
                "tokens": tokens or len(text), "stopped": stopped}

    def stop(self):
        info = {"peak_mb": self._peak_mb(), "load_ms": self.load_ms, "command": self.command,
                "log_path": self.log_path}
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=15)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        return info

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False


# =========================================================================== real Q4 pipeline
class RealQuantPipeline:
    """Actual full-model merge/export + GGUF conversion + Q4_K_M quantization + reload."""

    def __init__(self, ctx=None, tools=None):
        self.ctx = ctx
        self.tools = tools or {}
        self.last_run_meta = {}

    def available(self):
        missing = []
        for mod in ("torch", "transformers", "peft", "safetensors"):
            if importlib.util.find_spec(mod) is None:
                missing.append(mod)
        if not (M.BASE18 / "model.safetensors").is_file():
            missing.append("base18_model")
        return {"ok": not missing, "missing": missing}

    def _hash_out_files(self, out_dir: Path):
        names = ["model.safetensors", "model.safetensors.index.json", "config.json",
                 "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "chat_template.jinja", "special_tokens_map.json", "added_tokens.json"]
        files = {}
        for n in names:
            p = out_dir / n
            if p.is_file():
                files[n] = C.sha256_file(p)
        for p in sorted(out_dir.glob("model-*.safetensors")):
            files[p.name] = C.sha256_file(p)
        return files

    def export_model(self, role, spec, out_dir):
        import gc
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from safetensors.torch import load_file
        out_dir = Path(out_dir)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_dir = Path(spec["base_dir"])
        tok_dir = Path(spec["tokenizer_dir"])
        adapter_dir = Path(spec["adapter_dir"]) if spec.get("adapter_dir") else None
        rows_path = Path(spec["rows_path"]) if spec.get("rows_path") else None
        device = "cuda" if torch.cuda.is_available() else "cpu"
        base_tok = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
        tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(base_dir), local_files_only=True, dtype=torch.float16,
            device_map={"": 0} if device == "cuda" else None)
        if device == "cpu":
            model = model.to("cpu")
        rows_tensor = None
        n_new = 0
        if rows_path:
            rows_tensor = load_file(str(rows_path))["rows"]
            n_new = int(rows_tensor.shape[0])
            old_in = model.get_input_embeddings().weight.detach().clone()
            old_out = model.get_output_embeddings().weight.detach().clone()
            model.resize_token_embeddings(M.ORIG_VOCAB + n_new, mean_resizing=False)
            inp = model.get_input_embeddings().weight
            outw = model.get_output_embeddings().weight
            with torch.no_grad():
                inp[:M.ORIG_VOCAB].copy_(old_in.to(inp.dtype))
                inp[M.ORIG_VOCAB:M.ORIG_VOCAB + n_new].copy_(rows_tensor.to(inp.dtype))
                if outw.data_ptr() != inp.data_ptr():
                    outw[:M.ORIG_VOCAB].copy_(old_out.to(outw.dtype))
                    outw[M.ORIG_VOCAB:M.ORIG_VOCAB + n_new].copy_(rows_tensor.to(outw.dtype))
            model.config.vocab_size = M.ORIG_VOCAB + n_new
        if getattr(model.config, "tie_word_embeddings", False):
            model.tie_weights()
        if adapter_dir:
            from peft import PeftModel
            pm = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
            model = pm.merge_and_unload()
            if getattr(model.config, "tie_word_embeddings", False):
                model.tie_weights()
        model.eval()
        model.config.vocab_size = len(tok)
        model.save_pretrained(str(out_dir), safe_serialization=True)
        tok.save_pretrained(str(out_dir))
        for aux in ("generation_config.json", "chat_template.jinja"):
            src = base_dir / aux
            dst = out_dir / aux
            if src.is_file() and not dst.is_file():
                shutil.copy2(src, dst)
        # template check uses rendered probes before/after export
        probes = [M.build_prompt_text("zh-my", "金额 263 缅元，3 分钟。"),
                  M.build_prompt_text("my-zh", "၂၆၃ ကျပ် ၃ မိနစ်။")]
        rendered_before = [base_tok.apply_chat_template([{"role": "user", "content": p}],
                                                         add_generation_prompt=True, tokenize=False)
                           for p in probes]
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        exp_tok = AutoTokenizer.from_pretrained(str(out_dir), local_files_only=True)
        rendered_after = [exp_tok.apply_chat_template([{"role": "user", "content": p}],
                                                       add_generation_prompt=True, tokenize=False)
                          for p in probes]
        roundtrip_ok = True
        for p in rendered_after:
            ids = exp_tok.encode(p, add_special_tokens=False)
            if exp_tok.decode(ids, skip_special_tokens=False,
                              clean_up_tokenization_spaces=False) != p:
                roundtrip_ok = False
        tmpl_before = getattr(base_tok, "chat_template", None)
        tmpl_after = getattr(exp_tok, "chat_template", None)
        template_ok = bool(rendered_before == rendered_after and roundtrip_ok and tmpl_before == tmpl_after)
        template_check = {
            "ok": template_ok, "rendered_equal": rendered_before == rendered_after,
            "roundtrip_ok": roundtrip_ok, "chat_template_equal": tmpl_before == tmpl_after,
            "chat_template_sha256": C.sha256_bytes(str(tmpl_after or "").encode("utf-8")),
            "probe_rendered_sha256": C.sha256_obj(rendered_after),
        }
        # reload exported model: tied weights + new-token embeddings
        rel = AutoModelForCausalLM.from_pretrained(
            str(out_dir), local_files_only=True, dtype=torch.float16,
            device_map={"": 0} if device == "cuda" else None)
        inp_w = rel.get_input_embeddings().weight
        out_w = rel.get_output_embeddings().weight
        tied_reload = bool(inp_w.data_ptr() == out_w.data_ptr() and torch.equal(inp_w, out_w))
        config_tie = bool(getattr(rel.config, "tie_word_embeddings", False))
        tied_check = {"ok": bool(tied_reload and config_tie), "config_tie_word_embeddings": config_tie,
                      "input_output_ptr_equal": bool(inp_w.data_ptr() == out_w.data_ptr()),
                      "input_output_values_equal": bool(torch.equal(inp_w, out_w))}
        if rows_tensor is not None:
            emb_rows = inp_w[M.ORIG_VOCAB:M.ORIG_VOCAB + n_new].float().cpu()
            max_diff = float((emb_rows - rows_tensor.float()).abs().max()) if n_new else 0.0
            old_mismatch = 0
            base_vocab = base_tok.get_vocab()
            exp_vocab = exp_tok.get_vocab()
            for token, idx in list(base_vocab.items())[::max(1, len(base_vocab) // 256)]:
                if exp_vocab.get(token) != idx:
                    old_mismatch += 1
            new_tokens = range(M.ORIG_VOCAB, M.ORIG_VOCAB + n_new)
            tok_ids_ok = all(exp_tok.convert_ids_to_tokens(i) == tok.convert_ids_to_tokens(i) for i in new_tokens)
            vocab_len_ok = len(exp_tok) == M.ORIG_VOCAB + n_new == int(rel.config.vocab_size)
            new_token_check = {
                "ok": bool(max_diff <= 0.05 and old_mismatch == 0 and tok_ids_ok and vocab_len_ok
                           and not rows_tensor.isnan().any() and not rows_tensor.isinf().any()),
                "expected_vocab": M.ORIG_VOCAB + n_new, "tokenizer_len": len(exp_tok),
                "config_vocab_size": int(rel.config.vocab_size), "old_id_sample_mismatches": old_mismatch,
                "new_token_strings_equal": tok_ids_ok, "new_row_max_abs_diff": max_diff,
                "new_rows_finite": bool(not rows_tensor.isnan().any() and not rows_tensor.isinf().any()),
                "n_new": n_new,
            }
        else:
            base_vocab = base_tok.get_vocab()
            exp_vocab = exp_tok.get_vocab()
            old_mismatch = sum(1 for token, idx in list(base_vocab.items())[::max(1, len(base_vocab) // 256)]
                               if exp_vocab.get(token) != idx)
            new_token_check = {
                "ok": bool(len(exp_tok) == len(base_tok) == M.ORIG_VOCAB and old_mismatch == 0),
                "expected_vocab": len(base_tok), "tokenizer_len": len(exp_tok),
                "config_vocab_size": int(rel.config.vocab_size), "old_id_sample_mismatches": old_mismatch,
                "n_new": 0, "note": "no added tokens for original vocabulary",
            }
        del rel
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        files = self._hash_out_files(out_dir)
        checks = {"new_token_check": new_token_check, "template_check": template_check,
                  "tied_weight_check": tied_check}
        ok = all(bool(c.get("ok")) for c in checks.values()) and bool(files.get("model.safetensors"))
        return {"role": role, "ok": ok, "model_dir": str(out_dir), "files": files,
                "checks": checks, "source_bindings": {"base_dir": str(base_dir), "adapter_dir": str(adapter_dir) if adapter_dir else None,
                                                      "tokenizer_dir": str(tok_dir), "rows_path": str(rows_path) if rows_path else None}}

    @staticmethod
    def _run(cmd, timeout=1800):
        t0 = time.monotonic()
        proc = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, timeout=timeout)
        return {"command": [str(x) for x in cmd], "returncode": proc.returncode,
                "seconds": round(time.monotonic() - t0, 2),
                "stdout_tail": (proc.stdout or "")[-1500:], "stderr_tail": (proc.stderr or "")[-1500:]}

    def convert_and_quantize(self, role, exported_dir, out_dir, tools):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        convert = tools.get("convert_script")
        quantize = tools.get("quantize_bin")
        python_bin = tools.get("python_bin") or sys.executable
        if not convert or not Path(convert).is_file():
            return {"ok": False, "error": "convert_hf_to_gguf.py missing", "role": role}
        if not quantize or not Path(quantize).is_file():
            return {"ok": False, "error": "llama-quantize missing", "role": role}
        f16_path = out_dir / f"{role}_f16.gguf"
        q4_path = out_dir / f"{role}_Q4_K_M.gguf"
        convert_run = self._run(build_convert_cmd(python_bin, convert, exported_dir, f16_path))
        f16_verify = verify_gguf_file(f16_path)
        if convert_run["returncode"] != 0 or not f16_verify["ok"]:
            return {"ok": False, "role": role, "error": "gguf_convert_failed",
                    "convert": convert_run, "f16": f16_verify}
        quant_run = self._run(build_quantize_cmd(quantize, f16_path, q4_path, "Q4_K_M"))
        q4_verify = verify_gguf_file(q4_path)
        if quant_run["returncode"] != 0 or not q4_verify["ok"]:
            return {"ok": False, "role": role, "error": "q4_quantize_failed",
                    "convert": convert_run, "quantize": quant_run,
                    "f16": f16_verify, "q4": q4_verify}
        return {"ok": True, "role": role, "quant_type": "Q4_K_M",
                "f16_gguf": str(f16_path), "q4_gguf": str(q4_path),
                "f16": f16_verify, "q4": q4_verify,
                "commands": [convert_run, quant_run],
                "size_ratio_q4_over_f16": (q4_verify["size"] / f16_verify["size"]) if f16_verify.get("size") else None}

    def _render_prompt(self, base_tok, direction, source):
        messages = [{"role": "user", "content": M.build_prompt_text(direction, source)}]
        return base_tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def reload_gguf(self, role, gguf_path, tools):
        self.last_run_meta = {}
        if importlib.util.find_spec("llama_cpp") is not None:
            import llama_cpp
            t0 = time.monotonic()
            llm = llama_cpp.Llama(model_path=str(gguf_path), n_ctx=2048, n_gpu_layers=0, verbose=False)
            load_ms = (time.monotonic() - t0) * 1000.0
            del llm
            return {"reloaded": True, "backend": "llama_cpp", "load_ms": load_ms,
                    "gguf_path": str(gguf_path), "role": role}
        server_bin = tools.get("server_bin") or tools.get("cli_bin")
        if not server_bin or not Path(server_bin).is_file():
            return {"reloaded": False, "reason": "no_reload_backend", "role": role}
        try:
            rt = LlamaServerRuntime(server_bin, gguf_path, threads=int(os.environ.get("R48R49_LLAMA_THREADS", "4")))
            start = rt.start()
            stop = rt.stop()
            return {"reloaded": True, "backend": "llama-server", "load_ms": start["load_ms"],
                    "peak_mb": stop.get("peak_mb"), "command": start["command"],
                    "gguf_path": str(gguf_path), "role": role}
        except Exception as exc:
            return {"reloaded": False, "reason": f"reload_failed:{type(exc).__name__}:{exc}", "role": role}

    def generate_dev_float(self, role, model_dir, dev_rows):
        import gc
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.float16,
            device_map={"": 0} if torch.cuda.is_available() else None).eval()
        rows = [{"id": r["id"], "direction": r["direction"], "source": r["source"],
                 "reference": r["reference"], "budget": int(r.get("budget") or 96)}
                for r in dev_rows]
        try:
            return M.generate_rows("base18", tok, model, rows, batch_size=8)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def generate_dev_gguf(self, role, gguf_path, dev_rows, tools):
        from transformers import AutoTokenizer
        base_tok = AutoTokenizer.from_pretrained(str(M.BASE18), local_files_only=True)
        entries = [(r, self._render_prompt(base_tok, r["direction"], r["source"]),
                    int(r.get("budget") or 96)) for r in dev_rows]
        records = []
        t0 = time.monotonic()
        if importlib.util.find_spec("llama_cpp") is not None:
            import llama_cpp
            llm = llama_cpp.Llama(model_path=str(gguf_path), n_ctx=2048, n_gpu_layers=0, verbose=False)
            load_ms = (time.monotonic() - t0) * 1000.0
            for row, rendered, budget in entries:
                t1 = time.monotonic()
                res = llm.create_completion(prompt=rendered, max_tokens=budget, temperature=0.0,
                                            top_k=1, repeat_penalty=1.0, seed=47)
                dt = (time.monotonic() - t1) * 1000.0
                choice = (res.get("choices") or [{}])[0]
                text = choice.get("text", "")
                reason = choice.get("finish_reason")
                records.append({"id": row["id"], "direction": row["direction"], "source": row["source"],
                                "reference": row["reference"], "translation": text,
                                "capped": reason == "length", "ended": reason == "stop",
                                "generated": None, "arm": "q4_gguf", "seconds": round(dt / 1000.0, 3),
                                "first_token_ms": dt, "total_ms": dt})
            del llm
            self.last_run_meta = {"backend": "llama_cpp", "load_ms": load_ms}
            return records
        server_bin = tools.get("server_bin")
        if not server_bin or not Path(server_bin).is_file():
            raise RuntimeError("no_gguf_generation_backend")
        rt = LlamaServerRuntime(server_bin, gguf_path, threads=int(os.environ.get("R48R49_LLAMA_THREADS", "4")))
        start = rt.start()
        try:
            for row, rendered, budget in entries:
                out = rt.complete(rendered, budget)
                records.append({"id": row["id"], "direction": row["direction"], "source": row["source"],
                                "reference": row["reference"], "translation": out["text"],
                                "capped": False, "ended": out.get("stopped", False),
                                "generated": out.get("tokens"), "arm": "q4_gguf",
                                "seconds": round(out["total_ms"] / 1000.0, 3),
                                "first_token_ms": out["first_token_ms"], "total_ms": out["total_ms"]})
        finally:
            stop = rt.stop()
        self.last_run_meta = {"backend": "llama-server", "load_ms": start.get("load_ms"),
                              "peak_mb": stop.get("peak_mb"), "command": start.get("command")}
        return records


# =========================================================================== R49G11 validation helpers
def validate_export_result(exp, expected_role=None) -> dict:
    problems = []
    if not isinstance(exp, dict):
        return {"ok": False, "problems": ["export_result_invalid"]}
    if expected_role and exp.get("role") not in (None, expected_role):
        problems.append("export_role_mismatch")
    if exp.get("ok") is False:
        problems.append("export_reported_not_ok")
    md = Path(exp.get("model_dir") or "")
    if not str(md) or not md.is_dir():
        problems.append("export_model_dir_missing")
    checks = exp.get("checks") or {}
    for name in ("new_token_check", "template_check", "tied_weight_check"):
        c = checks.get(name)
        ok = bool(c.get("ok")) if isinstance(c, dict) else bool(c)
        if not ok:
            problems.append(f"check_failed:{name}")
    files = exp.get("files") or {}
    if not isinstance(files, dict) or not files:
        problems.append("export_files_unhashed")
    else:
        for fname, sha in files.items():
            p = md / fname
            if not p.is_file():
                problems.append(f"export_file_missing:{fname}")
            elif C.sha256_file(p) != sha:
                problems.append(f"export_file_sha256_mismatch:{fname}")
    required = ("config.json", "tokenizer.json", "tokenizer_config.json")
    for req in required:
        if not (md / req).is_file():
            problems.append(f"export_required_file_missing:{req}")
    if not (md / "model.safetensors").is_file() and not (md / "model.safetensors.index.json").is_file():
        problems.append("export_required_file_missing:model.safetensors")
    return {"ok": not problems, "problems": problems, "model_dir": str(md),
            "checks": checks, "files": files}


def validate_quant_result(q, expected_role=None) -> dict:
    problems = []
    if not isinstance(q, dict):
        return {"ok": False, "problems": ["quant_result_invalid"]}
    if expected_role and q.get("role") not in (None, expected_role):
        problems.append("quant_role_mismatch")
    if q.get("ok") is False:
        problems.append("quant_reported_not_ok")
    if q.get("quant_type") != "Q4_K_M":
        problems.append("quant_type_not_Q4_K_M")
    ver = {}
    for key in ("f16_gguf", "q4_gguf"):
        v = verify_gguf_file(q.get(key))
        ver[key] = v
        if not v.get("ok"):
            problems.append(f"{key}_invalid:" + str(v.get("reason") or "not_gguf"))
        declared = (q.get("f16") if key == "f16_gguf" else q.get("q4")) or {}
        if declared.get("sha256") and v.get("sha256") and declared["sha256"] != v["sha256"]:
            problems.append(f"{key}_declared_sha_mismatch")
    q4_size = (ver.get("q4_gguf") or {}).get("size")
    f16_size = (ver.get("f16_gguf") or {}).get("size")
    return {"ok": not problems, "problems": problems, "gguf": ver,
            "quant_type": q.get("quant_type"), "size_ratio_q4_over_f16": (q4_size / f16_size) if q4_size and f16_size else None}


def _q4_device_summary(ctx):
    try:
        disc = _resolve_device_discovery(ctx)
    except Exception as exc:
        return False, {"device_available": False, "reason": f"device_discovery_error:{type(exc).__name__}:{exc}"}
    return bool(disc.get("device_available")), {
        "device_available": bool(disc.get("device_available")), "source": disc.get("source"),
        "reason": disc.get("reason"), "device": disc.get("device"),
        "descriptor_sha256": disc.get("descriptor_sha256"),
    }


def _run_q4_role(ctx, pipeline, role, spec, tools, dev_rows, scorer, out_root):
    role_dir = out_root / role
    role_dir.mkdir(parents=True, exist_ok=True)
    result = {"role": role, "model": spec.get("model"), "vocab": spec.get("vocab"),
              "status": "FAILED", "passes": False, "problems": []}
    exp = pipeline.export_model(role, spec, role_dir / "export")
    exp_val = validate_export_result(exp, expected_role=role)
    result["export"] = exp_val
    if not exp_val["ok"]:
        result["problems"].extend(["export:" + p for p in exp_val["problems"]])
        return result
    model_dir = exp_val["model_dir"]
    quant = pipeline.convert_and_quantize(role, model_dir, role_dir / "gguf", tools)
    q_val = validate_quant_result(quant, expected_role=role)
    result["quantization"] = {**q_val, "commands": (quant or {}).get("commands") if isinstance(quant, dict) else None}
    if not q_val["ok"]:
        result["problems"].extend(["quant:" + p for p in q_val["problems"]])
        return result
    q4_path = q_val["gguf"]["q4_gguf"]["path"]
    reload_info = pipeline.reload_gguf(role, q4_path, tools)
    if not isinstance(reload_info, dict):
        reload_info = {"reloaded": False, "reason": "reload_result_invalid"}
    result["reload"] = reload_info
    if reload_info.get("reloaded") is not True:
        result["status"] = "UNVERIFIED"
        result["problems"].append("reload:" + str(reload_info.get("reason") or "not_reloaded"))
        return result
    float_records = pipeline.generate_dev_float(role, model_dir, dev_rows)
    q4_records = pipeline.generate_dev_gguf(role, q4_path, dev_rows, tools)
    fpath = out_root / f"{role}_float_records.jsonl"
    qpath = out_root / f"{role}_q4_records.jsonl"
    fsha = _write_jsonl(fpath, float_records)
    qsha = _write_jsonl(qpath, q4_records)
    _register_file(ctx, fpath, fpath.name)
    _register_file(ctx, qpath, qpath.name)
    float_scores = scorer(float_records, dev_rows)
    q4_scores = scorer(q4_records, dev_rows)
    fscore_list = [{"id": k, **v} for k, v in _scores_map(float_scores).items()]
    qscore_list = [{"id": k, **v} for k, v in _scores_map(q4_scores).items()]
    reg = compute_dev_regression(role, float_records, q4_records, dev_rows, float_scores, q4_scores)
    reg_problems = reg.get("problems", [])
    missing_eval_evidence = any(
        p.startswith("missing_chrfpp_scores:") or p.startswith("incomplete_denominator:")
        for p in reg_problems)
    result.update({
        "dev_records": {"rows": len(dev_rows), "float_path": str(fpath), "float_sha256": fsha,
                        "q4_path": str(qpath), "q4_sha256": qsha},
        "dev_scores": {"float_records": len(fscore_list), "q4_records": len(qscore_list)},
        "dev_regression": reg,
        "float_records": str(fpath), "float_records_sha256": fsha,
        "q4_records": str(qpath), "q4_records_sha256": qsha,
        "status": "UNVERIFIED" if missing_eval_evidence else "DONE",
        "passes": bool(exp_val["ok"] and q_val["ok"] and reload_info.get("reloaded") is True
                       and not missing_eval_evidence and reg["passes"]),
    })
    if not reg["passes"]:
        result["problems"].extend(["dev_regression:" + p for p in reg.get("problems", [])])
    return result


# =========================================================================== R49G11
def task_R49G11(ctx):
    """Export and Q4_K_M-quantize the identity-locked float candidate/control and verify reload + Dev."""
    fp, err = _safe_done_json(ctx, "R49C06", "fp-gate.json")
    if fp is None:
        doc = {"schema": Q4_SCHEMA, "task": "R49G11", "status": "BLOCKED",
               "reason": err, "verification": "UNVERIFIED_MISSING_FP_GATE", "passes": False,
               "time_utc": C.now_utc()}
        ctx.write_json("q4.json", doc)
        return {"status": "BLOCKED", "note": err}
    lock = None
    try:
        lock = ctx.done_json("R48C02", "lock.json")
    except Exception:
        lock = None
    fp_sha = C.sha256_obj(fp)
    bindings = resolve_float_bindings(fp, lock, ctx=ctx)
    if not bindings["ok"]:
        doc = {
            "schema": Q4_SCHEMA, "task": "R49G11", "status": "BLOCKED",
            "verification": "UNVERIFIED_FLOAT_IDENTITY_BINDING",
            "reason": "qualified identity-locked float candidate/control not verified: " + ",".join(bindings["problems"]),
            "input_identity": {"fp_gate_sha256": fp_sha, "qualified_float_candidate": fp.get("qualified_float_candidate"),
                               "quant_runtime_supported_declared": fp.get("quant_runtime_supported")},
            "bindings": bindings, "passes": False, "time_utc": C.now_utc(),
        }
        ctx.write_json("q4.json", doc)
        return {"status": "BLOCKED", "note": "float identity binding failed: " + ",".join(bindings["problems"][:5]),
                "metrics": {"passes": False, "binding_problems": len(bindings["problems"])}}

    pipeline = getattr(ctx, "quant_pipeline", None)
    tools = getattr(ctx, "quant_tools", None)
    if pipeline is None:
        if tools is None:
            extra_dirs = getattr(ctx, "quant_llama_dirs", None)
            tools = discover_quant_tools(extra_dirs=extra_dirs)
        if not isinstance(tools, dict) or not tools.get("ready"):
            doc = {
                "schema": Q4_SCHEMA, "task": "R49G11", "status": "BLOCKED",
                "verification": "UNVERIFIED_NO_QUANT_RUNTIME",
                "reason": "real llama.cpp convert/quantize/reload tools not available (declared quant_runtime_supported is not trusted)",
                "input_identity": {"fp_gate_sha256": fp_sha},
                "bindings": bindings, "tools": tools, "passes": False, "time_utc": C.now_utc(),
            }
            ctx.write_json("q4.json", doc)
            return {"status": "BLOCKED", "note": "quant runtime unavailable",
                    "metrics": {"passes": False, "tools_missing": (tools or {}).get("missing")}}
        pipeline = RealQuantPipeline(ctx, tools)
        avail = pipeline.available()
        if not avail.get("ok"):
            doc = {
                "schema": Q4_SCHEMA, "task": "R49G11", "status": "BLOCKED",
                "verification": "UNVERIFIED_NO_PYTHON_RUNTIME",
                "reason": "python export runtime unavailable: " + ",".join(avail.get("missing", [])),
                "input_identity": {"fp_gate_sha256": fp_sha}, "bindings": bindings,
                "tools": tools, "runtime": avail, "passes": False, "time_utc": C.now_utc(),
            }
            ctx.write_json("q4.json", doc)
            return {"status": "BLOCKED", "note": "export runtime unavailable",
                    "metrics": {"passes": False, "missing": avail.get("missing")}}
    else:
        if tools is None:
            tools = getattr(pipeline, "tools", None) or {"injected": True}

    dev_rows = getattr(ctx, "dev_rows", None)
    if dev_rows is None:
        try:
            dev_rows = M.load_dev900()
        except Exception as exc:
            doc = {
                "schema": Q4_SCHEMA, "task": "R49G11", "status": "BLOCKED",
                "verification": "UNVERIFIED_NO_DEV_DATA",
                "reason": f"Dev regression rows unavailable: {type(exc).__name__}: {exc}",
                "input_identity": {"fp_gate_sha256": fp_sha}, "bindings": bindings,
                "passes": False, "time_utc": C.now_utc(),
            }
            ctx.write_json("q4.json", doc)
            return {"status": "BLOCKED", "note": "dev rows unavailable"}
    dev_rows = [dict(r) for r in dev_rows]
    for r in dev_rows:
        if not r.get("budget"):
            r["budget"] = int(os.environ.get("R48R49_Q4_DEV_BUDGET", "96"))
    scorer = getattr(ctx, "dev_scorer", None)
    if scorer is None:
        if not (M.COMET_VENV_PY.is_file() and M.COMET_SCRIPT.is_file()):
            doc = {
                "schema": Q4_SCHEMA, "task": "R49G11", "status": "BLOCKED",
                "verification": "UNVERIFIED_NO_DEV_SCORER",
                "reason": "frozen COMET evaluator unavailable for Dev regression",
                "input_identity": {"fp_gate_sha256": fp_sha}, "bindings": bindings,
                "passes": False, "time_utc": C.now_utc(),
            }
            ctx.write_json("q4.json", doc)
            return {"status": "BLOCKED", "note": "dev scorer unavailable"}
        score_root = _work_path(ctx, "q4_scores")
        score_root.mkdir(parents=True, exist_ok=True)

        def scorer(records, rows):
            scores, _summary, _out = M.comet_chrf(records, score_root / f"run_{uuid_hex()}", device="gpu", batch_size=8)
            return scores

    out_root = _work_path(ctx, "q4_work")
    out_root.mkdir(parents=True, exist_ok=True)
    roles = {}
    errors = []
    for role in ("candidate", "control"):
        spec = bindings[role]
        try:
            roles[role] = _run_q4_role(ctx, pipeline, role, spec, tools, dev_rows, scorer, out_root)
        except Exception as exc:
            roles[role] = {"role": role, "model": spec.get("model"), "vocab": spec.get("vocab"),
                           "status": "FAILED", "passes": False,
                           "problems": [f"exception:{type(exc).__name__}:{exc}"]}
            errors.append(f"{role}:{type(exc).__name__}:{exc}")
    all_ok = all(roles[r].get("passes") for r in ("candidate", "control"))
    unverified = any(roles[r].get("status") == "UNVERIFIED" for r in roles)
    failed = any(roles[r].get("status") == "FAILED" for r in roles)
    if all_ok:
        status = "DONE"
        verification = "VERIFIED_EXPORT_Q4_K_M_RELOAD_DEV_REGRESSION"
    elif failed:
        status = "FAILED"
        verification = "FAILED_Q4_PIPELINE"
    elif unverified:
        status = "BLOCKED"
        verification = "UNVERIFIED_Q4_RELOAD_OR_CHECKS"
    else:
        status = "DONE"
        verification = "COMPLETED_Q4_REGRESSION_FAILED_THRESHOLDS"

    fallback_roles = {}
    for role in ("candidate", "control"):
        spec = bindings.get(role) or {}
        fallback_roles[role] = {
            "model": spec.get("model"), "vocab": spec.get("vocab"),
            "base_dir": spec.get("base_dir"), "adapter_dir": spec.get("adapter_dir"),
            "tokenizer_dir": spec.get("tokenizer_dir"), "rows_path": spec.get("rows_path"),
            "files": spec.get("files"),
        }
    device_available, device_summary = _q4_device_summary(ctx)
    doc = {
        "schema": Q4_SCHEMA, "task": "R49G11", "status": status, "verification": verification,
        "passes": bool(all_ok), "reason": ("all identity, export, quantization, reload and Dev regression checks passed"
                                           if all_ok else "Q4 verification incomplete or failed; float fallback retained"),
        "input_identity": {"fp_gate_sha256": fp_sha, "qualified_float_candidate": fp.get("qualified_float_candidate"),
                           "lock_identities_present": bindings.get("lock_identities_present"),
                           "locked_candidate": fp.get("locked_candidate"),
                           "declared_quant_runtime_supported": fp.get("quant_runtime_supported")},
        "bindings": bindings,
        "tools": tools,
        "roles": roles,
        "float_fallback": {
            "retained": True,
            "roles": fallback_roles,
            "note": "original float candidate/control weights, adapter, rows and tokenizer remain untouched; Q4 is an additional artifact",
        },
        "thresholds": Q4_THRESHOLDS,
        "dev": {"rows": len(dev_rows),
                "per_direction": {d: sum(1 for r in dev_rows if r["direction"] == d) for d in ("zh-my", "my-zh")},
                "rows_sha256": C.sha256_obj(dev_rows)},
        "device_available": device_available, "device_discovery": device_summary,
        "errors": errors,
        "time_utc": C.now_utc(),
    }
    ctx.write_json("q4.json", doc)
    return {"status": status,
            "note": f"Q4 {status}: passes={all_ok}; candidate={roles['candidate'].get('status')}; control={roles['control'].get('status')}",
            "metrics": {"passes": bool(all_ok), "status": status,
                        "candidate_passes": roles["candidate"].get("passes"),
                        "control_passes": roles["control"].get("passes")}}


def uuid_hex():
    import uuid
    return uuid.uuid4().hex[:8]


# =========================================================================== target device discovery
def validate_device_descriptor(descriptor, *, base_dir=None) -> dict:
    """Validate an explicit local target-device descriptor (identity, runtime, budget, protocol)."""
    out = {"ok": False, "problems": [], "descriptor": None, "descriptor_path": None,
           "descriptor_sha256": None, "budget": {}, "budget_missing": [], "runtime": {},
           "transport": None, "protocol": {}, "device": {}}
    if isinstance(descriptor, (str, Path)):
        p = Path(descriptor)
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        out["descriptor_path"] = str(p)
        if not p.is_file():
            out["problems"].append("descriptor_missing")
            return out
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            out["problems"].append(f"descriptor_unreadable:{exc}")
            return out
        out["descriptor_sha256"] = C.sha256_file(p)
    elif isinstance(descriptor, dict):
        doc = descriptor
        out["descriptor_sha256"] = C.sha256_obj(doc)
    else:
        out["problems"].append("descriptor_invalid")
        return out
    if not isinstance(doc, dict):
        out["problems"].append("descriptor_not_object")
        return out
    out["descriptor"] = doc
    serial = _first_field(doc, "serial", "device_id", "adb_serial", "id")
    model = _first_field(doc, "model", "device_model", "device_name")
    os_name = _first_field(doc, "os", "platform", "os_version", "android_version")
    runtime = doc.get("runtime") or doc.get("runner") or {}
    if isinstance(runtime, str):
        runtime = {"kind": runtime}
    if not isinstance(runtime, dict):
        runtime = {}
        out["problems"].append("runtime_invalid")
    transport = str(doc.get("transport") or runtime.get("transport")
                    or ("adb" if _first_field(doc, "serial", "adb_serial") else "local")).lower()
    if transport in ("local_target", "local_device", "target_local"):
        transport = "local"
    if not serial:
        out["problems"].append("serial_missing")
    if not model:
        out["problems"].append("model_missing")
    if not os_name:
        out["problems"].append("os_missing")
    if not runtime.get("kind"):
        out["problems"].append("runtime_kind_missing")
    if transport == "adb":
        pass
    elif transport == "local":
        explicit = bool(doc.get("explicit_local_target") or doc.get("explicitly_available")
                        or runtime.get("explicit_local_target") or runtime.get("explicitly_available"))
        if not explicit:
            out["problems"].append("local_target_not_explicit")
        if not (runtime.get("binary") or runtime.get("command") or runtime.get("server_bin")):
            out["problems"].append("runtime_binary_missing")
    else:
        out["problems"].append("transport_unknown")
    if not (runtime.get("model_path") or doc.get("model_path")):
        out["problems"].append("runtime_model_path_missing")
    budget = doc.get("budget") or doc.get("budgets") or doc.get("resource_budget") or {}
    if not isinstance(budget, dict):
        budget = {}
        out["problems"].append("budget_invalid")
    req = ("max_peak_mem_mb", "max_cold_start_ms", "max_first_token_ms", "max_full_sentence_ms")
    missing_budget = [k for k in req if not _finite_num(budget.get(k)) or float(budget.get(k)) <= 0]
    if missing_budget:
        out["problems"].append("budget_missing:" + ",".join(missing_budget))
    protocol_raw = doc.get("protocol") if isinstance(doc.get("protocol"), dict) else {}
    protocol = {
        "min_probe_items": int(protocol_raw.get("min_probe_items", doc.get("min_probe_items", 64))),
        "repeats": int(protocol_raw.get("repeats", doc.get("repeats", 3))),
        "max_new_tokens": int(protocol_raw.get("max_new_tokens",
                                              os.environ.get("R48R49_DEVICE_MAX_NEW", "96"))),
        "greedy": True, "seed": 47,
    }
    if protocol["min_probe_items"] < 1:
        out["problems"].append("min_probe_items_invalid")
    if protocol["repeats"] < 1:
        out["problems"].append("repeats_invalid")
    out.update({
        "budget": budget, "budget_missing": missing_budget, "runtime": runtime,
        "transport": transport, "protocol": protocol,
        "device": {"serial": serial, "model": model, "os": os_name,
                   "abi": doc.get("abi") or runtime.get("abi"),
                   "mem_total_mb": doc.get("mem_total_mb")},
        "ok": not out["problems"],
    })
    return out


def _default_adb_runner(args, timeout=20):
    adb = os.environ.get("R48R49_ADB") or shutil.which("adb")
    if not adb:
        return {"ok": False, "error": "adb_unavailable", "stdout": "", "stderr": ""}
    try:
        proc = subprocess.run([adb] + [str(a) for a in args], capture_output=True, text=True, timeout=timeout)
        return {"ok": proc.returncode == 0, "returncode": proc.returncode,
                "stdout": proc.stdout, "stderr": proc.stderr}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}:{exc}", "stdout": "", "stderr": ""}


def _run_adb(adb_runner, args, timeout=20):
    if callable(adb_runner):
        res = adb_runner([str(a) for a in args])
        if isinstance(res, dict):
            return res
        return {"ok": True, "returncode": 0, "stdout": str(res or ""), "stderr": ""}
    return _default_adb_runner(args, timeout=timeout)


def parse_adb_devices(text) -> list[str]:
    serials = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("List of devices") or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            serials.append(parts[0])
    return serials


def _default_local_runtime_probe(validated):
    rt = validated.get("runtime") or {}
    binary = rt.get("binary") or rt.get("command") or rt.get("server_bin")
    model_path = rt.get("model_path") or (validated.get("descriptor") or {}).get("model_path")
    problems = []
    binary_ok = False
    binary_version = None
    if not binary:
        problems.append("runtime_binary_missing")
    else:
        bp = Path(binary)
        if not bp.exists():
            problems.append("runtime_binary_not_found")
        else:
            try:
                proc = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=15)
                binary_version = (proc.stdout or proc.stderr or "")[:300]
                binary_ok = True
            except Exception as exc:
                problems.append(f"runtime_binary_probe_failed:{type(exc).__name__}")
    if model_path:
        if not Path(model_path).exists():
            problems.append("runtime_model_path_not_found")
    else:
        problems.append("runtime_model_path_missing")
    return {"verified": not problems and binary_ok, "problems": problems,
            "probe": "local_runtime_binary_version", "binary_version": binary_version}


def discover_target_device(*, descriptor_path=None, explicit_descriptor=None, base_dir=None,
                           probe=None, adb_runner=None, env=None, runtime_probe=None) -> dict:
    """Discover a real target device via validated descriptor + probe, or adb online device."""
    env = os.environ if env is None else env
    descriptor = explicit_descriptor if explicit_descriptor is not None else descriptor_path
    if descriptor is None:
        descriptor = env.get("R48R49_DEVICE_DESCRIPTOR")
    if descriptor is not None:
        val = validate_device_descriptor(descriptor, base_dir=base_dir)
        if not val.get("ok"):
            return {
                "device_available": False, "verified": False, "source": "descriptor",
                "reason": "invalid_device_descriptor:" + ",".join(val.get("problems", [])),
                "detail": "UNVERIFIED_DEVICE_DESCRIPTOR", "descriptor": val.get("descriptor"),
                "descriptor_path": val.get("descriptor_path"), "descriptor_sha256": val.get("descriptor_sha256"),
                "device": val.get("device"), "budget": val.get("budget"),
                "protocol": val.get("protocol"), "transport": val.get("transport"),
                "probe": None, "validation": val,
            }
        device = dict(val.get("device") or {})
        probe_evidence = None
        if callable(probe):
            res = probe(device, val.get("descriptor"))
            if isinstance(res, dict):
                probe_evidence = res
                verified = bool(res.get("verified", res.get("ok", False)))
                if verified and res.get("serial") and res.get("serial") != device.get("serial"):
                    verified = False
                    probe_evidence["mismatch"] = "serial"
            else:
                verified = bool(res)
                probe_evidence = {"verified": verified}
        elif val.get("transport") == "adb":
            dev_out = _run_adb(adb_runner, ["devices"])
            serials = parse_adb_devices(dev_out.get("stdout"))
            verified = bool(dev_out.get("ok") and device.get("serial") in serials)
            props = {}
            if verified:
                for prop_key, prop_name in (("model", "ro.product.model"), ("os", "ro.build.version.release"),
                                            ("abi", "ro.product.cpu.abi")):
                    pr = _run_adb(adb_runner, ["-s", device["serial"], "shell", "getprop", prop_name])
                    props[prop_key] = (pr.get("stdout") or "").strip() if pr.get("ok") else None
                device.update({k: v for k, v in props.items() if v})
            probe_evidence = {"serial_found": verified, "adb_devices": serials, "props": props,
                              "adb_error": dev_out.get("error")}
        else:
            rp = runtime_probe or _default_local_runtime_probe
            rp_res = rp(val) if callable(rp) else rp
            probe_evidence = rp_res if isinstance(rp_res, dict) else {"verified": bool(rp_res)}
            verified = bool(probe_evidence.get("verified", False))
        if not verified:
            return {
                "device_available": False, "verified": False, "source": "descriptor",
                "reason": "descriptor_probe_failed", "detail": "UNVERIFIED_DEVICE_PROBE_FAILED",
                "descriptor": val.get("descriptor"), "descriptor_path": val.get("descriptor_path"),
                "descriptor_sha256": val.get("descriptor_sha256"), "device": device,
                "budget": val.get("budget"), "protocol": val.get("protocol"),
                "transport": val.get("transport"), "probe": probe_evidence, "validation": val,
                "device_facts": device,
            }
        return {
            "device_available": True, "verified": True, "source": "descriptor",
            "reason": None, "detail": "VERIFIED_DEVICE",
            "descriptor": val.get("descriptor"), "descriptor_path": val.get("descriptor_path"),
            "descriptor_sha256": val.get("descriptor_sha256"), "device": device,
            "budget": val.get("budget"), "protocol": val.get("protocol"),
            "transport": val.get("transport"), "probe": probe_evidence,
            "device_facts": device,
        }
    # adb discovery without descriptor
    dev_out = _run_adb(adb_runner, ["devices"])
    serials = parse_adb_devices(dev_out.get("stdout"))
    if not dev_out.get("ok") or not serials:
        return {
            "device_available": False, "verified": False, "source": "none",
            "reason": "no_target_device:" + (dev_out.get("error") or "no adb device online"),
            "detail": "UNVERIFIED_NO_TARGET_DEVICE", "descriptor": None,
            "descriptor_sha256": None, "device": None, "budget": None,
            "protocol": {"min_probe_items": 64, "repeats": 3,
                         "max_new_tokens": int(env.get("R48R49_DEVICE_MAX_NEW", "96"))},
            "transport": None,
            "probe": {"adb_ok": bool(dev_out.get("ok")), "adb_devices": serials,
                      "adb_error": dev_out.get("error")},
        }
    preferred = env.get("R48R49_ADB_SERIAL")
    serial = preferred if preferred in serials else serials[0]
    props = {}
    for prop_key, prop_name in (("model", "ro.product.model"), ("os", "ro.build.version.release"),
                                ("abi", "ro.product.cpu.abi")):
        pr = _run_adb(adb_runner, ["-s", serial, "shell", "getprop", prop_name])
        props[prop_key] = (pr.get("stdout") or "").strip() if pr.get("ok") else None
    budget = None
    env_budget = env.get("R48R49_DEVICE_BUDGET")
    if env_budget:
        try:
            budget = json.loads(env_budget) if isinstance(env_budget, str) else env_budget
        except json.JSONDecodeError:
            budget = None
    device = {"serial": serial, "model": props.get("model"), "os": props.get("os"),
              "abi": props.get("abi")}
    return {
        "device_available": True, "verified": True, "source": "adb", "reason": None,
        "detail": "VERIFIED_ADB_DEVICE", "descriptor": None, "descriptor_sha256": None,
        "device": device, "budget": budget,
        "protocol": {"min_probe_items": 64, "repeats": 3,
                     "max_new_tokens": int(env.get("R48R49_DEVICE_MAX_NEW", "96"))},
        "transport": "adb", "device_facts": device,
        "probe": {"adb_ok": True, "adb_devices": serials, "selected": serial, "props": props},
    }


def _resolve_device_discovery(ctx) -> dict:
    injected = getattr(ctx, "device_discovery", None)
    budget_override = getattr(ctx, "device_budget", None)
    if budget_override is None:
        env_budget = os.environ.get("R48R49_DEVICE_BUDGET")
        if env_budget:
            try:
                budget_override = json.loads(env_budget)
            except Exception:
                budget_override = None
    if injected is not None:
        disc = injected() if callable(injected) else injected
        if not isinstance(disc, dict):
            return {"device_available": False, "reason": "injected_device_discovery_invalid",
                    "detail": "UNVERIFIED_NO_TARGET_DEVICE", "source": "injected"}
        disc = dict(disc)
        if isinstance(budget_override, dict):
            disc["budget"] = {**(disc.get("budget") or {}), **budget_override}
        return disc
    descriptor = getattr(ctx, "device_descriptor", None)
    if descriptor is None:
        descriptor = os.environ.get("R48R49_DEVICE_DESCRIPTOR")
    probe_fn = getattr(ctx, "device_probe", None)
    adb_runner = getattr(ctx, "adb_runner", None)
    disc = discover_target_device(explicit_descriptor=descriptor, probe=probe_fn, adb_runner=adb_runner)
    if isinstance(budget_override, dict):
        disc["budget"] = {**(disc.get("budget") or {}), **budget_override}
    return disc


# =========================================================================== device planning / evidence
def build_device_probe_items(dev_rows, *, min_items=None, max_items=None, default_budget=None) -> dict:
    min_items = int(min_items or 64)
    default_budget = int(default_budget or os.environ.get("R48R49_DEVICE_MAX_NEW", "96"))
    rows = []
    for r in dev_rows or []:
        if not isinstance(r, dict) or "id" not in r:
            continue
        if r.get("direction") not in ("zh-my", "my-zh") or not r.get("source") or not r.get("reference"):
            continue
        row = dict(r)
        row["id"] = str(row["id"])
        row["budget"] = int(row.get("budget") or default_budget)
        rows.append(row)
    rows.sort(key=lambda r: r["id"])
    if max_items:
        rows = rows[:int(max_items)]

    def cats(row):
        lang = "my" if row["direction"] == "zh-my" else "zh"
        facts = C.extract_facts(row["reference"], lang)
        out = set()
        if facts.get("numbers"):
            out.add("numbers")
        if facts.get("currencies"):
            out.add("currency")
        if facts.get("units"):
            out.add("unit")
        if facts.get("negation"):
            out.add("negation")
        return out

    row_cats = {r["id"]: cats(r) for r in rows}
    selected = []
    seen = set()
    for cat in REQUIRED_DEV_FACT_CATEGORIES:
        for d in ("zh-my", "my-zh"):
            cand = next((r for r in rows if r["id"] not in seen and r["direction"] == d and cat in row_cats[r["id"]]), None)
            if cand is not None:
                selected.append(cand)
                seen.add(cand["id"])
    for d in ("zh-my", "my-zh"):
        if not any(r["direction"] == d for r in selected):
            cand = next((r for r in rows if r["id"] not in seen and r["direction"] == d), None)
            if cand is not None:
                selected.append(cand)
                seen.add(cand["id"])
    for r in rows:
        if len(selected) >= min_items:
            break
        if r["id"] not in seen:
            selected.append(r)
            seen.add(r["id"])
    selected = sorted(selected, key=lambda r: r["id"])
    if max_items:
        selected = selected[:int(max_items)]
    coverage = {cat: sum(1 for r in selected if cat in row_cats[r["id"]]) for cat in REQUIRED_DEV_FACT_CATEGORIES}
    directions = {d: sum(1 for r in selected if r["direction"] == d) for d in ("zh-my", "my-zh")}
    shortfall = max(0, min_items - len(selected))
    categories_ok = all(coverage[c] > 0 for c in REQUIRED_DEV_FACT_CATEGORIES)
    directions_ok = all(directions[d] > 0 for d in ("zh-my", "my-zh"))
    return {
        "items": selected, "n_items": len(selected), "requested_min": min_items,
        "shortfall": shortfall, "fact_categories": coverage, "directions": directions,
        "categories_ok": categories_ok, "directions_ok": directions_ok,
        "complete": bool(shortfall == 0 and categories_ok and directions_ok),
        "sha256": C.sha256_obj([r["id"] for r in selected]),
    }


def _percentile(values, q):
    vals = sorted(float(v) for v in values if _finite_num(v))
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    if abs(q - 0.5) < 1e-9:
        return float(statistics.median(vals))
    idx = min(len(vals) - 1, max(0, int(math.ceil(q * len(vals))) - 1))
    return vals[idx]


def validate_benchmark_result(result, probe_items, repeats) -> dict:
    problems = []
    out = {"ok": False, "problems": problems, "repeats": [], "cold_start_ms": None,
           "peak_memory_mb": None, "backend": None, "commands": None,
           "deterministic_outputs": False}
    if not isinstance(result, dict):
        problems.append("benchmark_result_invalid")
        return out
    if result.get("ok") is False:
        problems.append("runner_reported_failure:" + str(result.get("reason") or result.get("error")))
    cold = result.get("cold_start_ms")
    if _finite_num(cold) and float(cold) >= 0:
        out["cold_start_ms"] = float(cold)
    else:
        problems.append("cold_start_ms_invalid")
    reps = result.get("repeats")
    if not isinstance(reps, list) or len(reps) != int(repeats):
        problems.append(f"repeat_count_mismatch:{len(reps) if isinstance(reps, list) else None}!={repeats}")
        reps = reps if isinstance(reps, list) else []
    expected_ids = [str(it["id"]) for it in probe_items]
    maps = []
    peak_vals = []
    for ri, rep in enumerate(reps):
        recs = rep.get("records") if isinstance(rep, dict) else rep
        if not isinstance(recs, list):
            problems.append(f"repeat_{ri}_records_invalid")
            continue
        m = {}
        for rec in recs:
            if not isinstance(rec, dict) or rec.get("id") is None:
                problems.append(f"repeat_{ri}_record_invalid")
                continue
            rid = str(rec["id"])
            if rid in m:
                problems.append(f"repeat_{ri}_duplicate_id:{rid}")
            if not isinstance(rec.get("translation"), str):
                problems.append(f"repeat_{ri}_translation_invalid:{rid}")
            if not _finite_num(rec.get("first_token_ms")) or float(rec["first_token_ms"]) < 0:
                problems.append(f"repeat_{ri}_first_token_invalid:{rid}")
            if not _finite_num(rec.get("total_ms")) or float(rec["total_ms"]) < 0:
                problems.append(f"repeat_{ri}_total_invalid:{rid}")
            if _finite_num(rec.get("peak_mem_mb")):
                peak_vals.append(float(rec["peak_mem_mb"]))
            m[rid] = rec
        missing = [i for i in expected_ids if i not in m]
        extra = [i for i in m if i not in expected_ids]
        if missing:
            problems.append(f"repeat_{ri}_missing_ids:{len(missing)}")
        if extra:
            problems.append(f"repeat_{ri}_extra_ids:{len(extra)}")
        maps.append(m)
    out["repeats"] = maps
    if _finite_num(result.get("peak_memory_mb")):
        peak_vals.append(float(result["peak_memory_mb"]))
    out["peak_memory_mb"] = max(peak_vals) if peak_vals else None
    if out["peak_memory_mb"] is None:
        problems.append("peak_memory_missing")
    deterministic = True
    for rid in expected_ids:
        texts = {_normalize_text(m[rid].get("translation", "")) for m in maps if rid in m}
        if len(texts) > 1:
            deterministic = False
            break
    out["deterministic_outputs"] = deterministic
    out["backend"] = result.get("backend")
    out["commands"] = result.get("commands")
    out["device_facts"] = result.get("device_facts")
    out["model_proof"] = (result.get("model_proof") or result.get("device_model_proof")
                          or result.get("model_binding_proof"))
    if out["model_proof"] is None:
        flat_path = result.get("device_model_path") or result.get("model_path")
        flat_sha = result.get("device_model_sha256") or result.get("model_sha256")
        flat_size = (result.get("device_model_size") if result.get("device_model_size") is not None
                     else result.get("model_size"))
        if flat_path or flat_sha or flat_size is not None:
            out["model_proof"] = {"path": flat_path, "sha256": flat_sha, "size": flat_size}
    out["ok"] = not problems
    return out


def summarize_benchmark(validated) -> dict:
    first, total = [], []
    tokens = 0
    for m in validated.get("repeats", []):
        for rec in m.values():
            if _finite_num(rec.get("first_token_ms")):
                first.append(float(rec["first_token_ms"]))
            if _finite_num(rec.get("total_ms")):
                total.append(float(rec["total_ms"]))
            tok = rec.get("tokens") if _finite_num(rec.get("tokens")) else rec.get("generated")
            if _finite_num(tok):
                tokens += int(tok)
    total_s = sum(total) / 1000.0
    return {
        "cold_start_ms": validated.get("cold_start_ms"),
        "first_token_ms": {"p50": _percentile(first, 0.5), "p95": _percentile(first, 0.95),
                           "min": min(first) if first else None, "max": max(first) if first else None,
                           "n": len(first)},
        "full_sentence_ms": {"p50": _percentile(total, 0.5), "p95": _percentile(total, 0.95),
                             "min": min(total) if total else None, "max": max(total) if total else None,
                             "n": len(total)},
        "peak_memory_mb": validated.get("peak_memory_mb"),
        "total_tokens": tokens,
        "throughput_tokens_per_s": (tokens / total_s) if total_s > 0 else None,
        "repeat_count": len(validated.get("repeats", [])),
        "deterministic_outputs": validated.get("deterministic_outputs"),
        "backend": validated.get("backend"),
    }


def summarize_device_critical_facts(probe_items, device_records, baseline_records=None) -> dict:
    dmap = _records_map(device_records)
    bmap = _records_map(baseline_records) if baseline_records is not None else {}
    by_cat = {c: {"reference_items": 0, "critical": 0, "new": 0, "fixed": 0}
              for c in REQUIRED_DEV_FACT_CATEGORIES}
    new_ids, fixed_ids, missing_device, missing_base, per_item = [], [], [], [], []
    for it in probe_items:
        rid = str(it["id"])
        direction = it["direction"]
        lang = "my" if direction == "zh-my" else "zh"
        facts = C.extract_facts(it.get("reference", ""), lang)
        present = {
            "numbers": bool(facts.get("numbers")), "currency": bool(facts.get("currencies")),
            "unit": bool(facts.get("units")), "negation": bool(facts.get("negation")),
        }
        for c in REQUIRED_DEV_FACT_CATEGORIES:
            if present[c]:
                by_cat[c]["reference_items"] += 1
        drec = dmap.get(rid)
        if drec is None:
            missing_device.append(rid)
            per_item.append({"id": rid, "missing_device": True})
            continue
        brec = bmap.get(rid) if baseline_records is not None else None
        if baseline_records is not None and brec is None:
            missing_base.append(rid)
        dc = C.critical_error(it.get("reference", ""), drec.get("translation", "") or "", direction,
                              truncated=bool(drec.get("capped") or drec.get("truncated")))
        bc = None
        if brec is not None:
            bc = C.critical_error(it.get("reference", ""), brec.get("translation", "") or "", direction,
                                  truncated=bool(brec.get("capped") or brec.get("truncated")))
        is_new = bool(dc["critical"] and bc is not None and not bc["critical"])
        is_fixed = bool(bc is not None and bc["critical"] and not dc["critical"])
        if is_new:
            new_ids.append(rid)
        if is_fixed:
            fixed_ids.append(rid)
        cats_affected = set()
        for issue in dc.get("issues", []):
            if issue == "numbers":
                cats_affected.add("numbers")
            elif issue.startswith("currency"):
                cats_affected.add("currency")
            elif issue.startswith("unit"):
                cats_affected.add("unit")
            elif issue == "negation":
                cats_affected.add("negation")
        for c in cats_affected:
            by_cat[c]["critical"] += 1
            if is_new:
                by_cat[c]["new"] += 1
            if is_fixed:
                by_cat[c]["fixed"] += 1
        per_item.append({
            "id": rid, "direction": direction, "device_critical": bool(dc["critical"]),
            "device_issues": dc.get("issues", []),
            "float_critical": bool(bc["critical"]) if bc is not None else None,
            "float_issues": bc.get("issues", []) if bc is not None else None,
            "new_critical": is_new, "fixed_critical": is_fixed,
            "fact_categories_present": [c for c in REQUIRED_DEV_FACT_CATEGORIES if present[c]],
            "translation": drec.get("translation", ""),
        })
    baseline_available = bool(bmap) and not missing_base
    return {
        "baseline_available": baseline_available,
        "baseline_missing_ids": missing_base[:50],
        "device_missing_ids": missing_device[:50],
        "device_critical_count": sum(1 for x in per_item if x.get("device_critical")),
        "device_critical_ids": [x["id"] for x in per_item if x.get("device_critical")],
        "float_critical_count": sum(1 for x in per_item if x.get("float_critical")),
        "new_critical_ids": new_ids, "new_critical_count": len(new_ids),
        "fixed_critical_ids": fixed_ids, "fixed_critical_count": len(fixed_ids),
        "by_category": by_cat, "items": per_item,
    }


def check_device_budget(metrics, budget) -> dict:
    if not isinstance(budget, dict) or not budget:
        return {"ok": False, "checks": {}, "problems": ["budget_missing"]}
    problems = []
    checks = {}
    mapping = [
        ("peak_memory_mb", "max_peak_mem_mb", lambda m: m.get("peak_memory_mb")),
        ("cold_start_ms", "max_cold_start_ms", lambda m: m.get("cold_start_ms")),
        ("first_token_p95_ms", "max_first_token_ms", lambda m: (m.get("first_token_ms") or {}).get("p95")),
        ("full_sentence_p95_ms", "max_full_sentence_ms", lambda m: (m.get("full_sentence_ms") or {}).get("p95")),
    ]
    for label, bkey, getter in mapping:
        b = budget.get(bkey)
        m = getter(metrics)
        if not _finite_num(b) or float(b) <= 0:
            checks[label] = {"budget": b, "actual": m, "ok": False, "reason": "budget_missing"}
            problems.append("budget_missing:" + bkey)
            continue
        if not _finite_num(m):
            checks[label] = {"budget": float(b), "actual": m, "ok": False, "reason": "measurement_missing"}
            problems.append("measurement_missing:" + label)
            continue
        ok = float(m) <= float(b)
        checks[label] = {"budget": float(b), "actual": float(m), "ok": ok, "margin": float(b) - float(m)}
        if not ok:
            problems.append("budget_exceeded:" + label)
    return {"ok": not problems, "checks": checks, "problems": problems}


# =========================================================================== real device runners
def _adb_model_proof(adb_runner, serial, model_path):
    """Device-side hash/size proof for the remote model file (real adb shell commands)."""
    proof = {"path": str(model_path), "sha256": None, "size": None, "commands": []}
    hash_run = _run_adb(adb_runner, ["-s", serial, "shell", "sha256sum", str(model_path)], timeout=120)
    proof["commands"].append({"action": "sha256sum", **hash_run})
    if hash_run.get("ok"):
        out = (hash_run.get("stdout") or "").strip()
        token = out.split()[0] if out else ""
        if re.fullmatch(r"[0-9a-fA-F]{64}", token):
            proof["sha256"] = token.lower()
    size_run = _run_adb(adb_runner, ["-s", serial, "shell", "stat", "-c", "%s", str(model_path)], timeout=60)
    if not size_run.get("ok"):
        size_run = _run_adb(adb_runner, ["-s", serial, "shell", "wc", "-c", str(model_path)], timeout=60)
    proof["commands"].append({"action": "size", **size_run})
    if size_run.get("ok"):
        nums = re.findall(r"\d+", size_run.get("stdout") or "")
        if nums:
            proof["size"] = int(nums[0])
    return proof


class AdbDeviceRunner:
    """Run a device-side benchmark command through adb and parse JSONL measurements.

    Device runtime contract (descriptor.runtime.benchmark_json_command):
      command template receiving {model_path}, {input_path}, {max_tokens}, {threads}, {repeats}.
      The pushed input JSON is {"items": [{id, direction, source, max_new_tokens}]}.
      The command must print one JSON object per item with at least:
        id, translation, first_token_ms, total_ms, cold_start_ms (one row), peak_mem_mb, tokens.
    """

    def __init__(self, adb_runner=None, timeout=900):
        self.adb_runner = adb_runner
        self.timeout = timeout

    def benchmark(self, probe_items, device, *, descriptor=None, budget=None, repeats=3, cold_start=True):
        runtime = (descriptor or {}).get("runtime") or {}
        serial = (device or {}).get("serial")
        if not serial:
            return {"ok": False, "reason": "device_serial_missing"}
        cmd = runtime.get("benchmark_json_command") or runtime.get("benchmark_command")
        if not cmd:
            return {"ok": False, "reason": "device_benchmark_json_command_missing"}
        model_path = runtime.get("model_path") or (descriptor or {}).get("model_path")
        if not model_path:
            return {"ok": False, "reason": "device_runtime_model_path_missing"}
        import tempfile
        payload = {"items": [{"id": it["id"], "direction": it["direction"], "source": it["source"],
                              "max_new_tokens": int(it.get("budget") or 96)} for it in probe_items]}
        tmp = Path(tempfile.mkdtemp(prefix="r49-adb-"))
        local_json = tmp / "probe.json"
        local_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        remote_json = runtime.get("remote_input_path") or "/data/local/tmp/r49_probe.json"
        commands = []
        push = _run_adb(self.adb_runner, ["-s", serial, "push", str(local_json), remote_json], timeout=120)
        commands.append({"action": "push", **push})
        if not push.get("ok"):
            return {"ok": False, "reason": "adb_push_failed", "commands": commands}
        stop_cmd = runtime.get("stop_command")
        reps = []
        for r in range(int(repeats)):
            if r == 0 and cold_start and stop_cmd:
                commands.append({"action": "cold_stop", **_run_adb(
                    self.adb_runner, ["-s", serial, "shell", str(stop_cmd)], timeout=60)})
            full_cmd = str(cmd).format(model_path=model_path, input_path=remote_json,
                                       max_tokens=int(os.environ.get("R48R49_DEVICE_MAX_NEW", "96")),
                                       threads=int(runtime.get("threads", 4)), repeats=int(repeats))
            run = _run_adb(self.adb_runner, ["-s", serial, "shell", full_cmd], timeout=self.timeout)
            commands.append({"action": "benchmark", "repeat": r + 1, **run})
            if not run.get("ok"):
                return {"ok": False, "reason": "device_benchmark_command_failed", "commands": commands}
            recs = []
            for line in str(run.get("stdout") or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and obj.get("id") is not None:
                    recs.append(obj)
            reps.append({"repeat": r + 1, "records": recs})
        cold_ms = None
        for rep in reps:
            for rec in rep["records"]:
                if _finite_num(rec.get("cold_start_ms")):
                    cold_ms = float(rec["cold_start_ms"])
                    break
            if cold_ms is not None:
                break
        model_proof = _adb_model_proof(self.adb_runner, serial, model_path)
        commands.append({"action": "model_proof", **model_proof})
        return {"ok": True, "cold_start_ms": cold_ms, "repeats": reps,
                "peak_memory_mb": None, "backend": "adb_device", "commands": commands,
                "device_facts": device, "model_proof": model_proof}


class LocalLlamaServerRunner:
    """Local llama-server benchmark runner (CPU proxy or explicitly available local target)."""

    def __init__(self, server_bin, model_path, *, threads=None, ctx_size=2048, ngl=0, port=None):
        self.server_bin = str(server_bin)
        self.model_path = str(model_path)
        self.threads = int(threads or os.environ.get("R48R49_LLAMA_THREADS", "4"))
        self.ctx_size = int(ctx_size)
        self.ngl = int(ngl)
        self.port = port

    def benchmark(self, probe_items, device=None, *, descriptor=None, budget=None, repeats=3, cold_start=True):
        from transformers import AutoTokenizer
        base_tok = AutoTokenizer.from_pretrained(str(M.BASE18), local_files_only=True)
        entries = []
        for it in probe_items:
            rendered = base_tok.apply_chat_template(
                [{"role": "user", "content": M.build_prompt_text(it["direction"], it["source"])}],
                add_generation_prompt=True, tokenize=False)
            entries.append((it, rendered, int(it.get("budget") or 96)))
        rt = LlamaServerRuntime(self.server_bin, self.model_path, threads=self.threads,
                                ctx_size=self.ctx_size, ngl=self.ngl, port=self.port)
        start = rt.start()
        commands = [start.get("command")]
        reps = []
        try:
            for r in range(int(repeats)):
                recs = []
                for it, rendered, cap in entries:
                    out = rt.complete(rendered, cap)
                    recs.append({"id": it["id"], "translation": out["text"],
                                 "first_token_ms": out["first_token_ms"], "total_ms": out["total_ms"],
                                 "tokens": out["tokens"], "capped": not out.get("stopped", False),
                                 "peak_mem_mb": rt.peak_mb})
                reps.append({"repeat": r + 1, "records": recs})
            peak = rt.peak_mb
            load_ms = start.get("load_ms")
        finally:
            stop = rt.stop()
        if peak is None:
            peak = stop.get("peak_mb")
        model_proof = None
        try:
            mp = Path(self.model_path)
            if mp.is_file():
                model_proof = {"path": str(self.model_path), "sha256": C.sha256_file(mp),
                               "size": mp.stat().st_size}
        except OSError:
            model_proof = None
        return {"ok": True, "cold_start_ms": load_ms if cold_start else load_ms,
                "repeats": reps, "peak_memory_mb": peak, "backend": "local-llama-server",
                "commands": commands, "device_facts": device, "model_proof": model_proof}


# =========================================================================== R49C07 model binding helpers
def _norm_lock_path(path):
    if path is None:
        return None
    try:
        return str(Path(path).expanduser().resolve())
    except Exception:
        return os.path.normpath(str(path))


def _validate_device_hash_proof(proof, expected_path, locked_sha, locked_size, *, local=False):
    problems = []
    detail = {"expected_path": expected_path, "expected_sha256": locked_sha,
              "expected_size": locked_size, "proof": proof, "path": None, "sha256": None, "size": None}
    if not isinstance(proof, dict) or not proof:
        return False, ["device_hash_proof_missing"], detail
    path = (proof.get("path") or proof.get("remote_path") or proof.get("model_path")
            or proof.get("device_path") or proof.get("device_model_path"))
    sha = proof.get("sha256") or proof.get("model_sha256") or proof.get("artifact_sha256")
    size = (proof.get("size") if proof.get("size") is not None else
            proof.get("bytes") if proof.get("bytes") is not None else
            proof.get("model_size") if proof.get("model_size") is not None else
            proof.get("artifact_size"))
    detail["path"] = path
    detail["sha256"] = sha
    detail["size"] = size
    if not path:
        problems.append("device_hash_proof_path_missing")
    elif local:
        if _norm_lock_path(path) != _norm_lock_path(expected_path):
            problems.append("device_hash_proof_path_mismatch")
    elif str(path).strip() != str(expected_path).strip():
        problems.append("device_hash_proof_path_mismatch")
    if not sha:
        problems.append("device_hash_proof_sha256_missing")
    elif str(sha).lower() != str(locked_sha).lower():
        problems.append("device_hash_proof_sha256_mismatch")
    if size is None:
        problems.append("device_hash_proof_size_missing")
    else:
        try:
            if int(size) != int(locked_size):
                problems.append("device_hash_proof_size_mismatch")
        except (TypeError, ValueError):
            problems.append("device_hash_proof_size_invalid")
    return not problems, problems, detail


def validate_device_model_binding(q4_info, discovery, proof=None) -> dict:
    """Bind the benchmarked model to the locked Q4 artifact (local path match or remote mapping + proof)."""
    problems = []
    out = {
        "ok": False, "problems": problems, "mode": None,
        "locked_artifact": {
            "path": q4_info.get("q4_path"), "sha256": q4_info.get("q4_sha256"),
            "size": q4_info.get("q4_size"),
        },
        "local_artifact": {"path": None, "sha256": None, "size": None, "ok": False},
        "descriptor_model_path": None, "transport": None, "mapping": None,
        "device_proof": proof, "device_proof_ok": False, "device_proof_detail": None,
    }
    locked_path = q4_info.get("q4_path")
    locked_sha = q4_info.get("q4_sha256")
    locked_size = q4_info.get("q4_size")
    if not locked_path or not locked_sha:
        problems.append("locked_q4_artifact_identity_missing")
        return out
    lp = Path(locked_path)
    if not lp.is_file():
        problems.append("locked_q4_file_missing")
        return out
    actual_sha = C.sha256_file(lp)
    actual_size = lp.stat().st_size
    out["local_artifact"] = {"path": str(lp), "sha256": actual_sha, "size": actual_size, "ok": False}
    if actual_sha.lower() != str(locked_sha).lower():
        problems.append("locked_q4_local_sha256_mismatch")
    size_source = "declared"
    if locked_size is None:
        size_source = "derived_from_verified_local_file"
        locked_size = actual_size
        out["locked_artifact"]["size"] = actual_size
    elif int(locked_size) != actual_size:
        problems.append("locked_q4_local_size_mismatch")
    out["locked_artifact"]["size_source"] = size_source
    if not problems:
        out["local_artifact"]["ok"] = True
    if problems:
        return out
    discovery = discovery if isinstance(discovery, dict) else {}
    descriptor = discovery.get("descriptor") if isinstance(discovery.get("descriptor"), dict) else {}
    runtime = descriptor.get("runtime") if isinstance(descriptor.get("runtime"), dict) else {}
    model_path = runtime.get("model_path") or descriptor.get("model_path")
    transport = discovery.get("transport") or descriptor.get("transport") or runtime.get("transport") or "adb"
    mapping = (descriptor.get("model_binding") or runtime.get("model_binding")
               or descriptor.get("device_model_binding") or runtime.get("device_model_binding")
               or descriptor.get("model_mapping") or runtime.get("model_mapping") or {})
    if not isinstance(mapping, dict):
        mapping = {}
    if not mapping:
        for src in (descriptor, runtime):
            if not isinstance(src, dict):
                continue
            remote = src.get("remote_model_path") or src.get("device_model_path")
            local = src.get("local_model_path") or src.get("source_model_path")
            sha_v = src.get("model_sha256") or src.get("artifact_sha256")
            size_v = (src.get("model_size") if src.get("model_size") is not None
                      else src.get("artifact_size"))
            if remote is None and (sha_v or size_v is not None):
                remote = src.get("model_path")
            if remote or local or sha_v or size_v is not None:
                mapping = {"remote_path": remote, "local_path": local,
                           "sha256": sha_v, "size": size_v}
                break
    out["descriptor_model_path"] = model_path
    out["transport"] = transport
    out["mapping"] = mapping or None
    if not model_path:
        problems.append("descriptor_model_path_missing")
        return out
    locked_res = _norm_lock_path(lp)
    if _norm_lock_path(model_path) == locked_res:
        out["mode"] = "local_path_match"
        if proof is not None:
            pok, pprobs, pdetail = _validate_device_hash_proof(
                proof, model_path, locked_sha, locked_size, local=True)
            out["device_proof_ok"] = pok
            out["device_proof_detail"] = pdetail
            problems.extend(pprobs)
        out["ok"] = not problems
        return out
    # Remote or different local path: explicit mapping + SHA/size + device-side hash proof required.
    out["mode"] = "remote_mapping"
    if not mapping:
        problems.append("descriptor_model_path_mismatch_no_binding")
        return out
    remote_path = (mapping.get("remote_path") or mapping.get("device_path")
                   or mapping.get("device_model_path") or mapping.get("remote_model_path")
                   or mapping.get("path"))
    local_path = (mapping.get("local_path") or mapping.get("local_artifact_path")
                  or mapping.get("local_model_path") or mapping.get("source_path")
                  or mapping.get("source_model_path"))
    map_sha = (mapping.get("sha256") or mapping.get("model_sha256")
               or mapping.get("artifact_sha256") or mapping.get("q4_sha256"))
    map_size = (mapping.get("size") if mapping.get("size") is not None else
                mapping.get("bytes") if mapping.get("bytes") is not None else
                mapping.get("model_size") if mapping.get("model_size") is not None else
                mapping.get("artifact_size") if mapping.get("artifact_size") is not None else
                mapping.get("q4_size"))
    if not remote_path:
        problems.append("model_binding_remote_path_missing")
    elif str(remote_path).strip() != str(model_path).strip():
        problems.append("model_binding_remote_path_mismatch")
    out["local_path_bound"] = None
    if local_path:
        if _norm_lock_path(local_path) == locked_res:
            out["local_path_bound"] = "resolved_path"
        else:
            lp2 = Path(local_path)
            if lp2.is_file() and C.sha256_file(lp2).lower() == str(locked_sha).lower() \
                    and lp2.stat().st_size == actual_size:
                out["local_path_bound"] = "sha_size_copy"
            else:
                problems.append("model_binding_local_path_mismatch")
    else:
        out["local_path_bound"] = "sha_size_only"
    if not map_sha:
        problems.append("model_binding_sha256_missing")
    elif str(map_sha).lower() != str(locked_sha).lower():
        problems.append("model_binding_sha256_mismatch")
    if map_size is None:
        problems.append("model_binding_size_missing")
    else:
        try:
            if int(map_size) != actual_size:
                problems.append("model_binding_size_mismatch")
        except (TypeError, ValueError):
            problems.append("model_binding_size_invalid")
    if proof is not None:
        pok, pprobs, pdetail = _validate_device_hash_proof(
            proof, remote_path or model_path, locked_sha, actual_size, local=False)
        out["device_proof_ok"] = pok
        out["device_proof_detail"] = pdetail
        problems.extend(pprobs)
    else:
        problems.append("device_hash_proof_missing")
    out["ok"] = not problems
    return out


# =========================================================================== R49C07 helpers
def _q4_candidate_artifact(q4):
    cand = ((q4.get("roles") or {}).get("candidate") or {})
    info = {"model": cand.get("model"), "vocab": cand.get("vocab"),
            "q4_path": None, "q4_sha256": None, "q4_size": None}
    quant = cand.get("quantization") or {}
    gg = quant.get("gguf") or {}
    q4g = gg.get("q4_gguf") or cand.get("q4_gguf") or q4.get("q4_gguf") or {}
    if isinstance(q4g, dict):
        info["q4_path"] = q4g.get("path")
        info["q4_sha256"] = q4g.get("sha256")
        info["q4_size"] = q4g.get("size")
    elif isinstance(q4g, str):
        info["q4_path"] = q4g
    if info["model"] is None:
        locked = (q4.get("input_identity") or {}).get("locked_candidate") or {}
        if isinstance(locked, dict):
            info["model"] = locked.get("model")
    dev = cand.get("dev_regression") or {}
    float_path = cand.get("float_records")
    float_sha = cand.get("float_records_sha256")
    if not float_path:
        dirs = ((dev.get("float") or {}).get("directions") or {})
        if dirs:
            first = next(iter(dirs.values()))
            float_path = first.get("records_path")
    info.update({"float_records_path": float_path, "float_records_sha256": float_sha})
    return info


def _load_float_baseline(ctx, q4_doc, q4_info):
    injected = getattr(ctx, "float_baseline_records", None)
    if injected is not None:
        return injected, {"source": "injected"}
    path = q4_info.get("float_records_path")
    expected_sha = q4_info.get("float_records_sha256")
    if not path:
        return None, {"source": "none", "reason": "no_float_records_path_in_q4"}
    p = Path(path)
    if not p.is_file():
        return None, {"source": "q4_artifact", "reason": "float_records_missing", "path": str(p)}
    actual = C.sha256_file(p)
    if expected_sha and actual != expected_sha:
        return None, {"source": "q4_artifact", "reason": "float_records_sha256_mismatch",
                      "path": str(p), "expected": expected_sha, "actual": actual}
    try:
        return C.read_jsonl(p), {"source": "q4_artifact", "path": str(p), "sha256": actual}
    except Exception as exc:
        return None, {"source": "q4_artifact", "reason": f"float_records_unreadable:{exc}"}


def _cpu_proxy_block(ctx, probe, baseline_records, q4_info, protocol):
    label = "CPU_PROXY_NOT_TARGET_DEVICE"
    runner = getattr(ctx, "cpu_proxy_runner", None)
    if runner is None:
        return {"status": "NOT_RUN", "label": label, "counts_toward_device_pass": False,
                "device_class": "cpu_proxy", "reason": "no_local_cpu_proxy_runtime_injected"}
    if not probe or not probe.get("items"):
        return {"status": "NOT_RUN", "label": label, "counts_toward_device_pass": False,
                "device_class": "cpu_proxy", "reason": "no_probe_items"}
    repeats = int(protocol.get("repeats", 3))
    try:
        bench = runner.benchmark(probe["items"], None, budget=getattr(ctx, "device_budget", None),
                                 repeats=repeats, cold_start=True)
    except Exception as exc:
        return {"status": "FAILED", "label": label, "counts_toward_device_pass": False,
                "device_class": "cpu_proxy", "reason": f"{type(exc).__name__}:{exc}"}
    validated = validate_benchmark_result(bench, probe["items"], repeats)
    if not validated["ok"]:
        return {"status": "BLOCKED", "label": label, "counts_toward_device_pass": False,
                "device_class": "cpu_proxy", "problems": validated["problems"],
                "validation": validated}
    metrics = summarize_benchmark(validated)
    device_records = next(iter(validated["repeats"]), {})
    records = [device_records[rid] for rid in sorted(device_records)]
    crit = summarize_device_critical_facts(probe["items"], records, baseline_records)
    return {
        "status": "DONE", "label": label, "counts_toward_device_pass": False,
        "device_class": "cpu_proxy", "backend": validated.get("backend"),
        "metrics": metrics, "critical_facts": crit,
        "deterministic_outputs": validated.get("deterministic_outputs"),
        "note": "CPU proxy is reported separately and never grants target-device qualification",
    }


# =========================================================================== R49C07
def task_R49C07(ctx):
    """Target-device acceptance: cold start, peak memory, first-token/full-sentence latency, critical facts."""
    q4, err = _safe_done_json(ctx, "R49G11", "q4.json")
    if q4 is None:
        doc = {"schema": DEVICE_SCHEMA, "task": "R49C07", "status": "BLOCKED",
               "reason": err, "verification": "UNVERIFIED_MISSING_Q4_ARTIFACT",
               "passes": False, "device_available": False, "time_utc": C.now_utc()}
        ctx.write_json("device.json", doc)
        return {"status": "BLOCKED", "note": err}
    if q4.get("passes") is not True:
        doc = {"schema": DEVICE_SCHEMA, "task": "R49C07", "status": "BLOCKED",
               "reason": "R49G11 q4.json does not pass; device gate requires a verified Q4 candidate",
               "verification": "UNVERIFIED_Q4_NOT_PASSED", "q4_status": q4.get("status"),
               "q4_verification": q4.get("verification"), "passes": False,
               "device_available": False, "time_utc": C.now_utc()}
        ctx.write_json("device.json", doc)
        return {"status": "BLOCKED", "note": "q4.json not passing"}
    try:
        fp = ctx.done_json("R49C06", "fp-gate.json")
    except Exception:
        fp = None
    q4_info = _q4_candidate_artifact(q4)
    discovery = _resolve_device_discovery(ctx)
    device_available = bool(discovery.get("device_available"))
    protocol = discovery.get("protocol") or (discovery.get("descriptor") or {}).get("protocol") or {}
    repeats = int(getattr(ctx, "device_repeats", None) or protocol.get("repeats", 3))
    min_items = int(getattr(ctx, "min_device_probe_items", None) or protocol.get("min_probe_items", 64))
    budget = discovery.get("budget") or getattr(ctx, "device_budget", None)
    dev_rows = getattr(ctx, "dev_rows", None)
    if dev_rows is None and device_available:
        try:
            dev_rows = M.load_dev900()
        except Exception as exc:
            doc = {"schema": DEVICE_SCHEMA, "task": "R49C07", "status": "UNVERIFIED",
                   "verification": "UNVERIFIED_NO_DEV_PROBE_ROWS",
                   "reason": f"device probe rows unavailable: {type(exc).__name__}: {exc}",
                   "q4_candidate": q4_info, "device_discovery": {k: discovery.get(k) for k in (
                       "device_available", "source", "reason", "detail", "device", "budget")},
                   "passes": False, "device_available": device_available,
                   "time_utc": C.now_utc()}
            ctx.write_json("device.json", doc)
            return {"status": "BLOCKED", "note": "device probe rows unavailable",
                    "metrics": {"passes": False, "device_available": True}}
    probe = build_device_probe_items(dev_rows, min_items=min_items,
                                     default_budget=protocol.get("max_new_tokens")) if dev_rows else None
    baseline_records, baseline_meta = _load_float_baseline(ctx, q4, q4_info)
    if not device_available:
        cpu_proxy = _cpu_proxy_block(ctx, probe, baseline_records, q4_info, protocol)
        doc = {
            "schema": DEVICE_SCHEMA, "task": "R49C07", "status": "DONE",
            "device_status": "UNVERIFIED_NO_TARGET_DEVICE",
            "detail": "UNVERIFIED_NO_TARGET_DEVICE",
            "verification": "UNVERIFIED_NO_TARGET_DEVICE",
            "passes": False, "device_available": False,
            "reason": "no real target device descriptor/adb or explicitly available local target; CPU proxy is separate and not a device pass",
            "q4_candidate": q4_info,
            "device_discovery": {k: discovery.get(k) for k in (
                "device_available", "verified", "source", "reason", "detail", "device",
                "descriptor_path", "descriptor_sha256", "budget", "protocol", "probe")},
            "protocol": {"repeats": repeats, "min_probe_items": min_items,
                         "minimum_required_by_protocol": 64,
                         "greedy": True, "seed": 47, "paid_api_used": False, "external_apis": []},
            "eval_set": probe,
            "float_baseline": baseline_meta,
            "cpu_proxy": cpu_proxy,
            "measurements": None, "critical_facts": None, "budget_checks": None,
            "evidence": {"outputs_path": None, "outputs_sha256": None},
            "limitations": ["no target device available; cold start/peak memory/latency not measured on device",
                            "CPU proxy cannot grant target-device qualification"],
            "time_utc": C.now_utc(),
        }
        ctx.write_json("device.json", doc)
        return {"status": "DONE",
                "note": "target device unverified (UNVERIFIED_NO_TARGET_DEVICE); never counted as pass",
                "metrics": {"passes": False, "device_available": False,
                            "device_status": "UNVERIFIED_NO_TARGET_DEVICE",
                            "cpu_proxy_status": cpu_proxy.get("status")}}

    # real target device path
    if probe is None or not probe.get("items"):
        doc = {"schema": DEVICE_SCHEMA, "task": "R49C07", "status": "UNVERIFIED",
               "verification": "UNVERIFIED_NO_PROBE_ROWS", "reason": "no valid dev probe rows",
               "passes": False, "device_available": True, "q4_candidate": q4_info,
               "device_discovery": {k: discovery.get(k) for k in ("device_available", "source", "device")},
               "time_utc": C.now_utc()}
        ctx.write_json("device.json", doc)
        return {"status": "BLOCKED", "note": "no probe rows", "metrics": {"passes": False, "device_available": True}}
    if not isinstance(budget, dict) or not budget:
        doc = {"schema": DEVICE_SCHEMA, "task": "R49C07", "status": "UNVERIFIED",
               "verification": "UNVERIFIED_DEVICE_BUDGET_MISSING",
               "reason": "target device admitted without resource budget; cannot verify pre-locked budget",
               "passes": False, "device_available": True, "q4_candidate": q4_info,
               "device_discovery": {k: discovery.get(k) for k in ("device_available", "source", "device")},
               "eval_set": probe, "time_utc": C.now_utc()}
        ctx.write_json("device.json", doc)
        return {"status": "BLOCKED", "note": "device budget missing",
                "metrics": {"passes": False, "device_available": True}}

    binding_pre = validate_device_model_binding(q4_info, discovery, proof=None)
    pre_problems = [p for p in binding_pre["problems"] if p != "device_hash_proof_missing"]
    if pre_problems:
        doc = {"schema": DEVICE_SCHEMA, "task": "R49C07", "status": "BLOCKED",
               "verification": "UNVERIFIED_DEVICE_MODEL_BINDING",
               "reason": "device descriptor does not bind benchmarked model to locked Q4 artifact: "
                         + ",".join(pre_problems[:10]),
               "problems": pre_problems, "model_binding": binding_pre,
               "passes": False, "device_available": True, "q4_candidate": q4_info,
               "device_discovery": {k: discovery.get(k) for k in ("device_available", "source", "device")},
               "eval_set": probe, "time_utc": C.now_utc()}
        ctx.write_json("device.json", doc)
        return {"status": "BLOCKED", "note": doc["reason"],
                "metrics": {"passes": False, "device_available": True, "model_binding_ok": False}}

    runner = getattr(ctx, "device_runner", None)
    if runner is None:
        descriptor = discovery.get("descriptor") or {}
        runtime = (descriptor.get("runtime") or {}) if isinstance(descriptor, dict) else {}
        transport = discovery.get("transport") or descriptor.get("transport") or "adb"
        try:
            if transport == "adb":
                runner = AdbDeviceRunner(adb_runner=getattr(ctx, "adb_runner", None))
            else:
                server_bin = runtime.get("server_bin") or runtime.get("binary") or runtime.get("command")
                model_path = runtime.get("model_path") or descriptor.get("model_path")
                if not (server_bin and model_path):
                    raise RuntimeError("local_target_runtime_binary_or_model_missing")
                runner = LocalLlamaServerRunner(server_bin, model_path,
                                                threads=runtime.get("threads"),
                                                ctx_size=runtime.get("ctx_size", 2048))
        except Exception as exc:
            doc = {"schema": DEVICE_SCHEMA, "task": "R49C07", "status": "UNVERIFIED",
                   "verification": "UNVERIFIED_NO_DEVICE_RUNNER",
                   "reason": f"device runner unavailable: {type(exc).__name__}: {exc}",
                   "passes": False, "device_available": True, "q4_candidate": q4_info,
                   "device_discovery": {k: discovery.get(k) for k in ("device_available", "source", "device")},
                   "eval_set": probe, "time_utc": C.now_utc()}
            ctx.write_json("device.json", doc)
            return {"status": "BLOCKED", "note": doc["reason"],
                    "metrics": {"passes": False, "device_available": True}}
    if not callable(getattr(runner, "benchmark", None)):
        doc = {"schema": DEVICE_SCHEMA, "task": "R49C07", "status": "BLOCKED",
               "verification": "UNVERIFIED_DEVICE_RUNNER_CONTRACT",
               "reason": "device runner lacks benchmark()", "passes": False,
               "device_available": True, "time_utc": C.now_utc()}
        ctx.write_json("device.json", doc)
        return {"status": "BLOCKED", "note": doc["reason"]}
    try:
        bench = runner.benchmark(probe["items"], discovery.get("device") or {},
                                 descriptor=discovery.get("descriptor"), budget=budget,
                                 repeats=repeats, cold_start=True)
    except Exception as exc:
        doc = {"schema": DEVICE_SCHEMA, "task": "R49C07", "status": "FAILED",
               "verification": "UNVERIFIED_DEVICE_RUNNER_FAILED",
               "reason": f"device benchmark failed: {type(exc).__name__}: {exc}",
               "passes": False, "device_available": True, "q4_candidate": q4_info,
               "device_discovery": {k: discovery.get(k) for k in ("device_available", "source", "device")},
               "eval_set": probe, "time_utc": C.now_utc()}
        ctx.write_json("device.json", doc)
        return {"status": "FAILED", "note": doc["reason"],
                "metrics": {"passes": False, "device_available": True}}
    validated = validate_benchmark_result(bench, probe["items"], repeats)
    if not validated["ok"]:
        doc = {"schema": DEVICE_SCHEMA, "task": "R49C07", "status": "FAILED",
               "verification": "UNVERIFIED_DEVICE_BENCHMARK_INVALID",
               "reason": "device benchmark result invalid: " + ",".join(validated["problems"][:10]),
               "problems": validated["problems"], "passes": False, "device_available": True,
               "q4_candidate": q4_info, "eval_set": probe,
               "device_discovery": {k: discovery.get(k) for k in ("device_available", "source", "device")},
               "time_utc": C.now_utc()}
        ctx.write_json("device.json", doc)
        return {"status": "FAILED", "note": doc["reason"],
                "metrics": {"passes": False, "device_available": True}}
    binding = validate_device_model_binding(q4_info, discovery, proof=validated.get("model_proof"))
    if not binding["ok"]:
        doc = {"schema": DEVICE_SCHEMA, "task": "R49C07", "status": "BLOCKED",
               "verification": "UNVERIFIED_DEVICE_MODEL_BINDING",
               "reason": "benchmarked model does not match locked Q4 artifact: "
                         + ",".join(binding["problems"][:10]),
               "problems": binding["problems"], "model_binding": binding,
               "device_proof": validated.get("model_proof"),
               "passes": False, "device_available": True, "q4_candidate": q4_info,
               "eval_set": probe,
               "device_discovery": {k: discovery.get(k) for k in ("device_available", "source", "device")},
               "time_utc": C.now_utc()}
        ctx.write_json("device.json", doc)
        return {"status": "BLOCKED", "note": doc["reason"],
                "metrics": {"passes": False, "device_available": True, "model_binding_ok": False}}
    metrics = summarize_benchmark(validated)
    first_rep = next(iter(validated["repeats"]), {})
    device_records = [first_rep[rid] for rid in sorted(first_rep)]
    output_path = _work_path(ctx, "device_outputs.jsonl")
    output_sha = _write_jsonl(output_path, device_records)
    _register_file(ctx, output_path, "device_outputs.jsonl")
    crit = summarize_device_critical_facts(probe["items"], device_records, baseline_records)
    budget_checks = check_device_budget(metrics, budget)
    cpu_proxy = _cpu_proxy_block(ctx, probe, baseline_records, q4_info, protocol)
    problems = []
    if not probe.get("complete"):
        problems.append("probe_set_incomplete")
    if not validated.get("deterministic_outputs"):
        problems.append("non_deterministic_repeats")
    if not crit.get("baseline_available"):
        problems.append("float_baseline_unavailable")
    if crit.get("new_critical_count", 0) != 0:
        problems.append("new_critical_errors")
    if crit.get("device_missing_ids"):
        problems.append("missing_device_outputs")
    if not budget_checks.get("ok"):
        problems.extend(budget_checks.get("problems", []))
    passes = bool(probe.get("complete") and validated.get("deterministic_outputs")
                  and crit.get("baseline_available") and crit.get("new_critical_count") == 0
                  and not crit.get("device_missing_ids") and budget_checks.get("ok")
                  and binding.get("ok") and q4_info.get("model") and q4_info.get("q4_path"))
    status = "DONE"
    device_status = "VERIFIED_TARGET_DEVICE" if passes else "MEASURED_NOT_PASSING"
    doc = {
        "schema": DEVICE_SCHEMA, "task": "R49C07", "status": status,
        "device_status": device_status,
        "detail": "VERIFIED_TARGET_DEVICE" if passes else "MEASURED_NOT_PASSING",
        "verification": "VERIFIED_DEVICE_COLD_PEAK_LATENCY_FACTS" if passes else "MEASURED_TARGET_DEVICE_REQUIREMENTS_NOT_MET",
        "passes": passes, "device_available": True,
        "problems": problems,
        "reason": "all device acceptance requirements met" if passes else "device measured but acceptance requirements not met",
        "q4_candidate": q4_info,
        "model_binding": binding,
        "device_proof": validated.get("model_proof"),
        "locked_fp_gate_present": fp is not None,
        "device_discovery": {k: discovery.get(k) for k in (
            "device_available", "verified", "source", "descriptor_path", "descriptor_sha256",
            "transport", "device", "probe", "device_facts")},
        "descriptor": discovery.get("descriptor"),
        "budget": budget,
        "protocol": {
            "repeats": repeats, "min_probe_items": min_items, "expected_min_probe_items": 64,
            "greedy": True, "seed": 47, "max_new_tokens": protocol.get("max_new_tokens", 96),
            "cold_start_measured": True,
            "paid_api_used": False, "external_apis": [],
        },
        "eval_set": {k: probe.get(k) for k in (
            "n_items", "requested_min", "shortfall", "fact_categories", "directions",
            "categories_ok", "directions_ok", "complete", "sha256")},
        "measurements": metrics,
        "measurement_repeats": repeats,
        "critical_facts": crit,
        "float_baseline": baseline_meta,
        "budget_checks": budget_checks,
        "cpu_proxy": cpu_proxy,
        "evidence": {"outputs_path": str(output_path), "outputs_sha256": output_sha,
                     "commands": validated.get("commands"), "backend": validated.get("backend")},
        "limitations": ["rule-based critical-fact screening; non-expert",
                        "CPU proxy is labelled separately and never counted as device pass",
                        "same device float vs Q4 measured against locked float dev records where available"],
        "time_utc": C.now_utc(),
    }
    ctx.write_json("device.json", doc)
    return {"status": status,
            "note": f"device acceptance {device_status}; passes={passes}; cold_start={metrics.get('cold_start_ms')}ms; peak={metrics.get('peak_memory_mb')}MB",
            "metrics": {"passes": passes, "device_available": True, "device_status": device_status,
                        "new_critical": crit.get("new_critical_count"),
                        "budget_ok": budget_checks.get("ok"),
                        "cpu_proxy_status": cpu_proxy.get("status")}}
