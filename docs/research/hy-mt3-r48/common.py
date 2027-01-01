#!/usr/bin/env python3
"""Shared pure-stdlib helpers for the Hy-MT3 R48/R49 research package.

Kept import-light (no torch / transformers) so unit tests and CPU-only
integrity checks run on both the workstation and the V100 host.
Model / tokenizer / GPU code lives in modeling.py.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import random
import re
from pathlib import Path

PLAN_SHA = "b61fbaff6ce3ce3a485fc218a00b12d734eade60"
PLANNING_BRANCH = "docs/hy-mt3-r48-r49-plan"
UPSTREAM_PR = 143
PLANNING_PR = 144
R47_BASE_SHA = "38e7b7f36d2a7f279e38dd79d2fdd09beab2b476"
DEFAULT_PRIVATE_ROOT = "~/.cache/mt-pruning/r48-r49-v1"
RANK_UNIT_COST = 62464

MY_DIGITS = "၀၁၂၃၄၅၆၇၈၉"
CN_NUM = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CURRENCIES = ["缅元", "缅币", "泰铢", "美元", "人民币", "欧元", "卢比", "日元", "卢布", "基普", "元", "铢"]
UNITS = ["分钟", "小时", "天", "年", "个月", "秒", "周", "千克", "公斤", "克", "公里", "千米", "米", "升", "斤", "美元"]
CUR_MY = ["ကျပ်", "ဘတ်", "ဒေါ်လာ", "ယွမ်", "ယူရို", "ရူပီး", "ယန်း", "ရူဘယ်"]
UNIT_MY = ["မိနစ်", "နာရီ", "ရက်", "နှစ်", "လ", "စက္ကန့်", "ကီလိုဂရမ်", "မီတာ", "လီတာ", "ကီလိုမီတာ"]
NEG_ZH = ["不", "没", "未", "无", "别", "勿"]
NEG_MY = ["မ", "မဟုတ်", "မရှိ"]


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json_atomic(path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        text = json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    except TypeError:
        text = json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=False) + "\n"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_file(path)


def write_text_atomic(path, text: str) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_file(path)


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def append_jsonl_fsync(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------- integrity helpers
def verify_artifacts(manifest: dict, base_dir) -> tuple[bool, list[dict]]:
    """manifest: {name: sha256}; returns (ok, mismatches)."""
    base = Path(base_dir)
    bad = []
    for name, expected in manifest.items():
        p = base / name
        if not p.is_file():
            bad.append({"file": name, "reason": "missing", "expected": expected})
            continue
        actual = sha256_file(p)
        if actual != expected:
            bad.append({"file": name, "reason": "sha256_mismatch", "expected": expected, "actual": actual})
    return (not bad), bad


def check_offset_roundtrip(src: str, old_ids: list[int], old_offsets: list[tuple[int, int]],
                           new_ids: list[int], new_offsets: list[tuple[int, int]],
                           decode_old, decode_new, allow_cross_boundary_skips: bool = True) -> dict:
    """Verify tokenization span alignment for R48C04 / R49C01.

    * decodes of both tokenizations must equal the source text (round-trip)
    * offsets must be monotonic, non-decreasing start/end, within source bounds
    * reports tokens whose decoded span crosses a word boundary (skipped and disclosed)
    * mismatch (roundtrip failure / non-monotonic offsets) is an integrity error
    """
    problems = []
    if len(old_ids) != len(old_offsets) or len(new_ids) != len(new_offsets):
        problems.append("offset_length_mismatch")
    if decode_old(old_ids) != src:
        problems.append("old_roundtrip_mismatch")
    if decode_new(new_ids) != src:
        problems.append("new_roundtrip_mismatch")

    def valid_offsets(offs):
        # byte-level BPE offsets on Myanmar/combining marks can overlap; starts must be non-decreasing
        prev_a = -1
        for a, b in offs:
            if not (0 <= a <= b <= len(src) + 1):
                return False
            if a == b:
                continue  # special / zero-width tokens
            if a < prev_a:
                return False
            prev_a = a
        return True

    if not valid_offsets(old_offsets):
        problems.append("old_offsets_non_monotonic")
    if not valid_offsets(new_offsets):
        problems.append("new_offsets_non_monotonic")
    skipped_cross = []
    for i, (a, b) in enumerate(new_offsets):
        if a <= 0 or b >= len(src):
            continue
        if src[a - 1].isspace() != src[b - 1].isspace() and src[a].isspace() != src[b]:
            skipped_cross.append(i)
    coverage = 1.0
    if src:
        covered = set()
        for a, b in new_offsets:
            for j in range(max(0, a), min(len(src), b)):
                covered.add(j)
        coverage = len(covered) / len(src)
    return {"ok": not problems, "problems": problems, "skipped_cross_boundary": skipped_cross,
            "coverage": coverage, "old_tokens": len(old_ids), "new_tokens": len(new_ids)}


def old_rows_unchanged(before: list[float] | str, after: list[float] | str, eps: float = 0.0) -> tuple[bool, dict]:
    """R49 old-row freeze check: exact hash or max abs delta on embedding old rows."""
    if isinstance(before, str) and isinstance(after, str):
        return before == after, {"before": before, "after": after}
    if len(before) != len(after):
        return False, {"reason": "length_mismatch", "before": len(before), "after": len(after)}
    mx = max((abs(a - b) for a, b in zip(before, after)), default=0.0)
    return mx <= eps, {"max_abs_delta": mx, "tolerance": eps}


def allocate_rank_units(n_layers_or_k: int, total_units: int = 256):
    """Distribute equal rank units without importing the GPU training stack."""
    k = int(n_layers_or_k)
    if k <= 0:
        return []
    base, rem = divmod(total_units, k)
    return [base + (1 if i < rem else 0) for i in range(k)]


def fixed_denominator_summary(items: dict, expected_n: int, direction: str = "all") -> dict:
    """Bidirectional fixed denominator accounting.

    items: {id: {direction, comet?, chrf?, failed?, truncated?, missing?}}
    A missing/failed/truncated item stays in the denominator and is counted
    as a non-score (worst-case pairing).  Never silently shrink the denominator.
    """
    per_dir = {}
    dirs = sorted({v.get("direction", "?") for v in items.values()}) or [direction]
    for d in dirs:
        rows = [v for v in items.values() if v.get("direction", d) == d]
        n = expected_n
        present = len(rows)
        failed = sum(1 for r in rows if r.get("failed"))
        truncated = sum(1 for r in rows if r.get("truncated"))
        missing = max(0, n - present)
        scored = [r for r in rows if (not r.get("failed")) and (not r.get("truncated")) and r.get("comet") is not None]
        comet_mean = (sum(r["comet"] for r in scored) / n) if n else None
        chrf_mean = (sum(r.get("chrf", 0.0) for r in scored) / n) if n else None
        per_dir[d] = {"expected": n, "present": present, "missing": missing, "failed": failed,
                      "truncated": truncated, "scored": len(scored),
                      "comet_fixed_denominator_mean": comet_mean,
                      "chrfpp_fixed_denominator_mean": chrf_mean}
    if len(per_dir) == 1:
        return list(per_dir.values())[0]
    return {"directions": per_dir,
            "comet_fixed_denominator_mean": sum(v["comet_fixed_denominator_mean"] or 0 for v in per_dir.values()) / len(per_dir)}


def paired_bootstrap_family(diffs_by_family: dict, n_boot: int = 10000, seed: int = 47) -> dict:
    """Paired bootstrap over semantic families (not sentences; seeds are not independent sentences)."""
    fams = [k for k, v in sorted(diffs_by_family.items()) if v]
    vals = []
    for k in fams:
        xs = [float(x) for x in diffs_by_family[k] if x is not None]
        if xs:
            vals.append(xs)
    if not vals:
        return {"n_families": 0, "n_items": 0, "mean": None, "lo": None, "hi": None, "n_boot": n_boot}
    flat = [x for xs in vals for x in xs]
    mean = sum(flat) / len(flat)
    rng = random.Random(seed)
    idxs = [rng.randrange(len(vals)) for _ in range(n_boot * len(vals))]
    means = []
    # simple cluster bootstrap; python-level is fine at <= 10k x ~450
    for b in range(n_boot):
        acc = 0.0
        cnt = 0
        base = b * len(vals)
        for j in range(len(vals)):
            xs = vals[idxs[base + j]]
            acc += sum(xs)
            cnt += len(xs)
        means.append(acc / cnt)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return {"n_families": len(vals), "n_items": len(flat), "mean": mean, "lo": lo, "hi": hi, "n_boot": n_boot}


def family_bootstrap_mean_ci(items: list[dict], value_key: str = "comet", n_boot: int = 10000, seed: int = 47) -> dict:
    """items: [{family, <value_key>}], cluster bootstrap by family with fixed item denominator."""
    groups = {}
    for it in items:
        groups.setdefault(it.get("family") or it.get("id"), []).append(float(it.get(value_key, 0.0)))
    return paired_bootstrap_family(groups, n_boot=n_boot, seed=seed)


def difference_bootstrap_by_family(cand: list[dict], ref: list[dict], key: str = "comet",
                                   n_boot: int = 10000, seed: int = 47) -> dict:
    """Paired family bootstrap of (candidate - reference) keyed by id.

    Both sides use the same fixed id set; missing items contribute a worst-case
    penalty (cand=0, ref=scored mean or 0) rather than being dropped.
    """
    cmap = {x["id"]: x for x in cand}
    rmap = {x["id"]: x for x in ref}
    ids = sorted(set(cmap) | set(rmap))
    groups = {}
    for i in ids:
        c = cmap.get(i, {})
        r = rmap.get(i, {})
        cv = 0.0 if (c.get("failed") or c.get("truncated") or c.get("missing")) else float(c.get(key, 0.0) or 0.0)
        rv = 0.0 if (r.get("failed") or r.get("truncated") or r.get("missing")) else float(r.get(key, 0.0) or 0.0)
        fam = c.get("family") or r.get("family") or i
        groups.setdefault(fam, []).append(cv - rv)
    out = paired_bootstrap_family(groups, n_boot=n_boot, seed=seed)
    out["ids"] = len(ids)
    return out


# --------------------------------------------------------------------------- critical-fact screening
def _my_to_arabic(s: str) -> str:
    return "".join(str(MY_DIGITS.index(ch)) if ch in MY_DIGITS else ch for ch in s)


def cn2num_simple(s: str) -> str:
    return re.sub(r"[零一二两三四五六七八九十百]+", lambda m: str(_cn_int(m.group())), s)


def _cn_int(run: str) -> int:
    total = section = digit = 0
    for ch in run:
        v = CN_NUM.get(ch)
        if v is not None:
            digit = v
        elif ch == "十":
            section += (digit or 1) * 10
            digit = 0
        elif ch == "百":
            section += (digit or 1) * 100
            digit = 0
    return total + section + digit


def extract_facts(text: str, lang: str) -> dict:
    """Rule-based critical fact signature for screening (NOT human semantics).

    lang = 'zh' for Chinese text, 'my' for Burmese text.
    Returns numbers (sorted normalized), currencies, units, negation polarity.
    """
    if lang == "my":
        nums = sorted(re.findall(r"\d+", _my_to_arabic(text).replace(",", "")))
        cur = sorted({c for c in CUR_MY if c in text})
        uni = sorted({u for u in UNIT_MY if u in text})
        neg = any(n in text for n in NEG_MY if n != "မ") or bool(re.search(r"မ.*?(?:ဘူး|ပါ)", text))
        return {"numbers": nums, "currencies": cur, "units": uni, "negation": neg}
    t = cn2num_simple(text.replace(",", ""))
    nums = sorted(re.findall(r"\d+", t))
    cur = sorted({c for c in CURRENCIES if c in text})
    uni = sorted({u for u in UNITS if u in text})
    neg = any(n in text for n in NEG_ZH)
    return {"numbers": nums, "currencies": cur, "units": uni, "negation": neg}


def critical_error(ref: str, hyp: str, direction: str, truncated: bool = False) -> dict:
    """Compare hypothesis fact signature with reference fact signature."""
    rlang, hlang = ("my", "my") if direction == "zh-my" else ("zh", "zh")
    rf = extract_facts(ref, rlang)
    hf = extract_facts(hyp, hlang)
    issues = []
    if truncated:
        issues.append("truncated")
    if rf["numbers"] != hf["numbers"]:
        issues.append("numbers")
    if set(rf["currencies"]) - set(hf["currencies"]):
        issues.append("currency_missing")
    if set(rf["currencies"]) != set(hf["currencies"]) and set(hf["currencies"]) - set(rf["currencies"]):
        issues.append("currency_added")
    if set(rf["units"]) - set(hf["units"]):
        issues.append("unit_missing")
    if rf["negation"] != hf["negation"]:
        issues.append("negation")
    # ambiguity: reference contains no extractable facts
    ambiguous = not (rf["numbers"] or rf["currencies"] or rf["units"] or rf["negation"])
    return {"critical": bool(issues), "issues": issues, "ref_facts": rf, "hyp_facts": hf,
            "ambiguous": bool(ambiguous), "truncated": bool(truncated),
            "method": "rule_based_screening_v1"}


# --------------------------------------------------------------------------- LoRA initialization identity
INIT_IDENTITY_SCHEMA = "hy-mt3-lora-init-v1"
INIT_METHOD = "seed_before_lora: random.seed + torch.manual_seed + torch.cuda.manual_seed_all before peft.get_peft_model"


def lora_init_digest(items) -> tuple[str, int, int]:
    """Canonical SHA-256 over (name, shape, dtype, raw-bytes) tensor entries.

    `items` is an iterable of (name, shape, dtype, raw_bytes).  Sorting by name
    makes the digest independent of container order; identical seeded weights
    yield identical digests across processes.
    """
    h = hashlib.sha256()
    count = 0
    params = 0
    for name, shape, dtype, raw in sorted(items, key=lambda x: str(x[0])):
        raw = bytes(raw or b"")
        h.update(str(name).encode("utf-8"))
        h.update(b"\0")
        h.update(json.dumps(list(shape), separators=(",", ":")).encode("ascii"))
        h.update(b"\0")
        h.update(str(dtype).encode("utf-8"))
        h.update(b"\0")
        h.update(len(raw).to_bytes(8, "big"))
        h.update(raw)
        count += 1
        params += len(raw)
    return h.hexdigest(), count, params


def make_init_identity(seed: int, spec, tensor_items, *, total_params=None, method=INIT_METHOD) -> dict:
    digest, count, raw_bytes = lora_init_digest(tensor_items)
    return {
        "schema": INIT_IDENTITY_SCHEMA,
        "seed": int(seed),
        "method": method,
        "seeded_before_lora": True,
        "spec_digest": sha256_obj(spec),
        "digest": digest,
        "tensor_count": int(count),
        "total_params": int(total_params if total_params is not None else raw_bytes // 2),
        "digest_scope": "all trainable lora_ tensors sorted by name (name,shape,dtype,raw bytes)",
    }


def validate_init_identity(record, seed: int, spec) -> dict:
    """Fail-closed check of a recorded LoRA initialization identity."""
    problems = []
    if not isinstance(record, dict):
        return {"ok": False, "problems": ["init_identity_missing"]}
    if record.get("schema") != INIT_IDENTITY_SCHEMA:
        problems.append("schema_mismatch")
    if record.get("seed") != int(seed):
        problems.append("seed_mismatch")
    if record.get("seeded_before_lora") is not True:
        problems.append("not_seeded_before_lora")
    method = str(record.get("method", ""))
    if "manual_seed" not in method or "before" not in method:
        problems.append("method_missing_manual_seed_order")
    if record.get("spec_digest") != sha256_obj(spec):
        problems.append("spec_mismatch")
    digest = str(record.get("digest") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        problems.append("digest_missing")
    if not isinstance(record.get("tensor_count"), int) or record.get("tensor_count", 0) <= 0:
        problems.append("empty_tensor_set")
    if not isinstance(record.get("total_params"), int) or record.get("total_params", 0) <= 0:
        problems.append("empty_param_count")
    return {"ok": not problems, "problems": problems}
