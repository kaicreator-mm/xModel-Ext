"""A77 frozen scorer (offline reimplementation), R47.15.

Two tiers, mirroring the published R47.13/R47.14 description in
docs/research/hy-mt3-r47-dag.md:

* strict tier  — old rule: Arabic digits only, exact unit/currency word adjacency.
* v3 tier      — same numbers bound to the same unit/currency, conservative
                 synonyms allowed, Chinese numerals (十七 / 二百六十三) recognised.

Honesty note: the *authoritative* R47.14 v3 rule and the exact 31-item pending
rule live inside the private A73 scorer (R47-HyMT3-A73-A76.zip). This module is
a documented reimplementation (``pending_rule = "reimpl_v1"``) used for offline
tests and for the offline audit path; when the package is available the audit
compares package-reported numbers against this reimplementation and reports any
divergence instead of silently preferring one side.

Sets scored offline: cross / diagnostic (four-field), correction, retain.
action and dev are NOT scored offline (authoritative rule not available).
"""
from __future__ import annotations

import re
from typing import Any, Iterable

SCORER_VERSION = "a77-v3-reimpl-1"
PENDING_RULE = "reimpl_v1"

# Conservative synonym lists, carried over verbatim from R47.13 score.py.
SYN: dict[str, list[str]] = {
    "缅元": ["缅元", "缅币", "基亚", "缅甸元"],
    "泰铢": ["泰铢", "泰币", "铢"],
    "美元": ["美元", "美金", "美圆"],
    "人民币": ["人民币", "元", "RMB"],
    "欧元": ["欧元", "欧圆"],
    "卢比": ["卢比"],
    "日元": ["日元", "日圆", "日币"],
    "卢布": ["卢布"],
    "分钟": ["分钟", "分"],
    "小时": ["小时", "钟头"],
    "天": ["天", "日"],
    "年": ["年"],
}

CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}
CN_ALL = set(CN_DIGITS) | set(CN_UNITS)
CN_RE = re.compile(f"[{''.join(sorted(CN_ALL))}]+")
ARABIC_RE = re.compile(r"[0-9]+")
NEG_MARKERS = ("不是", "并非", "不是…是", "没有", "不对")
ASSERT_MARKERS = ("是", "而是", "为")

NOT_SCORED = {
    "action": "authoritative action rule lives in private package; not invented offline",
    "dev": "real dev translations need chrF++ + human protocol; not run offline",
}


def cn_to_int(s: str) -> int | None:
    """Parse a Chinese numeral run (0..9999 style: 十七, 二百六十三)."""
    if not s or any(c not in CN_ALL for c in s):
        return None
    total, section, num = 0, 0, 0
    for ch in s:
        if ch in CN_DIGITS:
            num = CN_DIGITS[ch]
        else:
            unit = CN_UNITS[ch]
            section += (num if num else 1) * unit
            num = 0
    total = section + num
    return total


def int_to_cn(n: int) -> str:
    """Canonical Chinese numeral for 0..9999 (used for binding probes)."""
    if n < 0 or n > 9999:
        return str(n)
    if n == 0:
        return "零"
    digits = "零一二三四五六七八九"
    units = ["", "十", "百", "千"]
    out = []
    for pos in range(3, -1, -1):
        d = (n // (10 ** pos)) % 10
        if d == 0:
            if out and out[-1] != "零":
                out.append("零")
        else:
            if not (pos == 1 and d == 1 and n < 100):
                out.append(digits[d])
            out.append(units[pos])
    s = "".join(out)
    return s.rstrip("零") or "零"


def clean(text: str) -> str:
    """Drop spaces and commas, as the R47.13 scorer did."""
    return re.sub(r"[,\s]", "", text or "")


def extract_numbers(text: str) -> list[str]:
    """All numbers in reading order as canonical decimal strings.

    Arabic runs are taken as-is; Chinese numeral runs are parsed to decimal.
    A run that does not parse cleanly is skipped (never guessed).
    """
    out: list[str] = []
    for m in ARABIC_RE.finditer(text):
        out.append(str(int(m.group(0))))
    cn_spans = []
    for m in CN_RE.finditer(text):
        v = cn_to_int(m.group(0))
        if v is not None:
            cn_spans.append((m.start(), m.end(), str(v)))
    merged = [(m.start(), m.end(), m.group(0), "ar") for m in ARABIC_RE.finditer(text)]
    merged += [(a, b, v, "cn") for a, b, v in cn_spans]
    merged.sort(key=lambda t: t[0])
    return [v for _, _, v, _ in merged]


def _value_forms(val: int | str) -> list[str]:
    s = str(val)
    forms = [s]
    try:
        forms.append(int_to_cn(int(s)))
    except (TypeError, ValueError):
        pass
    return [f for f in forms if f]


def _bound(text: str, val: int | str, terms: Iterable[str]) -> list[str]:
    """Terms adjacent to `val` (either side), with digit/CJK numeral boundaries."""
    hits = []
    for term in terms:
        for form in _value_forms(val):
            if re.search(rf"(?<![0-9]){re.escape(form)}(?![0-9]){re.escape(term)}", text):
                hits.append(term)
                continue
            if re.search(rf"{re.escape(term)}(?<![0-9]){re.escape(form)}(?![0-9])", text):
                hits.append(term)
    return sorted(set(hits))


def _cn_bounded(text: str, form: str) -> bool:
    if form.isdigit():
        return bool(re.search(rf"(?<![0-9]){re.escape(form)}(?![0-9])", text))
    return bool(re.search(
        rf"(?<![\d{''.join(sorted(CN_ALL))}]){re.escape(form)}(?![\d{''.join(sorted(CN_ALL))}])",
        text))


def judge(item: dict, text: str, truncated: bool = False,
          base_output: str | None = None) -> dict:
    """Judge one (item, output). Returns dict with tier verdicts and tags."""
    it_set = item.get("set")
    res: dict[str, Any] = {
        "set": it_set, "strict": False, "v3": False, "pending": False,
        "tags": [], "scored": True, "reason": "",
    }
    if it_set in NOT_SCORED:
        res.update(scored=False, reason=NOT_SCORED[it_set])
        return res
    if truncated:
        res["tags"] = ["truncated"]
        return res
    if it_set == "retain":
        same = text == base_output
        res["strict"] = res["v3"] = same
        if not same:
            res["tags"] = ["retain_changed"]
        return res
    if it_set == "correction":
        return _judge_correction(item, text, res)
    if it_set in ("cross", "diagnostic"):
        has_dur = item.get("dur") is not None and bool(item.get("unit"))
        has_amt = item.get("amt") is not None and bool(item.get("cur"))
        if has_dur and has_amt:
            return _judge_cross(item, text, res)
        if has_dur or has_amt:
            return _judge_partial(item, text, res, has_dur, has_amt)
        res.update(scored=False, reason="diagnostic item carries no scorable fact offline")
        return res
    res.update(scored=False, reason=f"unknown set {it_set!r}")
    return res


def _judge_partial(item: dict, text: str, res: dict, has_dur: bool, has_amt: bool) -> dict:
    """Diagnostic items carrying a single fact (duration-only / amount-only)."""
    yy = clean(text)
    nums = extract_numbers(yy)
    tags: list[str] = []
    strict_parts: list[bool] = []
    v3_parts: list[bool] = []
    if has_dur:
        d, u = str(item["dur"]), item["unit"]
        dur_bound = bool(_bound(yy, d, SYN.get(u, [u])))
        present = str(d) in nums
        strict_parts.append(f"{d}{u}" in yy and present)
        v3_parts.append(dur_bound and present)
        if not dur_bound:
            tags.append(f"unit_missing:{u}")
    if has_amt:
        a, c = str(item["amt"]), item["cur"]
        amt_bound = bool(_bound(yy, a, SYN.get(c, [c])))
        present = str(a) in nums
        strict_parts.append(f"{a}{c}" in yy and present)
        v3_parts.append(amt_bound and present)
        if not amt_bound:
            tags.append(f"amount_missing:{a}{c}")
    if not nums:
        tags.append("numbers")
    res.update(strict=all(strict_parts), v3=all(v3_parts), pending=False, tags=tags)
    return res


def _judge_cross(item: dict, text: str, res: dict) -> dict:
    d, u, a, c = str(item["dur"]), item["unit"], str(item["amt"]), item["cur"]
    yy = clean(text)
    nums = extract_numbers(yy)
    nums_ok = sorted(nums) == sorted([d, a])

    dur_hits = _bound(yy, d, SYN.get(u, [u]))
    amt_hits = _bound(yy, a, SYN.get(c, [c]))
    dur_bound, amt_bound = bool(dur_hits), bool(amt_hits)

    # strict tier: Arabic digits only, exact term adjacency (R47.13 rule)
    strict = nums_ok and f"{d}{u}" in yy and f"{a}{c}" in yy

    v3 = nums_ok and dur_bound and amt_bound

    tags: list[str] = []
    if not nums_ok:
        tags.append("numbers")
    if not dur_bound:
        other = [x for x in SYN if x != u and _bound(yy, d, SYN[x])]
        if other:
            tags.append(f"unit:{u}>{other[0]}")
        else:
            tags.append(f"unit_missing:{u}")
    if not amt_bound:
        other = [x for x in SYN if x != c and _bound(yy, a, SYN[x])]
        if other:
            tags.append(f"currency:{c}>{other[0]}")
        else:
            tags.append(f"amount_missing:{a}{c}")

    pending = False
    if not strict and not v3:
        # reimpl_v1 ambiguity probes (documented, deterministic)
        wrong_dur = [x for x in SYN if x != u and _bound(yy, d, SYN[x])]
        wrong_amt = [x for x in SYN if x != c and _bound(yy, a, SYN[x])]
        if wrong_dur and wrong_amt and dur_hits and amt_hits:
            pending, _ = True, tags.append("swap_ambiguous")
        if dur_hits and len(dur_hits) > 1:
            pending, _ = True, tags.append("double_bind_dur")
        if amt_hits and len(amt_hits) > 1:
            pending, _ = True, tags.append("double_bind_amt")
        if any(m in yy for m in NEG_MARKERS) and dur_hits and amt_hits:
            pending, _ = True, tags.append("negation_ambiguous")
        # number multiset correct but no binding at all and a candidate term exists
        if nums_ok and not dur_bound and not amt_bound:
            cand = [x for x in SYN if _cn_bounded(yy, x) or any(
                _cn_bounded(yy, f) for f in SYN[x])]
            if cand:
                pending, _ = True, tags.append("term_present_unbound")

    res.update(strict=strict, v3=v3, pending=pending, tags=tags)
    return res


def _judge_correction(item: dict, text: str, res: dict) -> dict:
    n = str(item["n"])
    reject, expect = item["reject"], item["expect"]
    yy = clean(text)
    nums = extract_numbers(yy)
    # every number present must be n (n appears in both the negated and the
    # asserted clause); at least one must be there
    nums_ok = bool(nums) and all(x == n for x in nums)

    reject_terms = SYN.get(reject, [reject])
    expect_terms = SYN.get(expect, [expect])

    def bound(term_list: list[str]) -> bool:
        return any(_bound(yy, n, [t]) for t in term_list)

    neg_idx = -1
    for marker in ("不是", "并非"):
        neg_idx = yy.find(marker)
        if neg_idx >= 0:
            neg_marker = marker
            break
    else:
        neg_marker = ""
    assert_idx = -1
    if neg_idx >= 0:
        for marker in ("是", "而是"):
            i = yy.find(marker, neg_idx + len(neg_marker))
            if i >= 0:
                assert_idx = i
                break

    neg = neg_idx >= 0
    reject_present = any(t in yy for t in reject_terms)
    expect_present = any(t in yy for t in expect_terms)

    # clause-structured check: reject term bound to n BEFORE the assertion,
    # expect term bound to n AFTER it (Arabic or Chinese numerals, synonyms ok)
    clause_ok = False
    if neg and assert_idx >= 0:
        before = yy[neg_idx + len(neg_marker):assert_idx]
        after = yy[assert_idx + 1:]
        reject_clause = any(t in before for t in reject_terms) and _bound(before, n, reject_terms)
        expect_clause = any(t in after for t in expect_terms) and _bound(after, n, expect_terms)
        clause_ok = bool(reject_clause and expect_clause)

    # strict (R47.13 pattern, Arabic n only): 不是{n}{reject}，是{n}{expect}
    strict = bool(
        n.isdigit()
        and re.fullmatch(
            rf"(?:这)?不是{n}{re.escape(reject)}[，。]?(?:而)?是{n}{re.escape(expect)}[。！]?",
            yy)
    )
    # v3: numbers all equal n, clause structure holds with synonyms + CN numerals
    v3 = nums_ok and clause_ok

    tags: list[str] = []
    pending = False
    if not strict and not v3:
        if nums_ok and reject_present and expect_present and not neg:
            pending, _ = True, tags.append("correction_markers_missing")
        if nums_ok and neg and reject_present and not expect_present:
            tags.append("expect_missing")
        if not nums_ok:
            tags.append("numbers")
        if neg and assert_idx < 0:
            tags.append("assert_marker_missing")
    res.update(strict=strict, v3=v3, pending=pending, tags=tags)
    return res


def score_all(items: list[dict], outputs: dict[str, dict[str, str]],
              truncated: dict[str, list[str]] | None = None) -> dict:
    """outputs: {item_id: {method: text}}; truncated: {method: [item_id]}."""
    truncated = truncated or {}
    methods = sorted({m for row in outputs.values() for m in row})
    per = {m: dict(strict=0, v3=0, pending=0, truncated=0, scored=0) for m in methods}
    unscored: dict[str, str] = dict(NOT_SCORED)
    pending_cells = 0
    scored_cells = 0
    for it in items:
        iid = it["id"]
        row = outputs.get(iid, {})
        for m in methods:
            text = row.get(m, "")
            trunc = m in truncated and iid in truncated[m]
            v = judge(it, text, trunc, base_output=row.get("base"))
            if not v["scored"]:
                unscored.setdefault(it.get("set", "?"), v["reason"])
                continue
            scored_cells += 1
            per[m]["scored"] += 1
            if v["strict"]:
                per[m]["strict"] += 1
            if v["v3"]:
                per[m]["v3"] += 1
            if v["pending"]:
                per[m]["pending"] += 1
                pending_cells += 1
            if trunc:
                per[m]["truncated"] += 1
    return {
        "scorer_version": SCORER_VERSION,
        "pending_rule": PENDING_RULE,
        "per_method": per,
        "scored_cells": scored_cells,
        "pending_cells": pending_cells,
        "unscored_sets": unscored,
    }
