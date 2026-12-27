"""Native directional evaluation and exact matched-arm comparison.

Scores and declared receipts are not data admission or authenticated service evidence.
"""
from dataclasses import dataclass
from collections import Counter
from math import isfinite
from random import Random
from typing import Callable
from ..contracts import (DatasetManifest, EvaluationProtocol, EvaluationReport,
                         SelectionReceipt, TeacherQualificationReceipt, MatchedBudgetPlan,
                         TrainingReceipt, ComparisonReport, digest, canonical, loads,
                         record_identity, require, DIRECTIONS)
from ..contracts.identity import sha256
from ..contracts.directional import DirectionSetContract

ROLES = {"DEV_SELECTION", "INDEPENDENT_EVAL", "RETENTION"}
COMPLETE = {"COMPLETE", "EOS"}
STATUSES = COMPLETE | {"LENGTH", "FAILED", "UNKNOWN", "CANCELLED", "BLOCKED"}
SEVERE = {"SEVERE", "CLEAR", "UNKNOWN"}
SEVERITY_LABELS = SEVERE | {"DISPUTED"}
BLIND_READ_SOURCES = {"HUMAN_BLIND", "READER_AGENT_BLIND", "TEACHER_SELF_REVIEW"}
SEMANTIC_STATUSES = frozenset({"REVIEWED", "PENDING_REVIEW", "DEGRADED"})
INCOMPLETE_MARKERS = frozenset({"ADJUDICATION_MISSING", "ADJUDICATION_INCOMPLETE",
                               "ADJUDICATION_DISPUTED", "OUTPUTS_INCOMPLETE"})
INTERVAL_METHOD = "FAMILY_CLUSTER_BOOTSTRAP_PERCENTILE"
PAIRED_INTERVAL_METHOD = "PAIRED_FAMILY_CLUSTER_BOOTSTRAP_PERCENTILE"
PINNED_SACREBLEU_VERSION = "2.6.0"


@dataclass(frozen=True, slots=True)
class Scored:
    receipt: EvaluationReport
    report_json: str

    def __post_init__(self):
        report = loads(self.report_json)
        require(canonical(report).decode() == self.report_json, "noncanonical report")
        require(digest(report) == self.receipt.result_digest, "score report digest mismatch")
        for field in ("namespace", "role", "protocol_digest", "model_digest", "manifest_digest"):
            require(report[field] == getattr(self.receipt, field), "score identity mismatch")

    @property
    def report(self):
        return loads(self.report_json)


def _finite(x):
    return type(x) in (int, float) and isfinite(x)


def _chrfpp_metric():
    """Pinned chrF++ metric with explicit version and private-API capability guard.

    Family bootstrap uses CHRF._extract_corpus_statistics and
    CHRF._compute_score_from_stats. Any version drift from pyproject/requirements.lock
    (sacrebleu==2.6.0), missing/non-callable private method, or failed behavioral
    probe raises ContractError (ValueError) before computing scores or intervals.
    Not cached: runtime monkeypatching or environment drift must fail immediately.
    """
    import sacrebleu
    from sacrebleu.metrics import CHRF
    require(getattr(sacrebleu, "__version__", None) == PINNED_SACREBLEU_VERSION,
            "sacrebleu version mismatch for pinned chrF++ statistics")
    for name in ("_extract_corpus_statistics", "_compute_score_from_stats"):
        require(callable(getattr(CHRF, name, None)), "sacrebleu CHRF private statistics API missing")
    metric = CHRF(char_order=6, word_order=2, beta=2, lowercase=False)
    ok = False
    try:
        stats = metric._extract_corpus_statistics(["ab", ""], [["ab", "cd"]])
        width = 3 * (metric.char_order + metric.word_order)
        if (isinstance(stats, list) and len(stats) == 2 and
                all(isinstance(s, (list, tuple)) and len(s) == width and all(_finite(v) for v in s)
                    for s in stats)):
            s_exact = getattr(metric._compute_score_from_stats(stats[0]), "score", None)
            s_empty = getattr(metric._compute_score_from_stats(stats[1]), "score", None)
            ok = _finite(s_exact) and _finite(s_empty) and s_exact == 100.0 and s_empty == 0.0
    except Exception:
        ok = False
    require(ok, "sacrebleu CHRF private statistics capability probe failed")
    return metric


def reference_complete(d):
    """Explicit reference-coverage proof; absent/unknown keys fail closed (never default 0/n)."""
    if type(d) is not dict:
        return False
    n, mc, rc = d.get("n"), d.get("missing_reference_count"), d.get("reference_count")
    return (type(n) is int and n > 0 and type(mc) is int and mc == 0
            and type(rc) is int and rc == n)


def _percentile(ordered, q):
    """Linear-interpolated percentile over a non-empty sorted sequence."""
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    v = ordered[lo] * (1.0 - (pos - lo)) + ordered[hi] * (pos - lo)
    return 0.0 if v == 0 else v


def _interval_summary(point, replicates, confidence):
    ordered = sorted(replicates)
    tail = (1.0 - confidence) / 2.0
    p = 0.0 if point == 0 else point
    return {"point": p, "low": _percentile(ordered, tail),
            "high": _percentile(ordered, 1.0 - tail)}


def _blind_read_block(blind_read, has_labels):
    """Declared reader provenance and its limits; never raw reviewer text."""
    if blind_read is None:
        source, blinded = ("UNDECLARED" if has_labels else "NONE"), False
    else:
        require(type(blind_read) is dict and set(blind_read) <= {"source", "blinded"},
                "invalid blind_read provenance keys")
        source, blinded = blind_read.get("source"), blind_read.get("blinded")
        require(source in BLIND_READ_SOURCES and type(blinded) is bool,
                "invalid blind_read source or blinded flag")
    if source == "READER_AGENT_BLIND":
        limitation = "READER_AGENT_BLIND_READ_NOT_INDEPENDENT_HUMAN_CERTIFICATION"
    elif source == "TEACHER_SELF_REVIEW":
        limitation = "TEACHER_SELF_REVIEW_NOT_INDEPENDENT_OR_BLIND"
    elif source == "HUMAN_BLIND":
        limitation = ("DECLARED_HUMAN_BLIND_NOT_SERVICE_AUTHENTICATED" if blinded
                      else "HUMAN_BLIND_DECLARED_NOT_BLINDED")
    elif source == "UNDECLARED":
        limitation = "LABELS_WITHOUT_DECLARED_BLIND_READ_PROVENANCE"
    else:
        limitation = "NO_SEMANTIC_ADJUDICATION_PROVIDED"
    return {"source": source, "blinded": blinded,
            "independent_human_reader": source == "HUMAN_BLIND" and blinded,
            "independent_human_certification": False,
            "authenticity": "DECLARED_NOT_AUTHENTICATED", "limitation": limitation}


def _semantic_fields(n, complete, severe, disputed, adjudicated):
    """Deterministic semantic status and machine-readable incomplete markers."""
    adjudication_complete = adjudicated == n and n > 0
    if severe > 0:
        status = "DEGRADED"
    elif not adjudication_complete or disputed > 0:
        status = "PENDING_REVIEW"
    else:
        status = "REVIEWED"
    markers = []
    if adjudicated == 0:
        markers.append("ADJUDICATION_MISSING")
    elif not adjudication_complete:
        markers.append("ADJUDICATION_INCOMPLETE")
    if disputed > 0:
        markers.append("ADJUDICATION_DISPUTED")
    if complete < n:
        markers.append("OUTPUTS_INCOMPLETE")
    return {"disputed_count": disputed,
            "disputed_rate": disputed / n if adjudication_complete else None,
            "unadjudicated_count": n - adjudicated,
            "adjudication_complete": adjudication_complete,
            "semantic_status": status, "incomplete_markers": markers}


def _family_intervals(metric, group, raw_stats, strict_stats, raw_sents, strict_sents,
                      raw_score, strict_score, resamples, seed, confidence=0.95):
    """Deterministic family-cluster bootstrap; returns aggregate intervals only.

    Missing/failed outputs stay in the fixed row denominator via strict empty-hypothesis
    statistics. Family members are ordered canonically by id so float sums and RNG
    draws do not depend on input row order. Raw texts and replicate arrays are never returned.
    """
    n = len(group)
    fam_names = sorted({r["group"] for r in group})
    fam_index = {g: i for i, g in enumerate(fam_names)}
    k = len(fam_names)
    width = len(strict_stats[0])
    fam_n = [0] * k
    fam_raw = [[0] * width for _ in range(k)]
    fam_strict = [[0] * width for _ in range(k)]
    fam_raw_sent = [0.0] * k
    fam_strict_sent = [0.0] * k
    for i in sorted(range(n), key=lambda j: (group[j]["group"], group[j]["id"])):
        fi = fam_index[group[i]["group"]]
        fam_n[fi] += 1
        fam_raw_sent[fi] += raw_sents[i]
        fam_strict_sent[fi] += strict_sents[i]
        rr, rs = raw_stats[i], strict_stats[i]
        fr, fs = fam_raw[fi], fam_strict[fi]
        for j in range(width):
            fr[j] += int(rr[j])
            fs[j] += int(rs[j])
    point_raw_sm = sum(fam_raw_sent) / n
    point_strict_sm = sum(fam_strict_sent) / n
    if resamples == 0:
        return point_raw_sm, point_strict_sm, None
    rng = Random(seed)
    reps = {"raw_chrfpp": [], "strict_chrfpp": [],
            "raw_chrfpp_sentence_mean": [], "strict_chrfpp_sentence_mean": []}
    for _ in range(resamples):
        draws = [rng.randrange(k) for _ in range(k)]
        rt, st = [0] * width, [0] * width
        m_rows, rs_sum, ss_sum = 0, 0.0, 0.0
        for d in draws:
            m_rows += fam_n[d]
            rs_sum += fam_raw_sent[d]
            ss_sum += fam_strict_sent[d]
            fr, fs = fam_raw[d], fam_strict[d]
            for j in range(width):
                rt[j] += fr[j]
                st[j] += fs[j]
        reps["raw_chrfpp"].append(metric._compute_score_from_stats(rt).score)
        reps["strict_chrfpp"].append(metric._compute_score_from_stats(st).score)
        reps["raw_chrfpp_sentence_mean"].append(rs_sum / m_rows)
        reps["strict_chrfpp_sentence_mean"].append(ss_sum / m_rows)
    points = {"raw_chrfpp": raw_score, "strict_chrfpp": strict_score,
              "raw_chrfpp_sentence_mean": point_raw_sm,
              "strict_chrfpp_sentence_mean": point_strict_sm}
    intervals = {"method": INTERVAL_METHOD, "confidence": confidence,
                 "resamples": resamples, "seed": seed, "family_count": k, "n": n}
    for name in points:
        intervals[name] = _interval_summary(points[name], reps[name], confidence)
    return point_raw_sm, point_strict_sm, intervals


def paired_family_intervals(base_items, cand_items, *, point_corpus, point_sentence,
                            resamples=1000, seed=0, confidence=0.95):
    """Paired family-cluster bootstrap of candidate-minus-baseline chrF++ deltas.

    base_items/cand_items carry only {"id", "group", "chrfpp_stats"} (integer n-gram
    statistics, never text). Only aggregate delta intervals and counts are returned.
    """
    require(type(resamples) is int and resamples > 0, "positive resample count required")
    require(type(seed) is int and 0 <= seed < 2**32, "invalid bootstrap seed")
    _finite(confidence)
    require(0 < confidence < 1 and len(base_items) == len(cand_items) and bool(base_items),
            "paired bootstrap denominator mismatch")
    bmap = {x["id"]: x for x in base_items}
    cmap = {x["id"]: x for x in cand_items}
    require(len(bmap) == len(base_items) and set(bmap) == set(cmap), "paired id mismatch")
    for i in bmap:
        require(bmap[i]["group"] == cmap[i]["group"], "paired family mismatch")
    metric = _chrfpp_metric()
    fam_names = sorted({x["group"] for x in base_items})
    fids = {g: sorted(i for i in bmap if bmap[i]["group"] == g) for g in fam_names}
    k = len(fam_names)
    width = len(next(iter(bmap.values()))["chrfpp_stats"])
    require(width == 3 * (metric.char_order + metric.word_order) and
            all(len(x["chrfpp_stats"]) == width and len(cmap[i]["chrfpp_stats"]) == width
                for i, x in bmap.items()),
            "chrfpp statistics width mismatch with pinned metric")
    fam_n, fam_b, fam_c, fam_bs, fam_cs = [], [], [], [], []
    for g in fam_names:
        ids = fids[g]
        bn, cn = [0] * width, [0] * width
        bs_sum, cs_sum = 0.0, 0.0
        for i in ids:
            bst, cst = bmap[i]["chrfpp_stats"], cmap[i]["chrfpp_stats"]
            bs_sum += metric._compute_score_from_stats(bst).score
            cs_sum += metric._compute_score_from_stats(cst).score
            for j in range(width):
                bn[j] += int(bst[j])
                cn[j] += int(cst[j])
        fam_n.append(len(ids)); fam_b.append(bn); fam_c.append(cn)
        fam_bs.append(bs_sum); fam_cs.append(cs_sum)
    rng = Random(seed)
    dc_reps, ds_reps = [], []
    for _ in range(resamples):
        draws = [rng.randrange(k) for _ in range(k)]
        bt, ct = [0] * width, [0] * width
        m_rows, bs_sum, cs_sum = 0, 0.0, 0.0
        for d in draws:
            m_rows += fam_n[d]
            bs_sum += fam_bs[d]
            cs_sum += fam_cs[d]
            fb, fc = fam_b[d], fam_c[d]
            for j in range(width):
                bt[j] += fb[j]
                ct[j] += fc[j]
        dc_reps.append(metric._compute_score_from_stats(ct).score -
                       metric._compute_score_from_stats(bt).score)
        ds_reps.append(cs_sum / m_rows - bs_sum / m_rows)
    return {"method": PAIRED_INTERVAL_METHOD, "confidence": confidence,
            "resamples": resamples, "seed": seed, "family_count": k, "n": len(base_items),
            "delta_chrfpp": _interval_summary(point_corpus, dc_reps, confidence),
            "delta_sentence_chrfpp": _interval_summary(point_sentence, ds_reps, confidence)}


def development_gate(bd, cd, *, budget_matched=False):
    """Aggregate direction development screen; never an adoption or training grant.

    budget_matched defaults to False (unverified). Only an outer comparison that
    actually verified training budgets (compare_data_arms) may pass True; a bare
    matched-evaluation pair (compare_pair, training_budget_matched=False) passes False.
    Requires explicit reference_complete fields (absent/unknown keys fail closed),
    fixed matching denominators with complete candidate outputs, positive corpus and
    sentence-mean chrF++ gains without sentence-positive/corpus-negative divergence,
    no length-cap or severe/disputed increase, and completed non-degraded semantics.
    """
    require(type(budget_matched) is bool, "budget_matched flag must be bool")
    reasons = []
    if not budget_matched:
        reasons.append("BUDGET_MISMATCH")
    if not (reference_complete(bd) and reference_complete(cd)):
        reasons.append("MISSING_REFERENCE")
    n_b, n_c = bd.get("n"), cd.get("n")
    if type(n_b) is not int or type(n_c) is not int or n_b <= 0 or n_c != n_b:
        reasons.append("DENOMINATOR_MISMATCH")
    comp = cd.get("complete")
    if type(comp) is not int or type(n_c) is not int or comp != n_c:
        reasons.append("CANDIDATE_OUTPUTS_INCOMPLETE")
    b_c, c_c = bd.get("strict_chrfpp"), cd.get("strict_chrfpp")
    dc = (c_c - b_c) if (_finite(b_c) and _finite(c_c)) else None
    bs, cs = bd.get("strict_chrfpp_sentence_mean"), cd.get("strict_chrfpp_sentence_mean")
    ds = (cs - bs) if (_finite(bs) and _finite(cs)) else None
    if ds is not None and dc is not None and ds > 0 and dc < 0:
        reasons.append("SENTENCE_POSITIVE_CORPUS_NEGATIVE")
    if dc is None or dc <= 0:
        reasons.append("CORPUS_CHRFPP_NOT_IMPROVED")
    if ds is None or ds <= 0:
        reasons.append("SENTENCE_MEAN_NOT_IMPROVED")
    if cd.get("length_cap_rate", 0) > bd.get("length_cap_rate", 0):
        reasons.append("LENGTH_CAP_INCREASED")
    csem = cd.get("semantic_status", "PENDING_REVIEW")
    if csem == "DEGRADED":
        reasons.append("SEMANTIC_DEGRADED")
    elif csem != "REVIEWED":
        reasons.append("SEMANTIC_PENDING_REVIEW")
    if cd.get("severe_count", 0) > bd.get("severe_count", 0) and "SEMANTIC_DEGRADED" not in reasons:
        reasons.append("SEVERE_COUNT_INCREASED")
    if (cd.get("disputed_count", 0) > bd.get("disputed_count", 0)
            and "SEMANTIC_PENDING_REVIEW" not in reasons and "SEMANTIC_DEGRADED" not in reasons):
        reasons.append("DISPUTED_INCREASED")
    return {"passed": not reasons, "reasons": reasons}


def protocol_for(role, specification):
    require(role in ROLES and isinstance(specification, dict) and specification, "evaluation specification required")
    return EvaluationProtocol(digest({"role": role, "specification": specification}), role)


def _slice_summary(metric, char, group, by_id, severe_labels, flags_by_id):
    """Aggregate summary for a domain slice with the same metric key names as directions."""
    strict, targets = [], []
    statuses, flags = Counter(), Counter()
    severe = disputed = adjudicated = complete = length_cap = 0
    latency, tokens, peaks = [], [], []
    for r in group:
        o = by_id.get(r["id"], {"id": r["id"], "text": "", "status": "MISSING"})
        valid = o["status"] in COMPLETE and bool(o["text"].strip())
        complete += int(valid)
        statuses[o["status"] if valid or o["status"] not in COMPLETE else "EMPTY"] += 1
        length_cap += int(o["status"] == "LENGTH")
        label = severe_labels.get(r["id"], "UNKNOWN")
        adjudicated += int(label != "UNKNOWN")
        severe += int(label == "SEVERE")
        disputed += int(label == "DISPUTED")
        for name, flag in flags_by_id.get(r["id"], {}).items():
            flags[name] += int(flag)
        for k, target in (("latency_ms", latency), ("generated_tokens", tokens),
                          ("peak_vram_bytes", peaks)):
            if o.get(k) is not None:
                target.append(o[k])
        strict.append(o["text"] if valid else "")
        targets.append(r["target"])
    n = len(group)
    strict_sents = [metric.sentence_score(strict[i], [targets[i]]).score for i in range(n)]
    return {"n": n, "family_count": len({r["group"] for r in group}),
            "strict_chrfpp": metric.corpus_score(strict, [targets]).score,
            "strict_chrf": char.corpus_score(strict, [targets]).score,
            "strict_chrfpp_sentence_mean": sum(strict_sents) / n if n else None,
            "complete": complete, "completion_rate": (complete / n if n else None),
            "length_cap_count": length_cap, "length_cap_rate": (length_cap / n if n else None),
            "status_counts": dict(statuses), "severe_count": severe,
            "adjudicated": adjudicated, "reference_count": n, "missing_reference_count": 0,
            "domain_flags": dict(flags),
            "row_ids_digest": digest(sorted(r["id"] for r in group)),
            "resources": {"latency_ms_total": sum(latency) if latency else None, "latency_n": len(latency),
                          "generated_tokens": sum(tokens) if tokens else None, "tokens_n": len(tokens),
                          "peak_vram_bytes": max(peaks) if peaks else None, "peak_n": len(peaks)},
            **_semantic_fields(n, complete, severe, disputed, adjudicated)}


def _protocol_metric_values(summary, group, by_id, metric_specs, CHRF_cls):
    """Compute declared metric_values for one slice; unmeasured metrics stay None."""
    strict, raw, targets = [], [], []
    for r in group:
        o = by_id.get(r["id"], {"id": r["id"], "text": "", "status": "MISSING"})
        valid = o["status"] in COMPLETE and bool(o["text"].strip())
        raw.append(o["text"])
        strict.append(o["text"] if valid else "")
        targets.append(r["target"])
    cache = {}
    mv = {}
    for m in metric_specs:
        name, params = m["name"], m.get("params") or {}
        if name in ("chrfpp", "chrf", "chrfpp_raw", "chrfpp_sentence_mean"):
            key = (params.get("char_order", 6), params.get("word_order", 2),
                   params.get("beta", 2.0), params.get("lowercase", False))
            ch = cache.get(key)
            if ch is None:
                ch = CHRF_cls(char_order=key[0], word_order=key[1], beta=key[2], lowercase=key[3])
                cache[key] = ch
            if name == "chrfpp" or name == "chrf":
                v = ch.corpus_score(strict, [targets]).score
            elif name == "chrfpp_raw":
                v = ch.corpus_score(raw, [targets]).score
            else:
                sents = [ch.sentence_score(strict[i], [targets[i]]).score for i in range(len(group))]
                v = sum(sents) / len(group)
            mv[name] = float(v)
        elif name.startswith("domain_flag_rate:"):
            rule = name.split(":", 1)[1]
            flags = summary.get("domain_flags") or {}
            mv[name] = (float(flags[rule]) / summary["n"]
                        if rule in flags and summary.get("n") else None)
        else:
            from .protocol import metric_value
            mv[name] = metric_value(summary, name)
    return mv


def score(manifest, rows, source_digest, protocol, model_digest, outputs, *,
          route_digest, controls=None, severe_labels=None, domain_rules=None,
          blind_read=None, family_resamples=1000, family_seed=0,
          direction_contract=None, comet_scores=None, comet_info=None,
          run_timing=None, extended=False):
    """Score every expected row. Missing/failed outputs count as incomplete.

    Adds per-direction sentence-mean chrF++ alongside corpus chrF++ (fixed row
    denominator), explicit length-cap counts/rates, severe/disputed adjudication
    counts and semantic_status, declared blind-read provenance with incomplete
    markers, and deterministic family-cluster bootstrap intervals. Family bootstrap
    runs here while raw hypotheses/references are in memory; persisted direction
    metrics hold aggregate intervals and family counts only.

    Legacy default (direction_contract=None) accepts only legacy DIRECTIONS and
    produces the unchanged schema-1 report. Supplying an explicit
    DirectionSetContract scopes allowed directions to contract.directions and
    records contract_digest plus explicit missing-direction gaps.

    Passing a 04C ``ProtocolDigest`` as ``protocol`` binds the evaluation protocol:
    ``controls`` defaults to ``protocol.controls`` and must equal it (no decoding
    drift), pinned manifest/source/route and direction contract identities are
    enforced, and the report additionally records per-direction ``metric_values``,
    ``domain_metrics``, expected/missing directions and domain coverage. Unmeasured
    metrics (e.g. COMET) are recorded as None, never 0.

    08A optional ``extended`` / ``comet_scores`` / ``run_timing`` add full-denominator
    COMET, explicit EOS/truncation counts and separated phase timings. They are
    omitted entirely when not requested so legacy schema-1 reports are unchanged.
    COMET for a slice is ``None`` unless every row in that slice has a finite score
    (never partial-slice mean, never 0-filled). ``real_local_comet`` is only True
    when ``comet_info["provenance"] == "LOCAL_COMET_OFFLINE"``.
    """
    from sacrebleu.metrics import CHRF
    protocol_binding = None
    if not isinstance(protocol, EvaluationProtocol):
        from .protocol import ProtocolDigest
        if isinstance(protocol, ProtocolDigest):
            protocol_binding = protocol
            protocol = protocol.evaluation_protocol
    if direction_contract is not None:
        require(isinstance(direction_contract, DirectionSetContract),
                "explicit direction set contract (DirectionSetContract) required")
        allowed_directions = direction_contract.directions
    elif protocol_binding is not None:
        allowed_directions = protocol_binding.directions
    else:
        allowed_directions = DIRECTIONS
    require(isinstance(manifest, DatasetManifest) and manifest.role in ROLES,
            "evaluation-role manifest required")
    require(isinstance(protocol, EvaluationProtocol) and protocol.role == manifest.role,
            "protocol role mismatch")
    for x in (source_digest, model_digest, route_digest):
        sha256(x)
    if protocol_binding is not None:
        if controls is None:
            controls = protocol_binding.controls
        require(type(controls) is dict and digest(controls) == digest(protocol_binding.controls),
                "decoding controls do not match pinned evaluation protocol")
        pinned_refs = protocol_binding.references
        if pinned_refs.get("manifest_digest") is not None:
            require(manifest.manifest_digest == pinned_refs["manifest_digest"],
                    "reference manifest differs from pinned evaluation protocol")
        if pinned_refs.get("source_digest") is not None:
            require(source_digest == pinned_refs["source_digest"],
                    "reference source digest differs from pinned evaluation protocol")
        if pinned_refs.get("route_digest") is not None:
            require(route_digest == pinned_refs["route_digest"],
                    "route digest differs from pinned evaluation protocol")
        if protocol_binding.direction_contract_digest is not None:
            require(direction_contract is not None
                    and protocol_binding.direction_contract_digest == direction_contract.contract_digest,
                    "direction contract differs from pinned evaluation protocol")
            require(tuple(sorted(direction_contract.directions)) == tuple(protocol_binding.directions),
                    "direction set differs from pinned evaluation protocol")
    require(type(rows) is list and bool(rows), "empty evaluation")
    require(manifest.manifest_digest == digest({"namespace": manifest.namespace,
            "role": manifest.role, "view": manifest.view, "source": source_digest, "rows": rows}),
            "reference manifest digest mismatch")
    require(type(controls) is dict and bool(controls), "declared decoding controls required")
    refs = {}
    for r in rows:
        require(type(r) is dict and r.get("role") == manifest.role and
                r.get("direction") in allowed_directions and all(isinstance(r.get(k), str) and r[k].strip()
                for k in ("id", "group", "source", "target")), "invalid reference row")
        require(r["id"] not in refs, "duplicate reference id")
        refs[r["id"]] = r
    require(type(outputs) is list, "output list required")
    by_id = {}
    for o in outputs:
        require(type(o) is dict and isinstance(o.get("id"), str) and o["id"] in refs and
                o["id"] not in by_id, "unexpected or duplicate output")
        require(isinstance(o.get("text"), str) and isinstance(o.get("status"), str) and
                o["status"] in STATUSES, "invalid output")
        for k in ("latency_ms", "generated_tokens", "peak_vram_bytes"):
            if o.get(k) is not None:
                require(_finite(o[k]) and o[k] >= 0, "invalid resource measurement")
        by_id[o["id"]] = o
    severe_labels = {} if severe_labels is None else severe_labels
    require(type(severe_labels) is dict and set(severe_labels) <= set(refs), "invalid adjudication ids")
    require(all(isinstance(x, str) and x in SEVERITY_LABELS for x in severe_labels.values()), "invalid severity")
    require(type(family_resamples) is int and 0 <= family_resamples <= 100000,
            "invalid family_resamples count")
    require(type(family_seed) is int and 0 <= family_seed < 2**32, "invalid family_seed")
    rules = {} if domain_rules is None else domain_rules
    require(type(rules) is dict and all(isinstance(k, str) and callable(v) for k,v in rules.items()),
            "invalid domain rules")
    ext_mode = bool(extended or comet_scores is not None or comet_info is not None
                    or run_timing is not None)
    comet_by_id = None
    comet_meta = {}
    if comet_scores is not None:
        require(type(comet_scores) is dict and set(comet_scores) <= set(refs),
                "comet_scores keys must be a subset of reference ids")
        for cid, cv in comet_scores.items():
            require(cv is None or _finite(cv), "comet_scores values must be finite numbers or None")
        comet_by_id = dict(comet_scores)
    if comet_info is not None:
        require(type(comet_info) is dict, "comet_info must be an object")
        comet_meta = dict(comet_info)
    blind_block = _blind_read_block(blind_read, any(v != "UNKNOWN" for v in severe_labels.values()))
    metric = _chrfpp_metric()
    result, details = {}, []
    flags_by_id = {}
    for direction in sorted({r["direction"] for r in rows}):
        group = [r for r in rows if r["direction"] == direction]
        raw, strict, targets, statuses, flags = [], [], [], Counter(), Counter()
        severe, disputed, adjudicated, complete, length_cap = 0, 0, 0, 0, 0
        latency, tokens, peaks = [], [], []
        start = len(details)
        for r in group:
            o = by_id.get(r["id"], {"id": r["id"], "text": "", "status": "MISSING"})
            valid = o["status"] in COMPLETE and bool(o["text"].strip())
            complete += int(valid)
            status = o["status"] if valid or o["status"] not in COMPLETE else "EMPTY"
            statuses[status] += 1
            length_cap += int(o["status"] == "LENGTH")
            label = severe_labels.get(r["id"], "UNKNOWN")
            adjudicated += int(label != "UNKNOWN")
            severe += int(label == "SEVERE")
            disputed += int(label == "DISPUTED")
            row_flags = {}
            for name, rule in rules.items():
                flag = rule(r, o)
                require(type(flag) is bool, "domain rules must return boolean flags")
                row_flags[name] = flag
                flags[name] += int(flag)
            flags_by_id[r["id"]] = row_flags
            for k, target in (("latency_ms", latency), ("generated_tokens", tokens),
                              ("peak_vram_bytes", peaks)):
                if o.get(k) is not None:
                    target.append(o[k])
            raw.append(o["text"]); strict.append(o["text"] if valid else ""); targets.append(r["target"])
            details.append({"id":r["id"], "group":r["group"], "direction":direction,
                            "status":status, "text":o["text"], "severity":label, "flags":row_flags})
            if ext_mode:
                details[-1]["eos_reached"] = _eos_reached_flag(o)
                details[-1]["domain"] = (r.get("domain").strip()
                                         if isinstance(r.get("domain"), str) and r.get("domain").strip()
                                         else "UNSPECIFIED")
        raw_score = metric.corpus_score(raw,[targets]).score
        strict_score = metric.corpus_score(strict,[targets]).score
        char = CHRF(char_order=6, word_order=0, beta=2, lowercase=False)
        raw_stats = metric._extract_corpus_statistics(raw, [targets])
        strict_stats = metric._extract_corpus_statistics(strict, [targets])
        for j in range(len(group)):
            details[start + j]["chrfpp_stats"] = [int(v) for v in strict_stats[j]]
        raw_sents = [metric.sentence_score(raw[i], [targets[i]]).score for i in range(len(group))]
        strict_sents = [metric.sentence_score(strict[i], [targets[i]]).score for i in range(len(group))]
        raw_sm, strict_sm, intervals = _family_intervals(
            metric, group, raw_stats, strict_stats, raw_sents, strict_sents,
            raw_score, strict_score, family_resamples, family_seed)
        n = len(group)
        result[direction] = {"n":n, "groups":len({r["group"] for r in group}),
            "family_count": len({r["group"] for r in group}),
            "raw_chrfpp":raw_score, "strict_chrfpp":strict_score,
            "raw_chrfpp_sentence_mean":raw_sm, "strict_chrfpp_sentence_mean":strict_sm,
            "strict_chrf":char.corpus_score(strict,[targets]).score,
            "complete":complete, "completion_rate":complete/n,
            "length_cap_count":length_cap, "length_cap_rate":length_cap/n,
            "status_counts":dict(statuses), "severe_count":severe,
            "adjudicated":adjudicated, "severe_rate":severe/n if adjudicated == n else None,
            "reference_count":n, "missing_reference_count":0,
            "intervals":intervals, "blind_read":dict(blind_block),
            "domain_flags":dict(flags), "signature":str(metric.get_signature()),
            "resources":{"latency_ms_total":sum(latency) if latency else None,"latency_n":len(latency),
                         "generated_tokens":sum(tokens) if tokens else None,"tokens_n":len(tokens),
                         "peak_vram_bytes":max(peaks) if peaks else None,"peak_n":len(peaks)},
            **_semantic_fields(n, complete, severe, disputed, adjudicated)}
        if ext_mode:
            result[direction].update(_extended_slice_fields(
                group, by_id, comet_by_id, comet_meta, controls.get("max_new_tokens")))
    report = {"schema":1,"namespace":manifest.namespace,"role":manifest.role,
              "protocol_digest":protocol.protocol_digest,"model_digest":model_digest,
              "manifest_digest":manifest.manifest_digest,"route_digest":route_digest,
              "controls_digest":digest(controls),"directions":result,"rows":details,
              "blind_read":blind_block,
              "adjudication_complete":all(d["adjudication_complete"] for d in result.values()),
              "data_admission":"UNKNOWN","authenticity":"DECLARED_NOT_AUTHENTICATED"}
    if protocol_binding is not None:
        pb = protocol_binding
        specs = pb.specification["metrics"]
        missing_dirs = sorted(set(pb.directions) - set(result))
        domain_metrics_out, missing_domains_out, unassigned_out = {}, {}, {}
        for d in sorted(result):
            group = [r for r in rows if r["direction"] == d]
            d_summary = result[d]
            d_summary["metric_values"] = _protocol_metric_values(
                d_summary, group, by_id, specs, CHRF)
            slices = {}
            for r in group:
                dv = r.get("domain")
                dom_label = dv.strip() if isinstance(dv, str) and dv.strip() else "UNSPECIFIED"
                slices.setdefault(dom_label, []).append(r)
            char = CHRF(char_order=6, word_order=0, beta=2, lowercase=False)
            domain_metrics_out[d] = {}
            for dom in sorted(slices):
                sg = slices[dom]
                ds = _slice_summary(metric, char, sg, by_id, severe_labels, flags_by_id)
                if ext_mode:
                    ds.update(_extended_slice_fields(
                        sg, by_id, comet_by_id, comet_meta, controls.get("max_new_tokens")))
                ds["metric_values"] = _protocol_metric_values(ds, sg, by_id, specs, CHRF)
                domain_metrics_out[d][dom] = ds
            unassigned_out[d] = domain_metrics_out[d].get("UNSPECIFIED", {}).get("n", 0)
            if pb.domains == ("*",) and d in result:
                missing_domains_out[d] = []
            else:
                missing_domains_out[d] = sorted(set(pb.domains) - set(domain_metrics_out.get(d, {})))
        for d in missing_dirs:
            missing_domains_out[d] = ([] if pb.domains == ("*",) else sorted(pb.domains))
        domain_cov = (all(not v for v in missing_domains_out.values())
                      and (pb.domains == ("*",) or all(unassigned_out[d] == 0 for d in pb.directions if d in unassigned_out))
                      and not missing_dirs)
        report.update(protocol_schema=pb.specification["schema"],
                      expected_directions=list(pb.directions),
                      missing_directions=missing_dirs,
                      direction_coverage_complete=not missing_dirs,
                      domain_metrics=domain_metrics_out, required_domains=list(pb.domains),
                      missing_domains=missing_domains_out,
                      unassigned_domain_counts=unassigned_out,
                      domain_coverage_complete=bool(domain_cov))
    if ext_mode:
        n_all = len(rows)
        by_id_all = by_id
        eos_obs = sum(int(_eos_evidence_present(o)) for o in
                      (by_id_all.get(r["id"], {}) for r in rows))
        eos_cnt = sum(int(_eos_reached_flag(o)) for o in
                      (by_id_all.get(r["id"], {}) for r in rows))
        comet_statuses = sorted({result[d]["comet_status"] for d in result})
        report["eos_summary"] = {
            "n": n_all, "eos_count": eos_cnt, "eos_observed_n": eos_obs,
            "eos_rate": (eos_cnt / n_all if eos_obs == n_all and n_all else None),
        }
        report["comet_summary"] = {
            "status": (comet_statuses[0] if len(comet_statuses) == 1 else "MIXED")
                      if comet_statuses else "NOT_MEASURED",
            "provenance": (comet_meta.get("provenance") if comet_by_id is not None
                           else "NOT_MEASURED") or "DECLARED_NOT_AUTHENTICATED",
            "model": comet_meta.get("model"),
            "asset_digest": comet_meta.get("asset_digest"),
            "version": comet_meta.get("version"),
            "real_local_comet": bool(
                comet_by_id is not None
                and comet_meta.get("provenance") == "LOCAL_COMET_OFFLINE"
                and comet_meta.get("real_local_comet", True)),
        }
        report["performance"] = _run_performance_block(
            rows, by_id, result, run_timing)
    if direction_contract is not None:
        missing_dirs = sorted(set(direction_contract.directions) - set(result))
        report.update(direction_contract_digest=direction_contract.contract_digest,
                      expected_directions=sorted(direction_contract.directions),
                      missing_directions=missing_dirs,
                      direction_coverage_complete=not missing_dirs,
                      training_authorized=False)
    return Scored(EvaluationReport(manifest.namespace, manifest.role, protocol.protocol_digest,
                                  model_digest, manifest.manifest_digest, digest(report)),
                  canonical(report).decode())


def score_directional(manifest, rows, source_digest, protocol, model_digest, outputs, *,
                      contract, route_digest, controls, severe_labels=None,
                      domain_rules=None, blind_read=None, family_resamples=1000, family_seed=0):
    """Scoped directional evaluation entry requiring an explicit DirectionSetContract.

    Identical scoring and denominator semantics to score(); legacy score() callers
    are unaffected. Never grants data admission or training authorization.
    """
    require(isinstance(contract, DirectionSetContract),
            "explicit direction set contract (DirectionSetContract) required")
    return score(manifest, rows, source_digest, protocol, model_digest, outputs,
                 route_digest=route_digest, controls=controls, severe_labels=severe_labels,
                 domain_rules=domain_rules, blind_read=blind_read,
                 family_resamples=family_resamples, family_seed=family_seed,
                 direction_contract=contract)


def _comparable(*scores):
    require(all(isinstance(s, Scored) for s in scores), "score records required")
    first = scores[0].report
    keys = ("namespace","role","protocol_digest","manifest_digest","controls_digest")
    require(all(all(s.report[k] == first[k] for k in keys) for s in scores), "evaluation identity/control mismatch")
    require(all(s.report.get("direction_contract_digest") == first.get("direction_contract_digest")
                for s in scores), "direction contract mismatch")
    require(all(set(s.report["directions"]) == set(first["directions"]) for s in scores),
            "direction mismatch")
    for s in scores[1:]:
        require({(r["id"],r["group"],r["direction"]) for r in s.report["rows"]} ==
                {(r["id"],r["group"],r["direction"]) for r in first["rows"]}, "evaluation denominator mismatch")


_ARM_MISMATCH_CODES = frozenset({
    "NAMESPACE_MISMATCH", "ROLE_MISMATCH", "PROTOCOL_MISMATCH", "REFERENCE_SET_MISMATCH",
    "DECODING_CONTROLS_MISMATCH", "DIRECTION_CONTRACT_MISMATCH", "DIRECTION_SET_MISMATCH",
    "DENOMINATOR_MISMATCH",
})


def protocol_comparability(*scores, expected_directions=None, protocol=None):
    """Non-raising fixed-protocol comparability audit for selection (04C).

    Unlike ``_comparable`` (which raises for hard validation failures), this audit
    returns a structured verdict with explicit reason codes and ``None`` (never 0)
    for unknown or inconsistent denominators. Even when both arms omit the same
    required direction, ``direction_coverage_complete`` is False and
    ``MISSING_REQUIRED_DIRECTION`` is reported so it can never promote a candidate.
    """
    empty_dirs = {}
    if not scores:
        return {"comparable": False, "arms_matched": False, "direction_coverage_complete": False,
                "reference_complete": False, "reasons": ["NO_SCORES"], "directions": [],
                "required_directions": sorted(set(expected_directions or ())),
                "missing_directions": sorted(set(expected_directions or ())),
                "missing_directions_by_model": {}, "directions_comparable": {},
                "denominators": empty_dirs, "protocol_digest": None, "protocols": []}

    reports, labels = [], []
    invalid = False
    for i, s in enumerate(scores):
        if isinstance(s, Scored):
            reports.append(s.report)
        elif type(s) is dict and type(s.get("directions")) is dict and type(s.get("rows")) is list:
            reports.append(s)
        else:
            invalid = True
            break
        md = reports[-1].get("model_digest")
        labels.append(md if isinstance(md, str) and md and md not in labels else f"score_{i}")
    if invalid:
        return {"comparable": False, "arms_matched": False, "direction_coverage_complete": False,
                "reference_complete": False, "reasons": ["INVALID_SCORE_RECORD"], "directions": [],
                "required_directions": sorted(set(expected_directions or ())),
                "missing_directions": sorted(set(expected_directions or ())),
                "missing_directions_by_model": {}, "directions_comparable": {},
                "denominators": empty_dirs, "protocol_digest": None, "protocols": []}

    expected_pd = getattr(protocol, "protocol_digest", None) if protocol is not None else None
    if expected_directions is None and protocol is not None and hasattr(protocol, "directions"):
        expected_directions = list(protocol.directions)
    min_ref = None
    pinned_dc = None
    if protocol is not None and hasattr(protocol, "references"):
        min_ref = protocol.references.get("min_reference_count")
        pinned_dc = protocol.direction_contract_digest

    reasons = set()
    if len({r.get("namespace") for r in reports}) != 1 or reports[0].get("namespace") is None:
        reasons.add("NAMESPACE_MISMATCH")
    if len({r.get("role") for r in reports}) != 1 or reports[0].get("role") not in ROLES:
        reasons.add("ROLE_MISMATCH")
    p_set = {r.get("protocol_digest") for r in reports}
    if len(p_set) != 1 or (expected_pd is not None and p_set != {expected_pd}):
        reasons.add("PROTOCOL_MISMATCH")
    m_set = {r.get("manifest_digest") for r in reports}
    if len(m_set) != 1:
        reasons.add("REFERENCE_SET_MISMATCH")
    c_set = {r.get("controls_digest") for r in reports}
    if len(c_set) != 1:
        reasons.add("DECODING_CONTROLS_MISMATCH")
    dc_set = {r.get("direction_contract_digest") for r in reports}
    if len(dc_set) != 1 or (pinned_dc is not None and dc_set != {pinned_dc}) or (
            pinned_dc is None and dc_set != {None}):
        reasons.add("DIRECTION_CONTRACT_MISMATCH")

    dsets = [set(r["directions"]) for r in reports]
    common_dirs = sorted(set.intersection(*dsets)) if dsets else []
    union_dirs = sorted(set.union(*dsets)) if dsets else []
    if any(ds != dsets[0] for ds in dsets) or not common_dirs:
        reasons.add("DIRECTION_SET_MISMATCH")

    if expected_directions is not None:
        req = sorted(set(expected_directions))
    elif common_dirs:
        req = list(common_dirs)
    else:
        req = []
    if not req:
        reasons.add("MISSING_REQUIRED_DIRECTION")

    missing_by_model = {}
    for lbl, ds in zip(labels, dsets):
        missing_by_model[lbl] = sorted(set(req) - ds)
    missing_union = sorted({d for m in missing_by_model.values() for d in m})
    for lbl, mlist in missing_by_model.items():
        if mlist:
            reasons.add("MISSING_REQUIRED_DIRECTION")
            break

    dirs_comparable, denominators = {}, {}
    ref_ok_all = True
    dir_cov = not missing_union and bool(req)
    min_ref_ok = True
    for d in union_dirs:
        present_reports = [r for r in reports if d in r["directions"]]
        n_vals = [r["directions"][d].get("n") for r in present_reports]
        n_valid = (len(present_reports) == len(reports) and bool(n_vals)
                   and all(type(n) is int and n > 0 for n in n_vals))
        n_eq = bool(n_valid and all(n == n_vals[0] for n in n_vals))
        row_sets = [sorted((row.get("id"), row.get("group")) for row in r["rows"]
                           if isinstance(row, dict) and row.get("direction") == d)
                    for r in present_reports]
        ids_unique = all(len({x[0] for x in rs}) == len(rs) for rs in row_sets)
        rows_ok = (len(row_sets) == len(reports) and ids_unique
                   and all(rs == row_sets[0] for rs in row_sets)
                   and all(len(rs) == n_vals[0] for rs in row_sets))
        ref_pairs = [(r["directions"][d].get("reference_count"),
                      r["directions"][d].get("missing_reference_count")) for r in present_reports]
        ref_meta_ok = (len(ref_pairs) == len(reports)
                       and all(rp == ref_pairs[0] for rp in ref_pairs))
        if not (n_eq and rows_ok and ref_meta_ok):
            reasons.add("DENOMINATOR_MISMATCH")
        refs_complete_d = (len(present_reports) == len(reports)
                           and all(reference_complete(r["directions"][d]) for r in present_reports))
        if not refs_complete_d and d in req:
            ref_ok_all = False
            reasons.add("MISSING_REFERENCE")
        dc_ok = (d in common_dirs and n_eq and rows_ok and ref_meta_ok
                 and len(m_set) == 1 and len(p_set) == 1
                 and (expected_pd is None or p_set == {expected_pd}) and len(c_set) == 1)
        if d in common_dirs:
            dirs_comparable[d] = bool(dc_ok)
        n_show = n_vals[0] if (n_eq and n_valid) else None
        denominators[d] = {
            "n": n_show,
            "n_by_model": {labels[i]: n_vals[i] for i in range(len(n_vals))} if len(n_vals) == len(labels) else None,
            "reference_count": (ref_pairs[0][0] if ref_meta_ok and ref_pairs else None),
            "missing_reference_count": (ref_pairs[0][1] if ref_meta_ok and ref_pairs else None),
            "row_ids_digest": digest(row_sets[0]) if (rows_ok and row_sets) else None,
            "comparable": bool(dc_ok),
        }
    for d in req:
        if d not in dirs_comparable:
            dirs_comparable[d] = False

    if min_ref is not None:
        for d in req:
            for r in reports:
                sd = r["directions"].get(d)
                n = sd.get("n") if type(sd) is dict else None
                if type(n) is not int or n < min_ref:
                    min_ref_ok = False
                    ref_ok_all = False
                    reasons.add("REFERENCE_COUNT_BELOW_MIN")

    arms_matched = not (reasons & _ARM_MISMATCH_CODES)
    dir_cov_complete = bool(dir_cov and bool(common_dirs) and all(
        type(r["directions"].get(d, {}).get("n")) is int and r["directions"][d]["n"] > 0
        for d in req for r in reports if d in r["directions"]) and all(
        d in r["directions"] for d in req for r in reports))
    ref_complete = bool(ref_ok_all and min_ref_ok)
    comparable = not reasons
    return {
        "comparable": comparable, "arms_matched": bool(arms_matched),
        "direction_coverage_complete": dir_cov_complete, "reference_complete": ref_complete,
        "reasons": sorted(reasons), "directions": common_dirs,
        "union_directions": union_dirs, "required_directions": req,
        "missing_directions": missing_union, "missing_directions_by_model": missing_by_model,
        "directions_comparable": dirs_comparable, "denominators": denominators,
        "protocol_digest": (next(iter(p_set)) if len(p_set) == 1 else None),
        "protocols": sorted(x for x in p_set if isinstance(x, str)),
    }


def teacher_qualification(teacher, baseline, selection, *, min_margin, completion_floor, severe_ceiling):
    """Evidence-bound policy; every direction must meet declared floors.

    Service authenticates the selection and adjudication outside this pure function.
    """
    _comparable(teacher, baseline)
    require(isinstance(selection, SelectionReceipt), "selection receipt required")
    t, b = teacher.receipt, baseline.receipt
    require(t.role == "DEV_SELECTION" and selection.namespace == t.namespace and
            selection.teacher_digest == t.model_digest and selection.student_digest == b.model_digest and
            selection.dev_manifest_digest == t.manifest_digest and selection.protocol_digest == t.protocol_digest,
            "selection identity mismatch")
    route = digest({"teacher":teacher.report["route_digest"],"student":baseline.report["route_digest"]})
    require(selection.route_digest == route, "selection route mismatch")
    require(_finite(min_margin) and 0 < min_margin <= 100 and _finite(completion_floor) and
            0 <= completion_floor <= 1 and _finite(severe_ceiling) and 0 <= severe_ceiling <= 1,
            "invalid declared policy")
    reasons = []
    for direction, td in teacher.report["directions"].items():
        bd = baseline.report["directions"][direction]
        if td["strict_chrfpp"] - bd["strict_chrfpp"] < min_margin:
            reasons.append([direction,"MARGIN"])
        if td["completion_rate"] < completion_floor:
            reasons.append([direction,"COMPLETION"])
        if td["severe_rate"] is None or bd["severe_rate"] is None:
            reasons.append([direction,"ADJUDICATION_UNKNOWN"])
        elif td["severe_rate"] > severe_ceiling or td["severe_rate"] > bd["severe_rate"]:
            reasons.append([direction,"SEVERE_ERROR"])
    report = {"teacher":record_identity(t),"baseline":record_identity(b),
              "selection":record_identity(selection),"policy":{"min_margin":min_margin,
              "completion_floor":completion_floor,"severe_ceiling":severe_ceiling},
              "reasons":reasons,"qualified":not reasons,"authenticity":"DECLARED_NOT_AUTHENTICATED"}
    return TeacherQualificationReceipt(selection,digest(report),not reasons), report


def compare(base, teacher, reference, candidate, reference_training, candidate_training,
            budget, controls, *, reference_actual_controls, candidate_actual_controls):
    _comparable(base, teacher, reference, candidate)
    require(isinstance(budget, MatchedBudgetPlan) and isinstance(reference_training, TrainingReceipt)
            and isinstance(candidate_training, TrainingReceipt), "typed budget and training receipts required")
    require(type(controls) is dict and digest(controls) == budget.parameters_digest,
            "budget controls mismatch")
    for k in ("seed","max_steps","token_tolerance","update_tolerance"):
        require(type(controls.get(k)) is int, "missing integer control")
    require(controls["max_steps"] > 0 and controls["token_tolerance"] >= 0 and
            controls["update_tolerance"] >= 0, "invalid budget tolerances")
    r,c = reference_training,candidate_training
    ns = base.receipt.namespace
    reasons = []
    def check(condition, reason):
        if not condition: reasons.append(reason)
    check(budget.namespace == r.namespace == c.namespace == ns, "NAMESPACE")
    check(r.budget_digest == c.budget_digest == record_identity(budget), "BUDGET_IDENTITY")
    check(r.base_digest == c.base_digest == budget.base_digest == base.receipt.model_digest, "BASE_IDENTITY")
    check(r.manifest_digest == budget.reference_manifest_digest and
          c.manifest_digest == budget.teacher_manifest_digest and r.manifest_digest != c.manifest_digest, "ARM_MANIFEST")
    check(r.artifact_digest == reference.receipt.model_digest and
          c.artifact_digest == candidate.receipt.model_digest and r.artifact_digest != c.artifact_digest, "ARM_SCORE_LINEAGE")
    check(r.seed == c.seed == controls["seed"], "SEED")
    check(type(reference_actual_controls) is dict and type(candidate_actual_controls) is dict and
          reference_actual_controls == candidate_actual_controls == controls, "ACTUAL_CONTROLS")
    check(r.actual_updates > 0 and c.actual_updates > 0 and
          abs(r.actual_updates-controls["max_steps"]) <= controls["update_tolerance"] and
          abs(c.actual_updates-controls["max_steps"]) <= controls["update_tolerance"] and
          abs(r.actual_updates-c.actual_updates) <= controls["update_tolerance"], "UPDATES")
    check(r.actual_tokens > 0 and c.actual_tokens > 0 and
          abs(r.actual_tokens-c.actual_tokens) <= controls["token_tolerance"], "TOKENS")
    check(all(reference_complete(s.report["directions"][d])
              for s in (base, teacher, reference, candidate) for d in s.report["directions"]),
          "MISSING_REFERENCE")
    metrics = {}
    if not reasons:
        for direction, cd in candidate.report["directions"].items():
            rd = reference.report["directions"][direction]
            dc = cd["strict_chrfpp"] - rd["strict_chrfpp"]
            cs = cd.get("strict_chrfpp_sentence_mean")
            rs = rd.get("strict_chrfpp_sentence_mean")
            ds = (cs - rs) if (cs is not None and rs is not None) else None
            metrics[direction] = {"n":cd["n"],"candidate_minus_reference_chrfpp":dc,
                "candidate_minus_reference_sentence_chrfpp":ds,
                "candidate_minus_reference_completion":
                cd["completion_rate"]-rd["completion_rate"],"candidate_severe_rate":cd["severe_rate"],
                "reference_severe_rate":rd["severe_rate"],
                "sentence_positive_corpus_negative":bool(ds is not None and ds > 0 and dc < 0),
                "sentence_corpus_divergent":bool(ds is not None and ((ds > 0 and dc < 0) or (ds < 0 and dc > 0))),
                "candidate_semantic_status":cd.get("semantic_status", "PENDING_REVIEW"),
                "reference_semantic_status":rd.get("semantic_status", "PENDING_REVIEW")}
    report = {"comparable":not reasons,"reasons":reasons,"metrics":metrics,
              "budget":record_identity(budget),"reference_training":record_identity(r),
              "candidate_training":record_identity(c),"scores":[record_identity(s.receipt) for s in (base,teacher,reference,candidate)],
              "actual_controls":[reference_actual_controls,candidate_actual_controls],
              "authenticity":"DECLARED_NOT_AUTHENTICATED","scientific_adoption":"NOT_DETERMINED"}
    return ComparisonReport(ns,record_identity(budget),digest(report),not reasons),report


# ---------------------------------------------------------------------------
# 08A strict full-denominator EOS / truncation / local COMET and batch (#100) checks.
# ---------------------------------------------------------------------------

DEFAULT_BATCH_SIZES = (1, 4, 8)
ALLOWED_BENCHMARK_BATCH_SIZES = (1, 4, 8, 16)


def _eos_evidence_present(o):
    return isinstance(o, dict) and (
        type(o.get("eos_reached")) is bool
        or isinstance(o.get("finish_reason"), str)
        or o.get("status") in ("EOS", "LENGTH"))


def _eos_reached_flag(o):
    if not isinstance(o, dict):
        return False
    if type(o.get("eos_reached")) is bool:
        return o["eos_reached"]
    if o.get("finish_reason") in ("stop", "eos"):
        return True
    return o.get("status") == "EOS"


def _extended_slice_fields(group, by_id, comet_by_id, comet_meta, max_new_tokens):
    """Full-denominator COMET and explicit EOS/truncation fields for one slice."""
    n = len(group)
    eos_obs = eos_cnt = trunc = 0
    for r in group:
        o = by_id.get(r["id"], {"id": r["id"], "status": "MISSING"})
        eos_obs += int(_eos_evidence_present(o))
        eos_cnt += int(_eos_reached_flag(o))
        truncated = (o.get("status") == "LENGTH" or o.get("truncated") is True
                     or o.get("finish_reason") == "length"
                     or (type(max_new_tokens) is int and _finite(o.get("generated_tokens"))
                         and o["generated_tokens"] >= max_new_tokens and not _eos_reached_flag(o)))
        trunc += int(truncated)
    if comet_by_id is None:
        comet_val, comet_obs, cstatus, cprov = None, 0, "NOT_MEASURED", "NOT_MEASURED"
    else:
        vals = [comet_by_id[r["id"]] for r in group if _finite(comet_by_id.get(r["id"]))]
        comet_obs = len(vals)
        cstatus = ("MEASURED" if comet_obs == n and n > 0
                   else ("PARTIAL" if comet_obs else "NOT_MEASURED"))
        comet_val = (sum(vals) / n) if cstatus == "MEASURED" else None
        cprov = str(comet_meta.get("provenance") or "DECLARED_NOT_AUTHENTICATED")
    has_comet = comet_by_id is not None
    return {
        "comet": comet_val, "comet_status": cstatus,
        "comet_observed_n": comet_obs, "comet_missing_count": (n - comet_obs),
        "comet_provenance": cprov,
        "comet_model": comet_meta.get("model") if has_comet else None,
        "comet_asset_digest": comet_meta.get("asset_digest") if has_comet else None,
        "comet_version": comet_meta.get("version") if has_comet else None,
        "real_local_comet": bool(cstatus == "MEASURED" and cprov == "LOCAL_COMET_OFFLINE"
                                 and comet_meta.get("real_local_comet", True)),
        "eos_count": eos_cnt, "eos_observed_n": eos_obs,
        "eos_rate": (eos_cnt / n if eos_obs == n and n > 0 else None),
        "truncation_count": trunc, "truncation_rate": (trunc / n if n else None),
    }


def _run_performance_block(rows, by_id, result, run_timing):
    n_all = len(rows)
    res = [result[d]["resources"] for d in result]
    lat_sum = sum(r["latency_ms_total"] for r in res if _finite(r["latency_ms_total"]))
    lat_n = sum(r["latency_n"] for r in res)
    tok_sum = sum(r["generated_tokens"] for r in res if _finite(r["generated_tokens"]))
    tok_n = sum(r["tokens_n"] for r in res)
    row_peaks = [by_id[r["id"]]["peak_vram_bytes"] for r in rows
                 if r["id"] in by_id and by_id[r["id"]].get("peak_vram_bytes") is not None]
    timing = dict(run_timing or {})
    for k in ("load_ms", "generation_ms", "persist_ms", "score_ms", "end_to_end_ms"):
        v = timing.get(k)
        require(v is None or (_finite(v) and v >= 0), "invalid timing value: " + k)
    e2e = float(timing["end_to_end_ms"]) if _finite(timing.get("end_to_end_ms")) else None
    gen_ms = float(timing["generation_ms"]) if _finite(timing.get("generation_ms")) else None
    peak = timing.get("peak_vram_bytes")
    if not _finite(peak):
        peak = max(row_peaks) if (len(row_peaks) == n_all and row_peaks) else None
    if not _finite(peak) and n_all and all(r.get("peak_n") == n_all and _finite(r.get("peak_vram_bytes")) for r in res):
        peak = max(r["peak_vram_bytes"] for r in res)
    prov = timing.get("provenance") or "UNDECLARED"
    return {
        "n": n_all,
        "load_ms": float(timing["load_ms"]) if _finite(timing.get("load_ms")) else None,
        "generation_ms": gen_ms,
        "persist_ms": float(timing["persist_ms"]) if _finite(timing.get("persist_ms")) else None,
        "score_ms": float(timing["score_ms"]) if _finite(timing.get("score_ms")) else None,
        "end_to_end_ms": e2e,
        "latency_ms_mean": (lat_sum / lat_n if lat_n == n_all and n_all else None),
        "generated_tokens_mean": (tok_sum / tok_n if tok_n == n_all and n_all else None),
        "generated_tokens_total": tok_sum if tok_n == n_all else None,
        "sentences_per_s": (n_all / (e2e / 1000.0) if e2e and e2e > 0 else None),
        "tokens_per_s": (tok_sum / (gen_ms / 1000.0)
                         if gen_ms and gen_ms > 0 and tok_n == n_all else None),
        "peak_vram_bytes": float(peak) if _finite(peak) else None,
        "peak_vram_n": len(row_peaks),
        "provenance": prov, "device": timing.get("device", "UNKNOWN"),
        "real_gpu": bool(timing.get("real_gpu") is True
                         and prov not in ("CONTROLLED_FIXTURE_CLOCK", "CONTROLLED_LOCAL_FIXTURE")),
    }


def _batch_decoding_fields(controls):
    keys = ("max_new_tokens", "do_sample", "repetition_penalty", "eos_token_id",
            "temperature", "top_p", "top_k", "num_beams")
    return {k: controls.get(k) for k in keys if k in controls}


def _normalize_chunk_result(raw, chunk_rows, ctx, controls):
    """Normalize one generate_fn response; return (by_id, meta, anomalies)."""
    meta = {}
    items = raw
    if isinstance(raw, dict):
        if raw.get("error"):
            return {}, {}, ["BATCH_RUNNER_ERROR"]
        items = raw.get("items")
        meta = {k: raw[k] for k in ("actual_controls", "load_ms", "peak_vram_bytes") if k in raw}
    if not isinstance(items, list):
        return {}, {}, ["BATCH_RETURN_NOT_LIST"]
    expected = {r["id"] for r in chunk_rows}
    by_id = {}
    codes = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            codes.append("BATCH_ITEM_INVALID")
            continue
        iid = item["id"]
        if iid not in expected or iid in by_id:
            codes.append("BATCH_ITEM_ID_UNEXPECTED_OR_DUPLICATE")
            continue
        if not isinstance(item.get("text"), str):
            codes.append("BATCH_ITEM_TEXT_INVALID")
            continue
        by_id[iid] = item
    if set(by_id) != expected:
        codes.append("BATCH_ITEMS_MISSING")
    if "actual_controls" in meta:
        ac = meta["actual_controls"]
        req_keys = ("max_new_tokens", "do_sample", "repetition_penalty")
        if (not isinstance(ac, dict) or any(k not in ac for k in req_keys)
                or any(ac[k] != controls.get(k) for k in ac if k in controls)):
            codes.append("DECODING_CONTROL_DRIFT")
    max_new = ctx["max_new_tokens"]
    out = {}
    for r in chunk_rows:
        iid = r["id"]
        item = by_id.get(iid)
        if item is None:
            out[iid] = {"id": iid, "text": "", "status": "FAILED", "eos_reached": False,
                        "finish_reason": "error", "error_code": "MISSING_BATCH_ITEM_OUTPUT"}
            continue
        text = item["text"]
        st = item.get("status")
        eos_flag = (item["eos_reached"] if type(item.get("eos_reached")) is bool
                    else (item.get("finish_reason") in ("stop", "eos")
                          if isinstance(item.get("finish_reason"), str)
                          else (True if st == "EOS" else (False if st == "LENGTH" else None))))
        gt = item.get("generated_tokens")
        if gt is not None and not (_finite(gt) and gt >= 0):
            gt = None
        budget_hit = (gt is not None and gt >= max_new)
        if gt is not None and gt > max_new:
            codes.append("BATCH_BUDGET_EXCEEDED")
        if st not in STATUSES:
            if st is not None:
                codes.append("BATCH_ITEM_STATUS_INVALID")
            st = "EOS" if eos_flag is True else ("LENGTH" if budget_hit else "FAILED")
        elif st == "LENGTH":
            eos_flag = False
        elif st in ("COMPLETE", "EOS") and eos_flag is False and budget_hit:
            st = "LENGTH"
        rec = {"id": iid, "text": text, "status": st}
        if eos_flag is not None:
            rec["eos_reached"] = bool(eos_flag)
        if gt is not None:
            rec["generated_tokens"] = gt
        for rk in ("latency_ms", "peak_vram_bytes"):
            if item.get(rk) is not None:
                require(_finite(item[rk]) and item[rk] >= 0, "invalid batch resource measurement")
                rec[rk] = item[rk]
        if isinstance(item.get("finish_reason"), str):
            rec["finish_reason"] = item["finish_reason"]
        out[iid] = rec
    return out, meta, sorted(set(codes))


def _valid_checkpoint_output(out, expected_id):
    """Strict per-item output schema gate before trusting a resumed checkpoint entry."""
    if not isinstance(out, dict) or out.get("id") != expected_id:
        return False
    if not isinstance(out.get("text"), str) or out.get("status") not in STATUSES:
        return False
    if "eos_reached" in out and type(out["eos_reached"]) is not bool:
        return False
    for rk in ("generated_tokens", "latency_ms", "peak_vram_bytes"):
        if out.get(rk) is not None and not (_finite(out[rk]) and out[rk] >= 0):
            return False
    return True


def generate_batched(rows, batch_size, generate_fn, *, controls, checkpoint=None,
                     on_checkpoint=None, clock=None,
                     timing_provenance="MONOTONIC_WALL_CLOCK", load_ms=None,
                     fallback_batch_size=1):
    """Run length/budget-bucketed batched generation with per-sample EOS and batch-1 fallback.

    ``generate_fn(chunk_rows, context)`` receives left-padding / attention-mask /
    per-sample EOS context and returns a list of item dicts or
    ``{"items": [...], "actual_controls": {...}, ...}``. Batch-level exceptions,
    malformed returns, decoding-control drift, or budget violations on batch>1
    discard that chunk's partial output and retry every item in it at batch size 1.
    Missing/failed outputs stay in the fixed ``rows`` denominator.

    ``checkpoint`` maps row id -> ``{"row_digest", "output"}``; entries are only
    resumed when ``row_digest`` matches the exact row and decoding ``controls``.
    Raw text stays in the in-memory result for server-side scoring only.
    """
    import time
    require(type(batch_size) is int and batch_size >= 1, "batch_size must be a positive integer")
    require(isinstance(controls, dict) and type(controls.get("max_new_tokens")) is int
            and controls["max_new_tokens"] >= 1, "explicit max_new_tokens controls required")
    require(type(fallback_batch_size) is int and fallback_batch_size == 1,
            "batch anomaly fallback must be 1")
    require(callable(generate_fn), "generate_fn callable required")
    require(type(rows) is list and bool(rows), "rows required")
    row_ids = [r["id"] for r in rows]
    require(len(set(row_ids)) == len(row_ids), "duplicate row ids in batch input")
    clk = clock or time.perf_counter
    t_start = clk()
    row_digest_map = {r["id"]: digest({"row": r, "controls": controls}) for r in rows}
    completed = {}
    resumed_ids = []
    if checkpoint is not None:
        require(type(checkpoint) is dict, "checkpoint must be a dict")
        for rid, entry in checkpoint.items():
            if rid not in row_digest_map or not isinstance(entry, dict):
                continue
            if entry.get("row_digest") == row_digest_map[rid] and _valid_checkpoint_output(entry.get("output"), rid):
                completed[rid] = dict(entry["output"])
                resumed_ids.append(rid)
    execution = {
        "requested_batch_size": batch_size, "fallback_batch_size": fallback_batch_size,
        "fallback_applied": False, "batch_anomaly_count": 0, "batch_anomalies": [],
        "batch_1_failure_count": 0, "retried_item_ids": [], "resumed_item_count": len(resumed_ids),
        "resumed_ids": sorted(resumed_ids), "attempted_item_count": 0,
        "padding_side": "left", "attention_mask": True, "per_sample_eos": True,
        "truncation_policy": "STOP_AT_EOS_OR_MAX_NEW_TOKENS",
        "controls_digest": digest(controls), "actual_controls_match": True,
        "repetition_penalty": controls.get("repetition_penalty"),
        "max_new_tokens": controls.get("max_new_tokens"),
        "eos_token_id": controls.get("eos_token_id"),
        "buckets": [], "batch_size_histogram": {},
    }
    generation_ms = 0.0
    persist_ms = 0.0

    pending = [r for r in rows if r["id"] not in completed]
    groups = {}
    for r in pending:
        band = len(str(r.get("source", ""))) // 64
        groups.setdefault((controls["max_new_tokens"], band), []).append(r)
    chunks = []
    for key in sorted(groups):
        ordered = sorted(groups[key], key=lambda r: (len(str(r.get("source", ""))), r["id"]))
        for i in range(0, len(ordered), batch_size):
            chunks.append((key[0], key[1], ordered[i:i + batch_size]))

    def _ctx(size, part, fallback):
        return {"batch_size": size, "configured_batch_size": batch_size, "fallback": fallback,
                "padding_side": "left", "attention_mask": True, "per_sample_eos": True,
                "max_new_tokens": controls["max_new_tokens"],
                "eos_token_id": controls.get("eos_token_id"),
                "do_sample": controls.get("do_sample", False),
                "repetition_penalty": controls.get("repetition_penalty", 1.0),
                "num_beams": controls.get("num_beams", 1), "seed": controls.get("seed"),
                "sample_ids": [r["id"] for r in part]}

    def _one(part, size, fallback):
        nonlocal generation_ms
        ctx = _ctx(size, part, fallback)
        t0 = clk()
        try:
            raw = generate_fn(part, ctx)
            generation_ms += (clk() - t0) * 1000.0
        except Exception as exc:
            generation_ms += (clk() - t0) * 1000.0
            return {}, {}, ["BATCH_EXCEPTION:" + type(exc).__name__]
        norm, meta, codes = _normalize_chunk_result(raw, part, ctx, controls)
        return norm, meta, codes

    def _checkpoint_call():
        nonlocal persist_ms
        snapshot = {i: {"row_digest": row_digest_map[i], "output": dict(completed[i])}
                    for i in sorted(completed)}
        if on_checkpoint is not None:
            tp0 = clk()
            on_checkpoint(snapshot)
            persist_ms += (clk() - tp0) * 1000.0
        return snapshot

    for budget, band, part in chunks:
        execution["buckets"].append({"output_budget": budget, "length_band": band, "size": len(part)})
        norm, meta, codes = _one(part, len(part), False)
        execution["attempted_item_count"] += len(part)
        execution["batch_size_histogram"][str(len(part))] = (
            execution["batch_size_histogram"].get(str(len(part)), 0) + len(part))
        if codes:
            execution["batch_anomalies"].append({
                "batch_size": len(part), "item_ids": [r["id"] for r in part],
                "reasons": codes, "action": "RETRY_BATCH_SIZE_1" if len(part) > 1
                else "RECORD_AT_FIXED_DENOMINATOR",
            })
            execution["batch_anomaly_count"] += 1
            if "DECODING_CONTROL_DRIFT" in codes and len(part) == 1:
                execution["actual_controls_match"] = False
            if len(part) > 1:
                execution["fallback_applied"] = True
                norm = {}
                for single in part:
                    iid = single["id"]
                    s_norm, s_meta, s_codes = _one([single], 1, True)
                    execution["attempted_item_count"] += 1
                    execution["batch_size_histogram"]["1"] = (
                        execution["batch_size_histogram"].get("1", 0) + 1)
                    execution["retried_item_ids"].append(iid)
                    if s_codes:
                        execution["batch_anomaly_count"] += 1
                        execution["batch_anomalies"].append({
                            "batch_size": 1, "item_ids": [iid], "reasons": s_codes,
                            "action": "RECORD_AT_FIXED_DENOMINATOR",
                        })
                        if "DECODING_CONTROL_DRIFT" in s_codes:
                            execution["actual_controls_match"] = False
                    rec = dict(s_norm.get(iid) or {
                        "id": iid, "text": "", "status": "FAILED", "eos_reached": False,
                        "finish_reason": "error", "error_code": "BATCH_1_RETRY_FAILED"})
                    norm[iid] = rec
        else:
            if meta.get("load_ms") is not None and load_ms is None and _finite(meta["load_ms"]):
                load_ms = float(meta["load_ms"])
        for r in part:
            completed[r["id"]] = norm[r["id"]]
        _checkpoint_call()

    end_ms = (clk() - t_start) * 1000.0
    outputs = [completed[rid] for rid in row_ids]
    timing = {
        "load_ms": float(load_ms) if _finite(load_ms) else None,
        "generation_ms": float(generation_ms),
        "persist_ms": (float(persist_ms) if on_checkpoint is not None else None),
        "end_to_end_ms": float(end_ms), "provenance": timing_provenance,
    }
    snapshot = {i: {"row_digest": row_digest_map[i], "output": dict(completed[i])}
                for i in sorted(completed)}
    return {"outputs": outputs, "execution": execution, "timing": timing, "checkpoint": snapshot}


def check_batch_equivalence(base, cand, *, chrfpp_tolerance=1e-9, comet_tolerance=1e-6):
    """Compare a batched run against batch 1 on denominator, EOS, cap, controls, metrics, facts.

    Inputs carry ``report`` (extended ``score()`` report dict) and ``execution``
    (``generate_batched`` execution block). Only aggregate deltas and row ids are
    returned — never reference or hypothesis text. Unmeasured COMET is reported as
    ``comet_status='NOT_MEASURED'`` (never 0) and only fails parity if asymmetric.
    """
    br, cr = base["report"], cand["report"]
    require(type(br) is dict and type(cr) is dict and "directions" in br and "directions" in cr,
            "batch reports required")
    require(type(chrfpp_tolerance) in (int, float) and chrfpp_tolerance >= 0
            and type(comet_tolerance) in (int, float) and comet_tolerance >= 0,
            "invalid batch tolerance")
    b_dirs, c_dirs = br["directions"], cr["directions"]
    reasons = []
    b_rows = {r["id"]: r for r in br.get("rows", []) if isinstance(r, dict) and "id" in r}
    c_rows = {r["id"]: r for r in cr.get("rows", []) if isinstance(r, dict) and "id" in r}
    denom_match = (bool(b_dirs) and set(b_dirs) == set(c_dirs)
                   and all(d in c_dirs and type(b_dirs[d].get("n")) is int and b_dirs[d]["n"] > 0
                           and b_dirs[d].get("n") == c_dirs[d].get("n") for d in b_dirs)
                   and set(b_rows) == set(c_rows))
    if not denom_match:
        reasons.append("BATCH_DENOMINATOR_MISMATCH")

    cap_delta_dir, eos_delta_dir, chrfpp_delta_dir, sent_delta_dir, comet_delta_dir = {}, {}, {}, {}, {}
    cap_changed_ids, eos_changed_ids, text_changed_ids, flag_changed_ids = set(), set(), set(), set()
    all_rules = sorted({k for r in list(b_rows.values()) + list(c_rows.values())
                        for k in (r.get("flags") or {})})
    for d in sorted(set(b_dirs) | set(c_dirs)):
        bd, cd = b_dirs.get(d), c_dirs.get(d)
        if not (isinstance(bd, dict) and isinstance(cd, dict)):
            continue
        cap_delta_dir[d] = cd["length_cap_count"] - bd["length_cap_count"]
        b_eos, c_eos = bd.get("eos_count"), cd.get("eos_count")
        eos_delta_dir[d] = (c_eos - b_eos) if (_finite(b_eos) and _finite(c_eos)) else None
        chrfpp_delta_dir[d] = cd["strict_chrfpp"] - bd["strict_chrfpp"]
        bs, cs = bd.get("strict_chrfpp_sentence_mean"), cd.get("strict_chrfpp_sentence_mean")
        sent_delta_dir[d] = (cs - bs) if (_finite(bs) and _finite(cs)) else None
        bc, cc = bd.get("comet"), cd.get("comet")
        comet_delta_dir[d] = (cc - bc) if (_finite(bc) and _finite(cc)) else None
        for rid in sorted(rid for rid in b_rows if b_rows[rid]["direction"] == d and rid in c_rows):
            rb, rc = b_rows[rid], c_rows[rid]
            if (rb["status"] == "LENGTH") != (rc["status"] == "LENGTH"):
                cap_changed_ids.add(rid)
            if bool(rb.get("eos_reached")) != bool(rc.get("eos_reached")):
                eos_changed_ids.add(rid)
            if rb.get("text") != rc.get("text"):
                text_changed_ids.add(rid)
            if (rb.get("flags") or {}) != (rc.get("flags") or {}):
                flag_changed_ids.add(rid)
    fact_flag_diffs = {}
    for rule in all_rules:
        fact_flag_diffs[rule] = {
            d: (c_dirs[d].get("domain_flags") or {}).get(rule, 0)
               - (b_dirs[d].get("domain_flags") or {}).get(rule, 0)
            for d in sorted(b_dirs) if d in c_dirs
        }

    cap_match = bool(denom_match and all(v == 0 for v in cap_delta_dir.values()) and not cap_changed_ids)
    eos_observed_ok = bool(b_dirs) and set(b_dirs) == set(c_dirs) and all(
        b_dirs[d].get("eos_rate") is not None and c_dirs[d].get("eos_rate") is not None for d in b_dirs)
    eos_match = bool(denom_match and eos_observed_ok
                     and all(v == 0 for v in eos_delta_dir.values() if v is not None)
                     and not eos_changed_ids)
    if not eos_observed_ok:
        reasons.append("BATCH_EOS_UNOBSERVED")
    elif not eos_match:
        reasons.append("BATCH_EOS_DIFF")
    if not cap_match and denom_match:
        reasons.append("BATCH_TRUNCATION_DIFF")

    b_exec, c_exec = base.get("execution") or {}, cand.get("execution") or {}
    rep_match = bool(denom_match and b_exec.get("controls_digest") == c_exec.get("controls_digest")
                     and b_exec.get("repetition_penalty") == c_exec.get("repetition_penalty")
                     and b_exec.get("actual_controls_match", True) is not False
                     and c_exec.get("actual_controls_match", True) is not False)
    if not rep_match and denom_match:
        reasons.append("BATCH_REPETITION_PENALTY_OR_CONTROLS_DIFF")

    chrfpp_match = bool(denom_match and all(abs(v) <= chrfpp_tolerance for v in chrfpp_delta_dir.values()))
    if denom_match and not chrfpp_match:
        reasons.append("BATCH_CHRFPP_DRIFT")

    b_has_comet = bool(b_dirs) and all(_finite(b_dirs[d].get("comet")) for d in b_dirs)
    c_has_comet = bool(c_dirs) and all(_finite(c_dirs[d].get("comet")) for d in c_dirs)
    if not b_has_comet and not c_has_comet:
        comet_status, comet_match = "NOT_MEASURED", None
    elif b_has_comet != c_has_comet:
        comet_status, comet_match = "ASYMMETRIC", False
        if denom_match:
            reasons.append("BATCH_COMET_MEASUREMENT_ASYMMETRY")
    else:
        comet_status = "MEASURED"
        comet_match = bool(denom_match and all(
            v is not None and abs(v) <= comet_tolerance for v in comet_delta_dir.values()))
        if denom_match and not comet_match:
            reasons.append("BATCH_COMET_DRIFT")

    facts_checked = bool(all_rules)
    facts_match = (all(v == 0 for per_d in fact_flag_diffs.values() for v in per_d.values())
                   and not flag_changed_ids) if facts_checked else None
    if denom_match and facts_checked and not facts_match:
        reasons.append("BATCH_FACT_FLAG_DIFF")

    equivalent = bool(denom_match and cap_match and eos_match and rep_match
                      and chrfpp_match and comet_match is not False and facts_match is not False)
    n_ref = next((b_dirs[d]["n"] for d in sorted(b_dirs)
                  if type(b_dirs[d].get("n")) is int), None)
    return {
        "batch_size": (c_exec.get("requested_batch_size") or c_exec.get("configured_batch_size")),
        "reference_batch_size": 1, "n": n_ref, "denominator_match": bool(denom_match),
        "equivalent": equivalent, "reasons": sorted(set(reasons)),
        "eos": {"match": eos_match, "delta_by_direction": eos_delta_dir,
                "changed_count": len(eos_changed_ids), "changed_ids": sorted(eos_changed_ids)},
        "truncation": {"match": cap_match, "delta_count_by_direction": cap_delta_dir,
                       "changed_count": len(cap_changed_ids), "changed_ids": sorted(cap_changed_ids)},
        "repetition_penalty": {"match": rep_match,
                               "baseline": b_exec.get("repetition_penalty"),
                               "candidate": c_exec.get("repetition_penalty")},
        "chrfpp": {"match": chrfpp_match, "delta_by_direction": chrfpp_delta_dir,
                   "sentence_mean_delta_by_direction": sent_delta_dir},
        "comet": {"status": comet_status, "match": comet_match, "delta_by_direction": comet_delta_dir},
        "facts": {"checked": facts_checked, "match": facts_match,
                  "domain_flag_diffs": fact_flag_diffs, "changed_row_count": len(flag_changed_ids)},
        "output_diff_count": len(text_changed_ids), "changed_output_ids": sorted(text_changed_ids),
        "output_exact_match": bool(denom_match and not text_changed_ids),
        "includes_reference_text": False, "includes_output_text": False,
    }
