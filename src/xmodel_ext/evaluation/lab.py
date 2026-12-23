"""EV01 studio comparisons on existing E01 scored receipts.

Pair identities and denominators are checked by E01. Feedback is deliberately
restricted to DEV_SELECTION aggregate counts, never held-out text or references.
"""
from collections import Counter
import hashlib
import re
from ..contracts import DIRECTIONS, canonical, digest, loads, record_identity, require
from ..contracts.identity import NAMESPACES, sha256
from ..contracts.directional import DirectionSetContract
from .directional import (_comparable, development_gate, paired_family_intervals,
                          INCOMPLETE_MARKERS, SEMANTIC_STATUSES)

FEEDBACK_GAP_KINDS = frozenset({
    "COMPLETION_GAP", "DOMAIN_RULE_GAP", "QUALITY_REGRESSION",
    "LENGTH_CAP_GAP", "SEVERE_SEMANTIC_GAP", "METRIC_DIVERGENCE_GAP",
})
_RULE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,63}")


def _size(record,model_digest):
    require(type(record) is dict and record.get("model_digest")==model_digest,"asset score identity mismatch")
    for key in ("file_bytes","parameters"):
        value=record.get(key)
        require(value is None or type(value) is int and value>0,"invalid asset measure")
    return {k:record.get(k) for k in ("file_bytes","parameters")}


def _paired_delta_intervals(direction,a,b,bd,cd,dc,ds,rows_a):
    iv_c,iv_b=cd.get("intervals"),bd.get("intervals")
    if not (isinstance(iv_c,dict) and isinstance(iv_b,dict) and ds is not None):
        return None
    if iv_c.get("method")!=iv_b.get("method") or not (type(iv_c.get("resamples")) is int and iv_c["resamples"]>0):
        return None
    rows=[r for r in b["rows"] if r["direction"]==direction]
    if not all("chrfpp_stats" in r and "chrfpp_stats" in rows_a[r["id"]] for r in rows):
        return None
    base_items=[{"id":r["id"],"group":r["group"],"chrfpp_stats":rows_a[r["id"]]["chrfpp_stats"]} for r in rows]
    cand_items=[{"id":r["id"],"group":r["group"],"chrfpp_stats":r["chrfpp_stats"]} for r in rows]
    return paired_family_intervals(base_items,cand_items,point_corpus=dc,point_sentence=ds,
                                   resamples=iv_c["resamples"],seed=iv_c.get("seed",0),
                                   confidence=iv_c.get("confidence",0.95))


def compare_pair(baseline,candidate,*,baseline_asset,candidate_asset):
    """Matched evaluation only (never a matched training-budget claim).

    Adds sentence-mean vs corpus chrF++ divergence, length-cap and semantic
    adjudication summaries, actual family counts, aggregate paired family delta
    intervals and a development gate. Because pair.training_budget_matched is False,
    its development gate uses budget_matched=False and never declares a budget-
    verified win; only an outer verified-budget comparison (compare_data_arms) may
    rebind its own verified budget result. Row/reference/output text is never emitted.
    Absent reference-coverage keys surface as None (UNKNOWN), never default 0/n.
    """
    _comparable(baseline,candidate)
    a,b=baseline.report,candidate.report
    require(a["model_digest"]!=b["model_digest"],"distinct evaluated models required")
    sizes=[_size(baseline_asset,a["model_digest"]),_size(candidate_asset,b["model_digest"])]
    metrics={}
    rows_a={r["id"]:r for r in a["rows"]}
    for direction,cd in b["directions"].items():
        bd=a["directions"][direction]
        require(cd["n"]==bd["n"] and cd["n"]>0,"denominator mismatch")
        transitions=Counter()
        for r in b["rows"]:
            if r["direction"]!=direction:continue
            p=rows_a[r["id"]]
            transitions[p["status"]+"->"+r["status"]]+=1
        resource={}
        for name,count in (("latency_ms_total","latency_n"),("generated_tokens","tokens_n"),("peak_vram_bytes","peak_n")):
            x,y=bd["resources"],cd["resources"]
            # Only compare fully observed denominators. Peak is max, not sum.
            complete=x[count]==y[count]==cd["n"] and x[name] is not None and y[name] is not None
            resource[name]={"baseline":x[name],"candidate":y[name],"baseline_n":x[count],
                            "candidate_n":y[count],"delta":y[name]-x[name] if complete else None}
        dc=cd["strict_chrfpp"]-bd["strict_chrfpp"]
        bs,cs=bd.get("strict_chrfpp_sentence_mean"),cd.get("strict_chrfpp_sentence_mean")
        ds=(cs-bs) if (bs is not None and cs is not None) else None
        div=bool(ds is not None and ((ds>0 and dc<0) or (ds<0 and dc>0)))
        spcn=bool(ds is not None and ds>0 and dc<0)
        bsem=bd.get("semantic_status") if bd.get("semantic_status") in SEMANTIC_STATUSES else "PENDING_REVIEW"
        csem=cd.get("semantic_status") if cd.get("semantic_status") in SEMANTIC_STATUSES else "PENDING_REVIEW"
        bcap=bd.get("length_cap_count",bd.get("status_counts",{}).get("LENGTH",0))
        ccap=cd.get("length_cap_count",cd.get("status_counts",{}).get("LENGTH",0))
        brate=bd.get("length_cap_rate",bcap/bd["n"])
        crate=cd.get("length_cap_rate",ccap/cd["n"])
        markers=sorted({m for m in cd.get("incomplete_markers",()) if m in INCOMPLETE_MARKERS})
        delta_iv=_paired_delta_intervals(direction,a,b,bd,cd,dc,ds,rows_a)
        gate=development_gate(bd,cd,budget_matched=False)
        metrics[direction]={"n":cd["n"],"baseline_chrfpp":bd["strict_chrfpp"],
            "candidate_chrfpp":cd["strict_chrfpp"],"delta_chrfpp":dc,
            "delta_corpus_chrfpp":dc,
            "baseline_sentence_chrfpp":bs,"candidate_sentence_chrfpp":cs,"delta_sentence_chrfpp":ds,
            "sentence_corpus_divergent":div,"sentence_positive_corpus_negative":spcn,
            "baseline_complete":bd["complete"],"candidate_complete":cd["complete"],
            "baseline_status_counts":bd["status_counts"],"candidate_status_counts":cd["status_counts"],
            "status_transitions":dict(transitions),"baseline_severe_rate":bd["severe_rate"],
            "candidate_severe_rate":cd["severe_rate"],
            "baseline_length_cap_count":bcap,"candidate_length_cap_count":ccap,
            "baseline_length_cap_rate":brate,"candidate_length_cap_rate":crate,
            "baseline_severe_count":bd.get("severe_count",0),"candidate_severe_count":cd.get("severe_count",0),
            "baseline_disputed_count":bd.get("disputed_count",0),"candidate_disputed_count":cd.get("disputed_count",0),
            "baseline_semantic_status":bsem,"candidate_semantic_status":csem,
            "candidate_incomplete_markers":markers,
            "baseline_missing_reference_count":bd.get("missing_reference_count"),
            "candidate_missing_reference_count":cd.get("missing_reference_count"),
            "baseline_reference_count":bd.get("reference_count"),
            "candidate_reference_count":cd.get("reference_count"),
            "family_count":len({r["group"] for r in b["rows"] if r["direction"]==direction}),
            "baseline_family_count":bd.get("family_count",bd.get("groups")),
            "candidate_family_count":cd.get("family_count",cd.get("groups")),
            "delta_intervals":delta_iv,"development_gate":gate,
            "resources":resource,"candidate_domain_flags":cd["domain_flags"]}
    compression={}
    for k in sizes[0]:
        x,y=sizes[0][k],sizes[1][k]
        compression[k]={"baseline":x,"candidate":y,"reduction_fraction":1-y/x if x is not None and y is not None else None}
    body={"scope":"PAIRED_EVALUATION","role":a["role"],"namespace":a["namespace"],
          "manifest_digest":a["manifest_digest"],"protocol_digest":a["protocol_digest"],
          "baseline_score":record_identity(baseline.receipt),"candidate_score":record_identity(candidate.receipt),
          "baseline_model":a["model_digest"],"candidate_model":b["model_digest"],
          "metrics":metrics,"compression":compression,"training_budget_matched":False,
          "development_gate":{"passed":bool(metrics) and all(m["development_gate"]["passed"] for m in metrics.values()),
                              "reasons":sorted({r for m in metrics.values() for r in m["development_gate"]["reasons"]})},
          "scientific_adoption":"NOT_DETERMINED","data_admission":"UNKNOWN"}
    return {**body,"comparison_digest":digest(body)}


def bind_budget_gate(pair,baseline,candidate,*,budget_matched):
    """Rebind a paired evaluation's development gate to a verified budget result.

    Only outer compare_data_arms (after its actual token/update/control/budget checks)
    may pass budget_matched=True. Validates pair digest and score identities, never
    mutates the input pair, and returns a re-digested pair so summary/feedback digests
    remain consistent.
    """
    require(type(budget_matched) is bool,"budget_matched flag must be bool")
    require(type(pair) is dict and pair.get("scope")=="PAIRED_EVALUATION"
            and pair.get("comparison_digest")==digest({k:v for k,v in pair.items() if k!="comparison_digest"}),
            "invalid pair")
    _comparable(baseline,candidate)
    a,b=baseline.report,candidate.report
    require(pair["role"]==a["role"] and pair["manifest_digest"]==a["manifest_digest"]
            and pair["baseline_model"]==a["model_digest"] and pair["candidate_model"]==b["model_digest"],
            "pair score identity mismatch")
    out=loads(canonical(pair).decode())
    metrics={}
    for direction,m in out["metrics"].items():
        gate=development_gate(a["directions"][direction],b["directions"][direction],
                              budget_matched=budget_matched)
        metrics[direction]={**m,"development_gate":gate}
    out["metrics"]=metrics
    out["training_budget_matched"]=budget_matched
    out["development_gate"]={"passed":bool(metrics) and all(m["development_gate"]["passed"] for m in metrics.values()),
                             "reasons":sorted({r for m in metrics.values() for r in m["development_gate"]["reasons"]})}
    body={k:v for k,v in out.items() if k!="comparison_digest"}
    return {**body,"comparison_digest":digest(body)}


def evaluation_summary(domain,retention):
    """Keep domain and retention partitions separate, never average away regression."""
    for p in (domain,retention):
        require(type(p) is dict and p.get("scope")=="PAIRED_EVALUATION"
                and p.get("comparison_digest")==digest({k:v for k,v in p.items() if k!="comparison_digest"}),
                "invalid paired evaluation")
    require(domain["role"] in {"DEV_SELECTION","INDEPENDENT_EVAL"} and retention["role"]=="RETENTION",
            "distinct domain and retention roles required")
    require(all(domain[k]==retention[k] for k in ("namespace","baseline_model","candidate_model")),
            "model pair mismatch")
    body={"scope":"DOMAIN_RETENTION_COMPARISON","domain":domain,"retention":retention,
          "adoption":"NOT_DETERMINED"}
    return {**body,"summary_digest":digest(body)}


def feedback_requests(pair):
    require(type(pair) is dict and pair.get("scope")=="PAIRED_EVALUATION"
            and pair.get("comparison_digest")==digest({k:v for k,v in pair.items() if k!="comparison_digest"}),
            "invalid pair")
    if pair["role"]!="DEV_SELECTION":
        return {"state":"HOLD","reason":"ONLY_DEV_SELECTION_FEEDBACK","requests":[],
                "role":pair["role"],"includes_reference_text":False,"training_authorized":False}
    requests=[]
    for direction,m in pair["metrics"].items():
        failed=m["n"]-m["candidate_complete"]
        if failed:
            requests.append({"direction":direction,"kind":"COMPLETION_GAP","observed_count":failed})
        for name,count in sorted(m["candidate_domain_flags"].items()):
            if count:
                requests.append({"direction":direction,"kind":"DOMAIN_RULE_GAP","rule":name,"observed_count":count})
        if m["delta_chrfpp"]<0:
            requests.append({"direction":direction,"kind":"QUALITY_REGRESSION","observed_count":m["n"]})
    for direction,m in pair["metrics"].items():
        cap=m.get("candidate_length_cap_count",0)
        if cap:
            requests.append({"direction":direction,"kind":"LENGTH_CAP_GAP","observed_count":cap})
        severe=m.get("candidate_severe_count",0)
        if severe:
            requests.append({"direction":direction,"kind":"SEVERE_SEMANTIC_GAP","observed_count":severe})
        if m.get("sentence_positive_corpus_negative",False):
            requests.append({"direction":direction,"kind":"METRIC_DIVERGENCE_GAP","observed_count":m["n"]})
    return {"state":"CANDIDATE_REQUESTS","role":"DEV_SELECTION",
            "source_comparison":pair["comparison_digest"],
            "namespace":pair["namespace"],"protocol_digest":pair["protocol_digest"],
            "requests":requests,"includes_reference_text":False,"includes_output_text":False,
            "training_authorized":False}


def _clean_gap_request(r, *, allowed_directions=DIRECTIONS):
    """Whitelist one aggregate gap request so no free text can enter feedback."""
    require(type(r) is dict,"aggregate gap request object required")
    direction,kind,count=r.get("direction"),r.get("kind"),r.get("observed_count")
    require(direction in allowed_directions and kind in FEEDBACK_GAP_KINDS and type(count) is int and count>=0,
            "unsupported or non-aggregate gap request")
    out={"direction":direction,"kind":kind,"observed_count":count}
    if kind=="DOMAIN_RULE_GAP":
        rule=r.get("rule")
        require(isinstance(rule,str) and _RULE_NAME.fullmatch(rule) is not None,
                "domain rule identifier required in gap request")
        out["rule"]=rule
    return out


def _optional_digest(value):
    if value is not None:
        sha256(value)
    return value


def next_candidate_version_request(source,*,base_snapshot_digest,base_snapshot=None,direction_contract=None):
    """DEV-only request for a NEW candidate FIT data version from aggregate gaps.

    Never mutates or overwrites the original snapshot: base_snapshot_digest is
    bound as immutable parent lineage (and verified against base_snapshot bytes
    when supplied). Refuses INDEPENDENT_EVAL/RETENTION pairs, HOLD feedback,
    non-DEV feedback and unverified snapshots. Pure in-memory computation only.
    Legacy default (direction_contract=None) accepts only legacy DIRECTIONS.
    """
    sha256(base_snapshot_digest)
    if direction_contract is not None:
        require(isinstance(direction_contract, DirectionSetContract),
                "explicit direction set contract required")
        allowed_directions = direction_contract.directions
    else:
        allowed_directions = DIRECTIONS
    if base_snapshot is not None:
        require(type(base_snapshot) is bytes and
                hashlib.sha256(base_snapshot).hexdigest()==base_snapshot_digest,
                "base snapshot bytes do not match base_snapshot_digest")
    require(type(source) is dict,"pair or feedback dict required")
    before=canonical(source)
    if source.get("scope")=="PAIRED_EVALUATION":
        require(source.get("comparison_digest")==digest({k:v for k,v in source.items() if k!="comparison_digest"}),
                "pair integrity digest mismatch")
        require(source.get("role")=="DEV_SELECTION","only DEV_SELECTION evaluation may feed a candidate version")
        namespace=source.get("namespace")
        protocol_digest=_optional_digest(source.get("protocol_digest"))
        manifest_digest=_optional_digest(source.get("manifest_digest"))
        source_comparison=_optional_digest(source.get("comparison_digest"))
        feedback=feedback_requests(source)
        requests=[_clean_gap_request(r,allowed_directions=allowed_directions) for r in feedback["requests"]]
        aggregate_gaps={}
        for direction,m in source["metrics"].items():
            require(direction in allowed_directions and type(m) is dict,"invalid direction metric summary")
            n=m["n"]
            csem=m.get("candidate_semantic_status")
            if csem not in SEMANTIC_STATUSES:
                csem="PENDING_REVIEW"
            markers=sorted({x for x in m.get("candidate_incomplete_markers",()) if x in INCOMPLETE_MARKERS})
            rule_gaps={}
            for name,count in m.get("candidate_domain_flags",{}).items():
                require(isinstance(name,str) and _RULE_NAME.fullmatch(name) is not None
                        and type(count) is int and count>=0,"invalid aggregate domain flag")
                if count:
                    rule_gaps[name]=count
            aggregate_gaps[direction]={
                "n":n,"family_count":m.get("family_count"),
                "completion_gap_count":n-m["candidate_complete"],
                "length_cap_count":m.get("candidate_length_cap_count",0),
                "length_cap_rate":m.get("candidate_length_cap_rate",0.0),
                "severe_count":m.get("candidate_severe_count",0),
                "disputed_count":m.get("candidate_disputed_count",0),
                "semantic_status":csem,"incomplete_markers":markers,
                "corpus_chrfpp_delta":m.get("delta_corpus_chrfpp",m.get("delta_chrfpp")),
                "sentence_chrfpp_delta":m.get("delta_sentence_chrfpp"),
                "sentence_positive_corpus_negative":bool(m.get("sentence_positive_corpus_negative",False)),
                "domain_rule_gaps":dict(sorted(rule_gaps.items()))}
    else:
        require(source.get("state")=="CANDIDATE_REQUESTS","HOLD or non-candidate feedback is refused")
        require(source.get("role","DEV_SELECTION")=="DEV_SELECTION","only DEV_SELECTION feedback is accepted")
        require(source.get("includes_reference_text") is not True and
                source.get("training_authorized") is not True,"unredacted or training feedback refused")
        require(type(source.get("requests")) is list,"feedback requests list required")
        namespace=source.get("namespace")
        require(namespace is None or namespace in NAMESPACES,"invalid feedback namespace")
        protocol_digest=_optional_digest(source.get("protocol_digest"))
        manifest_digest=_optional_digest(source.get("manifest_digest"))
        source_comparison=_optional_digest(source.get("source_comparison"))
        unique={}
        for r in source["requests"]:
            clean=_clean_gap_request(r,allowed_directions=allowed_directions)
            unique[canonical(clean)]=clean
        requests=[unique[k] for k in sorted(unique)]
        aggregate_gaps={}
        for d in sorted({r["direction"] for r in requests}):
            by_kind={}
            for r in requests:
                if r["direction"]==d:
                    by_kind[r["kind"]]=by_kind.get(r["kind"],0)+r["observed_count"]
            aggregate_gaps[d]={"observed_counts_by_kind":dict(sorted(by_kind.items()))}
    require(namespace is None or namespace in NAMESPACES,"invalid feedback namespace")
    if base_snapshot is not None:
        require(hashlib.sha256(base_snapshot).hexdigest()==base_snapshot_digest,"base snapshot drift")
    require(canonical(source)==before,"source feedback mutated during request")
    body={"scope":"NEXT_CANDIDATE_VERSION_REQUEST","state":"CANDIDATE_VERSION_REQUEST",
          "role":"DEV_SELECTION","target_role":"FIT","namespace":namespace,
          "protocol_digest":protocol_digest,"manifest_digest":manifest_digest,
          "source_comparison":source_comparison,
          "base_snapshot_digest":base_snapshot_digest,"parent_snapshot_digest":base_snapshot_digest,
          "original_snapshot_preserved":True,"overwrite_base_snapshot":False,
          "aggregate_gaps":aggregate_gaps,"requests":requests,"has_gaps":bool(requests),
          "aggregate_only":True,"includes_reference_text":False,"includes_output_text":False,
          "includes_row_data":False,"training_authorized":False,"data_admission":"UNKNOWN",
          "scientific_adoption":"NOT_DETERMINED","requires_quality_review_and_admission":True}
    if direction_contract is not None:
        body["direction_contract_digest"] = direction_contract.contract_digest
    return {**body,"request_digest":digest(body)}
