"""EV01 studio comparisons on existing E01 scored receipts.

Pair identities and denominators are checked by E01. Feedback is deliberately
restricted to DEV_SELECTION aggregate counts, never held-out text or references.
"""
from collections import Counter
import hashlib
import re
from ..contracts import DIRECTIONS, ContractError, canonical, digest, loads, record_identity, require
from ..contracts.identity import NAMESPACES, sha256
from ..contracts.directional import DirectionSetContract
from .directional import (_comparable, development_gate, paired_family_intervals,
                          INCOMPLETE_MARKERS, SEMANTIC_STATUSES, Scored)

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


def compare_pair(baseline,candidate,*,baseline_asset,candidate_asset,protocol=None):
    """Matched evaluation only (never a matched training-budget claim).

    Adds sentence-mean vs corpus chrF++ divergence, length-cap and semantic
    adjudication summaries, actual family counts, aggregate paired family delta
    intervals and a development gate. Because pair.training_budget_matched is False,
    its development gate uses budget_matched=False and never declares a budget-
    verified win; only an outer verified-budget comparison (compare_data_arms) may
    rebind its own verified budget result. Row/reference/output text is never emitted.
    Absent reference-coverage keys surface as None (UNKNOWN), never default 0/n.

    Optional 04C ``protocol`` (ProtocolDigest or EvaluationProtocol) additionally
    binds both scores to that exact protocol_digest and, for ProtocolDigest, to its
    complete required language direction set and pinned reference manifest.
    """
    _comparable(baseline,candidate)
    a,b=baseline.report,candidate.report
    if protocol is not None:
        from .protocol import ProtocolDigest
        pdg = getattr(protocol,"protocol_digest",None)
        require(isinstance(pdg,str),"protocol must be a ProtocolDigest or EvaluationProtocol")
        require(a["protocol_digest"]==pdg and b["protocol_digest"]==pdg,
                "score protocol differs from pinned protocol")
        if isinstance(protocol,ProtocolDigest):
            req_dirs = list(protocol.directions)
            require(bool(req_dirs) and all(d in a["directions"] and d in b["directions"] for d in req_dirs),
                    "missing required direction for pinned protocol")
            pref = protocol.references
            if pref.get("manifest_digest") is not None:
                require(a["manifest_digest"]==pref["manifest_digest"],
                        "reference manifest differs from pinned protocol")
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


def compare_with_protocol(baseline,candidate,protocol,*,baseline_asset=None,candidate_asset=None,
                          baseline_extra=None,candidate_extra=None,view_refs=None,
                          selection_policy=None):
    """Non-raising fixed-protocol paired comparison + SelectionPolicy gate (04C).

    Never raises on protocol/denominator/direction mismatches: returns an explicit
    ``outcome`` (INCOMPARABLE, MISSING_DIRECTION, PENDING_REVIEW, IMPROVED, ...) and
    non-promoting ``decision`` (RETAIN_BASELINE / HOLD) with ``None`` (never 0) deltas
    where comparison is invalid or a metric is unmeasured. Metric recommendations
    (``RECOMMEND_CANDIDATE``) still carry ``adoption='NOT_DETERMINED'`` and
    ``auto_promote=False``; use ``protocol.human_adoption_decision`` for a separate
    explicit human receipt. Never emits reference or hypothesis text.
    """
    from .protocol import (EvalMethod, ProtocolDigest, _arm_summaries, _report_of,
                           compile_protocol, decide_pair_from_summaries, metric_value)
    from .directional import protocol_comparability
    if isinstance(protocol,ProtocolDigest):
        pd=protocol
    elif isinstance(protocol,EvalMethod) or type(protocol) is dict:
        pd=compile_protocol(protocol,selection_policy)
    else:
        raise ContractError("protocol must be ProtocolDigest or EvalMethod")
    b_report,c_report=_report_of(baseline),_report_of(candidate)
    b_dirs,b_doms,b_xdg=_arm_summaries(baseline,pd,baseline_extra)
    c_dirs,c_doms,c_xdg=_arm_summaries(candidate,pd,candidate_extra)

    audit=protocol_comparability(baseline,candidate,expected_directions=list(pd.directions),protocol=pd)
    audit=dict(audit)
    extra_reasons=[]
    pref=pd.references
    if pref.get("manifest_digest") is not None and (
            b_report.get("manifest_digest")!=pref["manifest_digest"]
            or c_report.get("manifest_digest")!=pref["manifest_digest"]):
        extra_reasons.append("REFERENCE_SET_MISMATCH")
    if view_refs is not None and pd.specification.get("views"):
        from ..data.processing.multilingual import ViewRef
        supplied={}
        vlist=list(view_refs.values()) if type(view_refs) is dict else list(view_refs)
        for v in vlist:
            v=v if isinstance(v,ViewRef) else ViewRef.from_dict(v)
            supplied[v.direction]=v
        for pin in pd.specification["views"]:
            v=supplied.get(pin["direction"])
            if v is None or v.digest!=pin["view_digest"] or v.dataset_digest!=pin["dataset_digest"]:
                extra_reasons.append("REFERENCE_VIEW_MISMATCH")
    if extra_reasons:
        audit["reasons"]=sorted(set(audit["reasons"])|set(extra_reasons))
        audit["arms_matched"]=False
        audit["comparable"]=False

    decided=decide_pair_from_summaries(pd,audit,c_dirs,b_dirs,c_doms,b_doms)
    gates=decided["gates"]
    mnames=[m["name"] for m in pd.metrics]

    dir_out={}
    for d in sorted(set(b_dirs)|set(c_dirs)|set(pd.directions)):
        b_sd,c_sd=b_dirs.get(d),c_dirs.get(d)
        mb={m:metric_value(b_sd,m) for m in mnames}
        mc={m:metric_value(c_sd,m) for m in mnames}
        dcomp=bool(audit.get("directions_comparable",{}).get(d,False) and audit["arms_matched"])
        deltas={m:(mc[m]-mb[m] if dcomp and mc[m] is not None and mb[m] is not None else None)
                for m in mnames}
        nb=b_sd.get("n") if isinstance(b_sd,dict) and type(b_sd.get("n")) is int else None
        nc=c_sd.get("n") if isinstance(c_sd,dict) and type(c_sd.get("n")) is int else None
        dir_out[d]={
            "present_baseline":b_sd is not None,"present_candidate":c_sd is not None,
            "comparable":dcomp,"n":(nc if dcomp and nb==nc else None),
            "baseline_n":nb,"candidate_n":nc,
            "baseline_metrics":mb,"candidate_metrics":mc,"deltas":deltas,"delta":deltas,
            "baseline_chrfpp":mb.get("chrfpp"),"candidate_chrfpp":mc.get("chrfpp"),
            "delta_chrfpp":deltas.get("chrfpp"),"delta_corpus_chrfpp":deltas.get("chrfpp"),
            "delta_sentence_chrfpp":deltas.get("chrfpp_sentence_mean"),
            "baseline_severe_rate":mb.get("severe_rate"),"candidate_severe_rate":mc.get("severe_rate"),
            "baseline_completion_rate":mb.get("completion_rate"),"candidate_completion_rate":mc.get("completion_rate"),
            "baseline_semantic_status":(b_sd.get("semantic_status") if isinstance(b_sd,dict) else None),
            "candidate_semantic_status":(c_sd.get("semantic_status") if isinstance(c_sd,dict) else None),
            "baseline_complete":(b_sd.get("complete") if isinstance(b_sd,dict) else None),
            "candidate_complete":(c_sd.get("complete") if isinstance(c_sd,dict) else None),
            "baseline_missing_reference_count":(b_sd.get("missing_reference_count") if isinstance(b_sd,dict) else None),
            "candidate_missing_reference_count":(c_sd.get("missing_reference_count") if isinstance(c_sd,dict) else None),
            "denominator":audit.get("denominators",{}).get(d),
            "direction_hard_constraints":[
                r for r in decided["hard_constraints"]["results"]
                if r["scope_key"]==d or r["scope_key"].startswith(d+"|")],
        }

    domain_out={}
    for d in sorted(set(b_doms)|set(c_doms)):
        bmap,cmap=b_doms.get(d) or {},c_doms.get(d) or {}
        req_doms=set(pd.domains) if pd.domains!=("*",) else (set(bmap)|set(cmap))
        domain_out[d]={}
        for dom in sorted(req_doms):
            bsd,csd=bmap.get(dom),cmap.get(dom)
            mb={m:metric_value(bsd,m) for m in mnames}
            mc={m:metric_value(csd,m) for m in mnames}
            same_cell=(type(bsd) is dict and type(csd) is dict and type(bsd.get("n")) is int
                       and bsd["n"]==csd.get("n") and bsd.get("row_ids_digest")==csd.get("row_ids_digest"))
            dcomp=bool(same_cell and audit["arms_matched"])
            domain_out[d][dom]={
                "present_baseline":bsd is not None,"present_candidate":csd is not None,
                "comparable":dcomp,
                "baseline_n":(bsd.get("n") if isinstance(bsd,dict) else None),
                "candidate_n":(csd.get("n") if isinstance(csd,dict) else None),
                "baseline_metrics":mb,"candidate_metrics":mc,
                "deltas":{m:(mc[m]-mb[m] if dcomp and mc[m] is not None and mb[m] is not None else None)
                          for m in mnames},
                "baseline_semantic_status":(bsd.get("semantic_status") if isinstance(bsd,dict) else None),
                "candidate_semantic_status":(csd.get("semantic_status") if isinstance(csd,dict) else None),
            }

    compression={}
    if baseline_asset is not None and candidate_asset is not None:
        b_model=b_report.get("model_digest")
        c_model=c_report.get("model_digest")
        sizes=[_size(baseline_asset,b_model),_size(candidate_asset,c_model)]
        for k in sizes[0]:
            x,y=sizes[0][k],sizes[1][k]
            compression[k]={"baseline":x,"candidate":y,
                            "reduction_fraction":1-y/x if x is not None and y is not None else None}

    b_model=b_report.get("model_digest")
    c_model=c_report.get("model_digest")
    decision=decided["decision"]
    body={
        "schema":"xmodel.r6.fixed-protocol-comparison.v1","scope":"FIXED_PROTOCOL_COMPARISON",
        "protocol_digest":pd.protocol_digest,"role":pd.role,"namespace":b_report.get("namespace"),
        "manifest_digest":b_report.get("manifest_digest"),
        "baseline_score":(record_identity(baseline.receipt) if isinstance(baseline,Scored) else digest(b_report)),
        "candidate_score":(record_identity(candidate.receipt) if isinstance(candidate,Scored) else digest(c_report)),
        "baseline_model":b_model,"candidate_model":c_model,
        "baseline_model_digest":b_model,"candidate_model_digest":c_model,
        "comparable":bool(audit["comparable"]),"arms_matched":bool(audit["arms_matched"]),
        "direction_coverage_complete":bool(gates["direction_coverage_complete"]),
        "domain_coverage_complete":bool(gates["domain_coverage_complete"]),
        "reference_complete":bool(gates["reference_complete"]),
        "semantic_review_complete":bool(gates["semantic_review_complete"]),
        "protocols_observed":audit.get("protocols",[]),
        "missing_directions":audit.get("missing_directions",[]),
        "outcome":decided["outcome"],"decision":decision,
        "gate":{"passed":bool(decided["gate_passed"]),"reasons":decided["reasons"]},
        "policy_gates":gates,"hard_constraints":decided["hard_constraints"],
        "ranking":decided["ranking"],"fallback":pd.fallback,
        "fallback_applied":decision!="RECOMMEND_CANDIDATE",
        "reasons":decided["reasons"],
        "directions":dir_out,"domain_comparisons":domain_out,"compression":compression,
        "recommended_model_digest":(c_model if decision=="RECOMMEND_CANDIDATE" else None),
        "retained_model_digest":(b_model if decision!="RECOMMEND_CANDIDATE" else None),
        "adoption":"NOT_DETERMINED","scientific_adoption":"NOT_DETERMINED",
        "auto_promote":False,"auto_adopt":False,"model_replaced":False,
        "human_adoption_required":True,"requires_user_confirmation":True,
        "training_authorized":False,"deployment_authorized":False,
        "includes_reference_text":False,"includes_output_text":False,
        "external_metrics_digest":digest({"baseline":b_xdg,"candidate":c_xdg}),
        "authenticity":"DECLARED_NOT_AUTHENTICATED",
    }
    return {**body,"comparison_digest":digest(body)}


compare_protocol_pair = compare_with_protocol
