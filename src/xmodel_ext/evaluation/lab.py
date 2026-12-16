"""EV01 studio comparisons on existing E01 scored receipts.

Pair identities and denominators are checked by E01. Feedback is deliberately
restricted to DEV_SELECTION aggregate counts, never held-out text or references.
"""
from collections import Counter
from ..contracts import digest,record_identity,require
from .directional import _comparable


def _size(record,model_digest):
    require(type(record) is dict and record.get("model_digest")==model_digest,"asset score identity mismatch")
    for key in ("file_bytes","parameters"):
        value=record.get(key)
        require(value is None or type(value) is int and value>0,"invalid asset measure")
    return {k:record.get(k) for k in ("file_bytes","parameters")}


def compare_pair(baseline,candidate,*,baseline_asset,candidate_asset):
    """Matched evaluation (not a matched training-budget claim)."""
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
        metrics[direction]={"n":cd["n"],"baseline_chrfpp":bd["strict_chrfpp"],
            "candidate_chrfpp":cd["strict_chrfpp"],"delta_chrfpp":cd["strict_chrfpp"]-bd["strict_chrfpp"],
            "baseline_complete":bd["complete"],"candidate_complete":cd["complete"],
            "baseline_status_counts":bd["status_counts"],"candidate_status_counts":cd["status_counts"],
            "status_transitions":dict(transitions),"baseline_severe_rate":bd["severe_rate"],
            "candidate_severe_rate":cd["severe_rate"],"resources":resource,
            "candidate_domain_flags":cd["domain_flags"]}
    compression={}
    for k in sizes[0]:
        x,y=sizes[0][k],sizes[1][k]
        compression[k]={"baseline":x,"candidate":y,"reduction_fraction":1-y/x if x is not None and y is not None else None}
    body={"scope":"PAIRED_EVALUATION","role":a["role"],"namespace":a["namespace"],
          "manifest_digest":a["manifest_digest"],"protocol_digest":a["protocol_digest"],
          "baseline_score":record_identity(baseline.receipt),"candidate_score":record_identity(candidate.receipt),
          "baseline_model":a["model_digest"],"candidate_model":b["model_digest"],
          "metrics":metrics,"compression":compression,"training_budget_matched":False,
          "scientific_adoption":"NOT_DETERMINED","data_admission":"UNKNOWN"}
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
        return {"state":"HOLD","reason":"ONLY_DEV_SELECTION_FEEDBACK","requests":[]}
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
    return {"state":"CANDIDATE_REQUESTS","source_comparison":pair["comparison_digest"],
            "requests":requests,"includes_reference_text":False,"training_authorized":False}
