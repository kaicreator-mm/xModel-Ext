"""Directional translation metrics using native SacreBLEU."""
from collections import Counter
from ..contracts import require

def evaluate(rows, outputs):
    from sacrebleu.metrics import CHRF
    require(bool(rows), "empty evaluation")
    require(all(r["role"] in {"DEV_SELECTION","INDEPENDENT_EVAL","RETENTION"}
                for r in rows), "evaluation requires evaluation-role rows")
    require(len({r["role"] for r in rows})==1,"evaluate one role at a time")
    refs={r["id"]:r for r in rows}
    require(len(refs)==len(rows),"duplicate reference IDs")
    by_id={}
    for out in outputs:
        require(isinstance(out,dict) and isinstance(out.get("id"),str)
                and isinstance(out.get("text"),str),"invalid output")
        require(out["id"] not in by_id,"duplicate output")
        require(out.get("status") in {"EOS","LENGTH","FAILED","UNKNOWN"},"invalid stop status")
        by_id[out["id"]]=out
    require(set(refs)==set(by_id),"output denominator mismatch")
    result={}
    for direction in sorted({r["direction"] for r in rows}):
        group=[r for r in rows if r["direction"]==direction]
        raw=[]; strict=[]; reference=[]; counts=Counter()
        for r in group:
            o=by_id[r["id"]]
            raw.append(o["text"])
            reference.append(r["target"])
            counts[o["status"]]+=1
            strict.append(o["text"] if o["status"]=="EOS" and o["text"].strip() else "")
        metric=CHRF(char_order=6,word_order=2,beta=2,lowercase=False)
        raw_score=metric.corpus_score(raw,[reference]).score
        strict_score=metric.corpus_score(strict,[reference]).score
        result[direction]={"n":len(group),"raw_chrfpp":raw_score,
                           "strict_chrfpp":strict_score,
                           "complete":sum(bool(s.strip()) for s in strict),
                           "status_counts":dict(counts),
                           "signature":str(metric.get_signature())}
    return {"schema":1,"role":rows[0]["role"],"directions":result,
            "semantic_adjudication":"NOT_RUN","data_admission":"UNKNOWN"}
