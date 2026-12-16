"""Sequential demand continuation: quality-screened candidates, not training admission."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
from ...contracts import canonical,digest,loads,require
from ..quality import assess,parse_fit
from ..intake import MAX_BYTES,MAX_ROWS,publish_rows
from .factory import METHOD,demand_spec,input_digest

VERSION="fit-gap-iteration-v1"

def _pack(rows):
    raw=b"".join(canonical(r)+b"\n" for r in rows)
    require(len(raw)<=MAX_BYTES and len(rows)<=MAX_ROWS,"iteration data exceeds local bounds")
    return raw

def _record(row):
    raw=loads(row["record"])
    require(digest(raw)==row["record_digest"],"iteration receipt drift")
    return raw

def _prepare(builder,db,project,plan,adapter,existing,budget,near_threshold,check_language,repairs,expected_source):
    spec=builder._spec(db,project,plan)
    require(spec["method"]==METHOD,"iteration requires a demand plan")
    require(asdict(adapter.identity)==spec["teacher"] and adapter.route_digest==spec["route_digest"],"teacher route changed")
    require(type(budget) is int and 1<=budget<=80,"invalid next round budget")
    batches=db.execute("SELECT * FROM batches WHERE plan=? ORDER BY idx",(plan,)).fetchall()
    require(len(batches)==len(spec["batches"]) and all(b["state"] in {"COMPLETE","PARTIAL","FAILED"} for b in batches),"finish all current batches before feedback; in-flight work is never replayed")
    link=db.execute("SELECT * FROM iterations WHERE project=? AND child=?",(project,plan)).fetchone()
    if link:
        parent=_record(link)
        require(existing is None,"child baseline is already bound")
        base=parent["effective_rows"]
        require(hashlib.sha256(_pack(base)).hexdigest()==parent["effective_sha256"],"iteration baseline drift")
        round_no=parent["round"]+1
    else:
        base=[];round_no=1
        if spec["existing_file_sha256"] is not None:
            require(existing is not None,"select original existing FIT file")
            p=Path(existing);require(p.is_file() and p.stat().st_size<=MAX_BYTES,"invalid baseline file")
            raw=p.read_bytes()
            require(hashlib.sha256(raw).hexdigest()==spec["existing_file_sha256"],"original baseline changed")
            base=parse_fit(raw)
        else:require(existing is None,"original plan had no existing FIT file")
    generated=[r for b in batches if b["rows"] for r in loads(b["rows"])]
    rows=base+generated;raw=_pack(rows);source_sha=hashlib.sha256(raw).hexdigest()
    require(not repairs or expected_source is not None,"bind repair to screened source")
    require(expected_source is None or expected_source==source_sha,"round source changed")
    if rows:
        report,effective=assess(rows,spec["schema"],source_sha256=source_sha,near_threshold=near_threshold,check_language=check_language,repairs=repairs)
    else:
        require(not repairs,"nothing to repair")
        effective=[]
        report={"scope":"FIT_QUALITY_CANDIDATE","state":"SCREENED","report_id":digest({"empty":source_sha,"schema":spec["schema"],"near_threshold":near_threshold,"check_language":check_language}),"source_sha256":source_sha,"rows":0,"accepted":0,"review":0,"rejected":0,"reason_counts":{},"findings":[],"review_preview":[],"coverage":[],"near_scan_truncated":False,"semantic_quality":"NOT_EVALUATED"}
    effective_raw=_pack(effective);effective_sha=hashlib.sha256(effective_raw).hexdigest()
    # Reuse exact demand compiler for group-counting semantics. Do not forward
    # selected teacher context from the prior round without a new choice.
    strata=[{k:d[k] for k in ("id","description","direction","target_groups")} for d in spec["coverage"]]
    with TemporaryDirectory() as td:
        path=Path(td)/"effective.jsonl"
        if effective:path.write_bytes(effective_raw)
        _,child=demand_spec(project,spec["domain"],spec["brief"],spec["schema"],spec["recipe_ref"],strata,budget,spec["batch_size"],spec["max_tokens"],adapter,path if effective else None,methods=["self_instruct","hard_cases"])
    # Exclude even previously rejected inputs, without using them as coverage.
    prior=set(spec["existing_input_digests"])
    for row in generated:
        prior.add(input_digest(spec["schema"],row.get("direction"),row))
    child["existing_input_digests"]=sorted(set(child["existing_input_digests"])|prior)
    child["iteration_parent"]=plan;child["iteration_round"]=round_no+1;child["iteration_quality_report"]=report["report_id"]
    gap=sum(d["initial_gap"] for d in child["coverage"])
    before=sum(d["initial_gap"] for d in spec["coverage"])
    # With an initial unfiltered baseline, effective coverage can decrease.
    state="TARGET_MET" if gap==0 else "RETRY_REQUIRED" if gap>=before else "NEXT_READY"
    child_id=digest(child) if gap else None
    public={"scope":"FIT_GAP_ITERATION","parent_plan":plan,"round":round_no,"state":state,"before_gap":before,"remaining_gap":gap,
            "coverage":child["coverage"],"quality":report,"next_plan_id":child_id,"next_methods":["self_instruct","hard_cases"],"next_budget":budget,
            "context_reused":False,"effective_sha256":effective_sha,"effective_rows":len(effective),"generated_rows":len(generated),
            "data_admission":"UNKNOWN","training_authorized":False}
    record={"version":VERSION,"round":round_no,"public":public,"effective_rows":effective,"effective_sha256":effective_sha,
            "source_rows":rows,"source_sha256":source_sha,"repairs":repairs or [],"child_spec":child if gap else None}
    public["feedback_id"]=digest({"parent":plan,"record":record})
    return record

def committed_feedback(builder,project,plan,output_root):
    from ..intake import candidate_asset
    with builder._db() as db:
        builder._spec(db,project,plan)
        prior=db.execute("SELECT * FROM iterations WHERE project=? AND parent=?",(project,plan)).fetchone()
        if prior is None:return None
        record=_record(prior)
    sha=record["effective_sha256"] if record["effective_rows"] else None
    dest=Path(output_root)/(sha+".jsonl") if sha else None
    if dest is not None and dest.exists():candidate_asset(dest)
    return {**record["public"],"committed":True,"candidate_path":str(dest) if dest is not None and dest.exists() else None,"candidate_sha256":sha}

def feedback(builder,project,plan,adapter,*,existing=None,budget=20,near_threshold=.85,check_language=True,repairs=None,expected_source=None):
    with builder._db() as db:
        builder._spec(db,project,plan)
        prior=db.execute("SELECT * FROM iterations WHERE project=? AND parent=?",(project,plan)).fetchone()
        if prior:return {**_record(prior)["public"],"committed":True}
        record=_prepare(builder,db,project,plan,adapter,existing,budget,near_threshold,check_language,repairs,expected_source)
        return {**record["public"],"committed":False}

def commit(builder,project,plan,adapter,output_root,*,expected_feedback,existing=None,budget=20,near_threshold=.85,check_language=True,repairs=None,expected_source=None,retry=False,stop=False):
    require(type(retry) is bool and type(stop) is bool and not (retry and stop),"invalid retry/stop decision")
    with builder._db() as db:
        db.execute("BEGIN IMMEDIATE");builder._spec(db,project,plan)
        prior=db.execute("SELECT * FROM iterations WHERE project=? AND parent=?",(project,plan)).fetchone()
        if prior:record=_record(prior)
        else:record=_prepare(builder,db,project,plan,adapter,existing,budget,near_threshold,check_language,repairs,expected_source)
        public=record["public"]
        require(public["feedback_id"]==expected_feedback,"iteration feedback changed")
        require(public["state"]!="RETRY_REQUIRED" or retry or stop or prior is not None,"no gap improvement; explicitly choose another round or stop")
        if prior is None and stop and public["state"]!="TARGET_MET":
            public.update(state="STOPPED",next_plan_id=None,stop_reason="USER_STOPPED_WITH_REMAINING_GAP")
            record["child_spec"]=None
        effective=record["effective_rows"]
        if effective:
            dest,sha=publish_rows(effective,output_root)
            require(sha==record["effective_sha256"],"candidate export drift")
        else:dest=sha=None
        child=public["next_plan_id"]
        if prior is None:
            if child:builder._insert(db,project,child,record["child_spec"])
            db.execute("INSERT INTO iterations(parent,project,child,record,record_digest) VALUES(?,?,?,?,?)",(plan,project,child,canonical(record).decode(),digest(record)))
        return {**public,"committed":True,"candidate_path":str(dest) if dest else None,"candidate_sha256":sha}
