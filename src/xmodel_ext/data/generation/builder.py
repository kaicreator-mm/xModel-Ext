"""Durable, bounded synthetic FIT candidate builder, independent of training."""
from dataclasses import asdict
from pathlib import Path
from contextlib import contextmanager
import sqlite3
import hashlib
import os
from ...contracts import canonical, digest, loads, require, DIRECTIONS
from .._legacy_jsonl import normalized
from . import GenerationRequest
from .deepseek import DeepSeekAdapter, teacher_ref
from .factory import demand_spec, coverage_status, input_digest, METHOD

VERSION="dataset-builder-v1"
SCHEMAS={"translation","instruction"}

def configured_teacher():
    key=os.environ.get("DEEPSEEK_API_KEY")
    enabled=os.environ.get("XMODEL_EXT_ALLOW_REMOTE")=="1"
    valid=bool(key and key.strip()==key and chr(10) not in key and chr(13) not in key)
    return DeepSeekAdapter(api_key=key if enabled and valid else None,allow_remote=enabled and valid),enabled and valid

def _text(value,n,empty=False):
    require(isinstance(value,str) and len(value)<=n and (empty or bool(value.strip())), "invalid text field")
    return value.strip()

def make_plan(project_id,domain,brief,schema,direction,count,batch_size,max_tokens,adapter):
    domain=_text(domain,120);brief=_text(brief,3000)
    require(schema in SCHEMAS,"unsupported dataset schema")
    require(direction in DIRECTIONS if schema=="translation" else direction is None,"invalid direction")
    require(type(count) is int and 1<=count<=80,"count must be 1..80")
    require(type(batch_size) is int and 1<=batch_size<=8,"batch size must be 1..8")
    require(type(max_tokens) is int and 256<=max_tokens<=4096,"invalid output token limit")
    batches=[]
    for start in range(0,count,batch_size):
        n=min(batch_size,count-start)
        fields='{"source":"...","target":"..."}' if schema=="translation" else '{"instruction":"...","input":"...","output":"..."}'
        prompt=("Generate synthetic training candidates, not evaluation or retention data. "
                "Use fictional examples and do not reproduce personal records. "
                "Return a JSON array only, with exactly "+str(n)+" objects shaped "+fields+". "
                "Do not use markdown, explanations or extra keys. Diversify scenarios; each item should be self-contained. "
                +"Domain: "+domain+". Task: "+brief+". Schema: "+schema+". Direction: "+str(direction)
                +". Batch "+str(len(batches)+1)+", example slots "+str(start+1)+" through "+str(start+n)+".")
        batches.append({"index":len(batches),"count":n,"prompt":prompt})
    spec={"method":VERSION,"project_id":project_id,"domain":domain,"brief":brief,"schema":schema,
          "direction":direction,"count":count,"batch_size":batch_size,"max_tokens":max_tokens,
          "teacher":asdict(adapter.identity),"route_digest":adapter.route_digest,"batches":batches}
    return digest(spec),spec

class DatasetBuilder:
    def __init__(self,path):
        self.path=Path(path)
        with self._db() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS plans(id TEXT PRIMARY KEY, project TEXT NOT NULL, spec TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS batches(plan TEXT NOT NULL, idx INTEGER NOT NULL, state TEXT NOT NULL,
              receipt TEXT, rows TEXT, rejected TEXT, PRIMARY KEY(plan,idx), FOREIGN KEY(plan) REFERENCES plans(id));
            CREATE TABLE IF NOT EXISTS feedback(parent TEXT PRIMARY KEY, options TEXT NOT NULL, receipt TEXT NOT NULL,
              child TEXT UNIQUE, FOREIGN KEY(parent) REFERENCES plans(id), FOREIGN KEY(child) REFERENCES plans(id));
            """)
    @contextmanager
    def _db(self):
        db=sqlite3.connect(self.path,timeout=10)
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:db.close()

    def _spec(self,db,project,plan):
        row=db.execute("SELECT spec FROM plans WHERE id=? AND project=?",(plan,project)).fetchone()
        if row is None:raise KeyError("dataset plan not found")
        spec=loads(row["spec"])
        require(digest(spec)==plan,"dataset plan drift")
        return spec

    def plan(self,project,domain,brief,schema,direction,count,batch_size,max_tokens,adapter):
        pid,spec=make_plan(project,domain,brief,schema,direction,count,batch_size,max_tokens,adapter)
        return self._save(project,pid,spec)

    def plan_demand(self,project,domain,brief,schema,recipe,strata,budget,batch_size,max_tokens,adapter,existing=None,**method_options):
        pid,spec=demand_spec(project,domain,brief,schema,recipe,strata,budget,batch_size,max_tokens,adapter,existing,**method_options)
        return self._save(project,pid,spec)

    def _insert(self,db,project,pid,spec):
        db.execute("INSERT OR IGNORE INTO plans VALUES(?,?,?)",(pid,project,canonical(spec).decode()))
        require(self._spec(db,project,pid)==spec,"plan identity collision")
        for b in spec["batches"]:
            db.execute("INSERT OR IGNORE INTO batches(plan,idx,state) VALUES(?,?,'PENDING')",(pid,b["index"]))

    def _save(self,project,pid,spec):
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._insert(db,project,pid,spec)
        return self.status(project,pid)

    def refill(self,project,parent,adapter,output_root,**options):
        from .feedback import refill
        return refill(self,project,parent,adapter,output_root,**options)

    def status(self,project,plan):
        with self._db() as db:
            spec=self._spec(db,project,plan)
            records=db.execute("SELECT * FROM batches WHERE plan=? ORDER BY idx",(plan,)).fetchall()
        batches=[{"index":r["idx"],"state":r["state"],"accepted":len(loads(r["rows"])) if r["rows"] else 0,
                  "rejected":loads(r["rejected"]) if r["rejected"] else [],
                  "receipt":loads(r["receipt"]) if r["receipt"] else None} for r in records]
        preview=[item for r in records if r["rows"] for item in loads(r["rows"])][:5]
        pending=[b["index"] for b in batches if b["state"]=="PENDING"]
        in_flight=any(b["state"]=="IN_FLIGHT" for b in batches)
        coverage=coverage_status(spec,[loads(r["rows"]) for r in records if r["rows"]]) if spec["method"]==METHOD else None
        public_spec={k:v for k,v in spec.items() if k not in {"existing_input_digests","method_contexts"}}
        if spec.get("method_pool",{}).get("includes_selected_context"):
            public_spec["batches"]=[{k:v for k,v in b.items() if k!="prompt"}|{"prompt_digest":digest(b["prompt"])} for b in spec["batches"]]
        return {"plan_id":plan,"scope":"SYNTHETIC_FIT_CANDIDATE","spec":public_spec,"batches":batches,"coverage":coverage,
                "accepted":sum(b["accepted"] for b in batches),"preview":preview,"next_batch":pending[0] if pending and not in_flight else None,
                "state":"IN_FLIGHT" if in_flight else "PENDING" if pending else "FINISHED",
                "data_admission":"UNKNOWN","training_authorized":False}

    def advance(self,project,plan,index,adapter,*,approved,remote_configured):
        require(approved is True and remote_configured is True,"explicit remote execution and configuration required")
        require(type(index) is int and index>=0,"invalid batch index")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            spec=self._spec(db,project,plan)
            require(asdict(adapter.identity)==spec["teacher"] and adapter.route_digest==spec["route_digest"],"teacher route changed")
            require(index<len(spec["batches"]),"invalid batch index")
            state=db.execute("SELECT state FROM batches WHERE plan=? AND idx=?",(plan,index)).fetchone()["state"]
            if state!="PENDING":
                already=True
            else:
                already=False
                first=db.execute("SELECT MIN(idx) FROM batches WHERE plan=? AND state='PENDING'",(plan,)).fetchone()[0]
                require(first==index,"execute next pending batch")
                require(db.execute("SELECT 1 FROM batches WHERE plan=? AND state='IN_FLIGHT'",(plan,)).fetchone() is None,"batch in flight; no automatic replay")
                db.execute("UPDATE batches SET state='IN_FLIGHT' WHERE plan=? AND idx=?",(plan,index))
        if already:return self.status(project,plan)
        # Claim is committed before the provider call. A crash leaves IN_FLIGHT:
        # do not automatically re-send a potentially billable request.
        b=spec["batches"][index]
        req=GenerationRequest(adapter.identity,adapter.route_digest,plan+":"+str(index),b["prompt"],spec["max_tokens"])
        result=adapter.generate(req)
        require(isinstance(result,dict) and result.get("id")==req.row_id,"invalid generation receipt")
        receipt={k:v for k,v in result.items() if k!="text"}
        receipt["text_digest"]=digest(result.get("text",""))
        accepted=[];rejected=[]
        demand=spec["method"]==METHOD
        direction=b["direction"] if demand else spec["direction"]
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            prior=[item for row in db.execute("SELECT rows FROM batches WHERE plan=? AND rows IS NOT NULL",(plan,)) for item in loads(row["rows"])]
            fields=("source","target") if spec["schema"]=="translation" else ("instruction","input","output")
            def key(row):return tuple(normalized(row[x]).casefold() for x in fields)
            seen={key(r) for r in prior}
            input_keys={key(r)[:-1] for r in prior}
            if demand:
                known_inputs=set(spec["existing_input_digests"])|{input_digest(spec["schema"],r.get("direction"),r) for r in prior}
            if result.get("status")!="COMPLETE":
                rejected.append({"reason":"INCOMPLETE_PROVIDER_RESPONSE","status":result.get("status")})
            else:
                try:
                    items=loads(result["text"])
                    require(type(items) is list and len(items)==b["count"],"wrong batch shape or count")
                except (ValueError,TypeError,KeyError):
                    items=[];rejected.append({"reason":"INVALID_JSON_OR_COUNT"})
                for i,item in enumerate(items):
                    try:
                        require(type(item) is dict and set(item)==set(fields),"unexpected fields")
                        clean={x:_text(item[x],4096,empty=x=="input") for x in fields}
                        k=key(clean)
                        if demand:
                            ik=input_digest(spec["schema"],direction,clean)
                            require(ik not in known_inputs,"duplicate or conflicting existing/generated input")
                            known_inputs.add(ik)
                        else:
                            require(k not in seen,"duplicate")
                            require(k[:-1] not in input_keys,"conflicting supervision for repeated input")
                            seen.add(k);input_keys.add(k[:-1])
                        rid=plan[:20]+"-"+str(index)+"-"+str(i)
                        row={**clean,"id":rid,"group":rid,"role":"FIT","origin":"synthetic_teacher_candidate",
                             "generation_plan":plan,"generation_batch":index,"provider_receipt_digest":digest(receipt)}
                        if spec["schema"]=="translation":row["direction"]=direction
                        if demand:row.update(factory_stratum=b["stratum"],recipe_ref=spec["recipe_ref"])
                        if spec.get("method_pool"):row.update(generation_methods=spec["method_pool"]["methods"],generation_context_digest=b["context_digest"])
                        accepted.append(row)
                    except (ValueError,TypeError,KeyError) as exc:
                        rejected.append({"index":i,"reason":str(exc)})
            state="COMPLETE" if len(accepted)==b["count"] else "PARTIAL" if accepted else "FAILED"
            db.execute("UPDATE batches SET state=?,receipt=?,rows=?,rejected=? WHERE plan=? AND idx=? AND state='IN_FLIGHT'",
                       (state,canonical(receipt).decode(),canonical(accepted).decode(),canonical(rejected).decode(),plan,index))
        return self.status(project,plan)

    def advance_window(self,project,plan,start,max_batches,adapter,*,approved,remote_configured):
        require(approved is True and remote_configured is True,"explicit remote execution and configuration required")
        require(type(start) is int and start>=0 and type(max_batches) is int and 1<=max_batches<=4,"invalid execution window")
        status=self.status(project,plan)
        require(start<len(status["batches"]),"invalid start index")
        # Fixed indices: repeat the same window, never extend to new batches.
        for index in range(start,min(start+max_batches,len(status["batches"]))):
            status=self.advance(project,plan,index,adapter,approved=True,remote_configured=True)
            if status["state"]=="IN_FLIGHT" or status["batches"][index]["state"] in {"FAILED","PARTIAL"}:break
        return status

    def export(self,project,plan):
        with self._db() as db:
            spec=self._spec(db,project,plan)
            rows=[item for r in db.execute("SELECT rows FROM batches WHERE plan=? AND rows IS NOT NULL ORDER BY idx",(plan,)) for item in loads(r["rows"])]
        require(bool(rows),"no accepted candidate rows")
        content=b"".join(canonical(row)+b"\n" for row in rows)
        return {"plan_id":plan,"schema":spec["schema"],"scope":"SYNTHETIC_FIT_CANDIDATE","rows":len(rows),
                "sha256":hashlib.sha256(content).hexdigest(),"jsonl":content.decode(),"data_admission":"UNKNOWN","training_authorized":False}
