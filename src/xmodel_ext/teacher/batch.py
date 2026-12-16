"""Durable sequential teacher execution on the existing local SQLite boundary.

Internal service interface only. The caller supplies authenticated FIT task
requests, current eligibility and trusted output validators. No client-supplied
invocation receipts, credentials, automatic retries or new scheduler.
"""
from contextlib import contextmanager, closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import sqlite3
from time import time, monotonic
from filelock import FileLock
from . import TeacherTaskRequest, TeacherTaskResult, invoke_provider, normalize_result, validate_binding
from ..contracts import ProviderModelRef, canonical, digest, loads, require
from ..contracts.identity import nonempty, sha256

TERMINAL=frozenset({"COMPLETE","FAILED","BLOCKED","LENGTH","CANCELLED","UNKNOWN","NOT_SENT"})

@dataclass(frozen=True,slots=True)
class BatchLimits:
    rows:int=80
    requests:int=80
    attempts:int=80
    attempts_per_request:int=2
    input_bytes:int=65536
    input_tokens:int=8192
    output_tokens:int=4096
    total_reserved_tokens:int=1000000
    wall_seconds:int=3600
    call_seconds:int=60
    concurrency:int=1
    def __post_init__(self):
        for n,v in asdict(self).items():require(type(v) is int and v>0,"positive finite "+n+" required")
        require(self.concurrency==1,"initial executor is sequential")
        require(self.call_seconds<=self.wall_seconds and self.output_tokens<=4096 and self.input_bytes<=65536,
                "invalid per-call limits")

def _manifest(project,run_key,requests,limits):
    nonempty(project);nonempty(run_key)
    require(isinstance(limits,BatchLimits) and type(requests) in (list,tuple) and requests,"nonempty batch required")
    require(all(isinstance(r,TeacherTaskRequest) and r.project==project for r in requests),"project/task mismatch")
    require(len({r.namespace for r in requests})==1,"mixed namespace")
    require(len({r.identity for r in requests})==len(requests),"duplicate logical request")
    rows={(r.source_view_digest,r.generation.row_id) for r in requests}
    require(len(rows)<=limits.rows and len(requests)<=limits.requests,"row/request limit")
    for r in requests:
        require(len(r.generation.prompt.encode("utf-8"))<=limits.input_bytes and
                r.generation.max_new_tokens<=limits.output_tokens,"per-call limit")
    return {"version":1,"project":project,"run_key":run_key,"requests":[r.identity for r in requests],
            "limits":asdict(limits),"namespace":requests[0].namespace}

class TeacherBatchExecutor:
    """Single live executor per existing job DB. OS-backed lock survives process death.

    Locks cover recovery and dispatch, not just SQLite writes. One immutable run
    key cannot be recreated with different limits or requests. A completed
    validated receipt is a durable same-run cache; no cross-run alias reuse.
    """
    def __init__(self,db_path):
        self.path=Path(db_path).resolve()
        self.lock=FileLock(str(self.path)+".teacher.lock",timeout=0)
        with self._db() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS teacher_runs(
              run_id TEXT PRIMARY KEY, project TEXT NOT NULL, run_key TEXT NOT NULL,
              manifest TEXT NOT NULL, deadline REAL NOT NULL, stopped TEXT,
              UNIQUE(project,run_key));
            CREATE TABLE IF NOT EXISTS teacher_attempts(
              run_id TEXT NOT NULL, request_id TEXT NOT NULL, n INTEGER NOT NULL,
              attempt_id TEXT UNIQUE NOT NULL, state TEXT NOT NULL,
              reserved INTEGER NOT NULL, observed INTEGER, result TEXT, result_digest TEXT,
              reason TEXT, PRIMARY KEY(run_id,request_id,n));
            """)
    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.path,timeout=10,isolation_level=None)) as c:
            c.row_factory=sqlite3.Row
            c.execute("PRAGMA synchronous=FULL")
            yield c
    @contextmanager
    def _tx(self,c):
        c.execute("BEGIN IMMEDIATE")
        try:yield
        except BaseException:c.rollback();raise
        else:c.commit()
    def _open(self,c,project,run_key,requests,limits):
        m=_manifest(project,run_key,requests,limits);rid=digest(m)
        with self._tx(c):
            old=c.execute("SELECT * FROM teacher_runs WHERE project=? AND run_key=?",(project,run_key)).fetchone()
            if old:
                require(old["run_id"]==rid and loads(old["manifest"])==m,"immutable run contract changed")
            else:c.execute("INSERT INTO teacher_runs VALUES(?,?,?,?,?,NULL)",(rid,project,run_key,canonical(m).decode(),time()+limits.wall_seconds))
            # Holding the OS lock proves previous owner is no longer live.
            c.execute("UPDATE teacher_attempts SET state='NOT_SENT',reason='RECOVERED_BEFORE_DISPATCH' WHERE run_id=? AND state='RESERVED'",(rid,))
            c.execute("UPDATE teacher_attempts SET state='UNKNOWN',reason='RECOVERED_IN_FLIGHT' WHERE run_id=? AND state='IN_FLIGHT'",(rid,))
        return rid
    def _latest(self,c,rid,request):
        return c.execute("SELECT * FROM teacher_attempts WHERE run_id=? AND request_id=? ORDER BY n DESC LIMIT 1",(rid,request)).fetchone()
    def _totals(self,c,rid):
        return c.execute("SELECT COUNT(*) AS attempts,COALESCE(SUM(reserved),0) AS reserved,COALESCE(SUM(observed),0) AS observed,COALESCE(SUM(CASE WHEN observed IS NULL AND state!='NOT_SENT' THEN reserved ELSE 0 END),0) AS unknown_reserved FROM teacher_attempts WHERE run_id=?",(rid,)).fetchone()
    def _stop(self,c,rid,reason):
        c.execute("UPDATE teacher_runs SET stopped=COALESCE(stopped,?) WHERE run_id=?",(reason,rid))
    def _reserve(self,c,rid,request,limits,input_bound,explicit_retry):
        require(type(input_bound) is int and 0<input_bound<=limits.input_tokens,"trusted input token bound required")
        amount=input_bound+request.generation.max_new_tokens
        with self._tx(c):
            run=c.execute("SELECT * FROM teacher_runs WHERE run_id=?",(rid,)).fetchone()
            if run["stopped"] is not None:return None
            if time()+limits.call_seconds>run["deadline"]:
                self._stop(c,rid,"DEADLINE");return None
            last=self._latest(c,rid,request.identity)
            if last and not explicit_retry:return None
            if last:
                require(last["state"] in TERMINAL-{"COMPLETE"},"retry requires terminal noncomplete attempt")
            elif explicit_retry:raise ValueError("no prior attempt to retry")
            n=1 if last is None else last["n"]+1
            totals=self._totals(c,rid)
            if n>limits.attempts_per_request or totals["attempts"]>=limits.attempts or totals["reserved"]+amount>limits.total_reserved_tokens:
                self._stop(c,rid,"WORKLOAD_LIMIT");return None
            aid=digest({"run":rid,"request":request.identity,"attempt":n})
            c.execute("INSERT INTO teacher_attempts VALUES(?,?,?,?, 'RESERVED',?,NULL,NULL,NULL,NULL)",
                      (rid,request.identity,n,aid,amount))
            return aid
    def _transition(self,c,aid,old,new,*,reason=None,result=None,observed=None):
        require(new in TERMINAL or new=="IN_FLIGHT","invalid state")
        payload=None if result is None else canonical(asdict(result)).decode()
        receipt=None if result is None else result.identity
        with self._tx(c):
            cur=c.execute("UPDATE teacher_attempts SET state=?,reason=?,result=?,result_digest=?,observed=? WHERE attempt_id=? AND state=?",
                          (new,reason,payload,receipt,observed,aid,old))
            require(cur.rowcount==1,"stale attempt transition")
    def _cache(self,row,request):
        require(row["state"]=="COMPLETE" and row["result"] is not None,"invalid cached state")
        result=TeacherTaskResult(**loads(row["result"]))
        require(result.identity==row["result_digest"] and result.request_id==request.identity and
                result.attempt_id==row["attempt_id"] and result.teacher_subject==request.teacher.subject and
                result.status=="COMPLETE","cached result identity drift")
        return result
    def run(self,project,run_key,requests,limits,*,provider_for,authorize,token_bound,validator_for,retry_ids=()):
        """Execute or resume a bounded batch synchronously. Callbacks are internal.

        authorize(request) must verify current project, FIT source and remote
        route admission even on cache hits. token_bound returns conservative
        service-owned effective input token upper bound. No automatic retry.
        The provider's actual transport timeout must be bounded; synchronous
        local calls cannot be forcibly interrupted, so late outcomes stop new work.
        """
        m=_manifest(project,run_key,requests,limits)
        require(type(retry_ids) in (tuple,list) and len(set(retry_ids))==len(retry_ids) and
                set(retry_ids)<=set(m["requests"]),"invalid retry selection")
        retry=set(retry_ids);items=[]
        with self.lock,self._db() as c:
            rid=self._open(c,project,run_key,requests,limits)
            # Validate explicit retry selections before any new side effect.
            for request_id in retry:
                last=self._latest(c,rid,request_id)
                require(last is not None and last["state"] in TERMINAL-{"COMPLETE"},
                        "retry requires prior terminal noncomplete attempt")
            for request in requests:
                last=self._latest(c,rid,request.identity)
                if authorize(request) is not True:
                    items.append({"request_id":request.identity,"state":"BLOCKED_CURRENT_ELIGIBILITY"});continue
                if last is not None and last["state"]=="COMPLETE":
                    require(request.identity not in retry,"complete request cannot be retried")
                    result=self._cache(last,request)
                    items.append({"request_id":request.identity,"state":"COMPLETE","cache_hit":True,"result":asdict(result)})
                    continue
                if last is not None and request.identity not in retry:
                    items.append({"request_id":request.identity,"state":last["state"]})
                    if last["state"] in {"UNKNOWN","NOT_SENT"}:break
                    continue
                # Any unresolved ambiguity must be explicitly reconciled first.
                uncertain=c.execute("""SELECT a.request_id FROM teacher_attempts a WHERE a.run_id=?
                    AND a.state IN ('UNKNOWN','NOT_SENT') AND a.n=(SELECT MAX(b.n) FROM teacher_attempts b
                    WHERE b.run_id=a.run_id AND b.request_id=a.request_id)""",(rid,)).fetchall()
                if any(x["request_id"]!=request.identity for x in uncertain):break
                provider=validate_binding(request.teacher,provider_for(request))
                if isinstance(request.teacher.identity,ProviderModelRef):
                    # Current hosted adapter exposes transport timeout, not a hard
                    # whole-call deadline. No claim of external cancellation.
                    require(type(getattr(provider,"transport_timeout_seconds",None)) is int and 0<provider.transport_timeout_seconds<=limits.call_seconds,
                            "hosted transport timeout exceeds limit")
                validator=validator_for(request)
                require(callable(validator),"trusted output validator required")
                input_bound=token_bound(request)
                aid=self._reserve(c,rid,request,limits,input_bound,request.identity in retry)
                if aid is None:break
                if authorize(request) is not True:
                    self._transition(c,aid,"RESERVED","NOT_SENT",reason="ELIGIBILITY_CHANGED");break
                run=c.execute("SELECT deadline FROM teacher_runs WHERE run_id=?",(rid,)).fetchone()
                if time()+limits.call_seconds>run["deadline"]:
                    self._transition(c,aid,"RESERVED","NOT_SENT",reason="DEADLINE");self._stop(c,rid,"DEADLINE");break
                self._transition(c,aid,"RESERVED","IN_FLIGHT")
                started=monotonic()
                try:
                    invocation=invoke_provider(request,aid,provider)
                    result=normalize_result(request,aid,invocation,validate_output=validator)
                    evidence=loads(result.provider_evidence_json);usage=evidence.get("usage")
                    # A hosted transport may have accepted a request even
                    # when the response cannot be parsed/authenticated.
                    if isinstance(request.teacher.identity,ProviderModelRef) and evidence.get("error")=="INVALID_PROVIDER_RESPONSE":
                        result=replace(result,status="UNKNOWN",output_json=None)
                    observed=None
                    if usage is not None:
                        observed=usage.get("total_tokens")
                        if "prompt_tokens" in usage and "completion_tokens" in usage:
                            observed=max(observed or 0,usage["prompt_tokens"]+usage["completion_tokens"])
                    if result.status=="UNKNOWN":observed=None
                    reserved=self._latest(c,rid,request.identity)["reserved"]
                    overrun=(observed is not None and observed>reserved) or (
                        usage is not None and (usage.get("prompt_tokens",0)>input_bound or
                        usage.get("completion_tokens",0)>request.generation.max_new_tokens)) or (
                        evidence.get("generated_tokens") is not None and
                        evidence["generated_tokens"]>request.generation.max_new_tokens)
                    late=monotonic()-started>limits.call_seconds or time()>run["deadline"]
                    # A complete but overrun result is not reusable.
                    if overrun or late:
                        self._transition(c,aid,"IN_FLIGHT","FAILED",reason="USAGE_OVERRUN" if overrun else "DEADLINE_OVERRUN",result=result,observed=observed)
                        self._stop(c,rid,"USAGE_OVERRUN" if overrun else "DEADLINE_OVERRUN")
                        items.append({"request_id":request.identity,"state":"FAILED","reason":"OVERRUN"});break
                    self._transition(c,aid,"IN_FLIGHT",result.status,result=result,observed=observed)
                    items.append({"request_id":request.identity,"state":result.status,"cache_hit":False,"result":asdict(result)})
                    if result.status=="UNKNOWN":break
                except Exception:
                    # No raw error or secret retained. A failure after dispatch
                    # is ambiguous until independently reconciled.
                    self._transition(c,aid,"IN_FLIGHT","UNKNOWN",reason="UNCONFIRMED_RESULT")
                    items.append({"request_id":request.identity,"state":"UNKNOWN"});break
            rows=c.execute("SELECT request_id,n,attempt_id,state,reserved,observed,result_digest,reason FROM teacher_attempts WHERE run_id=? ORDER BY rowid",(rid,)).fetchall()
            run=c.execute("SELECT stopped,deadline FROM teacher_runs WHERE run_id=?",(rid,)).fetchone()
            return {"run_id":rid,"items":items,"attempts":[dict(x) for x in rows],"totals":dict(self._totals(c,rid)),
                    "stopped":run["stopped"],"deadline":run["deadline"],"planned_requests":len(requests)}
