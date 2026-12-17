"""SQLite-backed durable project, plan and single-resource worker ownership."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import time
import uuid
from ..contracts import canonical, digest, loads, require, RunSpec
from ..contracts.identity import sha256


class StateConflict(RuntimeError):
    pass


SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
 id TEXT PRIMARY KEY, name TEXT NOT NULL, domain TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS plans (
 id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
 spec_json TEXT NOT NULL, executable INTEGER NOT NULL CHECK(executable IN (0,1))
);
CREATE TABLE IF NOT EXISTS runs (
 id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(id),
 request_key TEXT UNIQUE NOT NULL, state TEXT NOT NULL,
 owner TEXT, generation INTEGER NOT NULL DEFAULT 0, expires REAL,
 cancel_requested INTEGER NOT NULL DEFAULT 0,
 detail TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS events (
 sequence INTEGER PRIMARY KEY AUTOINCREMENT,
 run_id TEXT NOT NULL REFERENCES runs(id), kind TEXT NOT NULL,
 detail_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS stage_receipts (
 run_id TEXT NOT NULL REFERENCES runs(id), stage_id TEXT NOT NULL,
 receipt_json TEXT NOT NULL, PRIMARY KEY(run_id,stage_id)
);
CREATE TABLE IF NOT EXISTS selection_assessments (
 project_id TEXT NOT NULL REFERENCES projects(id), id TEXT NOT NULL, report_json TEXT NOT NULL,
 PRIMARY KEY(project_id,id)
);
CREATE TABLE IF NOT EXISTS confirmed_selections (
 project_id TEXT NOT NULL REFERENCES projects(id), id TEXT NOT NULL, assessment_id TEXT NOT NULL,
 receipt_json TEXT NOT NULL, PRIMARY KEY(project_id,id),
 FOREIGN KEY(project_id,assessment_id) REFERENCES selection_assessments(project_id,id)
);
CREATE UNIQUE INDEX IF NOT EXISTS single_cpu_owner ON runs ((1)) WHERE state='RUNNING';
"""


class StateStore:
    def __init__(self, path, *, clock=time.time):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.clock=clock
        with self._db() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _db(self):
        db=sqlite3.connect(self.path,timeout=5,isolation_level=None)
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=5000")
        try: yield db
        finally: db.close()

    @contextmanager
    def _tx(self):
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    @staticmethod
    def _one(db,sql,args):
        row=db.execute(sql,args).fetchone()
        if row is None: raise KeyError("unknown record")
        return row

    @staticmethod
    def _event(db,run_id,kind,detail):
        db.execute("INSERT INTO events(run_id,kind,detail_json) VALUES(?,?,?)",
                   (run_id,kind,canonical(detail).decode()))

    def projects(self):
        with self._db() as db:
            return [dict(r) for r in db.execute("SELECT id,name,domain FROM projects ORDER BY rowid")]

    def create_project(self,name,domain):
        require(isinstance(name,str) and 0<len(name.strip())<=80 and
                isinstance(domain,str) and 0<len(domain.strip())<=120,"invalid project fields")
        result={"id":uuid.uuid4().hex,"name":name.strip(),"domain":domain.strip()}
        with self._tx() as db:
            db.execute("INSERT INTO projects VALUES(:id,:name,:domain)",result)
        return result

    def project(self,project_id):
        with self._db() as db:
            return dict(self._one(db,"SELECT * FROM projects WHERE id=?",(project_id,)))

    def save_plan(self,spec,*,executable=False):
        """Only the internal service may set executable after authenticating inputs."""
        require(isinstance(spec,RunSpec) and type(executable) is bool,"typed plan required")
        from dataclasses import asdict
        raw=canonical(asdict(spec)).decode()
        with self._tx() as db:
            self._one(db,"SELECT id FROM projects WHERE id=?",(spec.project_id,))
            db.execute("INSERT OR IGNORE INTO plans VALUES(?,?,?,?)",
                       (spec.identity,spec.project_id,raw,int(executable)))
            row=self._one(db,"SELECT * FROM plans WHERE id=?",(spec.identity,))
            require(row["spec_json"]==raw and row["executable"]==int(executable),
                    "plan authority mismatch; create new authenticated plan")
        return spec.identity

    def start(self,plan_id,request_key):
        require(isinstance(request_key,str) and 0<len(request_key)<=128,"invalid request key")
        with self._tx() as db:
            plan=self._one(db,"SELECT * FROM plans WHERE id=?",(plan_id,))
            if not plan["executable"]: raise StateConflict("plan not executable")
            prior=db.execute("SELECT * FROM runs WHERE request_key=?",(request_key,)).fetchone()
            if prior is not None:
                if prior["plan_id"]!=plan_id: raise StateConflict("request key bound to another plan")
                return dict(prior)
            run_id=uuid.uuid4().hex
            db.execute("INSERT INTO runs(id,plan_id,request_key,state) VALUES(?,?,?,'QUEUED')",
                       (run_id,plan_id,request_key))
            self._event(db,run_id,"QUEUED",{})
            return dict(self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,)))

    def run(self,run_id):
        with self._db() as db:
            row=dict(self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,)))
            row["events"]=[{"sequence":x["sequence"],"kind":x["kind"],"detail":loads(x["detail_json"])}
                           for x in db.execute("SELECT * FROM events WHERE run_id=? ORDER BY sequence",(run_id,))]
            row["stages"]=[{"stage_id":x["stage_id"],"receipt":loads(x["receipt_json"])}
                           for x in db.execute("SELECT * FROM stage_receipts WHERE run_id=? ORDER BY rowid",(run_id,))]
            return row

    def _expire(self,db):
        # Expired ownership cannot grant authority to a new worker until the previous
        # process has been reaped by the service; preserve a resource-busy marker.
        for row in db.execute("SELECT id FROM runs WHERE state='RUNNING' AND expires<=?",(self.clock(),)).fetchall():
            db.execute("UPDATE runs SET state='RECOVERY_REQUIRED',detail='worker lease expired' WHERE id=?",(row["id"],))
            self._event(db,row["id"],"RECOVERY_REQUIRED",{})

    def reconcile(self):
        with self._tx() as db: self._expire(db)

    def acknowledge_reaped(self,run_id,owner,generation):
        """Internal worker supervisor only, after actual process exit verification."""
        with self._tx() as db:
            row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if row["state"]!="RECOVERY_REQUIRED" or row["owner"]!=owner or row["generation"]!=generation:
                raise StateConflict("recovery identity mismatch")
            db.execute("UPDATE runs SET state='INTERRUPTED',owner=NULL,expires=NULL WHERE id=?",(run_id,))
            self._event(db,run_id,"INTERRUPTED",{"reason":"previous worker reaped"})

    def claim(self,run_id,owner,ttl=60):
        require(isinstance(owner,str) and bool(owner) and type(ttl) is int and 1<=ttl<=3600,"invalid lease")
        self.reconcile()
        with self._tx() as db:
            row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if row["state"]!="QUEUED": raise StateConflict("run not queued")
            if db.execute("SELECT 1 FROM runs WHERE state IN ('RUNNING','RECOVERY_REQUIRED')").fetchone():
                raise StateConflict("CPU resource busy or unreconciled")
            generation=row["generation"]+1
            db.execute("UPDATE runs SET state='RUNNING',owner=?,generation=?,expires=? WHERE id=?",
                       (owner,generation,self.clock()+ttl,run_id))
            self._event(db,run_id,"CLAIMED",{"owner":owner,"generation":generation})
            return generation

    def _owned(self,db,run_id,owner,generation):
        row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
        if row["state"]!="RUNNING" or row["owner"]!=owner or row["generation"]!=generation or row["expires"]<=self.clock():
            raise StateConflict("stale worker ownership")
        return row

    def heartbeat(self,run_id,owner,generation,ttl=60):
        require(type(ttl) is int and 1<=ttl<=3600,"invalid lease")
        with self._tx() as db:
            self._owned(db,run_id,owner,generation)
            db.execute("UPDATE runs SET expires=? WHERE id=?",(self.clock()+ttl,run_id))

    def request_cancel(self,run_id):
        with self._tx() as db:
            row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if row["state"]=="QUEUED":
                db.execute("UPDATE runs SET state='CANCELLED',cancel_requested=1 WHERE id=?",(run_id,))
                self._event(db,run_id,"CANCELLED",{})
            elif row["state"]=="RUNNING" and not row["cancel_requested"]:
                db.execute("UPDATE runs SET cancel_requested=1 WHERE id=?",(run_id,))
                self._event(db,run_id,"CANCEL_REQUESTED",{})

    def cancelled(self,run_id,owner,generation):
        with self._db() as db:
            return bool(self._owned(db,run_id,owner,generation)["cancel_requested"])

    def record_failure(self,run_id,owner,generation,stage_id,evidence):
        """Retain bounded native operation evidence without exposing exception text."""
        require(isinstance(stage_id,str) and bool(stage_id) and type(evidence) is dict,
                "failed stage evidence required")
        with self._tx() as db:
            self._owned(db,run_id,owner,generation)
            self._event(db,run_id,"STAGE_FAILED",{"stage_id":stage_id,"evidence":evidence,
                                                  "evidence_digest":digest(evidence)})

    def stage(self,run_id,owner,generation,stage_id,receipt,*,verify_artifact):
        """Internal worker path. Verify durable files first, then transactional receipt.
        No filesystem/DB atomicity claim; reconciliation must reverify on restart.
        """
        require(isinstance(stage_id,str) and bool(stage_id) and type(receipt) is dict,"stage receipt required")
        require(verify_artifact(receipt) is True,"artifact verification failed")
        encoded=canonical(receipt).decode()
        with self._tx() as db:
            row=self._owned(db,run_id,owner,generation)
            if row["cancel_requested"]: raise StateConflict("cancel requested")
            prior=db.execute("SELECT receipt_json FROM stage_receipts WHERE run_id=? AND stage_id=?",(run_id,stage_id)).fetchone()
            if prior:
                if prior["receipt_json"]!=encoded: raise StateConflict("conflicting stage receipt")
                return
            db.execute("INSERT INTO stage_receipts VALUES(?,?,?)",(run_id,stage_id,encoded))
            self._event(db,run_id,"STAGE_COMMITTED",{"stage_id":stage_id,"receipt_digest":digest(receipt)})

    def finish(self,run_id,owner,generation,state,detail=""):
        require(state in {"COMPLETE","FAILED","CANCELLED","PAUSED"},"invalid terminal state")
        with self._tx() as db:
            row=self._owned(db,run_id,owner,generation)
            if row["cancel_requested"] and state not in {"CANCELLED","FAILED"}:
                raise StateConflict("cancel must be acknowledged")
            db.execute("UPDATE runs SET state=?,owner=NULL,expires=NULL,detail=? WHERE id=?",(state,detail,run_id))
            self._event(db,run_id,state,{"detail":detail})

    def resume(self,run_id,*,verify_checkpoint):
        # Supervisor proves checkpoint/artifact validity, not an HTTP supplied boolean.
        row=self.run(run_id)
        if row["state"] not in {"PAUSED","INTERRUPTED"}: raise StateConflict("run not resumable")
        require(verify_checkpoint(row) is True,"checkpoint not verified")
        with self._tx() as db:
            now=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if now["state"]!=row["state"] or now["generation"]!=row["generation"]:
                raise StateConflict("run changed during checkpoint verification")
            db.execute("UPDATE runs SET state='QUEUED',cancel_requested=0,detail='' WHERE id=?",(run_id,))
            self._event(db,run_id,"RESUME_QUEUED",{})

    def retry(self,run_id,*,verify_checkpoint):
        """Explicitly retry a failed/cancelled run after verifying all prior outputs."""
        row=self.run(run_id)
        if row["state"] not in {"FAILED","CANCELLED"}:raise StateConflict("run not retryable")
        require(verify_checkpoint(row) is True,"checkpoint not verified")
        with self._tx() as db:
            now=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if now["state"]!=row["state"] or now["generation"]!=row["generation"]:
                raise StateConflict("run changed during checkpoint verification")
            db.execute("UPDATE runs SET state='QUEUED',cancel_requested=0,detail='',owner=NULL,expires=NULL WHERE id=?",(run_id,))
            self._event(db,run_id,"RETRY_QUEUED",{"previous_state":row["state"]})

    def busy(self):
        self.reconcile()
        with self._db() as db:
            return db.execute("SELECT 1 FROM runs WHERE state IN ('RUNNING','RECOVERY_REQUIRED')").fetchone() is not None

    def save_selection_assessment(self,project_id,report):
        require(type(report) is dict and report.get("namespace")=="engineering_fixture","fixture assessment required")
        aid=report.get("assessment_digest");sha256(aid)
        require(digest({k:v for k,v in report.items() if k!="assessment_digest"})==aid,"assessment digest mismatch")
        raw=canonical(report).decode()
        with self._tx() as db:
            self._one(db,"SELECT id FROM projects WHERE id=?",(project_id,))
            db.execute("INSERT OR IGNORE INTO selection_assessments VALUES(?,?,?)",(project_id,aid,raw))
            require(self._one(db,"SELECT report_json FROM selection_assessments WHERE project_id=? AND id=?",(project_id,aid))[0]==raw,"assessment conflict")
        return aid

    def selection_assessment(self,project_id,aid):
        sha256(aid)
        with self._db() as db:
            r=loads(self._one(db,"SELECT report_json FROM selection_assessments WHERE project_id=? AND id=?",(project_id,aid))[0])
        require(r["assessment_digest"]==aid and digest({k:v for k,v in r.items() if k!="assessment_digest"})==aid,"assessment integrity")
        return r

    def save_confirmed_selection(self,project_id,aid,teacher_id,student_id):
        from dataclasses import asdict
        from ..models.selection import confirm_pair
        report=self.selection_assessment(project_id,aid)
        # This method is reachable only through the explicit confirmation endpoint.
        receipt=confirm_pair(report,teacher_id,student_id,expected_digest=aid,verify_confirmation=lambda *args: True)
        require(receipt.namespace=="engineering_fixture","fixture selection required")
        raw=canonical(asdict(receipt)).decode()
        sid=digest({"project":project_id,"assessment":aid,"teacher":teacher_id,"student":student_id,"receipt":asdict(receipt)})
        with self._tx() as db:
            db.execute("INSERT OR IGNORE INTO confirmed_selections VALUES(?,?,?,?)",(project_id,sid,aid,raw))
            require(self._one(db,"SELECT receipt_json FROM confirmed_selections WHERE project_id=? AND id=?",(project_id,sid))[0]==raw,"selection conflict")
        return {"selection_id":sid,"assessment_digest":aid,"receipt":asdict(receipt),"namespace":"engineering_fixture","application_runnable":False}

    def confirmed_selection(self,project_id,sid):
        from ..contracts import SelectionReceipt
        sha256(sid)
        with self._db() as db:
            row=self._one(db,"SELECT * FROM confirmed_selections WHERE project_id=? AND id=?",(project_id,sid))
        receipt=SelectionReceipt(**loads(row["receipt_json"]))
        report=self.selection_assessment(project_id,row["assessment_id"])
        matches=[p for p in report["pairs"] if p["state"]=="CANDIDATE" and p["selection"]==loads(row["receipt_json"])
                 and digest({"project":project_id,"assessment":row["assessment_id"],"teacher":p["teacher"],
                             "student":p["student"],"receipt":p["selection"]})==sid]
        require(len(matches)==1 and receipt.namespace=="engineering_fixture","confirmed selection integrity")
        return receipt
