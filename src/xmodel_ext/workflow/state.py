"""SQLite-backed durable project, plan and single-resource worker ownership.

Filesystem artifacts/checkpoints and SQLite commits are separate resources: this
module never claims cross-filesystem/DB atomicity. Durable files are published by
atomic rename before receipt commit, and restart/replay always re-verifies them
through mandatory server callbacks before trusting completion or resuming.
"""
from contextlib import closing, contextmanager
from dataclasses import asdict
import hashlib
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from ..contracts import canonical, digest, loads, require, RunSpec
from ..contracts.identity import sha256


class StateConflict(RuntimeError):
    pass


CHECKPOINT_MANIFEST = "manifest.json"
CHECKPOINT_COMPONENTS = ("model", "data", "backend", "optimizer", "scheduler", "rng", "sampler")
_STAGING_PREFIX = ".staging-"
_MAX_MANIFEST_BYTES = 1024 * 1024
_CHECKPOINT_RENAME_ATTEMPTS = 6


def _safe_relative_file(name):
    require(isinstance(name, str) and bool(name) and "\\" not in name and ":" not in name and "\x00" not in name,
            "invalid checkpoint relative path")
    pure = PurePosixPath(name)
    require(not pure.is_absolute() and ".." not in pure.parts and str(pure) != ".",
            "invalid checkpoint relative path")
    require(pure.name != CHECKPOINT_MANIFEST and not pure.parts[0].startswith(_STAGING_PREFIX),
            "checkpoint manifest/staging name not allowed as payload")
    return pure


def _fsync_dir(path):
    """Best-effort directory fsync; Windows-safe no-op where directory open/fsync unsupported."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _rename_no_replace(staging, directory, *, attempts=None, sleep=None):
    """Rename staging dir onto a non-existing target, retrying only PermissionError.

    Windows AV/indexer/reader handles can briefly lock a freshly written directory
    (WinError 5). Only PermissionError is retried, reusing the already-fsynced
    staging dir, with small bounded backoff and an explicit non-overwrite check
    before every attempt. Other OSErrors (including FileExistsError) never retry.
    """
    if attempts is None:
        attempts = _CHECKPOINT_RENAME_ATTEMPTS
    require(type(attempts) is int and attempts >= 1, "invalid rename attempt count")
    if sleep is None:
        sleep = time.sleep
    for attempt in range(attempts):
        if directory.exists() or directory.is_symlink():
            raise FileExistsError("checkpoint directory already exists: " + str(directory))
        try:
            os.rename(staging, directory)
            return
        except PermissionError:
            if directory.exists() or directory.is_symlink():
                raise FileExistsError("checkpoint directory already exists: " + str(directory))
            if not staging.exists() or attempt + 1 >= attempts:
                raise
            sleep(0.05 * (attempt + 1))


def _validate_checkpoint_record(record):
    require(type(record) is dict, "checkpoint record required")
    plan_id = record.get("plan_id")
    require(isinstance(plan_id, str), "checkpoint plan_id required")
    sha256(plan_id)
    step = record.get("step")
    require(type(step) is int and step >= 0, "invalid checkpoint step")
    tokens = record.get("supervised_tokens")
    require(type(tokens) is int and tokens >= 0, "invalid checkpoint supervised tokens")
    components = record.get("components")
    require(type(components) is dict and set(CHECKPOINT_COMPONENTS) <= set(components),
            "checkpoint missing required state components")
    for key in CHECKPOINT_COMPONENTS:
        value = components[key]
        require((type(value) is dict and bool(value)) or (isinstance(value, str) and bool(value.strip())),
                "invalid checkpoint component: " + key)


def save_checkpoint(directory, record, *, files):
    """Publish an immutable local checkpoint directory via atomic directory rename.

    record carries plan_id, step, supervised_tokens and components recording model,
    data, backend, optimizer, scheduler, rng and sampler position. files maps safe
    relative names to exact payload bytes. Payloads and manifest are written and
    fsynced in a private sibling staging directory, then published by one rename
    (bounded retry on PermissionError only, small backoff, never overwriting an
    existing target), followed by best-effort fsync of the published directory and
    its parent (Windows-safe no-op where directory fsync is unsupported).

    This is filesystem-only atomic publication, NOT atomic with any SQLite write.
    Existing directories are never overwritten; on failure this call removes its
    own staging directory and re-raises (load_checkpoint also rejects any stray
    .staging-* directories defensively).
    """
    directory = Path(directory)
    require(not directory.name.startswith(_STAGING_PREFIX) and directory.name not in {"", ".", ".."},
            "invalid checkpoint directory")
    _validate_checkpoint_record(record)
    require(type(files) is dict and bool(files), "checkpoint payload files required")
    clean = {}
    for name, data in files.items():
        pure = _safe_relative_file(name)
        require(type(data) is bytes and len(data) > 0, "checkpoint payload must be non-empty bytes")
        key = str(pure)
        require(key not in clean, "duplicate checkpoint file path")
        clean[key] = data
    manifest = {**record, "schema_version": 1,
                "files": {k: hashlib.sha256(v).hexdigest() for k, v in sorted(clean.items())}}
    try:
        raw = canonical(manifest) + b"\n"
    except Exception:
        require(False, "checkpoint manifest must be canonical JSON")
    require(len(raw) <= _MAX_MANIFEST_BYTES, "checkpoint manifest too large")
    require(not directory.exists() and not directory.is_symlink(), "checkpoint directory already exists")
    parent = directory.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=_STAGING_PREFIX + directory.name + "-", dir=str(parent)))
    try:
        base = staging.resolve()
        for rel, data in sorted(clean.items()):
            target = staging / PurePosixPath(rel)
            require(target.resolve().is_relative_to(base), "checkpoint path escapes staging")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        with (staging / CHECKPOINT_MANIFEST).open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        _rename_no_replace(staging, directory)
    except BaseException:
        # Only remove this attempt's own staging; never touch other writers' staging dirs.
        shutil.rmtree(staging, ignore_errors=True)
        raise
    _fsync_dir(directory)
    _fsync_dir(parent)
    return manifest


def load_checkpoint(directory, *, expected_plan_id=None):
    """Strictly verify a published checkpoint directory; raise ValueError on any defect.

    Fails closed on staging directories, missing/truncated/non-canonical manifests,
    missing model/data/backend/optimizer/scheduler/rng/sampler components, plan
    digest drift, symlinks, missing/extra files or payload hash mismatches.
    """
    directory = Path(directory)
    require(not directory.name.startswith(_STAGING_PREFIX), "unpublished checkpoint staging directory")
    require(directory.is_dir() and not directory.is_symlink(), "checkpoint directory required")
    marker = directory / CHECKPOINT_MANIFEST
    require(marker.is_file() and not marker.is_symlink(), "checkpoint manifest missing")
    raw = marker.read_bytes()
    require(0 < len(raw) <= _MAX_MANIFEST_BYTES, "invalid checkpoint manifest size")
    try:
        manifest = loads(raw.decode("utf-8"))
    except Exception:
        require(False, "corrupt checkpoint manifest")
    require(type(manifest) is dict and canonical(manifest) + b"\n" == raw,
            "non-canonical checkpoint manifest")
    require(manifest.get("schema_version") == 1, "unsupported checkpoint manifest schema")
    _validate_checkpoint_record(manifest)
    if expected_plan_id is not None:
        require(isinstance(expected_plan_id, str) and manifest["plan_id"] == expected_plan_id,
                "checkpoint plan digest mismatch")
    files = manifest.get("files")
    require(type(files) is dict and bool(files), "checkpoint files manifest missing")
    expected = set()
    for rel, h in files.items():
        pure = _safe_relative_file(rel)
        require(str(pure) == rel, "non-normalized checkpoint file path")
        sha256(h)
        expected.add(rel)
    base = directory.resolve()
    seen = set()
    for p in directory.rglob("*"):
        require(not p.is_symlink(), "checkpoint symlink not allowed")
        if p.is_dir():
            require(p.resolve().is_relative_to(base), "checkpoint directory escapes root")
            continue
        require(p.is_file(), "unsupported checkpoint entry")
        rel = p.relative_to(directory).as_posix()
        if rel == CHECKPOINT_MANIFEST:
            continue
        require(rel in expected and rel not in seen, "unexpected checkpoint file: " + rel)
        seen.add(rel)
        digest_hex = hashlib.sha256(p.read_bytes()).hexdigest()
        require(digest_hex == files[rel], "checkpoint file digest mismatch: " + rel)
    require(seen == expected, "checkpoint payload files missing")
    return manifest


class LeaseHeartbeat:
    """Background lease renewal for a single owned run/generation.

    Uses store.heartbeat inside its own per-beat SQLite transaction. Stops on stop()
    or immediately on StateConflict (stale owner/generation, expired lease or run no
    longer RUNNING), never resurrecting an expired lease or overlapping an owner.
    """

    def __init__(self, store, run_id, owner, generation, *, ttl=60, interval=None, on_beat=None):
        require(isinstance(store, StateStore) and type(ttl) is int and 1 <= ttl <= 3600, "invalid lease")
        if interval is None:
            interval = min(max(ttl / 4.0, 0.05), 30.0)
        require(isinstance(interval, (int, float)) and type(interval) is not bool and
                math.isfinite(interval) and 0.01 <= interval < ttl, "invalid heartbeat interval")
        require(on_beat is None or callable(on_beat), "on_beat must be callable")
        self.store = store
        self.run_id = run_id
        self.owner = owner
        self.generation = generation
        self.ttl = ttl
        self.interval = float(interval)
        self.on_beat = on_beat
        self.beats = 0
        self.lost = None
        self.stopped = threading.Event()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        require(self._thread is None and not self._stop.is_set(), "heartbeat already started or stopped")
        self.store.heartbeat(self.run_id, self.owner, self.generation, ttl=self.ttl)
        self.beats = 1
        if self.on_beat is not None:
            self.on_beat(self.beats)
        self._thread = threading.Thread(target=self._run, name="lease-heartbeat-" + self.run_id[:8], daemon=True)
        self._thread.start()
        return self

    def _run(self):
        try:
            while not self._stop.wait(self.interval):
                try:
                    self.store.heartbeat(self.run_id, self.owner, self.generation, ttl=self.ttl)
                except StateConflict as exc:
                    self.lost = exc
                    return
                self.beats += 1
                if self.on_beat is not None:
                    self.on_beat(self.beats)
        except Exception as exc:
            self.lost = exc
        finally:
            self.stopped.set()

    def stop(self):
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=10.0)

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False



SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
 id TEXT PRIMARY KEY, name TEXT NOT NULL, domain TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS objective_revisions (
 project_id TEXT NOT NULL REFERENCES projects(id), id TEXT NOT NULL, revision INTEGER NOT NULL,
 objective_json TEXT NOT NULL, digest TEXT NOT NULL,
 PRIMARY KEY(project_id,id,revision), UNIQUE(project_id,id,digest),
 CHECK(revision>=1)
);
CREATE TABLE IF NOT EXISTS objective_current (
 project_id TEXT NOT NULL REFERENCES projects(id), id TEXT NOT NULL, revision INTEGER NOT NULL,
 PRIMARY KEY(project_id,id),
 FOREIGN KEY(project_id,id,revision) REFERENCES objective_revisions(project_id,id,revision)
);
CREATE INDEX IF NOT EXISTS objective_revision_order ON objective_revisions(project_id,id,revision DESC);
CREATE TRIGGER IF NOT EXISTS objective_revisions_no_update BEFORE UPDATE ON objective_revisions
BEGIN SELECT RAISE(ABORT,'objective revisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS objective_revisions_no_delete BEFORE DELETE ON objective_revisions
BEGIN SELECT RAISE(ABORT,'objective revisions are immutable'); END;
CREATE TABLE IF NOT EXISTS environment_revisions (
 project_id TEXT NOT NULL REFERENCES projects(id), id TEXT NOT NULL, revision INTEGER NOT NULL,
 spec_json TEXT NOT NULL, digest TEXT NOT NULL, created_at REAL NOT NULL,
 PRIMARY KEY(project_id,id,revision), UNIQUE(project_id,id,digest), CHECK(revision>=1)
);
CREATE TABLE IF NOT EXISTS environment_current (
 project_id TEXT NOT NULL REFERENCES projects(id), id TEXT NOT NULL, revision INTEGER NOT NULL,
 PRIMARY KEY(project_id,id),
 FOREIGN KEY(project_id,id,revision) REFERENCES environment_revisions(project_id,id,revision)
);
CREATE TABLE IF NOT EXISTS environment_snapshots (
 project_id TEXT NOT NULL REFERENCES projects(id), id TEXT NOT NULL, digest TEXT NOT NULL,
 snapshot_json TEXT NOT NULL, sampled_at REAL,
 PRIMARY KEY(project_id,id,digest)
);
CREATE INDEX IF NOT EXISTS environment_revision_order ON environment_revisions(project_id,created_at DESC,id DESC);
CREATE TRIGGER IF NOT EXISTS environment_revisions_no_update BEFORE UPDATE ON environment_revisions
BEGIN SELECT RAISE(ABORT,'environment revisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS environment_revisions_no_delete BEFORE DELETE ON environment_revisions
BEGIN SELECT RAISE(ABORT,'environment revisions are immutable'); END;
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
-- R6 07B device lease and dispatch queue side tables. Physical GPU exclusivity is
-- global by device_uuid (never scoped by project_id); CPU leases use resource_kind='cpu'
-- and are excluded from the single-active-GPU-lease index so CPU jobs run in parallel.
CREATE TABLE IF NOT EXISTS device_lease_counters (
 device_key TEXT PRIMARY KEY, last_generation INTEGER NOT NULL CHECK(last_generation>=0)
);
CREATE TABLE IF NOT EXISTS device_leases (
 lease_id TEXT PRIMARY KEY,
 device_uuid TEXT NOT NULL, resource_kind TEXT NOT NULL CHECK(resource_kind IN ('gpu','cpu')),
 job_id TEXT NOT NULL, run_id TEXT, project_id TEXT NOT NULL REFERENCES projects(id),
 owner TEXT NOT NULL, generation INTEGER NOT NULL CHECK(generation>=1),
 state TEXT NOT NULL CHECK(state IN ('ACTIVE','RELEASED','RECLAIMED','REVOKED')),
 acquired_at REAL NOT NULL, heartbeat_at REAL NOT NULL, expires_at REAL NOT NULL,
 released_at REAL, ttl_seconds REAL NOT NULL,
 workload_pid INTEGER, owner_pid INTEGER, unit_name TEXT,
 resume_ref TEXT, release_reason TEXT, min_free_memory_bytes INTEGER,
 metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_gpu_lease_per_device
 ON device_leases(device_uuid) WHERE state='ACTIVE' AND resource_kind='gpu';
CREATE INDEX IF NOT EXISTS device_leases_job ON device_leases(job_id,generation DESC);
CREATE INDEX IF NOT EXISTS device_leases_active ON device_leases(state,resource_kind,device_uuid);
CREATE TABLE IF NOT EXISTS job_queue (
 job_id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id), run_id TEXT,
 kind TEXT NOT NULL CHECK(kind IN ('gpu','cpu')), device_uuid TEXT,
 state TEXT NOT NULL CHECK(state IN ('QUEUED','RUNNING','PAUSED','WAITING_EXTERNAL','INTERRUPTED','SUCCEEDED','FAILED','CANCELLED','BLOCKED')),
 priority INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL,
 deadline REAL, timezone TEXT, depends_on TEXT NOT NULL DEFAULT '[]',
 resume_ref TEXT, stop_after TEXT,
 allow_finish_after_deadline INTEGER NOT NULL DEFAULT 1 CHECK(allow_finish_after_deadline IN (0,1)),
 confirmed INTEGER NOT NULL DEFAULT 0 CHECK(confirmed IN (0,1)),
 min_free_memory_bytes INTEGER, unit_name TEXT, tracked_units TEXT NOT NULL DEFAULT '[]',
 metadata_json TEXT NOT NULL DEFAULT '{}',
 lease_id TEXT, lease_generation INTEGER NOT NULL DEFAULT 0, owner TEXT,
 heartbeat_at REAL, expires_at REAL, pid INTEGER, attempt INTEGER NOT NULL DEFAULT 0,
 cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK(cancel_requested IN (0,1)),
 started_at REAL, finished_at REAL,
 wait_reason TEXT, wait_detail TEXT, wait_since REAL, updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS job_queue_dispatch ON job_queue(state,kind,device_uuid,priority DESC,created_at);
CREATE INDEX IF NOT EXISTS job_queue_project ON job_queue(project_id,created_at DESC,job_id DESC);
CREATE INDEX IF NOT EXISTS job_queue_run ON job_queue(run_id);
CREATE TABLE IF NOT EXISTS job_receipts (
 job_id TEXT NOT NULL, attempt INTEGER NOT NULL, stage_id TEXT NOT NULL,
 receipt_json TEXT NOT NULL, lease_generation INTEGER NOT NULL, digest TEXT NOT NULL,
 PRIMARY KEY(job_id,attempt,stage_id)
);
CREATE TABLE IF NOT EXISTS lease_events (
 sequence INTEGER PRIMARY KEY AUTOINCREMENT,
 device_uuid TEXT, job_id TEXT, lease_id TEXT, generation INTEGER,
 kind TEXT NOT NULL, detail_json TEXT NOT NULL,
 server_time REAL NOT NULL, server_timezone TEXT NOT NULL, server_time_local TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS lease_events_job ON lease_events(job_id,sequence);
CREATE UNIQUE INDEX IF NOT EXISTS single_cpu_owner ON runs ((1)) WHERE state='RUNNING';
"""


class StateStore:
    def __init__(self, path, *, clock=time.time):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.clock=clock
        self._leases=None
        self._snapshot_before_r6_upgrade()
        with self._db() as db:
            try:
                db.executescript("BEGIN IMMEDIATE;\n"+SCHEMA+"\nCOMMIT;")
            except BaseException:
                db.rollback()
                raise

    def _snapshot_before_r6_upgrade(self):
        """Preserve an unmigrated backup once, without overwriting an earlier snapshot."""
        if not self.path.is_file() or self.path.stat().st_size==0: return
        with self._db() as source:
            old=source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='projects'").fetchone()
            if old is None: return
            objective=source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='objective_revisions'").fetchone()
            environments=source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='environment_revisions'").fetchone()
            leases=source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='device_leases'").fetchone()
            backups=[]
            if objective is None: backups.append(self.path.with_name(self.path.name+".pre-r6"))
            if environments is None: backups.append(self.path.with_name(self.path.name+".pre-r6-environments"))
            if leases is None: backups.append(self.path.with_name(self.path.name+".pre-r6-leases"))
            for backup in backups:
                if backup.exists(): continue
                with closing(sqlite3.connect(backup)) as target:
                    source.backup(target)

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

    def save_objective(self,project_id,objective_id,objective,*,expected_revision=None):
        """Append an objective revision and conditionally advance its current pointer."""
        from ..contracts.studio import new_objective_revision
        # Validate before opening the write transaction; no partial revision is retained.
        new_objective_revision(project_id,objective_id,1,objective)
        require(expected_revision is None or type(expected_revision) is int and expected_revision>=1,
                "invalid expected objective revision")
        with self._tx() as db:
            self._one(db,"SELECT id FROM projects WHERE id=?",(project_id,))
            row=db.execute("SELECT revision FROM objective_current WHERE project_id=? AND id=?",
                           (project_id,objective_id)).fetchone()
            current=row["revision"] if row is not None else 0
            if expected_revision is None:
                if current!=0: raise StateConflict("expected objective revision required")
            else:
                if current!=expected_revision: raise StateConflict("objective revision conflict")
            revision=new_objective_revision(project_id,objective_id,current+1,objective)
            db.execute("INSERT INTO objective_revisions(project_id,id,revision,objective_json,digest) VALUES(?,?,?,?,?)",
                       (project_id,objective_id,revision.ref.revision,
                        canonical(revision.objective.to_dict()).decode(),revision.ref.digest))
            if current==0:
                db.execute("INSERT INTO objective_current VALUES(?,?,?)",
                           (project_id,objective_id,revision.ref.revision))
            else:
                changed=db.execute("UPDATE objective_current SET revision=? WHERE project_id=? AND id=? AND revision=?",
                                   (revision.ref.revision,project_id,objective_id,current)).rowcount
                if changed!=1: raise StateConflict("objective revision conflict")
        return revision

    def objective_revisions(self,project_id,objective_id):
        from ..contracts.studio import new_objective_revision
        with self._db() as db:
            self._one(db,"SELECT id FROM projects WHERE id=?",(project_id,))
            rows=db.execute("SELECT revision,objective_json,digest FROM objective_revisions WHERE project_id=? AND id=? ORDER BY revision DESC",
                            (project_id,objective_id)).fetchall()
        from ..contracts.studio import Objective
        records=[]
        for row in rows:
            objective=Objective.from_dict(loads(row["objective_json"]))
            require(canonical(objective.to_dict()).decode()==row["objective_json"],"stored objective JSON is not canonical")
            item=new_objective_revision(project_id,objective_id,row["revision"],objective)
            require(item.ref.digest==row["digest"],"stored objective identity mismatch")
            records.append(item)
        return records

    def objective(self,project_id,objective_id,revision=None):
        with self._db() as db:
            self._one(db,"SELECT id FROM projects WHERE id=?",(project_id,))
            if revision is None:
                row=self._one(db,"SELECT revision FROM objective_current WHERE project_id=? AND id=?",
                              (project_id,objective_id))
                revision=row["revision"]
            require(type(revision) is int and revision>=1,"invalid objective revision")
        for item in self.objective_revisions(project_id,objective_id):
            if item.ref.revision==revision: return item
        raise KeyError("unknown objective revision")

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

    @staticmethod
    def _plan_row(db,plan_id):
        row=StateStore._one(db,"SELECT * FROM plans WHERE id=?",(plan_id,))
        try:
            fields=loads(row["spec_json"])
            spec=RunSpec(**fields)
            raw=canonical(asdict(spec)).decode()
        except Exception:
            require(False,"stored plan record corrupt")
        require(spec.identity==row["id"] and raw==row["spec_json"] and
                spec.project_id==row["project_id"],"stored plan identity mismatch")
        return row

    def _verify_plan_digest(self,db,plan_id,expected_plan_id):
        self._plan_row(db,plan_id)
        if expected_plan_id is not None:
            require(isinstance(expected_plan_id,str) and expected_plan_id==plan_id,
                    "expected plan digest mismatch")

    def start(self,plan_id,request_key,*,expected_plan_id=None):
        require(isinstance(request_key,str) and 0<len(request_key)<=128,"invalid request key")
        with self._tx() as db:
            self._verify_plan_digest(db,plan_id,expected_plan_id)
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

    def claim(self,run_id,owner,ttl=60,*,expected_plan_id=None):
        require(isinstance(owner,str) and bool(owner) and type(ttl) is int and 1<=ttl<=3600,"invalid lease")
        self.reconcile()
        with self._tx() as db:
            row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            self._verify_plan_digest(db,row["plan_id"],expected_plan_id)
            if row["state"]!="QUEUED": raise StateConflict("run not queued")
            if db.execute("SELECT 1 FROM runs WHERE state IN ('RUNNING','RECOVERY_REQUIRED')").fetchone():
                raise StateConflict("CPU resource busy or unreconciled")
            generation=row["generation"]+1
            db.execute("UPDATE runs SET state='RUNNING',owner=?,generation=?,expires=? WHERE id=?",
                       (owner,generation,self.clock()+ttl,run_id))
            self._event(db,run_id,"CLAIMED",{"owner":owner,"generation":generation})
            return generation

    def claim_next(self,owner,ttl=60,*,expected_plan_id=None):
        """Atomically claim oldest persisted QUEUED run, or None when busy/empty.

        Never preempts RUNNING or unreconciled RECOVERY_REQUIRED owners.
        """
        require(isinstance(owner,str) and bool(owner) and type(ttl) is int and 1<=ttl<=3600,"invalid lease")
        self.reconcile()
        with self._tx() as db:
            if db.execute("SELECT 1 FROM runs WHERE state IN ('RUNNING','RECOVERY_REQUIRED') LIMIT 1").fetchone():
                return None
            row=db.execute("SELECT * FROM runs WHERE state='QUEUED' ORDER BY rowid LIMIT 1").fetchone()
            if row is None: return None
            self._verify_plan_digest(db,row["plan_id"],expected_plan_id)
            generation=row["generation"]+1
            db.execute("UPDATE runs SET state='RUNNING',owner=?,generation=?,expires=? WHERE id=?",
                       (owner,generation,self.clock()+ttl,row["id"]))
            self._event(db,row["id"],"CLAIMED",{"owner":owner,"generation":generation})
            return dict(self._one(db,"SELECT * FROM runs WHERE id=?",(row["id"],)))

    def maintain_lease(self,run_id,owner,generation,ttl=60,*,interval=None,on_beat=None):
        """Context manager running automatic lease heartbeats during blocking stages."""
        return LeaseHeartbeat(self,run_id,owner,generation,ttl=ttl,interval=interval,on_beat=on_beat)

    def _owned(self,db,run_id,owner,generation):
        row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
        if row["state"]!="RUNNING" or row["owner"]!=owner or row["generation"]!=generation or row["expires"]<=self.clock():
            raise StateConflict("stale worker ownership")
        return row

    def _verify_queue_lease_generation(self,db,run_id,lease_generation):
        if type(lease_generation) is not int or lease_generation<1:
            raise StateConflict("invalid lease generation")
        rows=db.execute("SELECT job_id,state,lease_generation FROM job_queue WHERE run_id=? OR job_id=?",
                        (run_id,run_id)).fetchall()
        if not rows:
            raise StateConflict("no 07B queue job linked to run for lease generation check")
        exact=[r for r in rows if r["job_id"]==run_id]
        chosen=exact or rows
        if any(r["state"]!="RUNNING" or r["lease_generation"]!=lease_generation for r in chosen):
            raise StateConflict("stale lease generation cannot write")

    def heartbeat(self,run_id,owner,generation,ttl=60,*,lease_generation=None):
        require(type(ttl) is int and 1<=ttl<=3600,"invalid lease")
        with self._tx() as db:
            self._owned(db,run_id,owner,generation)
            if lease_generation is not None:
                self._verify_queue_lease_generation(db,run_id,lease_generation)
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

    def stage(self,run_id,owner,generation,stage_id,receipt,*,verify_artifact,expected_plan_id=None,
              lease_generation=None):
        """Internal worker path. Verify durable files first, then transactional receipt.
        No filesystem/DB atomicity claim; reconciliation must reverify on restart.
        When lease_generation is given, also fence against the 07B queue lease generation.
        """
        require(isinstance(stage_id,str) and bool(stage_id) and type(receipt) is dict,"stage receipt required")
        require(callable(verify_artifact),"verify_artifact server callback required")
        require(verify_artifact(receipt) is True,"artifact verification failed")
        encoded=canonical(receipt).decode()
        with self._tx() as db:
            row=self._owned(db,run_id,owner,generation)
            if lease_generation is not None:
                self._verify_queue_lease_generation(db,run_id,lease_generation)
            if expected_plan_id is not None:
                self._verify_plan_digest(db,row["plan_id"],expected_plan_id)
            if row["cancel_requested"]: raise StateConflict("cancel requested")
            prior=db.execute("SELECT receipt_json FROM stage_receipts WHERE run_id=? AND stage_id=?",(run_id,stage_id)).fetchone()
            if prior:
                if prior["receipt_json"]!=encoded: raise StateConflict("conflicting stage receipt")
                return
            db.execute("INSERT INTO stage_receipts VALUES(?,?,?)",(run_id,stage_id,encoded))
            self._event(db,run_id,"STAGE_COMMITTED",{"stage_id":stage_id,"receipt_digest":digest(receipt)})

    def _native_terminal_ok(self,run_id,native_terminal,verify_artifact):
        return (type(native_terminal) is dict and native_terminal.get("status")=="COMPLETE" and
                native_terminal.get("run_id")==run_id and
                type(native_terminal.get("exit_code",0)) is int and native_terminal.get("exit_code",0)==0 and
                verify_artifact(native_terminal) is True)

    def _legacy_fixture_allowed(self,db,plan_id):
        """Narrow legacy bare-COMPLETE eligibility; never DF13/native training plans.

        Evaluates exact parsed RunSpec fields (namespace, adapter keys/versions,
        parameter fields and input keys), never raw JSON substrings: hex project
        ids, recipe/input digests and record hashes can legitimately contain the
        hex sequence 'df13'.
        """
        row=self._plan_row(db,plan_id)
        spec=RunSpec(**loads(row["spec_json"]))
        try:
            versions=loads(spec.adapter_versions_json)
            params=loads(spec.parameters_json)
            inputs=loads(spec.input_identities_json)
        except Exception:
            return False
        if type(versions) is not dict or not versions or type(params) is not dict or type(inputs) is not dict:
            return False
        def _sha_hex(value):
            return (type(value) is str and len(value)==64 and
                    all(c in "0123456789abcdef" for c in value))
        for k,v in versions.items():
            if type(k) is not str or type(v) is not str:
                return False
            kl=k.lower();vl=v.lower()
            if (kl in ("train","native_train","df13_train","worker.native") or kl.startswith("df13") or
                    vl.startswith("t03") or vl.startswith("df13-") or vl.startswith("native-training") or
                    vl.startswith("trl-peft-")):
                return False
            # Legacy graph fixtures bind sha256 adapter digests; named training routes do not.
            if kl.startswith("training.") and not _sha_hex(v):
                return False
        scope=params.get("scope")
        if type(scope) is str and scope.startswith("DF13_"):
            return False
        route=params.get("route")
        if type(route) is str and route.lower().startswith("trl-peft-"):
            return False
        if spec.namespace=="engineering_fixture":
            return True
        # Dataset Factory candidate-only fixture path (unseeded/reward_task also runs
        # under application namespace with factory capabilities and factory version).
        factory_caps=("data.factory_generate","data.factory_generate_root",
                      "data.factory_screen","data.factory_compose","data.factory_publish")
        if spec.namespace!="application":
            return False
        if any(k not in factory_caps for k in versions) or len(set(versions.values()))!=1:
            return False
        if not all(v.startswith("factory-") for v in versions.values()):
            return False
        if params or any(k not in ("config","source") for k in inputs):
            return False
        return True

    def finish(self,run_id,owner,generation,state,detail="",*,native_terminal=None,verify_artifact=None,
               expected_plan_id=None,legacy_fixture=False,lease_generation=None):
        """Worker completion/terminal commit; releases owner and lease.

        COMPLETE without native_terminal is refused unless legacy_fixture=True
        is explicitly opted into by the exact legacy engineering-fixture callers
        and passes _legacy_fixture_allowed. Supplying native_terminal for COMPLETE
        makes verify_artifact mandatory and verifies run/plan/status binding.
        """
        require(state in {"COMPLETE","FAILED","CANCELLED","PAUSED","INTERRUPTED"},"invalid terminal state")
        require(isinstance(detail,str),"detail must be string")
        require(type(legacy_fixture) is bool,"legacy_fixture must be boolean")
        if native_terminal is not None:
            require(state=="COMPLETE","native terminal receipt requires COMPLETE state")
            require(callable(verify_artifact),"verify_artifact server callback required")
            try:
                verified=self._native_terminal_ok(run_id,native_terminal,verify_artifact)
            except Exception:
                verified=False
            require(verified,"native terminal receipt verification failed")
        with self._tx() as db:
            row=self._owned(db,run_id,owner,generation)
            if lease_generation is not None:
                self._verify_queue_lease_generation(db,run_id,lease_generation)
            if expected_plan_id is not None:
                self._verify_plan_digest(db,row["plan_id"],expected_plan_id)
            if native_terminal is not None:
                require(native_terminal.get("plan_id")==row["plan_id"],"native terminal plan mismatch")
            if row["cancel_requested"] and state not in {"CANCELLED","FAILED"}:
                raise StateConflict("cancel must be acknowledged")
            if state=="COMPLETE" and native_terminal is None:
                if not legacy_fixture:
                    raise StateConflict("bare COMPLETE requires verified native_terminal outside legacy fixture paths")
                if not self._legacy_fixture_allowed(db,row["plan_id"]):
                    raise StateConflict("legacy fixture completion not allowed for native/DF13 plan")
            db.execute("UPDATE runs SET state=?,owner=NULL,expires=NULL,detail=? WHERE id=?",(state,detail,run_id))
            if native_terminal is not None:
                self._event(db,run_id,state,{"detail":detail,"native_terminal_digest":digest(native_terminal)})
            else:
                self._event(db,run_id,state,{"detail":detail})

    def record_worker_exit(self,run_id,owner,generation,exit_code,*,native_terminal=None,verify_artifact=None,
                          expected_plan_id=None):
        """Supervisor path after observing actual worker process exit.

        A requested cancel is always honored as CANCELLED with ownership released.
        Otherwise process exit (even exit_code=0) NEVER implies COMPLETE: only
        exit_code==0 plus a native_terminal receipt verified by the mandatory
        verify_artifact server callback and bound to this run/plan completes the
        run. Any other exit transitions RUNNING/RECOVERY_REQUIRED to INTERRUPTED.
        """
        require(type(exit_code) is int,"integer process exit code required")
        verified=False
        if native_terminal is not None:
            require(callable(verify_artifact),"verify_artifact server callback required")
            if exit_code==0:
                try:
                    verified=self._native_terminal_ok(run_id,native_terminal,verify_artifact)
                except Exception:
                    verified=False
                if verified and expected_plan_id is not None:
                    verified=native_terminal.get("plan_id")==expected_plan_id
        with self._tx() as db:
            row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if row["state"] not in {"RUNNING","RECOVERY_REQUIRED"} or row["owner"]!=owner or row["generation"]!=generation:
                raise StateConflict("worker exit identity mismatch")
            if expected_plan_id is not None:
                self._verify_plan_digest(db,row["plan_id"],expected_plan_id)
            verified=bool(verified) and native_terminal.get("plan_id")==row["plan_id"]
            cancelled=bool(row["cancel_requested"])
            complete=verified and not cancelled
            self._event(db,run_id,"WORKER_EXITED",{"exit_code":exit_code,
                        "native_terminal_present":native_terminal is not None,
                        "native_terminal_verified":verified,"cancel_requested":cancelled,
                        "owner":owner,"generation":generation})
            if cancelled:
                detail="worker exited after cancel requested"
                db.execute("UPDATE runs SET state='CANCELLED',owner=NULL,expires=NULL,detail=? WHERE id=?",(detail,run_id))
                self._event(db,run_id,"CANCELLED",{"detail":detail,"exit_code":exit_code})
            elif complete:
                detail="native terminal receipt verified after worker exit"
                db.execute("UPDATE runs SET state='COMPLETE',owner=NULL,expires=NULL,detail=? WHERE id=?",(detail,run_id))
                self._event(db,run_id,"COMPLETE",{"detail":detail,"exit_code":exit_code,
                            "native_terminal_digest":digest(native_terminal)})
            else:
                detail="worker exited without verified native terminal receipt"
                db.execute("UPDATE runs SET state='INTERRUPTED',owner=NULL,expires=NULL,detail=? WHERE id=?",(detail,run_id))
                self._event(db,run_id,"INTERRUPTED",{"reason":detail,"exit_code":exit_code})
            return dict(self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,)))

    def resume(self,run_id,*,verify_checkpoint,expected_plan_id=None):
        # Supervisor proves checkpoint/artifact validity, not an HTTP supplied boolean.
        require(callable(verify_checkpoint),"verify_checkpoint server callback required")
        row=self.run(run_id)
        if row["state"] not in {"PAUSED","INTERRUPTED"}: raise StateConflict("run not resumable")
        with self._db() as db:
            self._verify_plan_digest(db,row["plan_id"],expected_plan_id)
        require(verify_checkpoint(row) is True,"checkpoint not verified")
        with self._tx() as db:
            now=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if now["state"]!=row["state"] or now["generation"]!=row["generation"] or \
                    now["plan_id"]!=row["plan_id"] or now["request_key"]!=row["request_key"]:
                raise StateConflict("run changed during checkpoint verification")
            if expected_plan_id is not None:
                self._verify_plan_digest(db,now["plan_id"],expected_plan_id)
            db.execute("UPDATE runs SET state='QUEUED',cancel_requested=0,detail='',owner=NULL,expires=NULL WHERE id=?",(run_id,))
            self._event(db,run_id,"RESUME_QUEUED",{})

    def retry(self,run_id,*,verify_checkpoint,expected_plan_id=None):
        """Explicitly retry a failed/cancelled run after verifying all prior outputs."""
        require(callable(verify_checkpoint),"verify_checkpoint server callback required")
        row=self.run(run_id)
        if row["state"] not in {"FAILED","CANCELLED"}:raise StateConflict("run not retryable")
        with self._db() as db:
            self._verify_plan_digest(db,row["plan_id"],expected_plan_id)
        require(verify_checkpoint(row) is True,"checkpoint not verified")
        with self._tx() as db:
            now=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if now["state"]!=row["state"] or now["generation"]!=row["generation"] or \
                    now["plan_id"]!=row["plan_id"] or now["request_key"]!=row["request_key"]:
                raise StateConflict("run changed during checkpoint verification")
            if expected_plan_id is not None:
                self._verify_plan_digest(db,now["plan_id"],expected_plan_id)
            db.execute("UPDATE runs SET state='QUEUED',cancel_requested=0,detail='',owner=NULL,expires=NULL WHERE id=?",(run_id,))
            self._event(db,run_id,"RETRY_QUEUED",{"previous_state":row["state"]})

    def progress(self,run_id,*,stage_order=None):
        """Additive progress/recovery view derived from committed stage receipts.

        Unknown counters (e.g. legacy receipts without step/supervised_tokens)
        are reported as None rather than fabricated.
        """
        if stage_order is not None:
            require(isinstance(stage_order,(list,tuple)) and all(isinstance(x,str) for x in stage_order),
                    "stage_order must be a sequence of stage ids")
        row=self.run(run_id)
        committed=[s["stage_id"] for s in row["stages"]]
        step=tokens=None
        if row["stages"]:
            latest=row["stages"][-1]["receipt"]
            scope=latest.get("evidence") if isinstance(latest,dict) and isinstance(latest.get("evidence"),dict) else latest
            if isinstance(scope,dict):
                if type(scope.get("step")) is int: step=scope["step"]
                if type(scope.get("supervised_tokens")) is int: tokens=scope["supervised_tokens"]
        order=list(stage_order) if stage_order is not None else None
        return {"run_id":row["id"],"plan_id":row["plan_id"],"request_key":row["request_key"],
                "state":row["state"],"terminal":row["state"] in {"COMPLETE","FAILED","CANCELLED"},
                "recovery_required":row["state"] in {"RECOVERY_REQUIRED","INTERRUPTED"},
                "completed_stages":committed,"completed":len(committed),
                "total":len(order) if order is not None else None,
                "next":next((sid for sid in order if sid not in committed),None) if order is not None else None,
                "owner":row["owner"],"generation":row["generation"],"expires":row["expires"],
                "cancel_requested":bool(row["cancel_requested"]),"step":step,"supervised_tokens":tokens,
                "detail":row["detail"]}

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

    @property
    def leases(self):
        """Default 07B DeviceLeaseManager bound to this store and its clock."""
        if self._leases is None:
            from .leases import DeviceLeaseManager
            self._leases=DeviceLeaseManager(self)
        return self._leases

    def lease_manager(self, **kwargs):
        """Return DeviceLeaseManager (default cached instance, or configured with kwargs)."""
        if not kwargs:
            return self.leases
        from .leases import DeviceLeaseManager
        return DeviceLeaseManager(self, **kwargs)
