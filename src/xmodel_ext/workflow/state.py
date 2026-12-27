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
from ..contracts import experience as experience_contracts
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


def _deep_merge_mapping(base, extra):
    """Recursive dict merge: nested mapping keys merge instead of replacing siblings."""
    out=dict(base or {})
    for k,v in (extra or {}).items():
        if isinstance(v,dict) and isinstance(out.get(k),dict):
            out[k]=_deep_merge_mapping(out[k],v)
        else:
            out[k]=v
    return out


def verify_task_receipt_artifact(run_dir,run_id,plan_id,task_id,receipt):
    """Server-side integrity verification of a committed task receipt and its artifact.

    For cpu_handler receipts re-reads and hashes the immutable artifact file inside
    run_dir and checks canonical body, outputs digest and input_digest. Missing,
    tampered or deleted files return False (never trusted from DB rows alone).
    """
    try:
        if type(receipt) is not dict or receipt.get("format")!="r6-06a-task-receipt-v1":
            return False
        if receipt.get("run_id")!=run_id or receipt.get("plan_id")!=plan_id or \
                receipt.get("task_id")!=task_id or receipt.get("status")!="SUCCEEDED":
            return False
        if receipt.get("training_authorized") is not False or type(receipt.get("outputs")) is not dict:
            return False
        if digest(receipt["outputs"])!=receipt.get("output_digest"):
            return False
        sha256(receipt.get("input_digest"))
        art=receipt.get("artifact")
        if type(art) is not dict:
            return False
        source=receipt.get("source")
        if source=="cpu_handler":
            rel=art.get("path")
            if type(rel) is not str or not rel:
                return False
            pure_parts=Path(rel).parts
            if Path(rel).is_absolute() or ".." in pure_parts or "\\" in rel:
                return False
            base=Path(run_dir).resolve()
            p=(base/Path(rel)).resolve()
            if not p.is_relative_to(base) or not p.is_file() or p.is_symlink():
                return False
            raw=p.read_bytes()
            if type(art.get("bytes")) is not int or len(raw)!=art["bytes"] or \
                    hashlib.sha256(raw).hexdigest()!=art.get("sha256"):
                return False
            body=loads(raw.decode("utf-8"))
            if canonical(body)!=raw or body.get("format")!="r6-06a-dag-task-artifact-v1":
                return False
            if body.get("task_id")!=task_id or body.get("run_id")!=run_id or \
                    body.get("plan_digest")!=receipt.get("plan_digest") or \
                    body.get("input_digest")!=receipt.get("input_digest") or \
                    body.get("outputs")!=receipt["outputs"]:
                return False
            return True
        if source in ("external_return","human_decision"):
            if art.get("return_digest")!=receipt.get("output_digest"):
                return False
            if source=="external_return":
                sha256(art.get("manifest_digest"))
            return True
        return False
    except Exception:
        return False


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
-- R6 06A durable DAG execution side tables. Legacy runs, events and stage_receipts
-- remain the run ownership, event ledger and committed success receipts; these
-- side tables bind planDigest+requestKey and track DAG task states and attempt
-- history (attempts are never overwritten or deleted). One writer: StateStore.
CREATE TABLE IF NOT EXISTS dag_runs (
 run_id TEXT PRIMARY KEY REFERENCES runs(id),
 project_id TEXT NOT NULL REFERENCES projects(id),
 plan_digest TEXT NOT NULL, plan_id TEXT NOT NULL,
 preflight_digest TEXT NOT NULL DEFAULT '', confirmation_id TEXT NOT NULL DEFAULT '',
 intent_run_id TEXT, public_request_key TEXT NOT NULL, request_digest TEXT NOT NULL,
 execution_mode TEXT NOT NULL DEFAULT 'cpu_engineering',
 graph_digest TEXT NOT NULL, graph_json TEXT NOT NULL,
 facts_json TEXT NOT NULL DEFAULT '{}', options_json TEXT NOT NULL DEFAULT '{}',
 cursor_json TEXT, outcome TEXT, park_reason TEXT,
 pause_requested INTEGER NOT NULL DEFAULT 0 CHECK(pause_requested IN (0,1)),
 created_at REAL NOT NULL, updated_at REAL NOT NULL,
 UNIQUE(project_id, public_request_key)
);
CREATE INDEX IF NOT EXISTS dag_runs_plan_order ON dag_runs(project_id, plan_digest, created_at DESC, run_id DESC);
CREATE INDEX IF NOT EXISTS dag_runs_intent ON dag_runs(project_id, intent_run_id);
CREATE TABLE IF NOT EXISTS dag_tasks (
 run_id TEXT NOT NULL REFERENCES dag_runs(run_id), task_id TEXT NOT NULL,
 position INTEGER NOT NULL DEFAULT 0, kind TEXT NOT NULL, status TEXT NOT NULL,
 attempt INTEGER NOT NULL DEFAULT 0, lease_generation INTEGER NOT NULL DEFAULT 0,
 receipt_digest TEXT, output_json TEXT, skip_reason TEXT, block_reason TEXT,
 handoff_id TEXT, human_gate INTEGER NOT NULL DEFAULT 0 CHECK(human_gate IN (0,1)),
 wait_reason TEXT, updated_at REAL NOT NULL,
 PRIMARY KEY(run_id, task_id)
);
CREATE INDEX IF NOT EXISTS dag_tasks_status ON dag_tasks(run_id, status);
CREATE TABLE IF NOT EXISTS task_attempts (
 attempt_id TEXT PRIMARY KEY,
 run_id TEXT NOT NULL REFERENCES dag_runs(run_id), task_id TEXT NOT NULL,
 attempt INTEGER NOT NULL, status TEXT NOT NULL,
 worker_owner TEXT NOT NULL, worker_generation INTEGER NOT NULL,
 lease_owner TEXT, lease_generation INTEGER NOT NULL DEFAULT 0,
 lease_id TEXT, job_id TEXT, resource_kind TEXT NOT NULL DEFAULT 'cpu',
 input_digest TEXT NOT NULL, output_digest TEXT, receipt_digest TEXT, receipt_json TEXT,
 artifact_path TEXT, error_type TEXT, error_detail TEXT, resume_ref TEXT,
 started_at REAL NOT NULL, finished_at REAL, expires_at REAL,
 UNIQUE(run_id, task_id, attempt)
);
CREATE INDEX IF NOT EXISTS task_attempts_run_status ON task_attempts(run_id, status);
CREATE TRIGGER IF NOT EXISTS task_attempts_no_delete BEFORE DELETE ON task_attempts
BEGIN SELECT RAISE(ABORT,'task attempts are append-only history'); END;
CREATE TABLE IF NOT EXISTS external_handoffs (
 handoff_id TEXT PRIMARY KEY,
 run_id TEXT NOT NULL REFERENCES dag_runs(run_id), task_id TEXT NOT NULL,
 attempt INTEGER NOT NULL, project_id TEXT NOT NULL REFERENCES projects(id),
 state TEXT NOT NULL CHECK(state IN ('PENDING','ACCEPTED','CANCELLED')),
 channel TEXT, cursor_json TEXT NOT NULL, manifest_digest TEXT, mapping_revision TEXT,
 return_digest TEXT, return_json TEXT, preview_digest TEXT, preview_json TEXT,
 created_at REAL NOT NULL, updated_at REAL NOT NULL,
 UNIQUE(run_id, task_id, attempt)
);
CREATE INDEX IF NOT EXISTS external_handoffs_run ON external_handoffs(run_id, state);
-- R6 09A experience ledger side tables. 06A runs/events/task_attempts/dag_runs remain
-- the execution authority; experience_outbox is written in the SAME transaction as
-- each relevant 06A event. experience_facts is strictly append-only (one immutable
-- content-addressed row per Fact version, never UPDATEd or DELETEd); experience_ledger
-- stores immutable per-runTerminal Experience rows linked to exact Fact versions.
CREATE TABLE IF NOT EXISTS experience_outbox (
 outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
 event_sequence INTEGER NOT NULL UNIQUE REFERENCES events(sequence),
 project_id TEXT NOT NULL REFERENCES projects(id),
 run_id TEXT NOT NULL REFERENCES runs(id),
 category TEXT NOT NULL CHECK(category IN ('ATTEMPT_EVENT','RUN_TERMINAL')),
 subject_key TEXT NOT NULL,
 event_kind TEXT NOT NULL,
 task_id TEXT,
 attempt INTEGER,
 attempt_id TEXT,
 state TEXT NOT NULL DEFAULT 'PENDING' CHECK(state IN ('PENDING','DONE')),
 fact_id TEXT,
 experience_id TEXT,
 payload_json TEXT NOT NULL,
 created_at REAL NOT NULL,
 processed_at REAL,
 attempts INTEGER NOT NULL DEFAULT 0,
 last_error TEXT
);
CREATE INDEX IF NOT EXISTS experience_outbox_pending ON experience_outbox(state, outbox_id);
CREATE INDEX IF NOT EXISTS experience_outbox_run ON experience_outbox(project_id, run_id, event_sequence);
CREATE INDEX IF NOT EXISTS experience_outbox_subject ON experience_outbox(run_id, subject_key, event_sequence);
CREATE INDEX IF NOT EXISTS experience_outbox_fact ON experience_outbox(fact_id, event_sequence);
CREATE TRIGGER IF NOT EXISTS experience_outbox_insert_guard BEFORE INSERT ON experience_outbox
BEGIN
 SELECT CASE WHEN
  (SELECT p.project_id FROM runs r JOIN plans p ON p.id=r.plan_id WHERE r.id=NEW.run_id) IS NOT NEW.project_id
  OR (SELECT e.run_id FROM events e WHERE e.sequence=NEW.event_sequence) IS NOT NEW.run_id
 THEN RAISE(ABORT,'experience outbox run/project/event mismatch') END;
END;
CREATE TRIGGER IF NOT EXISTS experience_outbox_identity_guard BEFORE UPDATE ON experience_outbox
BEGIN
 SELECT CASE WHEN NEW.event_sequence IS NOT OLD.event_sequence OR NEW.run_id IS NOT OLD.run_id
  OR NEW.project_id IS NOT OLD.project_id OR NEW.subject_key IS NOT OLD.subject_key
  OR NEW.category IS NOT OLD.category OR NEW.event_kind IS NOT OLD.event_kind
  OR NEW.payload_json IS NOT OLD.payload_json OR NEW.created_at IS NOT OLD.created_at
  OR (OLD.state='DONE' AND (NEW.state IS NOT OLD.state OR NEW.fact_id IS NOT OLD.fact_id
      OR NEW.experience_id IS NOT OLD.experience_id))
 THEN RAISE(ABORT,'experience outbox identity/completed link is immutable') END;
END;
CREATE TRIGGER IF NOT EXISTS experience_outbox_no_delete BEFORE DELETE ON experience_outbox
BEGIN SELECT RAISE(ABORT,'experience outbox rows are retained'); END;

CREATE TABLE IF NOT EXISTS experience_facts (
 fact_id TEXT PRIMARY KEY,
 project_id TEXT NOT NULL REFERENCES projects(id),
 run_id TEXT NOT NULL REFERENCES runs(id),
 task_id TEXT NOT NULL,
 attempt INTEGER NOT NULL CHECK(attempt>=0),
 attempt_id TEXT,
 subject_kind TEXT NOT NULL CHECK(subject_kind IN ('ATTEMPT','TASK')),
 subject_key TEXT NOT NULL,
 version_index INTEGER NOT NULL CHECK(version_index>=1),
 supersedes_fact_id TEXT,
 status TEXT NOT NULL CHECK(status IN ('SUCCEEDED','FAILED','CANCELLED','SKIPPED','INTERRUPTED','BLOCKED')),
 settled INTEGER NOT NULL CHECK(settled=1),
 invalidated INTEGER NOT NULL DEFAULT 0 CHECK(invalidated IN (0,1)),
 plan_digest TEXT,
 body_json TEXT NOT NULL,
 fact_digest TEXT NOT NULL UNIQUE,
 first_event_sequence INTEGER NOT NULL CHECK(first_event_sequence>=0),
 last_event_sequence INTEGER NOT NULL CHECK(last_event_sequence>=first_event_sequence),
 created_at REAL NOT NULL,
 CHECK ((subject_kind='ATTEMPT')=(attempt_id IS NOT NULL)),
 UNIQUE(run_id, subject_key, version_index)
);
CREATE INDEX IF NOT EXISTS experience_facts_project_run ON experience_facts(project_id, run_id, task_id, attempt);
CREATE INDEX IF NOT EXISTS experience_facts_subject_version ON experience_facts(run_id, subject_key, version_index);
CREATE INDEX IF NOT EXISTS experience_facts_supersedes ON experience_facts(supersedes_fact_id);
CREATE TRIGGER IF NOT EXISTS experience_facts_insert_guard BEFORE INSERT ON experience_facts
BEGIN
 SELECT CASE WHEN
  (SELECT p.project_id FROM runs r JOIN plans p ON p.id=r.plan_id WHERE r.id=NEW.run_id) IS NOT NEW.project_id
  OR (NEW.last_event_sequence>0 AND (SELECT e.run_id FROM events e WHERE e.sequence=NEW.last_event_sequence) IS NOT NEW.run_id)
  OR (NEW.attempt_id IS NOT NULL AND (SELECT COUNT(*) FROM task_attempts a WHERE a.attempt_id=NEW.attempt_id
      AND a.run_id=NEW.run_id AND a.task_id=NEW.task_id AND a.attempt=NEW.attempt)<>1)
  OR (NEW.supersedes_fact_id IS NOT NULL AND (SELECT COUNT(*) FROM experience_facts pf WHERE pf.fact_id=NEW.supersedes_fact_id
      AND pf.run_id=NEW.run_id AND pf.subject_key=NEW.subject_key)<>1)
 THEN RAISE(ABORT,'experience fact lineage/project mismatch') END;
END;
CREATE TRIGGER IF NOT EXISTS experience_facts_no_update BEFORE UPDATE ON experience_facts
BEGIN SELECT RAISE(ABORT,'experience facts are append-only versions'); END;
CREATE TRIGGER IF NOT EXISTS experience_facts_no_delete BEFORE DELETE ON experience_facts
BEGIN SELECT RAISE(ABORT,'experience facts are append-only versions'); END;

CREATE TABLE IF NOT EXISTS experience_ledger (
 experience_id TEXT PRIMARY KEY,
 project_id TEXT NOT NULL REFERENCES projects(id),
 run_id TEXT NOT NULL REFERENCES runs(id),
 terminal_event_sequence INTEGER NOT NULL UNIQUE REFERENCES events(sequence),
 plan_digest TEXT,
 status TEXT NOT NULL CHECK(status IN ('COMPLETE','FAILED','CANCELLED')),
 outcome TEXT NOT NULL CHECK(outcome IN ('SUCCEEDED','FAILED','CANCELLED')),
 body_json TEXT NOT NULL,
 experience_digest TEXT NOT NULL,
 fact_ids_json TEXT NOT NULL,
 created_at REAL NOT NULL,
 analysis_status TEXT NOT NULL DEFAULT 'PENDING' CHECK(analysis_status IN ('PENDING','LLM_OFFLINE','COMPLETED','FAILED')),
 analysis_json TEXT,
 analysis_error TEXT,
 analysis_updated_at REAL
);
CREATE INDEX IF NOT EXISTS experience_ledger_project_order ON experience_ledger(project_id, created_at DESC, experience_id DESC);
CREATE INDEX IF NOT EXISTS experience_ledger_project_plan ON experience_ledger(project_id, plan_digest, created_at DESC);
CREATE INDEX IF NOT EXISTS experience_ledger_run ON experience_ledger(project_id, run_id, terminal_event_sequence DESC);
CREATE INDEX IF NOT EXISTS experience_ledger_analysis ON experience_ledger(analysis_status, created_at, experience_id);
CREATE TRIGGER IF NOT EXISTS experience_ledger_insert_guard BEFORE INSERT ON experience_ledger
BEGIN
 SELECT CASE WHEN
  (SELECT p.project_id FROM runs r JOIN plans p ON p.id=r.plan_id WHERE r.id=NEW.run_id) IS NOT NEW.project_id
  OR (SELECT e.kind FROM events e WHERE e.sequence=NEW.terminal_event_sequence AND e.run_id=NEW.run_id) IS NOT NEW.status
 THEN RAISE(ABORT,'experience ledger terminal event/project mismatch') END;
END;
CREATE TRIGGER IF NOT EXISTS experience_ledger_core_guard BEFORE UPDATE ON experience_ledger
BEGIN
 SELECT CASE WHEN
  NEW.experience_id IS NOT OLD.experience_id OR NEW.project_id IS NOT OLD.project_id
  OR NEW.run_id IS NOT OLD.run_id OR NEW.terminal_event_sequence IS NOT OLD.terminal_event_sequence
  OR NEW.plan_digest IS NOT OLD.plan_digest OR NEW.status IS NOT OLD.status
  OR NEW.outcome IS NOT OLD.outcome OR NEW.body_json IS NOT OLD.body_json
  OR NEW.experience_digest IS NOT OLD.experience_digest OR NEW.fact_ids_json IS NOT OLD.fact_ids_json
  OR NEW.created_at IS NOT OLD.created_at
 THEN RAISE(ABORT,'experience ledger factual core is immutable') END;
END;
CREATE TRIGGER IF NOT EXISTS experience_ledger_no_delete BEFORE DELETE ON experience_ledger
BEGIN SELECT RAISE(ABORT,'experience ledger entries are append-only'); END;
"""


def _exp_gate_condition(d):
    return (d.get("origin") == "condition" or d.get("condition_error") is True or
            d.get("code") == "CONDITION_EVALUATION_ERROR")


def _exp_receipt_inv(kind, d):
    return (kind == "TASK_RECEIPT_INVALID" or
            (kind == "TASK_FAILED" and (d.get("origin") == "receipt_verification" or
                                       d.get("code") == "RECEIPT_VERIFICATION_FAILED")))


def exp_resolve_event_subject(run_id, run_events, task_attempts, sequence):
    """Pure deterministic outbox/slice subject mapping from events and task_attempts.

    Never reads state='PENDING', dag_tasks mutable columns, or projection time. Returns
    (category, subject_key, task_id, attempt_no, attempt_id).
    """
    ec = experience_contracts
    ev = None
    for e in run_events:
        if e["sequence"] == sequence:
            ev = e
            break
    if ev is None:
        return None
    kind = ev["kind"]
    d = ev["detail"] if isinstance(ev["detail"], dict) else {}
    if kind in ec.RUN_TERMINAL_EVENT_KINDS:
        return ("RUN_TERMINAL", f"run-terminal:{run_id}:{sequence}", None, None, None)
    if kind not in ec.ATTEMPT_FACT_EVENT_KINDS:
        return None
    if kind == "TASK_PAUSED" and not (isinstance(d.get("attempt_id"), str) and d["attempt_id"]):
        return None
    task_id = d.get("task_id") or d.get("stage_id")
    if not isinstance(task_id, str) or not task_id:
        return None

    by_aid = {t["attempt_id"]: t for t in task_attempts if t.get("attempt_id") is not None}
    by_ta = {(t["task_id"], t["attempt"]): t for t in task_attempts}
    aid = d.get("attempt_id") if isinstance(d.get("attempt_id"), str) and d["attempt_id"] else None
    att_row = None
    if aid is not None:
        ar = by_aid.get(aid)
        if ar is not None and ar["task_id"] != task_id:
            raise StateConflict("attempt event attempt_id belongs to another task")
        att_row = ar
    if aid is None and kind == "TASK_RECEIPT_INVALID":
        prev = d.get("previous_attempt")
        if type(prev) is int and prev >= 1:
            ar = by_ta.get((task_id, prev))
            if ar is not None:
                att_row = ar
                aid = ar["attempt_id"]
    elif aid is None and kind == "TASK_FAILED" and not _exp_gate_condition(d):
        prev = d.get("attempt")
        if type(prev) is int and prev >= 1:
            ar = by_ta.get((task_id, prev))
            if ar is not None and (_exp_receipt_inv(kind, d) or ar["status"] == "FAILED"):
                att_row = ar
                aid = ar["attempt_id"]
    elif aid is None and kind in ("TASK_INTERRUPTED", "TASK_CANCELLED"):
        prev = d.get("attempt")
        if type(prev) is int and prev >= 1:
            ar = by_ta.get((task_id, prev))
            if ar is not None and (ar["status"] == "CANCELLED" if kind == "TASK_CANCELLED"
                                  else ar["status"] in ("INTERRUPTED", "FAILED")):
                att_row = ar
                aid = ar["attempt_id"]

    if aid is not None and kind not in ("TASK_SKIPPED", "TASK_BLOCKED"):
        if att_row is not None:
            attempt_no = int(att_row["attempt"])
        else:
            attempt_no = d.get("attempt") if type(d.get("attempt")) is int and d["attempt"] >= 1 else 1
        return ("ATTEMPT_EVENT", "attempt:" + aid, task_id, max(1, attempt_no), aid)

    cat = ("SKIPPED" if kind == "TASK_SKIPPED" else
           "BLOCKED" if kind == "TASK_BLOCKED" else
           "CANCELLED" if kind == "TASK_CANCELLED" else
           "INTERRUPTED" if kind in ("TASK_INTERRUPTED", "TASK_PAUSED") else
           "RECEIPT_INVALID" if kind == "TASK_RECEIPT_INVALID" else "FAILED")
    if type(d.get("attempt")) is int and d["attempt"] >= 0:
        attempt_no = int(d["attempt"])
    else:
        prior = [e["detail"]["attempt"] for e in run_events
                 if e["sequence"] <= sequence and e["kind"] == "TASK_ATTEMPT_STARTED"
                 and isinstance(e["detail"], dict) and type(e["detail"].get("attempt")) is int
                 and (e["detail"].get("task_id") or e["detail"].get("stage_id")) == task_id]
        attempt_no = max(prior) if prior else 0
    boundary = max([e["sequence"] for e in run_events
                    if e["sequence"] < sequence and
                    e["kind"] in ("QUEUED", "RETRY_QUEUED", "RESUME_QUEUED")] or [0])

    def _in_group(e):
        if not (boundary < e["sequence"] <= sequence):
            return False
        ek = e["kind"]
        if ek not in ec.ATTEMPT_FACT_EVENT_KINDS:
            return False
        ed = e["detail"] if isinstance(e["detail"], dict) else {}
        if (ed.get("task_id") or ed.get("stage_id")) != task_id:
            return False
        if isinstance(ed.get("attempt_id"), str) and ed["attempt_id"]:
            return False
        ecat = ("SKIPPED" if ek == "TASK_SKIPPED" else
                "BLOCKED" if ek == "TASK_BLOCKED" else
                "CANCELLED" if ek == "TASK_CANCELLED" else
                "INTERRUPTED" if ek in ("TASK_INTERRUPTED", "TASK_PAUSED") else
                "RECEIPT_INVALID" if ek == "TASK_RECEIPT_INVALID" else "FAILED")
        if ecat != cat:
            return False
        return True

    seqs_in_group = [e["sequence"] for e in run_events if _in_group(e)]
    anchor = min(seqs_in_group) if seqs_in_group else sequence
    return ("ATTEMPT_EVENT", f"task:{task_id}:{cat}:s{anchor}", task_id, attempt_no, None)


class StateStore:
    def __init__(self, path, *, clock=time.time, experience_sync=True):
        require(type(experience_sync) is bool, "experience_sync must be boolean")
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.clock=clock
        self._experience_sync=experience_sync
        self._local=threading.local()
        # Suppress post-commit auto-drain until startup backfill of missing outbox rows
        # has fully completed (never project from a half-backfilled outbox).
        self._experience_booting=True
        self._leases=None
        self._snapshot_before_r6_upgrade()
        with self._db() as db:
            try:
                db.executescript("BEGIN IMMEDIATE;\n"+SCHEMA+"\nCOMMIT;")
            except BaseException:
                db.rollback()
                raise
        # Additive column migration for task_attempts on stores created by an earlier
        # 06A build: append-only per-attempt receipt JSON (never updated after settle).
        with self._tx() as db:
            cols={r["name"] for r in db.execute("PRAGMA table_info(task_attempts)").fetchall()}
            if cols and "receipt_json" not in cols:
                db.execute("ALTER TABLE task_attempts ADD COLUMN receipt_json TEXT")
        if self._experience_sync:
            # Startup: backfill ALL missing outbox rows first with auto-drain suppressed;
            # only after backfill completes do the first drain on default sync stores.
            self._backfill_experience_outbox(project_id=None, limit=2000)
        self._experience_booting=False
        if self._experience_sync:
            self.process_experience_outbox(limit=500)

    def _snapshot_before_r6_upgrade(self):
        """Preserve an unmigrated backup once, without overwriting an earlier snapshot."""
        if not self.path.is_file() or self.path.stat().st_size==0: return
        with self._db() as source:
            old=source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='projects'").fetchone()
            if old is None: return
            objective=source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='objective_revisions'").fetchone()
            environments=source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='environment_revisions'").fetchone()
            leases=source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='device_leases'").fetchone()
            dag=source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='dag_runs'").fetchone()
            experience=source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='experience_outbox'").fetchone()
            backups=[]
            if objective is None: backups.append(self.path.with_name(self.path.name+".pre-r6"))
            if environments is None: backups.append(self.path.with_name(self.path.name+".pre-r6-environments"))
            if leases is None: backups.append(self.path.with_name(self.path.name+".pre-r6-leases"))
            if dag is None: backups.append(self.path.with_name(self.path.name+".pre-r6-dag"))
            if experience is None: backups.append(self.path.with_name(self.path.name+".pre-r6-experience"))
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
        depth=getattr(self._local,"tx_depth",0)
        self._local.tx_depth=depth+1
        try:
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                try:
                    yield db
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
        finally:
            self._local.tx_depth=depth
        if depth==0 and getattr(self,"_experience_sync",False) and not getattr(self,"_experience_booting",False):
            self._drain_experience_best_effort()

    def _drain_experience_best_effort(self, run_id=None):
        """Post-commit outbox drain: never inside caller tx, never recursive, never fatal."""
        if not getattr(self,"_experience_sync",True):
            return
        local=self._local
        if getattr(local,"draining_experience",False): return
        local.draining_experience=True
        try:
            for _ in range(10):
                res=self.process_experience_outbox(run_id=run_id,limit=500)
                if res["processed_outbox"]==0:
                    break
        except Exception:
            # Outbox rows are durably PENDING; restart compensation / read paths retry.
            pass
        finally:
            local.draining_experience=False

    @staticmethod
    def _one(db,sql,args):
        row=db.execute(sql,args).fetchone()
        if row is None: raise KeyError("unknown record")
        return row

    def _event(self,db,run_id,kind,detail):
        cur=db.execute("INSERT INTO events(run_id,kind,detail_json) VALUES(?,?,?)",
                       (run_id,kind,canonical(detail).decode()))
        # Same-transaction transactional outbox capture (09A): PENDING row references
        # exact events.sequence; projection runs only AFTER this tx commits so
        # task_attempts/dag_tasks/dag_runs writes later in the tx are all visible.
        self._experience_enqueue_tx(db,cur.lastrowid,run_id,kind,detail)

    def projects(self):
        with self._db() as db:
            return [dict(r) for r in db.execute("SELECT id,name,domain FROM projects ORDER BY rowid")]

    def create_project(self,name,domain):
        require(isinstance(name,str) and 0<len(name.strip())<=80 and
                isinstance(domain,str) and 0<len(domain.strip())<=120,"invalid project fields")
        result={"id":uuid.uuid4().hex,"name":name.strip(),"domain":domain.strip()}
        with self._tx() as db:
            db.execute("INSERT INTO projects(id,name,domain) VALUES(:id,:name,:domain)",result)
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
        with self._tx() as db:
            return self._save_plan_tx(db,spec,executable)

    def _save_plan_tx(self,db,spec,executable=True):
        from dataclasses import asdict
        require(isinstance(spec,RunSpec) and type(executable) is bool,"typed plan required")
        raw=canonical(asdict(spec)).decode()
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
            row,_=self._start_tx(db,plan_id,request_key,expected_plan_id=expected_plan_id)
            return row

    def _start_tx(self,db,plan_id,request_key,*,expected_plan_id=None,run_id=None):
        require(isinstance(request_key,str) and 0<len(request_key)<=128,"invalid request key")
        self._verify_plan_digest(db,plan_id,expected_plan_id)
        plan=self._one(db,"SELECT * FROM plans WHERE id=?",(plan_id,))
        if not plan["executable"]: raise StateConflict("plan not executable")
        prior=db.execute("SELECT * FROM runs WHERE request_key=?",(request_key,)).fetchone()
        if prior is not None:
            if prior["plan_id"]!=plan_id: raise StateConflict("request key bound to another plan")
            return dict(prior),False
        rid=run_id or uuid.uuid4().hex
        if run_id is not None:
            clash=db.execute("SELECT id,request_key FROM runs WHERE id=?",(rid,)).fetchone()
            if clash is not None:
                raise StateConflict("run id already bound to another run")
        db.execute("INSERT INTO runs(id,plan_id,request_key,state) VALUES(?,?,?,'QUEUED')",
                   (rid,plan_id,request_key))
        self._event(db,rid,"QUEUED",{})
        return dict(self._one(db,"SELECT * FROM runs WHERE id=?",(rid,))),True

    def run(self,run_id):
        with self._db() as db:
            row=dict(self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,)))
            row["events"]=[{"sequence":x["sequence"],"kind":x["kind"],"detail":loads(x["detail_json"])}
                           for x in db.execute("SELECT * FROM events WHERE run_id=? ORDER BY sequence",(run_id,))]
            is_dag=db.execute("SELECT 1 FROM dag_runs WHERE run_id=?",(run_id,)).fetchone() is not None
            if not is_dag:
                row["stages"]=[{"stage_id":x["stage_id"],"receipt":loads(x["receipt_json"])}
                               for x in db.execute("SELECT * FROM stage_receipts WHERE run_id=? ORDER BY rowid",(run_id,))]
        if is_dag:
            # DAG runs expose current authoritative per-task receipts (from append-only
            # task_attempts matched by dag_tasks.receipt_digest), not only first-insert
            # stage_receipts rows, so deep links after recovery/retry resolve correctly.
            row["stages"]=[{"stage_id":tid,"receipt":rc}
                           for tid,rc in self.dag_stage_receipts(run_id).items()]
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
            self._reconcile_dag_attempts_tx(db,run_id)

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
            self._reconcile_dag_attempts_tx(db,run_id)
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
            self._reconcile_dag_attempts_tx(db,row["id"])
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
            self._stage_receipt_tx(db,run_id,stage_id,receipt,encoded)

    def _stage_receipt_tx(self,db,run_id,stage_id,receipt,encoded=None):
        """Shared stage_receipts + STAGE_COMMITTED write (caller holds write tx and fences)."""
        encoded=encoded if encoded is not None else canonical(receipt).decode()
        prior=db.execute("SELECT receipt_json FROM stage_receipts WHERE run_id=? AND stage_id=?",(run_id,stage_id)).fetchone()
        if prior:
            if prior["receipt_json"]!=encoded: raise StateConflict("conflicting stage receipt")
            return False
        db.execute("INSERT INTO stage_receipts VALUES(?,?,?)",(run_id,stage_id,encoded))
        self._event(db,run_id,"STAGE_COMMITTED",{"stage_id":stage_id,"receipt_digest":digest(receipt)})
        return True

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
            self._finish_tx(db,run_id,owner,generation,state,detail,
                            native_terminal=native_terminal,lease_generation=lease_generation,
                            expected_plan_id=expected_plan_id,legacy_fixture=legacy_fixture)

    def _finish_tx(self,db,run_id,owner,generation,state,detail,*,native_terminal=None,
                   lease_generation=None,expected_plan_id=None,legacy_fixture=False):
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

    # ------------------------------------------------------------------
    # R6 06A durable DAG execution side-table methods.
    # These methods never create a second scheduler or DB: runs, events and
    # stage_receipts stay authoritative, and every mutation is fenced in one
    # short SQLite write transaction (_owned for worker writes, explicit CAS
    # on task/handoff state for external/human completions).
    # ------------------------------------------------------------------

    @staticmethod
    def _dag_from_row(row):
        out=dict(row)
        out["graph"]=loads(out.pop("graph_json"))
        out["facts"]=loads(out.pop("facts_json"))
        out["options"]=loads(out.pop("options_json"))
        cur=out.pop("cursor_json")
        out["cursor"]=loads(cur) if cur is not None else None
        return out

    @staticmethod
    def _dag_task_from_row(row):
        out=dict(row)
        raw=out.pop("output_json")
        out["output"]=loads(raw) if raw is not None else None
        return out

    @staticmethod
    def _dag_handoff_from_row(row):
        out=dict(row)
        for k in ("cursor","preview","return"):
            raw=out.pop(k+"_json")
            out[k]=loads(raw) if raw is not None else None
        return out

    def start_dag_run(self,spec,internal_key,meta,tasks,*,run_id=None,expected_plan_id=None):
        """Atomically create Run + initial DAG tasks bound to planDigest+requestKey.

        Reuses _save_plan_tx and _start_tx inside one write transaction. Replays
        with the same request_digest return the existing Run without new events;
        key conflicts raise StateConflict.
        """
        require(isinstance(spec,RunSpec) and type(meta) is dict and type(tasks) in (list,tuple),
                "typed RunSpec, meta dict and tasks sequence required")
        require(meta.get("project_id")==spec.project_id,"dag run project does not match RunSpec")
        graph_raw=canonical(meta["graph"]).decode("utf-8")
        facts_raw=canonical(meta.get("facts") or {}).decode("utf-8")
        options_raw=canonical(meta.get("options") or {}).decode("utf-8")
        public_key=meta["public_request_key"]
        require(isinstance(public_key,str) and 0<len(public_key)<=128,"invalid public request key")
        now=self.clock()
        with self._tx() as db:
            self._save_plan_tx(db,spec,True)
            row,created=self._start_tx(db,spec.identity,internal_key,
                                      expected_plan_id=expected_plan_id or spec.identity,
                                      run_id=run_id)
            rid=row["id"]
            existing=db.execute("SELECT * FROM dag_runs WHERE run_id=?",(rid,)).fetchone()
            if existing is not None:
                if existing["request_digest"]!=meta["request_digest"] or \
                        existing["plan_digest"]!=meta["plan_digest"]:
                    raise StateConflict("request key bound to another run request")
                out=dict(self._one(db,"SELECT * FROM runs WHERE id=?",(rid,)))
                out["dag_replayed"]=True
                return out
            clash=db.execute("SELECT run_id FROM dag_runs WHERE project_id=? AND public_request_key=?",
                             (meta["project_id"],public_key)).fetchone()
            if clash is not None:
                raise StateConflict("request key bound to another run")
            if not created:
                raise StateConflict("run id collision")
            db.execute(
                "INSERT INTO dag_runs(run_id,project_id,plan_digest,plan_id,preflight_digest,"
                "confirmation_id,intent_run_id,public_request_key,request_digest,execution_mode,"
                "graph_digest,graph_json,facts_json,options_json,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (rid,meta["project_id"],meta["plan_digest"],meta["plan_id"],
                 meta.get("preflight_digest") or "",meta.get("confirmation_id") or "",
                 meta.get("intent_run_id"),public_key,meta["request_digest"],
                 meta.get("execution_mode") or "cpu_engineering",meta["graph_digest"],
                 graph_raw,facts_raw,options_raw,now,now))
            for pos,t in enumerate(tasks):
                tid=t["task_id"]
                db.execute(
                    "INSERT INTO dag_tasks(run_id,task_id,position,kind,status,attempt,human_gate,updated_at) "
                    "VALUES(?,?,?,?,?,0,?,?)",
                    (rid,tid,pos,t.get("kind") or "capability",t.get("status") or "PENDING",
                     int(bool(t.get("human_gate"))),now))
            self._event(db,rid,"DAG_DISPATCHED",{
                "plan_digest":meta["plan_digest"],"graph_digest":meta["graph_digest"],
                "task_count":len(tasks),"execution_mode":meta.get("execution_mode") or "cpu_engineering",
                "public_request_key":public_key,"intent_run_id":meta.get("intent_run_id")})
            out=dict(self._one(db,"SELECT * FROM runs WHERE id=?",(rid,)))
            out["dag_replayed"]=False
            return out

    def dag_run(self,run_id,*,required=True):
        with self._db() as db:
            row=db.execute("SELECT * FROM dag_runs WHERE run_id=?",(run_id,)).fetchone()
        if row is None:
            if required: raise KeyError("unknown DAG run")
            return None
        return self._dag_from_row(row)

    def dag_run_by_request(self,project_id,public_request_key):
        with self._db() as db:
            row=db.execute("SELECT * FROM dag_runs WHERE project_id=? AND public_request_key=?",
                           (project_id,public_request_key)).fetchone()
        return self._dag_from_row(row) if row is not None else None

    def list_dag_runs(self,project_id,*,plan_digest=None,limit=50,cursor=None):
        """Keyset page ordered by created_at DESC, run_id DESC (stable on ties)."""
        require(type(limit) is int and 1<=limit<=200,"invalid limit")
        args=[project_id]
        sql="SELECT * FROM dag_runs WHERE project_id=?"
        if plan_digest is not None:
            sql+=" AND plan_digest=?"; args.append(plan_digest)
        if cursor is not None:
            try:
                cj=loads(cursor) if isinstance(cursor,str) and cursor.startswith("{") else None
            except Exception:
                cj=None
            require(isinstance(cj,dict) and isinstance(cj.get("run_id"),str) and
                    isinstance(cj.get("created_at"),(int,float)),"invalid cursor")
            sql+=" AND (created_at<? OR (created_at=? AND run_id<?))"
            args.extend([cj["created_at"],cj["created_at"],cj["run_id"]])
        sql+=" ORDER BY created_at DESC, run_id DESC LIMIT ?"
        args.append(limit+1)
        with self._db() as db:
            rows=db.execute(sql,tuple(args)).fetchall()
        page=rows[:limit]
        nxt=None
        if len(rows)>limit and page:
            nxt=canonical({"created_at":page[-1]["created_at"],"run_id":page[-1]["run_id"]}).decode("utf-8")
        return [self._dag_from_row(r) for r in page],nxt

    def dag_tasks(self,run_id):
        with self._db() as db:
            return [self._dag_task_from_row(r) for r in db.execute(
                "SELECT * FROM dag_tasks WHERE run_id=? ORDER BY position,task_id",(run_id,)).fetchall()]

    def dag_attempts(self,run_id,*,task_id=None,attempt=None):
        sql="SELECT * FROM task_attempts WHERE run_id=?" + \
            (" AND task_id=?" if task_id is not None else "") + \
            (" AND attempt=?" if attempt is not None else "") + " ORDER BY rowid"
        args=[run_id]+([task_id] if task_id is not None else [])+([attempt] if attempt is not None else [])
        with self._db() as db:
            return [dict(r) for r in db.execute(sql,tuple(args)).fetchall()]

    def dag_handoffs(self,run_id,*,task_id=None):
        sql="SELECT * FROM external_handoffs WHERE run_id=?" + (" AND task_id=?" if task_id is not None else "") + \
            " ORDER BY rowid"
        args=(run_id,task_id) if task_id is not None else (run_id,)
        with self._db() as db:
            return [self._dag_handoff_from_row(r) for r in db.execute(sql,args).fetchall()]

    def dag_handoff(self,handoff_id):
        with self._db() as db:
            row=db.execute("SELECT * FROM external_handoffs WHERE handoff_id=?",(handoff_id,)).fetchone()
        return self._dag_handoff_from_row(row) if row is not None else None

    def dag_events(self,run_id,*,after=0,limit=100):
        require(type(after) is int and after>=0 and type(limit) is int and 1<=limit<=500,
                "invalid event cursor or limit")
        with self._db() as db:
            rows=db.execute("SELECT sequence,kind,detail_json FROM events WHERE run_id=? AND sequence>? "
                            "ORDER BY sequence LIMIT ?",(run_id,after,limit+1)).fetchall()
            mx=db.execute("SELECT MAX(sequence) FROM events WHERE run_id=?",(run_id,)).fetchone()[0]
        items=[{"sequence":r["sequence"],"kind":r["kind"],"detail":loads(r["detail_json"])} for r in rows[:limit]]
        has_more=len(rows)>limit
        nxt=items[-1]["sequence"] if items else after
        return {"items":items,"next":nxt,"has_more":has_more,"after":after,
                "last_sequence":mx or 0}

    @staticmethod
    def _task_counts_tx(db,run_id):
        out={}
        for r in db.execute("SELECT status,COUNT(*) AS n FROM dag_tasks WHERE run_id=? GROUP BY status",
                            (run_id,)).fetchall():
            out[r["status"]]=r["n"]
        out["total"]=sum(v for k,v in out.items() if k!="total")
        return out

    def _owned_dag_task_tx(self,db,run_id,owner,generation,task_id,expected_plan_id=None,
                           allow_cancel=False):
        row=self._owned(db,run_id,owner,generation)
        if expected_plan_id is not None:
            self._verify_plan_digest(db,row["plan_id"],expected_plan_id)
        if row["cancel_requested"] and not allow_cancel:
            raise StateConflict("cancel requested")
        t=self._one(db,"SELECT * FROM dag_tasks WHERE run_id=? AND task_id=?",(run_id,task_id))
        return row,t

    def note_dag_task_wait(self,run_id,owner,generation,task_id,code,reason=None,
                           *,expected_plan_id=None):
        with self._tx() as db:
            _,t=self._owned_dag_task_tx(db,run_id,owner,generation,task_id,expected_plan_id)
            if t["status"]!="PENDING" or t["wait_reason"]==code:
                return False
            db.execute("UPDATE dag_tasks SET wait_reason=?,updated_at=? WHERE run_id=? AND task_id=?",
                       (code,self.clock(),run_id,task_id))
            if code is not None:
                self._event(db,run_id,"TASK_WAITING",{"task_id":task_id,"code":code,
                                                     "reason":str(reason or "")[:300]})
            return True

    def skip_dag_task(self,run_id,owner,generation,task_id,skip_receipt,*,expected_plan_id=None):
        from ..contracts.template_graph import is_policy_skip
        require(isinstance(skip_receipt,dict) and is_policy_skip(skip_receipt),
                "explicit policy skip receipt with reason required")
        encoded=canonical(skip_receipt).decode("utf-8")
        rd=digest(skip_receipt)
        with self._tx() as db:
            _,t=self._owned_dag_task_tx(db,run_id,owner,generation,task_id,expected_plan_id)
            if t["status"]=="SKIPPED":
                if t["receipt_digest"]!=rd: raise StateConflict("conflicting skip receipt")
                return {"changed":False,"duplicate":True,"receipt_digest":rd}
            if t["status"] not in ("PENDING","READY"):
                raise StateConflict("task not skippable from state "+t["status"])
            db.execute("UPDATE dag_tasks SET status='SKIPPED',receipt_digest=?,output_json=?,"
                       "skip_reason=?,wait_reason=NULL,block_reason=NULL,updated_at=? WHERE run_id=? AND task_id=?",
                       (rd,encoded,skip_receipt["reason"],self.clock(),run_id,task_id))
            self._event(db,run_id,"TASK_SKIPPED",{
                "task_id":task_id,"status":"SKIPPED","policy_skip":True,
                "reason":skip_receipt["reason"],"receipt_digest":rd})
            return {"changed":True,"duplicate":False,"receipt_digest":rd}

    def block_dag_task(self,run_id,owner,generation,task_id,code,reason,*,expected_plan_id=None):
        body={"status":"BLOCKED","code":str(code or "BLOCKED")[:80],"reason":str(reason or "")[:300]}
        with self._tx() as db:
            _,t=self._owned_dag_task_tx(db,run_id,owner,generation,task_id,expected_plan_id)
            if t["status"]=="BLOCKED":
                prior=loads(t["output_json"]) if t["output_json"] else {}
                if prior.get("code")==body["code"]:
                    return {"changed":False}
                raise StateConflict("task already blocked with different reason")
            if t["status"] not in ("PENDING","READY"):
                raise StateConflict("task not blockable from state "+t["status"])
            db.execute("UPDATE dag_tasks SET status='BLOCKED',block_reason=?,output_json=?,updated_at=? "
                       "WHERE run_id=? AND task_id=?",
                       (body["reason"],canonical(body).decode("utf-8"),self.clock(),run_id,task_id))
            self._event(db,run_id,"TASK_BLOCKED",{"task_id":task_id,**body})
            return {"changed":True}

    def enter_dag_external_wait(self,run_id,owner,generation,task_id,*,handoff_id,cursor,
                                expected_plan_id=None):
        with self._tx() as db:
            _,t=self._owned_dag_task_tx(db,run_id,owner,generation,task_id,expected_plan_id)
            if t["status"]=="WAITING_EXTERNAL":
                return {"changed":False,"handoff_id":t["handoff_id"]}
            if t["status"] not in ("PENDING","READY"):
                raise StateConflict("task not ready for external handoff: "+t["status"])
            hrow=db.execute("SELECT handoff_id FROM external_handoffs WHERE handoff_id=?",
                            (handoff_id,)).fetchone()
            now=self.clock()
            if hrow is None:
                node_ho=cursor.get("handoff_contract") if isinstance(cursor,dict) else None
                channel=(node_ho or {}).get("channel") if isinstance(node_ho,dict) else None
                project_id=self._one(db,"SELECT project_id FROM runs r JOIN plans p ON r.plan_id=p.id "
                                       "WHERE r.id=?",(run_id,))["project_id"]
                db.execute(
                    "INSERT INTO external_handoffs(handoff_id,run_id,task_id,attempt,project_id,state,"
                    "channel,cursor_json,created_at,updated_at) VALUES(?,?,?,?,?,'PENDING',?,?,?,?)",
                    (handoff_id,run_id,task_id,int(t["attempt"])+1,project_id,channel,
                     canonical(cursor or {}).decode("utf-8"),now,now))
            db.execute("UPDATE dag_tasks SET status='WAITING_EXTERNAL',handoff_id=?,wait_reason=?,updated_at=? "
                       "WHERE run_id=? AND task_id=?",
                       (handoff_id,"EXTERNAL_WAIT",now,run_id,task_id))
            self._event(db,run_id,"TASK_WAITING_EXTERNAL",{
                "task_id":task_id,"handoff_id":handoff_id,"status":"WAITING_EXTERNAL",
                "channel":(cursor.get("handoff_contract") or {}).get("channel")
                    if isinstance(cursor.get("handoff_contract"),dict) else None,
                "release_lease":True,"seal_cursor":True,
                "cursor_digest":digest(cursor or {})})
            return {"changed":True,"handoff_id":handoff_id}

    def enter_dag_human_pause(self,run_id,owner,generation,task_id,*,cursor,reason="AWAITING_HUMAN",
                              expected_plan_id=None):
        with self._tx() as db:
            _,t=self._owned_dag_task_tx(db,run_id,owner,generation,task_id,expected_plan_id)
            if t["status"]=="PAUSED" and t["human_gate"]:
                return {"changed":False}
            if t["status"] not in ("PENDING","READY"):
                raise StateConflict("task not ready for human gate: "+t["status"])
            db.execute("UPDATE dag_tasks SET status='PAUSED',human_gate=1,wait_reason=?,updated_at=? "
                       "WHERE run_id=? AND task_id=?",
                       (reason,self.clock(),run_id,task_id))
            self._event(db,run_id,"TASK_PAUSED",{
                "task_id":task_id,"human_gate":True,"reason":reason,"status":"PAUSED",
                "release_lease":True,"seal_cursor":True,"cursor_digest":digest(cursor or {})})
            return {"changed":True}

    def begin_dag_attempt(self,run_id,owner,generation,task_id,*,job_id,lease_generation,lease_id,
                          lease_owner,input_digest,expires_at,resource_kind="cpu",expected_plan_id=None):
        require(resource_kind in ("cpu","gpu"),"invalid task resource kind")
        now=self.clock()
        with self._tx() as db:
            _,t=self._owned_dag_task_tx(db,run_id,owner,generation,task_id,expected_plan_id)
            if t["status"] not in ("PENDING","READY"):
                raise StateConflict("task not pending for new attempt: "+t["status"])
            attempt_no=int(t["attempt"])+1
            attempt_id=digest({"r6-06a-attempt-id":True,"run_id":run_id,
                               "task_id":task_id,"attempt":attempt_no})[:32]
            lres=db.execute("SELECT resume_ref FROM device_leases WHERE lease_id=?",(lease_id,)).fetchone()
            db.execute(
                "INSERT INTO task_attempts(attempt_id,run_id,task_id,attempt,status,worker_owner,"
                "worker_generation,lease_owner,lease_generation,lease_id,job_id,resource_kind,"
                "input_digest,started_at,expires_at,resume_ref) VALUES(?,?,?,?,'RUNNING',?,?,?,?,?,?,?,?,?,?,?)",
                (attempt_id,run_id,task_id,attempt_no,owner,generation,lease_owner,lease_generation,
                 lease_id,job_id,resource_kind,input_digest,now,expires_at,
                 lres["resume_ref"] if lres is not None else None))
            db.execute("UPDATE dag_tasks SET status='RUNNING',attempt=?,lease_generation=?,wait_reason=NULL,"
                       "updated_at=? WHERE run_id=? AND task_id=?",
                       (attempt_no,lease_generation,now,run_id,task_id))
            self._event(db,run_id,"TASK_ATTEMPT_STARTED",{
                "task_id":task_id,"attempt":attempt_no,"attempt_id":attempt_id,
                "lease_generation":lease_generation,"input_digest":input_digest,
                "resource_kind":resource_kind})
            return dict(self._one(db,"SELECT * FROM task_attempts WHERE attempt_id=?",(attempt_id,)))

    def _verify_task_lease_tx(self,db,att):
        """Fence a RUNNING task_attempts row on its exact 07B job/lease generation."""
        if att["resource_kind"]=="external" or att["resource_kind"]=="human":
            return
        jid=att["job_id"]
        if not jid:
            raise StateConflict("task attempt missing 07B job id")
        jrow=db.execute("SELECT state,lease_generation,owner FROM job_queue WHERE job_id=?",
                        (jid,)).fetchone()
        if jrow is None or jrow["state"]!="RUNNING" or \
                jrow["lease_generation"]!=att["lease_generation"] or \
                jrow["owner"]!=att["lease_owner"]:
            raise StateConflict("stale 07B lease generation cannot write")
        lrow=db.execute("SELECT state,generation,expires_at,lease_id FROM device_leases WHERE lease_id=?",
                        (att["lease_id"],)).fetchone()
        if lrow is None or lrow["state"]!="ACTIVE" or \
                lrow["generation"]!=att["lease_generation"] or \
                lrow["expires_at"]<=self.clock():
            raise StateConflict("07B device lease expired or inactive")

    def commit_dag_task(self,run_id,owner,generation,task_id,receipt,*,attempt_id,verify_artifact,
                        expected_plan_id=None):
        require(isinstance(receipt,dict),"task receipt dict required")
        require(callable(verify_artifact) and verify_artifact(receipt) is True,
                "artifact verification failed")
        encoded=canonical(receipt).decode("utf-8")
        rd=digest(receipt)
        with self._tx() as db:
            self._owned_dag_task_tx(db,run_id,owner,generation,task_id,expected_plan_id)
            att=self._one(db,"SELECT * FROM task_attempts WHERE attempt_id=?",(attempt_id,))
            if att["run_id"]!=run_id or att["task_id"]!=task_id or \
                    att["worker_owner"]!=owner or att["worker_generation"]!=generation:
                raise StateConflict("attempt worker identity mismatch")
            if att["status"]=="SUCCEEDED":
                if att["receipt_digest"]!=rd: raise StateConflict("conflicting stage receipt")
                return {"committed":False,"duplicate":True,"receipt_digest":rd,"attempt":att["attempt"]}
            if att["status"]!="RUNNING":
                raise StateConflict("attempt already settled: "+att["status"])
            t=self._one(db,"SELECT * FROM dag_tasks WHERE run_id=? AND task_id=?",(run_id,task_id))
            if t["status"]!="RUNNING" or t["attempt"]!=att["attempt"] or \
                    t["lease_generation"]!=att["lease_generation"]:
                raise StateConflict("task is not running this attempt")
            self._verify_task_lease_tx(db,att)
            # Append-only receipt ledger invariant: legacy stage_receipts is INSERT-only
            # (first receipt per stage kept forever, never UPDATEd). Every attempt's full
            # receipt is stored immutably in its own task_attempts.receipt_json row (set once
            # on RUNNING->SUCCEEDED CAS), and STAGE_COMMITTED is appended to events for every
            # attempt. Current task receipt is resolved via dag_tasks.receipt_digest.
            prior=db.execute("SELECT receipt_json FROM stage_receipts WHERE run_id=? AND stage_id=?",
                             (run_id,task_id)).fetchone()
            if prior is None:
                self._stage_receipt_tx(db,run_id,task_id,receipt,encoded)
            else:
                self._event(db,run_id,"STAGE_COMMITTED",{
                    "stage_id":task_id,"receipt_digest":rd,"attempt":att["attempt"],
                    "prior_receipt_digest":digest(loads(prior["receipt_json"]))})
            now=self.clock()
            changed=db.execute(
                "UPDATE task_attempts SET status='SUCCEEDED',receipt_json=?,output_digest=?,receipt_digest=?,"
                "artifact_path=?,finished_at=? WHERE attempt_id=? AND status='RUNNING'",
                (encoded,receipt.get("output_digest"),rd,(receipt.get("artifact") or {}).get("path"),
                 now,attempt_id)).rowcount
            if changed!=1: raise StateConflict("attempt changed during commit")
            out_payload={"outputs":receipt.get("outputs",{}),"receipt_digest":rd,
                         "source":receipt.get("source","cpu_handler")}
            db.execute("UPDATE dag_tasks SET status='SUCCEEDED',receipt_digest=?,output_json=?,"
                       "wait_reason=NULL,block_reason=NULL,updated_at=? WHERE run_id=? AND task_id=?",
                       (rd,canonical(out_payload).decode("utf-8"),now,run_id,task_id))
            self._event(db,run_id,"TASK_COMMITTED",{
                "task_id":task_id,"attempt":att["attempt"],"attempt_id":attempt_id,
                "receipt_digest":rd,"output_digest":receipt.get("output_digest"),
                "lease_generation":att["lease_generation"],"source":receipt.get("source","cpu_handler")})
            return {"committed":True,"duplicate":False,"receipt_digest":rd,"attempt":att["attempt"]}

    def fail_dag_task(self,run_id,owner,generation,task_id,attempt_id,error_type,error_detail,
                      *,expected_plan_id=None):
        ev={"generation":generation,"error_type":str(error_type)[:80],
            "detail":str(error_detail)[:300],"attempt_id":attempt_id}
        with self._tx() as db:
            row,t=self._owned_dag_task_tx(db,run_id,owner,generation,task_id,expected_plan_id)
            att=self._one(db,"SELECT * FROM task_attempts WHERE attempt_id=?",(attempt_id,))
            if att["run_id"]!=run_id or att["task_id"]!=task_id or \
                    att["worker_owner"]!=owner or att["worker_generation"]!=generation:
                raise StateConflict("attempt worker identity mismatch")
            if att["status"]=="FAILED":
                return {"changed":False}
            if att["status"]!="RUNNING": raise StateConflict("attempt not running")
            if t["status"]!="RUNNING" or t["attempt"]!=att["attempt"] or \
                    t["lease_generation"]!=att["lease_generation"]:
                raise StateConflict("task is not running this attempt")
            self._verify_task_lease_tx(db,att)
            now=self.clock()
            changed=db.execute("UPDATE task_attempts SET status='FAILED',error_type=?,error_detail=?,"
                               "finished_at=? WHERE attempt_id=? AND status='RUNNING'",
                               (ev["error_type"],ev["detail"],now,attempt_id)).rowcount
            if changed!=1: raise StateConflict("attempt changed during fail commit")
            body={"status":"FAILED","code":ev["error_type"],"reason":ev["detail"]}
            db.execute("UPDATE dag_tasks SET status='FAILED',block_reason=?,output_json=?,updated_at=? "
                       "WHERE run_id=? AND task_id=?",
                       (ev["detail"],canonical(body).decode("utf-8"),now,run_id,task_id))
            ev["attempt"]=att["attempt"]
            self._event(db,run_id,"STAGE_FAILED",{"stage_id":task_id,"evidence":ev,
                                                 "evidence_digest":digest(ev)})
            self._event(db,run_id,"TASK_FAILED",{"task_id":task_id,"attempt":att["attempt"],
                        "attempt_id":attempt_id,"error_type":ev["error_type"],
                        "reason":ev["detail"],"lease_generation":att["lease_generation"]})
            return {"changed":True}

    def abort_dag_attempt(self,run_id,owner,generation,attempt_id,*,attempt_status="INTERRUPTED",
                          task_status=None,detail="",require_live_lease=True):
        require(attempt_status in ("INTERRUPTED","CANCELLED","FAILED"),"invalid attempt abort status")
        require(task_status is None or task_status in ("PENDING","PAUSED","CANCELLED"),
                "invalid abort target task status")
        with self._tx() as db:
            self._owned(db,run_id,owner,generation)
            att=self._one(db,"SELECT * FROM task_attempts WHERE attempt_id=?",(attempt_id,))
            if att["run_id"]!=run_id or att["worker_owner"]!=owner or \
                    att["worker_generation"]!=generation:
                raise StateConflict("attempt worker identity mismatch")
            if att["status"]!="RUNNING":
                return {"changed":False}
            if require_live_lease:
                self._verify_task_lease_tx(db,att)
            now=self.clock()
            changed=db.execute("UPDATE task_attempts SET status=?,error_detail=?,finished_at=? "
                               "WHERE attempt_id=? AND status='RUNNING'",
                               (attempt_status,str(detail)[:300],now,attempt_id)).rowcount
            if changed!=1: raise StateConflict("attempt changed during abort")
            t=self._one(db,"SELECT status,attempt FROM dag_tasks WHERE run_id=? AND task_id=?",
                        (run_id,att["task_id"]))
            task_changed=(task_status is not None and t["status"]=="RUNNING" and
                          t["attempt"]==att["attempt"])
            if task_changed:
                db.execute("UPDATE dag_tasks SET status=?,wait_reason=?,updated_at=? "
                           "WHERE run_id=? AND task_id=?",
                           (task_status,str(detail)[:120],now,run_id,att["task_id"]))
                kind="TASK_CANCELLED" if task_status=="CANCELLED" else (
                    "TASK_PAUSED" if task_status=="PAUSED" else "TASK_INTERRUPTED")
                self._event(db,run_id,kind,{"task_id":att["task_id"],"attempt":att["attempt"],
                            "attempt_id":attempt_id,"attempt_status":attempt_status,"reason":str(detail)[:200],
                            "task_status":task_status,"task_changed":True})
            return {"changed":True,"task_changed":task_changed}

    def fail_dag_gate_error(self,run_id,owner,generation,task_id,error_type,reason,
                            *,expected_plan_id=None,code="CONDITION_EVALUATION_ERROR",origin="condition"):
        """Isolate a per-task condition/gate/handler error as task FAILED with events."""
        msg=str(reason or "condition evaluation failed")[:300]
        err_type=str(error_type or "ContractError")[:80]
        code=str(code)[:80]
        body={"status":"FAILED","code":code,"origin":str(origin)[:32],
              "condition_error":True,"policy_skip":False,"succeeded":False,
              "error_type":err_type,"reason":msg}
        with self._tx() as db:
            _,t=self._owned_dag_task_tx(db,run_id,owner,generation,task_id,expected_plan_id)
            if t["status"] not in ("PENDING","READY"):
                raise StateConflict("task not pending for gate failure: "+t["status"])
            db.execute("UPDATE dag_tasks SET status='FAILED',block_reason=?,output_json=?,wait_reason=NULL,"
                       "receipt_digest=NULL,updated_at=? WHERE run_id=? AND task_id=?",
                       (msg,canonical(body).decode("utf-8"),self.clock(),run_id,task_id))
            self._event(db,run_id,"TASK_FAILED",{
                "task_id":task_id,"attempt":t["attempt"],"code":code,
                "origin":str(origin)[:32],"condition_error":origin=="condition",
                "error_type":err_type,"reason":msg})
            return {"changed":True}

    def mark_dag_receipt_invalid(self,run_id,owner,generation,task_id,reason,
                                 *,expected_plan_id=None):
        """Fail-closed a SUCCEEDED task whose committed artifact/receipt fails verify.

        Mirrors legacy run_graph verify_completed fail-closed semantics: resume must
        NEVER skip a task with an unverifiable/missing artifact and must NEVER silently
        re-execute it to manufacture COMPLETE. Marks task FAILED with code
        RECEIPT_VERIFICATION_FAILED and emits TASK_RECEIPT_INVALID + TASK_FAILED; only
        an explicit retry_dag_run afterward can authorize a fresh verified new attempt.
        Historical task_attempts rows and legacy stage_receipts are never modified.
        """
        msg=str(reason or "committed artifact verification failed")[:300]
        with self._tx() as db:
            _,t=self._owned_dag_task_tx(db,run_id,owner,generation,task_id,expected_plan_id)
            if t["status"]!="SUCCEEDED":
                return {"changed":False}
            old_rd=t["receipt_digest"]
            body={"status":"FAILED","code":"RECEIPT_VERIFICATION_FAILED",
                  "origin":"receipt_verification","succeeded":False,"policy_skip":False,
                  "reason":msg}
            db.execute("UPDATE dag_tasks SET status='FAILED',receipt_digest=NULL,block_reason=?,"
                       "output_json=?,wait_reason=NULL,updated_at=? WHERE run_id=? AND task_id=?",
                       (msg,canonical(body).decode("utf-8"),self.clock(),run_id,task_id))
            self._event(db,run_id,"TASK_RECEIPT_INVALID",{
                "task_id":task_id,"receipt_digest":old_rd,"reason":msg,
                "previous_attempt":t["attempt"],"action":"explicit_retry_required"})
            self._event(db,run_id,"TASK_FAILED",{
                "task_id":task_id,"attempt":t["attempt"],"code":"RECEIPT_VERIFICATION_FAILED",
                "origin":"receipt_verification","error_type":"ArtifactVerificationError",
                "reason":msg,"lease_generation":t["lease_generation"]})
            return {"changed":True}

    def dag_stage_receipts(self,run_id):
        """Current authoritative committed receipts per task from append-only task_attempts."""
        out={}
        with self._db() as db:
            rows=db.execute(
                "SELECT t.task_id AS tid,t.receipt_digest AS cur_rd,a.receipt_json AS rj "
                "FROM dag_tasks t JOIN task_attempts a ON a.run_id=t.run_id AND a.task_id=t.task_id "
                "WHERE t.run_id=? AND t.status='SUCCEEDED' AND a.status='SUCCEEDED' "
                "AND a.receipt_digest=t.receipt_digest AND a.receipt_json IS NOT NULL "
                "ORDER BY t.position,t.task_id",(run_id,)).fetchall()
        for r in rows:
            rc=loads(r["rj"])
            if digest(rc)==r["cur_rd"]:
                out[r["tid"]]=rc
        return out

    def _sealed_cursor_tx(self,db,run_id,generation):
        tasks=db.execute("SELECT task_id,status,handoff_id,receipt_digest FROM dag_tasks "
                         "WHERE run_id=? ORDER BY position,task_id",(run_id,)).fetchall()
        return {
            "run_id":run_id,"generation":int(generation),"sealed_at":self.clock(),
            "task_states":{t["task_id"]:t["status"] for t in tasks},
            "committed_receipts":{t["task_id"]:t["receipt_digest"] for t in tasks
                                  if t["status"]=="SUCCEEDED" and t["receipt_digest"]},
            "external_handoffs":{t["task_id"]:t["handoff_id"] for t in tasks
                                 if t["status"]=="WAITING_EXTERNAL" and t["handoff_id"]},
        }

    def park_dag_run(self,run_id,owner,generation,target_state,detail="",*,cursor=None,
                     park_reason=None,expected_plan_id=None):
        require(target_state in ("WAITING_EXTERNAL","PAUSED"),"invalid park target state")
        now=self.clock()
        with self._tx() as db:
            row=self._owned(db,run_id,owner,generation)
            if expected_plan_id is not None:
                self._verify_plan_digest(db,row["plan_id"],expected_plan_id)
            if row["cancel_requested"]: raise StateConflict("cancel requested")
            running=db.execute("SELECT COUNT(*) FROM dag_tasks WHERE run_id=? AND status='RUNNING'",
                               (run_id,)).fetchone()[0]
            if running: raise StateConflict("cannot park run with running tasks")
            counts=self._task_counts_tx(db,run_id)
            if target_state=="WAITING_EXTERNAL" and not counts.get("WAITING_EXTERNAL"):
                raise StateConflict("no external-waiting tasks left to park")
            if target_state=="PAUSED" and not (counts.get("PAUSED") or counts.get("PENDING")):
                raise StateConflict("no paused or held tasks left to park")
            cur_body=cursor if cursor is not None else self._sealed_cursor_tx(db,run_id,generation)
            cur=canonical(cur_body).decode("utf-8")
            db.execute("UPDATE runs SET state=?,owner=NULL,expires=NULL,detail=? WHERE id=? "
                       "AND state='RUNNING' AND owner=? AND generation=?",
                       (target_state,str(detail),run_id,owner,generation))
            db.execute("UPDATE dag_runs SET cursor_json=?,park_reason=?,pause_requested=0,outcome=NULL,"
                       "updated_at=? WHERE run_id=?",
                       (cur,park_reason,now,run_id))
            self._event(db,run_id,target_state,{
                "detail":str(detail),"park_reason":park_reason,
                "cursor_digest":digest(cur_body),"counts":counts})
            return dict(self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,)))

    def _dag_terminal_matches_db(self,db,run_id,body,*,run_dir=None):
        from ..contracts.template_graph import is_policy_skip
        try:
            rrow=db.execute("SELECT plan_id FROM runs WHERE id=?",(run_id,)).fetchone()
            dr=db.execute("SELECT plan_digest,graph_digest FROM dag_runs WHERE run_id=?",(run_id,)).fetchone()
            if rrow is None or dr is None: return False
            if body.get("run_id")!=run_id or body.get("plan_id")!=rrow["plan_id"] or \
                    body.get("plan_digest")!=dr["plan_digest"] or \
                    body.get("graph_digest")!=dr["graph_digest"]:
                return False
            base_dir=Path(run_dir) if run_dir is not None else (self.path.parent/"runs"/run_id)
            tasks=db.execute("SELECT task_id,status,receipt_digest,output_json FROM dag_tasks WHERE run_id=? "
                             "ORDER BY position,task_id",(run_id,)).fetchall()
            if not tasks: return False
            stages=[];skips=[]
            for t in tasks:
                if t["status"]=="SUCCEEDED":
                    if t["receipt_digest"] is None: return False
                    ar=db.execute("SELECT receipt_json FROM task_attempts WHERE run_id=? AND task_id=? "
                                  "AND status='SUCCEEDED' AND receipt_digest=? AND receipt_json IS NOT NULL "
                                  "ORDER BY attempt DESC LIMIT 1",
                                  (run_id,t["task_id"],t["receipt_digest"])).fetchone()
                    if ar is None: return False
                    rc=loads(ar["receipt_json"])
                    srd=digest(rc)
                    if srd!=t["receipt_digest"]: return False
                    # Re-verify on-disk artifact bytes and receipt contract, not DB alone.
                    if not verify_task_receipt_artifact(base_dir,run_id,rrow["plan_id"],t["task_id"],rc):
                        return False
                    stages.append({"stage_id":t["task_id"],"task_id":t["task_id"],"receipt_digest":srd})
                elif t["status"]=="SKIPPED":
                    if t["receipt_digest"] is None: return False
                    if not (t["output_json"] and is_policy_skip(loads(t["output_json"]))):
                        return False
                    skips.append({"task_id":t["task_id"],"receipt_digest":t["receipt_digest"],
                                  "policy_skip":True})
                else:
                    return False
            return (body.get("stages")==stages and body.get("skips")==skips and
                    body.get("succeeded")==len(stages) and body.get("skipped")==len(skips))
        except Exception:
            return False

    def build_dag_native_terminal(self,run_id,generation,run_dir):
        """Read-consistent terminal receipt builder for an owned worker before finish_dag_run."""
        with self._db() as db:
            rrow=self._one(db,"SELECT plan_id FROM runs WHERE id=?",(run_id,))
            dr=self._one(db,"SELECT plan_digest,graph_digest FROM dag_runs WHERE run_id=?",(run_id,))
            tasks=db.execute("SELECT task_id,status,receipt_digest FROM dag_tasks WHERE run_id=? "
                             "ORDER BY position,task_id",(run_id,)).fetchall()
            stages=[];skips=[]
            for t in tasks:
                if t["status"]=="SUCCEEDED":
                    stages.append({"stage_id":t["task_id"],"task_id":t["task_id"],
                                   "receipt_digest":t["receipt_digest"]})
                elif t["status"]=="SKIPPED":
                    skips.append({"task_id":t["task_id"],"receipt_digest":t["receipt_digest"],
                                  "policy_skip":True})
        payload={"format":"r6-06a-dag-terminal-v1","run_id":run_id,"plan_id":rrow["plan_id"],
                 "plan_digest":dr["plan_digest"],"graph_digest":dr["graph_digest"],
                 "generation":int(generation),"status":"COMPLETE","exit_code":0,
                 "succeeded":len(stages),"skipped":len(skips),"stages":stages,"skips":skips,
                 "native_training":False,"training_authorized":False}
        raw=canonical(payload)
        sha=hashlib.sha256(raw).hexdigest()
        name="dag-terminal-%s.json"%digest(payload)[:32]
        run_dir=Path(run_dir)
        run_dir.mkdir(parents=True,exist_ok=True)
        target=run_dir/name
        if target.exists():
            if target.read_bytes()!=raw: raise StateConflict("terminal artifact collision")
        else:
            tmp=run_dir/(".staging-terminal-"+uuid.uuid4().hex+".tmp")
            with tmp.open("xb") as f:
                f.write(raw); f.flush(); os.fsync(f.fileno())
            os.rename(tmp,target)
        _fsync_dir(run_dir)
        return {**payload,"path":name,"sha256":sha,"bytes":len(raw)}

    def build_dag_native_terminal_tx(self,db,run_id,generation,run_dir):
        """Build + atomically publish immutable content-addressed terminal file inside tx."""
        rrow=self._one(db,"SELECT plan_id FROM runs WHERE id=?",(run_id,))
        dr=self._one(db,"SELECT plan_digest,graph_digest FROM dag_runs WHERE run_id=?",(run_id,))
        tasks=db.execute("SELECT task_id,status,receipt_digest FROM dag_tasks WHERE run_id=? "
                         "ORDER BY position,task_id",(run_id,)).fetchall()
        stages=[];skips=[]
        for t in tasks:
            if t["status"]=="SUCCEEDED":
                stages.append({"stage_id":t["task_id"],"task_id":t["task_id"],
                               "receipt_digest":t["receipt_digest"]})
            elif t["status"]=="SKIPPED":
                skips.append({"task_id":t["task_id"],"receipt_digest":t["receipt_digest"],
                              "policy_skip":True})
        payload={"format":"r6-06a-dag-terminal-v1","run_id":run_id,"plan_id":rrow["plan_id"],
                 "plan_digest":dr["plan_digest"],"graph_digest":dr["graph_digest"],
                 "generation":int(generation),"status":"COMPLETE","exit_code":0,
                 "succeeded":len(stages),"skipped":len(skips),"stages":stages,"skips":skips,
                 "native_training":False,"training_authorized":False}
        raw=canonical(payload)
        sha=hashlib.sha256(raw).hexdigest()
        name="dag-terminal-%s.json"%digest(payload)[:32]
        run_dir=Path(run_dir)
        run_dir.mkdir(parents=True,exist_ok=True)
        target=run_dir/name
        if target.exists():
            if target.read_bytes()!=raw: raise StateConflict("terminal artifact collision")
        else:
            tmp=run_dir/(".staging-terminal-"+uuid.uuid4().hex+".tmp")
            with tmp.open("xb") as f:
                f.write(raw); f.flush(); os.fsync(f.fileno())
            os.rename(tmp,target)
        _fsync_dir(run_dir)
        return {**payload,"path":name,"sha256":sha,"bytes":len(raw)}

    def verify_dag_native_terminal(self,run_dir,nt):
        try:
            if type(nt) is not dict: return False
            rel=nt.get("path")
            if type(rel) is not str or not rel or "/" in rel or "\\" in rel or rel in (".",".."):
                return False
            run_dir=Path(run_dir).resolve()
            p=(run_dir/rel).resolve()
            if not p.is_relative_to(run_dir) or not p.is_file() or p.is_symlink(): return False
            raw=p.read_bytes()
            if nt.get("bytes")!=len(raw) or hashlib.sha256(raw).hexdigest()!=nt.get("sha256"):
                return False
            body=loads(raw.decode("utf-8"))
            if canonical(body)!=raw or body.get("format")!="r6-06a-dag-terminal-v1": return False
            for k,v in body.items():
                if nt.get(k)!=v: return False
            with self._db() as db:
                return self._dag_terminal_matches_db(db,nt.get("run_id"),body,run_dir=run_dir)
        except Exception:
            return False

    def finish_dag_run(self,run_id,owner,generation,state,detail="",*,native_terminal=None,
                       verify_artifact=None,expected_plan_id=None,cursor=None,run_dir=None):
        require(state in {"COMPLETE","FAILED","CANCELLED","PAUSED","INTERRUPTED"},"invalid terminal state")
        require(isinstance(detail,str),"detail must be string")
        if state=="COMPLETE" and native_terminal is not None:
            require(callable(verify_artifact),"verify_artifact server callback required")
            if self._native_terminal_ok(run_id,native_terminal,verify_artifact) is not True:
                raise StateConflict("native terminal receipt verification failed")
        elif native_terminal is not None:
            raise StateConflict("native terminal receipt requires COMPLETE state")
        outcome_map={"COMPLETE":"SUCCEEDED","FAILED":"FAILED","CANCELLED":"CANCELLED"}
        with self._tx() as db:
            row=self._owned(db,run_id,owner,generation)
            now=self.clock()
            cur_body=cursor if cursor is not None else self._sealed_cursor_tx(db,run_id,generation)
            cur=canonical(cur_body).decode("utf-8")
            if row["cancel_requested"]:
                # Transaction-order arbitration: a cancel committed before this finish
                # transaction always wins -> acknowledge CANCELLED, never FAILED/COMPLETE.
                self._cancel_nonterminal_dag_tasks_tx(db,run_id,"cancel acknowledged at finish")
                db.execute("UPDATE dag_runs SET outcome='CANCELLED',cursor_json=?,pause_requested=0,"
                           "park_reason='CANCELLED',updated_at=? WHERE run_id=?",
                           (cur,now,run_id))
                self._finish_tx(db,run_id,owner,generation,"CANCELLED",
                                detail or "cancel acknowledged",
                                expected_plan_id=expected_plan_id)
                return dict(self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,)))
            if state=="COMPLETE":
                if native_terminal is None or not self._dag_terminal_matches_db(
                        db,run_id,native_terminal,run_dir=run_dir):
                    raise StateConflict("native terminal does not match committed DAG tasks or artifacts")
            db.execute("UPDATE dag_runs SET outcome=?,cursor_json=COALESCE(?,cursor_json),"
                       "pause_requested=0,park_reason=NULL,updated_at=? WHERE run_id=?",
                       (outcome_map.get(state),cur,now,run_id))
            self._finish_tx(db,run_id,owner,generation,state,detail,native_terminal=native_terminal,
                            expected_plan_id=expected_plan_id)
            return dict(self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,)))

    def _cancel_nonterminal_dag_tasks_tx(self,db,run_id,reason):
        now=self.clock()
        running_aids={(r["task_id"],r["attempt"]):r["attempt_id"] for r in db.execute(
            "SELECT attempt_id,task_id,attempt FROM task_attempts WHERE run_id=? AND status='RUNNING'",
            (run_id,)).fetchall()}
        rows=db.execute("SELECT task_id,attempt FROM dag_tasks WHERE run_id=? AND status IN "
                        "('PENDING','READY','RUNNING','PAUSED','WAITING_EXTERNAL') ORDER BY position",
                        (run_id,)).fetchall()
        for r in rows:
            db.execute("UPDATE dag_tasks SET status='CANCELLED',wait_reason='CANCELLED',updated_at=? "
                       "WHERE run_id=? AND task_id=?",(now,run_id,r["task_id"]))
            ev_detail={"task_id":r["task_id"],"attempt":r["attempt"],
                       "reason":str(reason)[:200]}
            aid=running_aids.get((r["task_id"],r["attempt"]))
            if aid is not None:
                ev_detail["attempt_id"]=aid
            self._event(db,run_id,"TASK_CANCELLED",ev_detail)
        db.execute("UPDATE task_attempts SET status='CANCELLED',finished_at=?,error_detail=? "
                   "WHERE run_id=? AND status='RUNNING'",(now,str(reason)[:200],run_id))
        db.execute("UPDATE external_handoffs SET state='CANCELLED',updated_at=? "
                   "WHERE run_id=? AND state='PENDING'",(now,run_id))
        return len(rows)

    def cancel_owned_dag_run(self,run_id,owner,generation,detail="cancel acknowledged",*,cursor=None):
        with self._tx() as db:
            self._owned(db,run_id,owner,generation)
            self._cancel_nonterminal_dag_tasks_tx(db,run_id,"run cancelled")
            cur=canonical(cursor).decode("utf-8") if cursor is not None else None
            db.execute("UPDATE dag_runs SET outcome='CANCELLED',cursor_json=COALESCE(?,cursor_json),"
                       "pause_requested=0,park_reason='CANCELLED',updated_at=? WHERE run_id=?",
                       (cur,self.clock(),run_id))
            self._finish_tx(db,run_id,owner,generation,"CANCELLED",str(detail))
            return dict(self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,)))

    def cancel_dag_run(self,run_id,*,expected_generation=None):
        """Cancel a DAG run; transaction order arbitrates against completion."""
        with self._tx() as db:
            row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if expected_generation is not None and row["generation"]!=expected_generation:
                raise StateConflict("run generation conflict")
            if row["state"] in ("COMPLETE","FAILED","CANCELLED"):
                return {"cancelled":False,"already_terminal":True,"pending_ack":False}
            now=self.clock()
            db.execute("UPDATE dag_runs SET pause_requested=0,updated_at=? WHERE run_id=?",(now,run_id))
            if row["state"]=="RUNNING":
                if not row["cancel_requested"]:
                    db.execute("UPDATE runs SET cancel_requested=1 WHERE id=?",(run_id,))
                    self._event(db,run_id,"CANCEL_REQUESTED",{})
                return {"cancelled":True,"already_terminal":False,"pending_ack":True}
            # Non-running states (QUEUED/PAUSED/WAITING_EXTERNAL/INTERRUPTED/RECOVERY_REQUIRED)
            # can never have a live task write: cancel immediately in one transaction.
            self._cancel_nonterminal_dag_tasks_tx(db,run_id,"cancelled by request")
            db.execute("UPDATE runs SET state='CANCELLED',cancel_requested=1,owner=NULL,expires=NULL,"
                       "detail='cancelled by request' WHERE id=?",(run_id,))
            db.execute("UPDATE dag_runs SET outcome='CANCELLED',updated_at=? WHERE run_id=?",
                       (now,run_id))
            self._event(db,run_id,"CANCELLED",{"detail":"cancelled by request","from_state":row["state"]})
            return {"cancelled":True,"already_terminal":False,"pending_ack":False}

    def dag_pause_requested(self,run_id):
        with self._db() as db:
            r=db.execute("SELECT pause_requested FROM dag_runs WHERE run_id=?",(run_id,)).fetchone()
            return bool(r[0]) if r is not None else False

    def request_dag_pause(self,run_id,*,expected_generation=None,cursor=None):
        with self._tx() as db:
            row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if expected_generation is not None and row["generation"]!=expected_generation:
                raise StateConflict("run generation conflict")
            now=self.clock()
            if row["state"]=="PAUSED":
                return {"state":"PAUSED","pause_requested":False,"already_paused":True}
            if row["state"]=="QUEUED":
                cur=canonical(cursor if cursor is not None else
                              self._sealed_cursor_tx(db,run_id,row["generation"])).decode("utf-8")
                db.execute("UPDATE runs SET state='PAUSED',owner=NULL,expires=NULL,detail='paused' WHERE id=?",
                           (run_id,))
                db.execute("UPDATE dag_runs SET pause_requested=0,cursor_json=?,park_reason='PAUSED',"
                           "outcome=NULL,updated_at=? WHERE run_id=?",(cur,now,run_id))
                self._event(db,run_id,"PAUSED",{"from_state":"QUEUED","reason":"pause requested on queued run"})
                return {"state":"PAUSED","pause_requested":False,"already_paused":False}
            if row["state"]=="RUNNING":
                db.execute("UPDATE dag_runs SET pause_requested=1,updated_at=? WHERE run_id=?",
                           (now,run_id))
                self._event(db,run_id,"PAUSE_REQUESTED",{})
                return {"state":"RUNNING","pause_requested":True,"already_paused":False}
            raise StateConflict("run cannot pause from state "+row["state"])

    def resume_dag_run(self,run_id,*,expected_generation=None,facts=None):
        with self._tx() as db:
            row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if expected_generation is not None and row["generation"]!=expected_generation:
                raise StateConflict("run generation conflict")
            if row["state"] not in ("PAUSED","INTERRUPTED","WAITING_EXTERNAL","FAILED"):
                raise StateConflict("run not resumable from state "+row["state"])
            self._reconcile_dag_attempts_tx(db,run_id)
            now=self.clock()
            if row["state"]=="FAILED":
                # Retryable resume from FAILED: requeue non-healthy failed/blocked/cancelled
                # tasks (healthy SUCCEEDED/SKIPPED verified on next run_dag_graph entry).
                for t in db.execute("SELECT task_id,status,attempt FROM dag_tasks WHERE run_id=? "
                                    "AND status IN ('FAILED','BLOCKED','CANCELLED') ORDER BY position",
                                    (run_id,)).fetchall():
                    db.execute("UPDATE dag_tasks SET status='PENDING',block_reason=NULL,wait_reason=NULL,"
                               "output_json=NULL,receipt_digest=NULL,skip_reason=NULL,updated_at=? "
                               "WHERE run_id=? AND task_id=?",(now,run_id,t["task_id"]))
                    self._event(db,run_id,"TASK_REQUEUED",{"task_id":t["task_id"],
                                "from_status":t["status"],"attempt":t["attempt"],
                                "reason":"resume failed run"})
            for t in db.execute("SELECT task_id,attempt FROM dag_tasks WHERE run_id=? AND "
                                "status='PAUSED' AND human_gate=0 ORDER BY position",
                                (run_id,)).fetchall():
                db.execute("UPDATE dag_tasks SET status='PENDING',wait_reason=NULL,updated_at=? "
                           "WHERE run_id=? AND task_id=?",(now,run_id,t["task_id"]))
                self._event(db,run_id,"TASK_REQUEUED",{"task_id":t["task_id"],"from_status":"PAUSED",
                            "attempt":t["attempt"],"reason":"run resume"})
            facts_raw=None
            if facts is not None:
                require(isinstance(facts,dict),"facts must be dict")
                canonical(facts)
                old=self._one(db,"SELECT facts_json FROM dag_runs WHERE run_id=?",(run_id,))
                merged=_deep_merge_mapping(loads(old["facts_json"]),facts)
                facts_raw=canonical(merged).decode("utf-8")
            db.execute("UPDATE runs SET state='QUEUED',cancel_requested=0,owner=NULL,expires=NULL,"
                       "detail='' WHERE id=?",(run_id,))
            db.execute("UPDATE dag_runs SET outcome=NULL,pause_requested=0,"
                       "facts_json=COALESCE(?,facts_json),updated_at=? WHERE run_id=?",
                       (facts_raw,now,run_id))
            self._event(db,run_id,"RESUME_QUEUED",{"from_state":row["state"]})
            return dict(self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,)))

    def retry_dag_run(self,run_id,*,task_id=None,expected_generation=None,facts=None):
        with self._tx() as db:
            row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if expected_generation is not None and row["generation"]!=expected_generation:
                raise StateConflict("run generation conflict")
            if facts is not None:
                require(isinstance(facts,dict),"facts must be dict")
                canonical(facts)
            graph=loads(self._one(db,"SELECT graph_json FROM dag_runs WHERE run_id=?",
                                  (run_id,))["graph_json"])
            all_tasks=db.execute("SELECT task_id,status FROM dag_tasks WHERE run_id=? "
                                 "ORDER BY position,task_id",(run_id,)).fetchall()
            by_id={t["task_id"]:t for t in all_tasks}
            reset_from={}
            if task_id is None:
                if row["state"] not in ("FAILED","CANCELLED"):
                    raise StateConflict("run not retryable from state "+row["state"])
                for t in all_tasks:
                    if t["status"] in ("FAILED","CANCELLED","BLOCKED"):
                        reset_from[t["task_id"]]=t["status"]
            else:
                if row["state"] not in ("FAILED","CANCELLED","PAUSED","INTERRUPTED"):
                    raise StateConflict("task retry not allowed from run state "+row["state"])
                target=by_id.get(task_id)
                if target is None:
                    raise KeyError("task not found in run")
                if target["status"] not in ("FAILED","CANCELLED","BLOCKED"):
                    raise StateConflict("task not retryable from state "+target["status"])
                deps=graph.get("dependencies") or {}
                down={}
                for k,ps in deps.items():
                    for p in ps:
                        down.setdefault(p,set()).add(k)
                # Required DAG scope: target + non-healthy transitive downstream +
                # derived BLOCKED tasks anywhere in run + (on CANCELLED runs) cancel-marked
                # collateral tasks. Healthy SUCCEEDED/SKIPPED branches are NEVER reset.
                reset_set={task_id}
                stack=[task_id]
                while stack:
                    cur=stack.pop()
                    for nxt in sorted(down.get(cur,())):
                        if nxt not in reset_set:
                            reset_set.add(nxt); stack.append(nxt)
                for tid in reset_set:
                    st=by_id[tid]["status"] if tid in by_id else None
                    if st not in ("SUCCEEDED","SKIPPED",None):
                        reset_from[tid]=st
                for t in all_tasks:
                    if t["status"]=="BLOCKED":
                        reset_from[t["task_id"]]="BLOCKED"
                    elif row["state"]=="CANCELLED" and t["status"]=="CANCELLED":
                        reset_from[t["task_id"]]="CANCELLED"
            now=self.clock()
            reset=sorted(reset_from)
            for tid in reset:
                db.execute("UPDATE dag_tasks SET status='PENDING',block_reason=NULL,wait_reason=NULL,"
                           "output_json=NULL,receipt_digest=NULL,skip_reason=NULL,updated_at=? "
                           "WHERE run_id=? AND task_id=?",
                           (now,run_id,tid))
                self._event(db,run_id,"TASK_REQUEUED",{"task_id":tid,
                            "from_status":reset_from[tid],"retry_of":task_id,
                            "reason":"explicit retry"})
            facts_raw=None
            if facts is not None:
                old=self._one(db,"SELECT facts_json FROM dag_runs WHERE run_id=?",(run_id,))
                merged=_deep_merge_mapping(loads(old["facts_json"]),facts)
                facts_raw=canonical(merged).decode("utf-8")
            db.execute("UPDATE runs SET state='QUEUED',cancel_requested=0,owner=NULL,expires=NULL,"
                       "detail='' WHERE id=?",(run_id,))
            db.execute("UPDATE dag_runs SET outcome=NULL,pause_requested=0,park_reason=NULL,"
                       "facts_json=COALESCE(?,facts_json),updated_at=? WHERE run_id=?",
                       (facts_raw,now,run_id))
            self._event(db,run_id,"RETRY_QUEUED",{"previous_state":row["state"],
                                                 "task_id":task_id,"reset_tasks":reset,
                                                 "facts_updated":facts is not None})
            return dict(self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,)))

    def _reconcile_dag_attempts_tx(self,db,run_id,*,include_live=False):
        dr=db.execute("SELECT run_id FROM dag_runs WHERE run_id=?",(run_id,)).fetchone()
        if dr is None: return []
        row=self._one(db,"SELECT state,owner,generation,expires FROM runs WHERE id=?",(run_id,))
        now=self.clock()
        stale=[]
        for att in db.execute("SELECT * FROM task_attempts WHERE run_id=? AND status='RUNNING'",
                              (run_id,)).fetchall():
            live=(not include_live and row["state"]=="RUNNING" and
                  att["worker_generation"]==row["generation"] and
                  att["worker_owner"]==row["owner"] and
                  (row["expires"] is not None and row["expires"]>now))
            if live and att["resource_kind"]=="cpu":
                lrow=db.execute("SELECT state,expires_at FROM device_leases WHERE lease_id=?",
                                (att["lease_id"],)).fetchone()
                jrow=db.execute("SELECT state,lease_generation FROM job_queue WHERE job_id=?",
                                (att["job_id"],)).fetchone()
                if (lrow is None or lrow["state"]!="ACTIVE" or lrow["expires_at"]<=now or
                        jrow is None or jrow["state"]!="RUNNING" or
                        jrow["lease_generation"]!=att["lease_generation"]):
                    live=False
            if not live:
                stale.append(att)
        for att in stale:
            db.execute("UPDATE task_attempts SET status='INTERRUPTED',error_type='STALE_LEASE_OR_WORKER',"
                       "error_detail='attempt lease or worker generation superseded',finished_at=? "
                       "WHERE attempt_id=? AND status='RUNNING'",(now,att["attempt_id"]))
            t=db.execute("SELECT status,attempt FROM dag_tasks WHERE run_id=? AND task_id=?",
                         (run_id,att["task_id"])).fetchone()
            if t is not None and t["status"]=="RUNNING" and t["attempt"]==att["attempt"]:
                new_st="CANCELLED" if row["state"]=="CANCELLED" else "PENDING"
                db.execute("UPDATE dag_tasks SET status=?,wait_reason=?,updated_at=? "
                           "WHERE run_id=? AND task_id=?",
                           (new_st,"attempt_interrupted" if new_st=="PENDING" else "CANCELLED",
                            now,run_id,att["task_id"]))
                self._event(db,run_id,"TASK_INTERRUPTED" if new_st=="PENDING" else "TASK_CANCELLED",
                            {"task_id":att["task_id"],"attempt":att["attempt"],
                             "attempt_id":att["attempt_id"],"attempt_status":"INTERRUPTED",
                             "reason":"stale attempt lease or worker reconciled"})
        # Heal any dag_tasks row still marked RUNNING when its attempt no longer has a
        # live RUNNING task_attempts row (e.g. attempt already aborted with task untouched).
        live_task_ids=set()
        for att in db.execute("SELECT task_id FROM task_attempts WHERE run_id=? AND status='RUNNING'",
                              (run_id,)).fetchall():
            live_task_ids.add(att["task_id"])
        for t in db.execute("SELECT task_id,attempt FROM dag_tasks WHERE run_id=? AND status='RUNNING'",
                            (run_id,)).fetchall():
            if t["task_id"] not in live_task_ids:
                new_st="CANCELLED" if row["state"]=="CANCELLED" else "PENDING"
                att_row=db.execute("SELECT attempt_id,status FROM task_attempts WHERE run_id=? AND task_id=? "
                                   "AND attempt=? ORDER BY attempt DESC LIMIT 1",
                                   (run_id,t["task_id"],t["attempt"])).fetchone()
                db.execute("UPDATE dag_tasks SET status=?,wait_reason=?,updated_at=? "
                           "WHERE run_id=? AND task_id=? AND status='RUNNING'",
                           (new_st,"attempt_settled_reconciled" if new_st=="PENDING" else "CANCELLED",
                            now,run_id,t["task_id"]))
                ev_d={"task_id":t["task_id"],"attempt":t["attempt"],
                      "reason":"running task reconciled to settled attempt state"}
                if att_row is not None:
                    ev_d["attempt_id"]=att_row["attempt_id"]
                    ev_d["attempt_status"]=att_row["status"]
                self._event(db,run_id,"TASK_INTERRUPTED" if new_st=="PENDING" else "TASK_CANCELLED",ev_d)
        return stale

    def reconcile_dag_attempts(self,run_id,*,include_live=False):
        with self._tx() as db:
            stale=self._reconcile_dag_attempts_tx(db,run_id,include_live=include_live)
        for att in stale:
            if att["job_id"] and att["lease_owner"]:
                try:
                    self.leases.release(att["job_id"],att["lease_owner"],att["lease_generation"],
                                        state="INTERRUPTED",reason="stale_attempt_reconciled")
                except Exception:
                    pass
        return stale

    def prepare_dag_worker_exit(self,run_id,owner,generation,*,cancelled=False):
        """Supervisor pre-exit ledger cleanup BEFORE run terminal event is emitted.

        Cancels non-settled tasks/attempts and appends TASK_CANCELLED (or stale
        TASK_INTERRUPTED) events BEFORE record_worker_exit emits run CANCELLED, so
        run terminal events are always last in the run's append-only event ledger.
        """
        with self._tx() as db:
            row=db.execute("SELECT state,owner,generation FROM runs WHERE id=?",(run_id,)).fetchone()
            if row is None or row["state"] not in ("RUNNING","RECOVERY_REQUIRED") or \
                    row["owner"]!=owner or row["generation"]!=generation:
                return False
            if db.execute("SELECT 1 FROM dag_runs WHERE run_id=?",(run_id,)).fetchone() is None:
                return False
            if cancelled:
                self._cancel_nonterminal_dag_tasks_tx(db,run_id,"run cancelled")
                db.execute("UPDATE dag_runs SET outcome='CANCELLED',pause_requested=0,updated_at=? "
                           "WHERE run_id=?",(self.clock(),run_id))
            else:
                self._reconcile_dag_attempts_tx(db,run_id)
            return True

    def cancel_remaining_dag_tasks_for_exit(self,run_id):
        with self._tx() as db:
            self._cancel_nonterminal_dag_tasks_tx(db,run_id,"run cancelled")

    def mark_remaining_tasks_blocked_for_failed_exit(self,run_id):
        """Pre-FAILED-transition task settlement (appends TASK_BLOCKED BEFORE run FAILED)."""
        with self._tx() as db:
            now=self.clock()
            for t in db.execute("SELECT task_id FROM dag_tasks WHERE run_id=? AND status='PENDING'",
                                (run_id,)).fetchall():
                reason="run terminated failed before task dispatch"
                db.execute("UPDATE dag_tasks SET status='BLOCKED',block_reason=?,output_json=?,"
                           "updated_at=? WHERE run_id=? AND task_id=?",
                           (reason,
                            canonical({"status":"BLOCKED","code":"RUN_TERMINATED_FAILED",
                                       "reason":reason}).decode("utf-8"),
                            now,run_id,t["task_id"]))
                self._event(db,run_id,"TASK_BLOCKED",{"task_id":t["task_id"],
                            "status":"BLOCKED","code":"RUN_TERMINATED_FAILED","reason":reason})

    def reconcile_dag_after_exit(self,run_id,*,generation=None):
        """Supervisor post-exit reconciliation for plan_dag runs (idempotent).

        Already-terminal runs (COMPLETE/FAILED/CANCELLED): only align dag_runs.outcome
        inside one transaction — never touch dag_tasks (never write INTERRUPTED task
        status) and never append events after the run terminal event. Non-terminal runs
        reconcile stale attempts via the lease-verifying reconciler and keep
        dag_runs.outcome NULL until terminal.
        """
        with self._db() as db:
            r0=db.execute("SELECT state FROM runs WHERE id=?",(run_id,)).fetchone()
            dr0=db.execute("SELECT run_id FROM dag_runs WHERE run_id=?",(run_id,)).fetchone()
        if dr0 is None or r0 is None:
            return
        if r0["state"] in ("COMPLETE","FAILED","CANCELLED"):
            term_outcome={"COMPLETE":"SUCCEEDED","FAILED":"FAILED","CANCELLED":"CANCELLED"}[r0["state"]]
            with self._tx() as db:
                cur=self._one(db,"SELECT r.state AS rstate,d.outcome AS doutcome FROM runs r "
                                 "JOIN dag_runs d ON r.id=d.run_id WHERE r.id=?",(run_id,))
                if cur["rstate"] in ("COMPLETE","FAILED","CANCELLED") and cur["doutcome"]!=term_outcome:
                    db.execute("UPDATE dag_runs SET outcome=?,updated_at=? WHERE run_id=?",
                               (term_outcome,self.clock(),run_id))
            return
        if r0["state"]=="RUNNING":
            return
        # Non-terminal run (e.g. INTERRUPTED after worker exit): reconcile stale attempts
        # (TASK_INTERRUPTED events before any PAUSED transition), keep outcome NULL.
        self.reconcile_dag_attempts(run_id)
        with self._tx() as db:
            dr=db.execute("SELECT outcome,pause_requested FROM dag_runs WHERE run_id=?",
                          (run_id,)).fetchone()
            if dr is None: return
            row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            if row["state"]=="RUNNING":
                return
            if row["state"]=="INTERRUPTED" and dr["pause_requested"]:
                now=self.clock()
                cur=self._sealed_cursor_tx(db,run_id,row["generation"])
                db.execute("UPDATE runs SET state='PAUSED',owner=NULL,expires=NULL,"
                           "detail='pause acknowledged after worker exit' WHERE id=?",(run_id,))
                db.execute("UPDATE dag_runs SET pause_requested=0,park_reason='PAUSED',"
                           "cursor_json=?,outcome=NULL,updated_at=? WHERE run_id=?",
                           (canonical(cur).decode("utf-8"),now,row["id"]))
                self._event(db,run_id,"PAUSED",{"from_state":"INTERRUPTED",
                            "reason":"pause requested before worker exit",
                            "cursor_digest":digest(cur)})
            else:
                db.execute("UPDATE dag_runs SET outcome=NULL,updated_at=? WHERE run_id=?",
                           (self.clock(),row["id"]))

    def preview_dag_handoff(self,handoff_id,*,manifest_digest,mapping_revision,preview_digest,
                            preview_payload):
        from ..contracts.identity import sha256 as _sha
        _sha(manifest_digest); _sha(preview_digest)
        with self._tx() as db:
            h=self._one(db,"SELECT * FROM external_handoffs WHERE handoff_id=?",(handoff_id,))
            if h["state"]!="PENDING":
                if h["state"]=="ACCEPTED":
                    raise StateConflict("handoff return already accepted")
                raise StateConflict("handoff is not pending")
            now=self.clock()
            db.execute("UPDATE external_handoffs SET manifest_digest=?,mapping_revision=?,preview_digest=?,"
                       "preview_json=?,updated_at=? WHERE handoff_id=? AND state='PENDING'",
                       (manifest_digest,None if mapping_revision is None else str(mapping_revision),
                        preview_digest,canonical(preview_payload).decode("utf-8"),now,handoff_id))
            return self._dag_handoff_from_row(self._one(db,"SELECT * FROM external_handoffs WHERE handoff_id=?",
                                                       (handoff_id,)))

    def commit_external_task_result(self,run_id,task_id,receipt,*,source,verify_artifact,
                                    handoff_id=None,preview_digest=None,manifest_digest=None,
                                    mapping_revision=None,run_dir=None,actor=None):
        """Commit an external handoff return or human decision without worker ownership.

        Idempotent identical repeat returns duplicate=True (even after run COMPLETE).
        Conflicting content or cancelled/terminal run rejects without any write.
        """
        require(source in ("external_return","human_decision"),"invalid external commit source")
        require(callable(verify_artifact) and verify_artifact(receipt) is True,
                "external artifact verification failed")
        encoded=canonical(receipt).decode("utf-8")
        rd=digest(receipt)
        with self._tx() as db:
            row=self._one(db,"SELECT * FROM runs WHERE id=?",(run_id,))
            dr=self._one(db,"SELECT * FROM dag_runs WHERE run_id=?",(run_id,))
            t=self._one(db,"SELECT * FROM dag_tasks WHERE run_id=? AND task_id=?",(run_id,task_id))
            if t["status"]=="SUCCEEDED":
                if t["receipt_digest"]==rd:
                    if source=="external_return":
                        if t["handoff_id"]!=handoff_id:
                            raise StateConflict("conflicting duplicate handoff return")
                        hh=self._one(db,"SELECT preview_digest,mapping_revision FROM external_handoffs "
                                       "WHERE handoff_id=?",(handoff_id,))
                        if (preview_digest is not None and preview_digest!=hh["preview_digest"]):
                            raise StateConflict("conflicting duplicate handoff preview_digest")
                    return {"committed":False,"duplicate":True,"receipt_digest":rd,
                            "run_state":row["state"],"requeued":False}
                raise StateConflict("task already succeeded with a different receipt")
            if row["cancel_requested"] or row["state"] in ("CANCELLED","COMPLETE","FAILED"):
                raise StateConflict("run already cancelled or terminal")
            now=self.clock()
            if source=="external_return":
                if t["status"]!="WAITING_EXTERNAL" or t["handoff_id"]!=handoff_id:
                    raise StateConflict("task is not waiting on this handoff")
                h=self._one(db,"SELECT * FROM external_handoffs WHERE handoff_id=?",(handoff_id,))
                if h["run_id"]!=run_id or h["task_id"]!=task_id or h["state"]!="PENDING":
                    raise StateConflict("handoff is not pending")
                # Same-transaction preview binding: committed outputs digest MUST equal the
                # previewed payload_digest, manifest_digest MUST equal previewed manifest,
                # mapping_revision MUST match the previewed revision column, and caller's
                # preview_digest MUST equal the stored preview_digest. Never trust a bare
                # preview_digest header while committing unpreviewed payload/revision.
                pv=loads(h["preview_json"]) if h["preview_json"] else None
                mr_norm=None if mapping_revision is None else str(mapping_revision)
                if (h["preview_digest"] is None or h["preview_digest"]!=preview_digest or
                        h["manifest_digest"]!=manifest_digest or
                        h["mapping_revision"]!=mr_norm or
                        not isinstance(pv,dict) or
                        pv.get("payload_digest")!=receipt.get("output_digest") or
                        pv.get("manifest_digest")!=manifest_digest or
                        digest(receipt.get("outputs") or {})!=pv.get("payload_digest")):
                    raise StateConflict("return does not match verified handoff preview payload/revision/manifest")
                db.execute("UPDATE external_handoffs SET state='ACCEPTED',return_digest=?,return_json=?,"
                           "mapping_revision=?,updated_at=? WHERE handoff_id=? AND state='PENDING'",
                           (receipt.get("output_digest"),
                            canonical(receipt.get("outputs") or {}).decode("utf-8"),
                            h["mapping_revision"],now,handoff_id))
            else:
                if t["status"]!="PAUSED" or not t["human_gate"]:
                    raise StateConflict("task is not awaiting human decision")
            attempt_no=int(t["attempt"])+1
            attempt_id=digest({"r6-06a-attempt-id":True,"run_id":run_id,
                               "task_id":task_id,"attempt":attempt_no})[:32]
            db.execute(
                "INSERT INTO task_attempts(attempt_id,run_id,task_id,attempt,status,worker_owner,"
                "worker_generation,lease_generation,resource_kind,input_digest,output_digest,"
                "receipt_digest,receipt_json,started_at,finished_at) "
                "VALUES(:aid,:rid,:tid,:ano,'SUCCEEDED',:wowner,:wgen,0,:rkind,:idig,:odig,:rdig,:rj,:now,:now)",
                {"aid":attempt_id,"rid":run_id,"tid":task_id,"ano":attempt_no,
                 "wowner":"external-callback" if source=="external_return" else "human-decision",
                 "wgen":row["generation"],
                 "rkind":"external" if source=="external_return" else "human",
                 "idig":receipt.get("input_digest"),"odig":receipt.get("output_digest"),
                 "rdig":rd,"rj":encoded,"now":now})
            prior=db.execute("SELECT receipt_json FROM stage_receipts WHERE run_id=? AND stage_id=?",
                             (run_id,task_id)).fetchone()
            if prior is None:
                self._stage_receipt_tx(db,run_id,task_id,receipt,encoded)
            else:
                # Append-only: never overwrite legacy stage_receipts; record this attempt's
                # receipt commit in events and its immutable task_attempts row above.
                self._event(db,run_id,"STAGE_COMMITTED",{
                    "stage_id":task_id,"receipt_digest":rd,"attempt":attempt_no,
                    "prior_receipt_digest":digest(loads(prior["receipt_json"]))})
            db.execute("UPDATE dag_tasks SET status='SUCCEEDED',attempt=?,receipt_digest=?,output_json=?,"
                       "wait_reason=NULL,block_reason=NULL,updated_at=? WHERE run_id=? AND task_id=?",
                       (attempt_no,rd,canonical({"outputs":receipt.get("outputs") or {},
                                                "receipt_digest":rd,"source":source}).decode("utf-8"),
                        now,run_id,task_id))
            self._event(db,run_id,"TASK_COMMITTED",{
                "task_id":task_id,"attempt":attempt_no,"attempt_id":attempt_id,"receipt_digest":rd,
                "output_digest":receipt.get("output_digest"),"source":source,
                "handoff_id":handoff_id,"actor":actor})
            remaining=db.execute(
                "SELECT COUNT(*) FROM dag_tasks WHERE run_id=? AND status NOT IN "
                "('SUCCEEDED','SKIPPED','FAILED','CANCELLED','BLOCKED')",(run_id,)).fetchone()[0]
            failed=db.execute("SELECT COUNT(*) FROM dag_tasks WHERE run_id=? AND status IN ('FAILED','BLOCKED')",
                              (run_id,)).fetchone()[0]
            requeued=False
            if remaining==0:
                if failed==0:
                    require(run_dir is not None,"run_dir required for terminal commit")
                    nt=self.build_dag_native_terminal_tx(db,run_id,row["generation"],run_dir)
                    p=(Path(run_dir).resolve()/nt["path"]).resolve()
                    ok=(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==nt["sha256"]
                        and canonical(nt) is not None and
                        self._dag_terminal_matches_db(db,run_id,nt,run_dir=run_dir))
                    if not ok: raise StateConflict("terminal receipt verification failed")
                    db.execute("UPDATE dag_runs SET outcome='SUCCEEDED',park_reason=NULL,updated_at=? "
                               "WHERE run_id=?",(now,run_id))
                    db.execute("UPDATE runs SET state='COMPLETE',owner=NULL,expires=NULL,detail=? WHERE id=?",
                               ("all DAG tasks settled",run_id))
                    self._event(db,run_id,"COMPLETE",
                                {"detail":"all DAG tasks settled","native_terminal_digest":digest(nt)})
                else:
                    db.execute("UPDATE runs SET state='FAILED',owner=NULL,expires=NULL,detail=? WHERE id=?",
                               ("upstream branch failed",run_id))
                    db.execute("UPDATE dag_runs SET outcome='FAILED',park_reason=NULL,updated_at=? "
                               "WHERE run_id=?",(now,run_id))
                    self._event(db,run_id,"FAILED",{"detail":"upstream branch failed"})
            elif row["state"] in ("WAITING_EXTERNAL","PAUSED") and not row["cancel_requested"]:
                db.execute("UPDATE runs SET state='QUEUED',owner=NULL,expires=NULL,detail=? WHERE id=?",
                           ("resumed after external task result",run_id))
                db.execute("UPDATE dag_runs SET outcome=NULL,park_reason=NULL,updated_at=? WHERE run_id=?",
                           (now,run_id))
                self._event(db,run_id,"RESUME_QUEUED",{"reason":source,"task_id":task_id})
                requeued=True
            final_state=self._one(db,"SELECT state FROM runs WHERE id=?",(run_id,))["state"]
            return {"committed":True,"duplicate":False,"receipt_digest":rd,"run_state":final_state,
                    "requeued":requeued}

    # ------------------------------------------------------------------
    # R6 09A experience ledger: transactional outbox -> append-only Fact versions
    # and immutable per-runTerminal Experience records, restart compensation,
    # optional async LLM analysis, project-isolated reads and strict item-by-item
    # reconciliation against 06A runs/events/task_attempts. One writer: StateStore.
    # ------------------------------------------------------------------

    def _experience_enqueue_tx(self, db, sequence, run_id, kind, detail, *, historical=False, project_id=None):
        """Insert one PENDING experience_outbox row in the SAME tx as the 06A event.

        subject_key is computed by the pure exp_resolve_event_subject mapping over
        committed events and task_attempts (never PENDING state or mutable dag_tasks).
        Never materializes Facts inside caller transaction.
        """
        ec = experience_contracts
        if kind in ec.ATTEMPT_FACT_EVENT_KINDS:
            if kind == "TASK_PAUSED" and not (isinstance(detail.get("attempt_id"), str) and detail["attempt_id"]):
                return False
            category = "ATTEMPT_EVENT"
        elif kind in ec.RUN_TERMINAL_EVENT_KINDS:
            category = "RUN_TERMINAL"
        else:
            return False
        dr = db.execute("SELECT run_id,project_id,plan_digest,graph_digest,cursor_json,facts_json "
                        "FROM dag_runs WHERE run_id=?", (run_id,)).fetchone()
        if dr is None:
            return False
        rrow = self._one(db, "SELECT r.id,r.plan_id,r.state,r.generation,p.project_id AS owner_project "
                             "FROM runs r JOIN plans p ON p.id=r.plan_id WHERE r.id=?", (run_id,))
        if dr["project_id"] != rrow["owner_project"]:
            raise StateConflict("dag run project differs from runs project")
        pid = dr["project_id"]
        if project_id is not None and project_id != pid:
            return False
        if category == "RUN_TERMINAL" and not historical and rrow["state"] != kind:
            return False

        run_events = [{"sequence": r["sequence"], "kind": r["kind"], "detail": loads(r["detail_json"])}
                      for r in db.execute("SELECT sequence,kind,detail_json FROM events "
                                          "WHERE run_id=? AND sequence<=? ORDER BY sequence",
                                          (run_id, sequence)).fetchall()]
        ta_list = [dict(r) for r in db.execute(
            "SELECT attempt_id,task_id,attempt,status FROM task_attempts WHERE run_id=?",
            (run_id,)).fetchall()]
        resolved = exp_resolve_event_subject(run_id, run_events, ta_list, sequence)
        if resolved is None or resolved[0] != category:
            return False
        _cat, subject_key, task_id, attempt_no, attempt_id = resolved

        now = self.clock()
        payload = {"event_sequence": sequence, "event_kind": kind, "detail": detail,
                   "recorded_at": None if historical else now, "historical": bool(historical),
                   "project_id": pid, "run_id": run_id}
        if category == "RUN_TERMINAL":
            payload["run_state"] = kind
            payload["run_generation"] = int(rrow["generation"])
            payload["outcome"] = ec.RUN_OUTCOME_MAP[kind]
            if historical:
                later_any = db.execute(
                    "SELECT 1 FROM events WHERE run_id=? AND sequence>? AND kind IN "
                    "('COMPLETE','FAILED','CANCELLED','QUEUED','RETRY_QUEUED','RESUME_QUEUED') LIMIT 1",
                    (run_id, sequence)).fetchone()
                is_latest = (later_any is None)
                payload["cursor"] = (loads(dr["cursor_json"]) if (is_latest and dr["cursor_json"]) else None)
                payload["facts"] = (loads(dr["facts_json"]) if is_latest else None)
            else:
                payload["cursor"] = loads(dr["cursor_json"]) if dr["cursor_json"] else None
                payload["facts"] = loads(dr["facts_json"])
            payload["task_snapshot"] = self._replay_dag_tasks_at_tx(db, run_id, sequence)

        cur = db.execute(
            "INSERT INTO experience_outbox(event_sequence,project_id,run_id,category,subject_key,"
            "event_kind,task_id,attempt,attempt_id,state,payload_json,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,'PENDING',?,?) ON CONFLICT(event_sequence) DO NOTHING",
            (sequence, pid, run_id, category, subject_key, kind, task_id, attempt_no, attempt_id,
             canonical(payload).decode("utf-8"), now))
        return cur.rowcount == 1

    @staticmethod
    def _replay_dag_tasks_at_tx(db,run_id,term_seq):
        """Reconstruct dag_tasks projection at terminal event sequence from append-only events.

        Only immutable dag_tasks identity columns (task_id, position, kind) and append-only
        events are read — never current mutable status/receipt/skip/block columns. Pure
        function of immutable rows, so live and historical backfill produce identical
        task_snapshot for the same terminal sequence across arbitrary later retries.
        """
        base=[{"task_id":r["task_id"],"position":r["position"],"kind":r["kind"],"status":"PENDING",
               "attempt":0,"receipt_digest":None,"skip_reason":None,"block_reason":None}
              for r in db.execute("SELECT task_id,position,kind FROM dag_tasks WHERE run_id=? "
                                  "ORDER BY position,task_id",(run_id,)).fetchall()]
        by_id={t["task_id"]:t for t in base}
        for ev in db.execute("SELECT kind,detail_json FROM events WHERE run_id=? AND sequence<=? "
                             "ORDER BY sequence",(run_id,term_seq)).fetchall():
            k=ev["kind"]
            if not k.startswith("TASK_"):
                continue
            d=loads(ev["detail_json"])
            if not isinstance(d,dict): continue
            tid=d.get("task_id") or d.get("stage_id")
            t=by_id.get(tid)
            if t is None: continue
            if k=="TASK_ATTEMPT_STARTED":
                t["status"]="RUNNING"
                if type(d.get("attempt")) is int: t["attempt"]=d["attempt"]
            elif k=="TASK_COMMITTED":
                t["status"]="SUCCEEDED"
                if type(d.get("attempt")) is int: t["attempt"]=d["attempt"]
                t["receipt_digest"]=d.get("receipt_digest")
                t["block_reason"]=None; t["skip_reason"]=None
            elif k=="TASK_FAILED":
                t["status"]="FAILED"
                t["block_reason"]=d.get("reason")
                if d.get("origin")=="receipt_verification": t["receipt_digest"]=None
            elif k=="TASK_SKIPPED":
                t["status"]="SKIPPED"; t["receipt_digest"]=d.get("receipt_digest")
                t["skip_reason"]=d.get("reason"); t["block_reason"]=None
            elif k=="TASK_BLOCKED":
                t["status"]="BLOCKED"; t["block_reason"]=d.get("reason")
            elif k=="TASK_CANCELLED":
                ts=d.get("task_status") if d.get("task_changed") else None
                t["status"]=ts if isinstance(ts,str) else "CANCELLED"
            elif k=="TASK_PAUSED":
                t["status"]="PAUSED"
            elif k=="TASK_WAITING_EXTERNAL":
                t["status"]="WAITING_EXTERNAL"
            elif k=="TASK_INTERRUPTED":
                ts=d.get("task_status") if d.get("task_changed") else None
                t["status"]=ts if isinstance(ts,str) else "PENDING"
            elif k=="TASK_REQUEUED":
                t["status"]="PENDING"; t["receipt_digest"]=None
                t["skip_reason"]=None; t["block_reason"]=None
        return base

    def _experience_plan_record_tx(self,ctx):
        """Read verified 05C PlanRevision storage body (read-only separate DB file).

        Bound by exact project_id + plan_digest and verified canonical body,
        storage_digest, record_digest and project/plan_digest fields. Absent or
        unreadable store returns None (fields stay UNKNOWN, never fabricated).
        """
        if "plan_record" in ctx:
            return ctx["plan_record"]
        ctx["plan_record"]=None
        pa_path=self.path.parent/"plan-authority.sqlite3"
        if not pa_path.is_file():
            return None
        plan_digest=ctx["dr"].get("plan_digest")
        if not isinstance(plan_digest,str) or not plan_digest:
            return None
        try:
            uri=pa_path.resolve().as_uri()+"?mode=ro"
            with closing(sqlite3.connect(uri,uri=True,timeout=2)) as db:
                db.row_factory=sqlite3.Row
                row=db.execute("SELECT * FROM plan_records WHERE project_id=? AND plan_digest=?",
                               (ctx["pid"],plan_digest)).fetchone()
                if row is None:
                    return None
                body=loads(row["body_json"])
                if canonical(body).decode("utf-8")!=row["body_json"] or digest(body)!=row["storage_digest"]:
                    return None
                env={"kind":"plan_record","project_id":row["project_id"],
                     "plan_digest":row["plan_digest"],"plan_id":row["plan_id"],
                     "revision":row["revision"],"body_json":row["body_json"],
                     "storage_digest":row["storage_digest"],
                     "request_key":row["request_key"],"created_at":row["created_at"]}
                if digest(env)!=row["record_digest"]:
                    return None
                if body.get("project_id") not in (None,ctx["pid"]) or \
                        body.get("plan_digest") not in (None,plan_digest):
                    return None
                ctx["plan_record"]=body
                return body
        except Exception:
            return None

    def _experience_env_sources_tx(self,db,ctx):
        """Resolve bound environment ref (graph/options or PlanRevision bindings) and its
        revision/snapshot rows strictly inside this project.

        Production `save_snapshot` keys environment_snapshots by ref.digest; explicit
        test/import refs may carry an explicit snapshot_digest — both exact keys tried,
        never an unbound or cross-project snapshot.
        """
        if "env_sources" in ctx:
            return ctx["env_sources"]
        graph=ctx["graph"] if isinstance(ctx.get("graph"),dict) else {}
        options=ctx["dr"].get("options") if isinstance(ctx["dr"].get("options"),dict) else {}
        ref=None
        for cand in (graph.get("environment"),options.get("environment"),options.get("environment_ref")):
            if isinstance(cand,dict):
                ref=cand; break
        if ref is None:
            pr=self._experience_plan_record_tx(ctx)
            bindings=pr.get("bindings") if isinstance(pr,dict) and isinstance(pr.get("bindings"),dict) else {}
            if isinstance(bindings.get("environment"),dict):
                ref=bindings["environment"]
        if isinstance(ref,dict) and ref.get("project_id") not in (None,ctx["pid"]):
            ref=None
        if not isinstance(ref,dict):
            ctx["env_sources"]=(None,None,None)
            return ctx["env_sources"]
        pid=ctx["pid"]
        eid=ref.get("id") if isinstance(ref.get("id"),str) else (
            ref.get("environment_id") if isinstance(ref.get("environment_id"),str) else None)
        rev_row=None;snap_row=None
        if eid and type(ref.get("revision")) is int:
            r=db.execute("SELECT digest FROM environment_revisions WHERE project_id=? AND id=? AND revision=?",
                         (pid,eid,ref["revision"])).fetchone()
            if r is not None and (ref.get("digest") is None or ref.get("digest")==r["digest"]):
                rev_row={"digest":r["digest"]}
        cands=[]
        for d in (ref.get("snapshot_digest"),ref.get("digest")):
            if isinstance(d,str) and d and d not in cands:
                cands.append(d)
        if eid:
            for d in cands:
                s=db.execute("SELECT digest,snapshot_json,sampled_at FROM environment_snapshots "
                             "WHERE project_id=? AND id=? AND digest=?",(pid,eid,d)).fetchone()
                if s is not None:
                    try:
                        parsed=loads(s["snapshot_json"])
                    except Exception:
                        continue
                    if isinstance(parsed,dict):
                        snap_row={"digest":s["digest"],"snapshot_json":s["snapshot_json"],
                                  "sampled_at":s["sampled_at"]}
                        break
        ctx["env_sources"]=(ref,rev_row,snap_row)
        return ctx["env_sources"]

    def _experience_plan_context_tx(self,db,run_id):
        rrow=db.execute("SELECT * FROM runs WHERE id=?",(run_id,)).fetchone()
        if rrow is None: raise KeyError("unknown run for experience projection")
        rrow_d=dict(rrow)
        prow=self._one(db,"SELECT * FROM plans WHERE id=?",(rrow_d["plan_id"],))
        plan_spec=loads(prow["spec_json"])
        dr_row=db.execute("SELECT * FROM dag_runs WHERE run_id=?",(run_id,)).fetchone()
        if dr_row is None: raise StateConflict("experience run is not a durable DAG run")
        dr=dict(dr_row)
        dr["graph"]=loads(dr["graph_json"])
        dr["options"]=loads(dr["options_json"])
        dr["facts"]=loads(dr["facts_json"])
        dr["cursor"]=loads(dr["cursor_json"]) if dr["cursor_json"] is not None else None
        pid=dr["project_id"]
        if pid!=prow["project_id"]:
            raise StateConflict("experience run project mismatch")
        return {"run_id":run_id,"pid":pid,"rrow":rrow_d,"dr":dr,"plan_spec":plan_spec,"graph":dr["graph"]}

    def _compute_fact_for_slice_tx(self, db, ctx, subj, att, run_events, sl_def, slice_kind, env_tuple, pr):
        ec = experience_contracts
        ev_map = {e["sequence"]: e for e in run_events}
        ev_list = [ev_map[s] for s in sl_def["state_event_sequences"] if s in ev_map]
        if not ev_list:
            return None
        lease = None
        if att and att.get("lease_id"):
            lrow = db.execute("SELECT * FROM device_leases WHERE lease_id=?", (att["lease_id"],)).fetchone()
            if lrow is not None and lrow["project_id"] == ctx["pid"] and \
                    lrow["run_id"] in (None, ctx["run_id"]) and \
                    (not att.get("job_id") or lrow["job_id"] == att["job_id"]) and \
                    lrow["generation"] == att["lease_generation"]:
                lease = dict(lrow)
        env_ref, env_rev, env_snap = env_tuple
        eff_cfg = pr.get("effective_config") if isinstance(pr, dict) and isinstance(pr.get("effective_config"), dict) else None
        plan_params = pr.get("parameters") if isinstance(pr, dict) and isinstance(pr.get("parameters"), dict) else None
        return ec.fact_from_attempt_event(
            ev_list[-1], task_attempt=att, graph=ctx["graph"], dag_run=ctx["dr"],
            plan_spec=ctx["plan_spec"], project_id=ctx["pid"], run_id=ctx["run_id"],
            attempt_id=(subj["attempt_id"] if slice_kind == "ATTEMPT" else None),
            attempt=subj["attempt"], lease=lease, environment_ref=env_ref,
            environment_revision=env_rev, environment_snapshot=env_snap,
            task_row=None, events=ev_list, max_sequence=None,
            subject_key=subj["subject_key"], run=ctx["rrow"], plan_parameters=plan_params,
            plan_effective_config=eff_cfg,
            slice_event_sequences=list(sl_def["source_event_sequences"]))

    def _expected_run_facts_tx(self, db, ctx):
        """Pure expected Fact slices computed ONLY from events + task_attempts + immutable
        verified receipts/plan/env sources. Independent of outbox PENDING state and links.
        """
        ec = experience_contracts
        run_id = ctx["run_id"]
        run_events = [{"sequence": r["sequence"], "kind": r["kind"], "detail": loads(r["detail_json"])}
                      for r in db.execute("SELECT sequence,kind,detail_json FROM events WHERE run_id=? "
                                          "ORDER BY sequence", (run_id,)).fetchall()]
        ta_rows = [dict(r) for r in db.execute("SELECT * FROM task_attempts WHERE run_id=?", (run_id,)).fetchall()]
        att_by_aid = {t["attempt_id"]: t for t in ta_rows if t.get("attempt_id") is not None}

        subjects = {}
        pure_meta = {}
        for ev in run_events:
            res = exp_resolve_event_subject(run_id, run_events, ta_rows, ev["sequence"])
            pure_meta[ev["sequence"]] = res
            if res is None or res[0] != "ATTEMPT_EVENT":
                continue
            _cat, skey, tid, ano, aid = res
            ent = subjects.setdefault(skey, {"subject_key": skey, "subject_kind": "ATTEMPT" if aid else "TASK",
                                             "task_id": tid, "attempt": ano, "attempt_id": aid, "events": []})
            ent["events"].append(ev)

        env_tuple = self._experience_env_sources_tx(db, ctx)
        pr = self._experience_plan_record_tx(ctx)
        slices = []
        by_subject = {}
        for skey in sorted(subjects):
            subj = subjects[skey]
            is_att = subj["subject_kind"] == "ATTEMPT"
            att = att_by_aid.get(subj["attempt_id"]) if is_att else None
            if is_att:
                sl_defs = ec.compute_attempt_logical_slices(
                    att, subj["events"], subj["task_id"], subj["attempt_id"], subj["attempt"])
            else:
                sl0 = ec.compute_task_observation_logical_slice(subj["events"], subj["task_id"])
                sl_defs = [sl0] if sl0 is not None else []
            subj_slices = []
            for sl_def in sl_defs:
                fact = self._compute_fact_for_slice_tx(
                    db, ctx, subj, att, run_events, sl_def, subj["subject_kind"], env_tuple, pr)
                if fact is None or not fact.settled:
                    raise StateConflict("expected logical slice produced non-settled Fact")
                entry = {"subject_key": skey, "subject_kind": subj["subject_kind"],
                         "task_id": subj["task_id"], "boundary_seq": sl_def["boundary_seq"],
                         "source_event_sequences": list(sl_def["source_event_sequences"]),
                         "fact": fact}
                subj_slices.append(entry)
            subj_slices.sort(key=lambda x: x["boundary_seq"])
            # Verify strict increasing slice boundaries and non-overlapping source spans.
            for prev, nxt in zip(subj_slices, subj_slices[1:]):
                if prev["boundary_seq"] >= nxt["boundary_seq"] or \
                        max(prev["source_event_sequences"]) >= min(nxt["source_event_sequences"]):
                    raise StateConflict("logical slice boundaries are not strictly increasing")
            by_subject[skey] = subj_slices
            slices.extend(subj_slices)

        # Pure canonical representative sequence for duplicate delivery events per subject.
        canon_rep = {}
        for ev in run_events:
            res = pure_meta.get(ev["sequence"])
            if res is None or res[0] != "ATTEMPT_EVENT":
                continue
            skey = res[1]
            ck = (skey, canonical(ev["detail"]).decode("utf-8"))
            prev = canon_rep.get(ck)
            if prev is None or ev["sequence"] < prev:
                canon_rep[ck] = ev["sequence"]
        slice_of_canon_seq = {}
        for sl in slices:
            skey = sl["subject_key"]
            for csq in sl["source_event_sequences"]:
                slice_of_canon_seq.setdefault(skey, {})[csq] = sl["fact"].fact_id
        outbox_expected_fid = {}
        for ev in run_events:
            res = pure_meta.get(ev["sequence"])
            if res is None or res[0] != "ATTEMPT_EVENT":
                continue
            skey = res[1]
            ck = (skey, canonical(ev["detail"]).decode("utf-8"))
            rep = canon_rep.get(ck)
            outbox_expected_fid[ev["sequence"]] = slice_of_canon_seq.get(skey, {}).get(rep)
        pure_subject_of_seq = {s: r[1] for s, r in pure_meta.items() if r is not None}
        return {"slices": slices, "by_subject": by_subject, "outbox_expected_fid": outbox_expected_fid,
                "pure_subject_of_seq": pure_subject_of_seq, "run_events": run_events}

    def _stored_fact_from_row(self, db, row):
        raw = row["body_json"]
        fact = experience_contracts.validate_fact(loads(raw))
        d = fact.body
        if canonical(d).decode("utf-8") != raw or fact.fact_digest != row["fact_digest"] or \
                fact.fact_id != row["fact_id"] or d["project_id"] != row["project_id"] or \
                d["run_id"] != row["run_id"] or d["task_id"] != row["task_id"] or \
                d["attempt"] != row["attempt"] or d.get("attempt_id") != row["attempt_id"] or \
                d["subject_kind"] != row["subject_kind"] or d["subject_key"] != row["subject_key"] or \
                d["status"] != row["status"] or d["settled"] != bool(row["settled"]) or \
                d["invalidated"] != bool(row["invalidated"]) or \
                d["versions"]["plan_digest"] != row["plan_digest"] or \
                d["recovery"]["first_event_sequence"] != row["first_event_sequence"] or \
                d["recovery"]["last_event_sequence"] != row["last_event_sequence"] or \
                type(row["version_index"]) is not int or row["version_index"] < 1:
            raise StateConflict("stored experience fact integrity mismatch")
        return fact

    @staticmethod
    def _stored_run_experience_from_row(row):
        raw = row["body_json"]
        rexp = experience_contracts.validate_run_experience(loads(raw))
        if canonical(rexp.data).decode("utf-8") != raw or rexp.experience_digest != row["experience_digest"] or \
                rexp.experience_id != row["experience_id"] or rexp.project_id != row["project_id"] or \
                rexp.run_id != row["run_id"]:
            raise StateConflict("stored run experience integrity mismatch")
        out = rexp.to_dict()
        out["analysis_status"] = row["analysis_status"]
        out["analysis"] = loads(row["analysis_json"]) if row["analysis_json"] is not None else None
        out["analysis_error"] = row["analysis_error"]
        out["analysis_updated_at"] = row["analysis_updated_at"]
        return out

    def _persist_fact_version_tx(self, db, fact, now):
        """Append-only insert of a settled Fact version; never UPDATEs an existing row."""
        if not fact.settled:
            return fact, False
        existing = db.execute("SELECT * FROM experience_facts WHERE fact_id=?", (fact.fact_id,)).fetchone()
        fd = fact.body
        if existing is not None:
            stored = self._stored_fact_from_row(db, existing)
            if canonical(stored.body).decode("utf-8") != canonical(fd).decode("utf-8"):
                raise StateConflict("content-addressed fact_id collision with different body")
            return stored, False
        prev = db.execute("SELECT version_index,fact_id FROM experience_facts WHERE run_id=? AND subject_key=? "
                          "ORDER BY version_index DESC LIMIT 1", (fact.run_id, fd["subject_key"])).fetchone()
        v_idx = (int(prev["version_index"]) + 1) if prev is not None else 1
        sup = prev["fact_id"] if prev is not None else None
        db.execute(
            "INSERT INTO experience_facts(fact_id,project_id,run_id,task_id,attempt,attempt_id,"
            "subject_kind,subject_key,version_index,supersedes_fact_id,status,settled,invalidated,"
            "plan_digest,body_json,fact_digest,first_event_sequence,last_event_sequence,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,1,?,?,?,?,?,?,?)",
            (fact.fact_id, fd["project_id"], fd["run_id"], fd["task_id"], fd["attempt"], fd["attempt_id"],
             fd["subject_kind"], fd["subject_key"], v_idx, sup, fd["status"], int(fd["invalidated"]),
             fd["versions"]["plan_digest"], canonical(fd).decode("utf-8"), fact.fact_digest,
             fd["recovery"]["first_event_sequence"], fd["recovery"]["last_event_sequence"], now))
        return fact, True

    def _materialize_pure_run_tx(self, db, ctx, info, now, *, subject_filter=None):
        """Materialize expected Fact slices from pure info and link outbox rows purely.

        Every outbox row linked to fact_id F is linked ONLY because pure slice mapping
        assigned that outbox event to slice F (never because it was merely PENDING).
        """
        slices = [s for s in info["slices"]
                  if subject_filter is None or s["subject_key"] == subject_filter]
        facts_written = 0
        allowed_fids = set()
        for sl in slices:
            fid = sl["fact"].fact_id
            _, inserted = self._persist_fact_version_tx(db, sl["fact"], now)
            if inserted:
                facts_written += 1
            allowed_fids.add(fid)

        by_fid_seqs = {}
        for o in db.execute("SELECT event_sequence FROM experience_outbox WHERE run_id=? AND state='PENDING'",
                            (ctx["run_id"],)).fetchall():
            eseq = o["event_sequence"]
            fid = info["outbox_expected_fid"].get(eseq)
            if fid is None or fid not in allowed_fids:
                continue
            by_fid_seqs.setdefault(fid, []).append(eseq)
        done_count = 0
        for fid in sorted(by_fid_seqs):
            seqs = sorted(by_fid_seqs[fid])
            marks = ",".join("?" for _ in seqs)
            cur = db.execute(
                f"UPDATE experience_outbox SET state='DONE',fact_id=?,experience_id=NULL,processed_at=?,"
                f"attempts=attempts+1,last_error=NULL WHERE event_sequence IN ({marks}) AND state='PENDING'",
                tuple([fid, now] + seqs))
            done_count += cur.rowcount
        return done_count, facts_written

    def _compute_run_experience_tx(self, db, ctx, info, orow):
        ec = experience_contracts
        term_seq = orow["event_sequence"]
        ev_row = db.execute("SELECT sequence,kind,detail_json FROM events WHERE sequence=? AND run_id=?",
                            (term_seq, ctx["run_id"])).fetchone()
        if ev_row is None or ev_row["kind"] != orow["event_kind"] or \
                orow["event_kind"] not in ec.RUN_TERMINAL_EVENT_KINDS:
            raise StateConflict("run terminal outbox row not bound to matching 06A terminal event")
        epoch_start = db.execute(
            "SELECT COALESCE(MAX(sequence),0) FROM events WHERE run_id=? AND sequence<? "
            "AND kind IN ('QUEUED','RETRY_QUEUED','RESUME_QUEUED')", (ctx["run_id"], term_seq)).fetchone()[0]
        next_boundary_row = db.execute(
            "SELECT MIN(sequence) FROM events WHERE run_id=? AND sequence>? "
            "AND kind IN ('QUEUED','RETRY_QUEUED','RESUME_QUEUED')", (ctx["run_id"], term_seq)).fetchone()[0]
        epoch_end = next_boundary_row if next_boundary_row is not None else (1 << 62)
        canon_ev = db.execute(
            "SELECT sequence,kind,detail_json FROM events WHERE run_id=? AND sequence>? AND sequence<? "
            "AND kind IN ('COMPLETE','FAILED','CANCELLED') ORDER BY sequence LIMIT 1",
            (ctx["run_id"], epoch_start, epoch_end)).fetchone()
        if canon_ev is None:
            raise StateConflict("no canonical runTerminal event found in terminal epoch")
        canon_seq = canon_ev["sequence"]
        canon_ob = db.execute("SELECT payload_json FROM experience_outbox WHERE event_sequence=?",
                              (canon_seq,)).fetchone()
        payload = loads(canon_ob["payload_json"] if canon_ob is not None else orow["payload_json"])
        ev = {"sequence": canon_seq, "kind": canon_ev["kind"], "detail": loads(canon_ev["detail_json"])}

        # Ensure every pure expected slice up to canonical_seq exists in Fact table.
        now = self.clock()
        for sl in info["slices"]:
            if sl["boundary_seq"] <= canon_seq:
                self._persist_fact_version_tx(db, sl["fact"], now)

        all_rows = db.execute("SELECT * FROM experience_facts WHERE run_id=? ORDER BY subject_key,version_index",
                              (ctx["run_id"],)).fetchall()
        by_subj = {}
        for row in all_rows:
            f = self._stored_fact_from_row(db, row)
            if f.data["recovery"]["last_event_sequence"] <= canon_seq:
                by_subj.setdefault(f.data["subject_key"], []).append(f)
        chosen_facts = [versions[-1] for _skey, versions in sorted(by_subj.items())]

        task_snapshot = self._replay_dag_tasks_at_tx(db, ctx["run_id"], canon_seq)
        rec_at = payload.get("recorded_at") if not payload.get("historical") else None
        cursor = payload.get("cursor") if isinstance(payload.get("cursor"), dict) else None
        if payload.get("historical"):
            later_any = db.execute(
                "SELECT 1 FROM events WHERE run_id=? AND sequence>? AND kind IN "
                "('COMPLETE','FAILED','CANCELLED','QUEUED','RETRY_QUEUED','RESUME_QUEUED') LIMIT 1",
                (ctx["run_id"], canon_seq)).fetchone()
            if later_any is None and isinstance(ctx["dr"].get("updated_at"), (int, float)):
                rec_at = float(ctx["dr"]["updated_at"])
            else:
                cursor = None
                rec_at = None
        env_ref, env_rev, env_snap = self._experience_env_sources_tx(db, ctx)
        pr = self._experience_plan_record_tx(ctx)
        eff_cfg = pr.get("effective_config") if isinstance(pr, dict) and isinstance(pr.get("effective_config"), dict) else None
        plan_params = pr.get("parameters") if isinstance(pr, dict) and isinstance(pr.get("parameters"), dict) else None
        dr_view = dict(ctx["dr"])
        dr_view["facts"] = payload.get("facts") if isinstance(payload.get("facts"), dict) else None
        dr_view["cursor"] = cursor
        return ec.experience_from_run_terminal(
            ev, facts=chosen_facts, run=ctx["rrow"], dag_run=dr_view, plan_spec=ctx["plan_spec"],
            graph=ctx["graph"], project_id=ctx["pid"], run_id=ctx["run_id"],
            status=ev["kind"], outcome=ec.RUN_OUTCOME_MAP[ev["kind"]],
            task_snapshot=task_snapshot, cursor=cursor,
            run_facts=dr_view["facts"], recorded_at=rec_at, generation=payload.get("run_generation"),
            environment_ref=env_ref, environment_revision=env_rev, environment_snapshot=env_snap,
            effective_config=eff_cfg, plan_parameters=plan_params)

    def _persist_run_experience_tx(self, db, rexp, created_at):
        raw = canonical(rexp.data).decode("utf-8")
        ed = rexp.experience_digest
        existing = db.execute("SELECT * FROM experience_ledger WHERE experience_id=?",
                              (rexp.experience_id,)).fetchone()
        if existing is not None:
            if existing["body_json"] != raw or existing["experience_digest"] != ed:
                raise StateConflict("conflicting immutable run experience for terminal event")
            row = db.execute("SELECT * FROM experience_ledger WHERE experience_id=?",
                             (rexp.experience_id,)).fetchone()
            return self._stored_run_experience_from_row(row), False
        db.execute(
            "INSERT INTO experience_ledger(experience_id,project_id,run_id,terminal_event_sequence,"
            "plan_digest,status,outcome,body_json,experience_digest,fact_ids_json,created_at,"
            "analysis_status) VALUES(?,?,?,?,?,?,?,?,?,?,?,'PENDING')",
            (rexp.experience_id, rexp.project_id, rexp.run_id, rexp.data["terminal_event_sequence"],
             rexp.data["plan_digest"], rexp.status, rexp.outcome, raw, ed,
             canonical(list(rexp.fact_ids)).decode("utf-8"), created_at))
        row = db.execute("SELECT * FROM experience_ledger WHERE experience_id=?",
                         (rexp.experience_id,)).fetchone()
        return self._stored_run_experience_from_row(row), True

    def _project_run_pending_tx(self, db, run_id, *, project_id=None, subject_key=None, outbox_id=None):
        sql = "SELECT * FROM experience_outbox WHERE run_id=? AND state='PENDING'"
        args = [run_id]
        if project_id is not None:
            sql += " AND project_id=?"; args.append(project_id)
        if outbox_id is not None:
            sql += " AND outbox_id=?"; args.append(outbox_id)
        if subject_key is not None and outbox_id is None:
            sql += " AND subject_key=?"; args.append(subject_key)
        sql += " ORDER BY event_sequence"
        rows = [dict(r) for r in db.execute(sql, tuple(args)).fetchall()]
        if not rows:
            return {"processed_outbox": 0, "facts_written": 0, "experiences_written": 0}
        ctx = self._experience_plan_context_tx(db, run_id)
        if project_id is not None and ctx["pid"] != project_id:
            raise StateConflict("outbox project differs from run project")
        info = self._expected_run_facts_tx(db, ctx)
        now = self.clock()
        done_count, facts_written = self._materialize_pure_run_tx(
            db, ctx, info, now, subject_filter=(subject_key if subject_key is not None and outbox_id is None else None))
        experiences_written = 0

        term_sql = "SELECT * FROM experience_outbox WHERE run_id=? AND category='RUN_TERMINAL' AND state='PENDING'"
        targs = [run_id]
        if outbox_id is not None:
            term_sql += " AND outbox_id=?"; targs.append(outbox_id)
        elif subject_key is not None:
            term_sql += " AND subject_key=?"; targs.append(subject_key)
        term_sql += " ORDER BY event_sequence"
        term_rows = [dict(r) for r in db.execute(term_sql, tuple(targs)).fetchall()]
        for tr in term_rows:
            rexp = self._compute_run_experience_tx(db, ctx, info, tr)
            created = (rexp.data["recorded_at"] if rexp.data["recorded_at"] is not None
                       else float(rexp.data["terminal_event_sequence"]))
            _, inserted = self._persist_run_experience_tx(db, rexp, created)
            if inserted:
                experiences_written += 1
            cur = db.execute(
                "UPDATE experience_outbox SET state='DONE',experience_id=?,fact_id=NULL,processed_at=?,"
                "attempts=attempts+1,last_error=NULL WHERE outbox_id=? AND state='PENDING'",
                (rexp.experience_id, now, tr["outbox_id"]))
            done_count += cur.rowcount
        return {"processed_outbox": done_count, "facts_written": facts_written,
                "experiences_written": experiences_written}

    def process_experience_outbox(self,*,run_id=None,project_id=None,limit=500,strict=False):
        """Drain PENDING experience_outbox rows into append-only Fact versions and Experiences.

        Fact projection never invokes an LLM. Running attempts stay PENDING until
        settled. Non-strict mode retries subjects independently so poison items stay
        PENDING (with bounded last_error) without blocking healthy subjects; strict=True
        rolls back and raises.
        """
        require(run_id is None or (isinstance(run_id,str) and bool(run_id)),"invalid run_id")
        require(project_id is None or (isinstance(project_id,str) and bool(project_id)),"invalid project_id")
        require(type(limit) is int and 1<=limit<=10000,"invalid limit")
        require(type(strict) is bool,"strict must be boolean")
        total={"processed_outbox":0,"facts_written":0,"experiences_written":0,
               "failed_outbox":0,"errors":[]}

        def _merge(res):
            for k in ("processed_outbox","facts_written","experiences_written"):
                total[k]+=res[k]

        for _round in range(50):
            sql="SELECT run_id FROM experience_outbox WHERE state='PENDING'"
            args=[]
            if run_id is not None:
                sql+=" AND run_id=?"; args.append(run_id)
            if project_id is not None:
                sql+=" AND project_id=?"; args.append(project_id)
            sql+=" GROUP BY run_id ORDER BY MIN(attempts) ASC,MIN(event_sequence) ASC LIMIT ?"
            args.append(min(max(1,limit),500))
            with self._db() as db:
                rids=[r["run_id"] for r in db.execute(sql,tuple(args)).fetchall()]
            if not rids:
                break
            progressed=False
            for rid in rids:
                try:
                    with self._tx() as db:
                        res=self._project_run_pending_tx(db,rid,project_id=project_id)
                    _merge(res)
                    if res["processed_outbox"]>0:
                        progressed=True
                    continue
                except Exception:
                    if strict:
                        raise
                with self._db() as db:
                    pending_subjects=[r["subject_key"] for r in db.execute(
                        "SELECT subject_key,MIN(event_sequence) AS s FROM experience_outbox "
                        "WHERE run_id=? AND state='PENDING' GROUP BY subject_key ORDER BY s LIMIT ?",
                        (rid,min(limit,500))).fetchall()]
                for skey in pending_subjects:
                    try:
                        with self._tx() as db:
                            res=self._project_run_pending_tx(db,rid,project_id=project_id,subject_key=skey)
                        _merge(res)
                        if res["processed_outbox"]>0:
                            progressed=True
                    except Exception as item_exc:
                        msg=(type(item_exc).__name__+": "+str(item_exc))[:300]
                        with self._tx() as db:
                            cur=db.execute(
                                "UPDATE experience_outbox SET attempts=attempts+1,last_error=? "
                                "WHERE run_id=? AND state='PENDING' AND subject_key=?",
                                (msg,rid,skey))
                        total["failed_outbox"]+=cur.rowcount
                        total["errors"].append({"run_id":rid,"subject_key":skey,"error":msg})
            if not progressed:
                break
        sql="SELECT COUNT(*) AS n FROM experience_outbox WHERE state='PENDING'"
        args=[]
        if run_id is not None:
            sql+=" AND run_id=?"; args.append(run_id)
        if project_id is not None:
            sql+=" AND project_id=?"; args.append(project_id)
        with self._db() as db:
            total["pending"]=db.execute(sql,tuple(args)).fetchone()["n"]
        return total

    def _backfill_experience_outbox(self, *, project_id=None, limit=2000):
        """Backfill all missing outbox rows from committed 06A events (NO drain)."""
        require(project_id is None or (isinstance(project_id, str) and bool(project_id)), "invalid project_id")
        require(type(limit) is int and 1 <= limit <= 50000, "invalid limit")
        kinds = sorted(experience_contracts.ATTEMPT_FACT_EVENT_KINDS | experience_contracts.RUN_TERMINAL_EVENT_KINDS)
        placeholders = ",".join("?" for _ in kinds)
        backfilled = 0
        skipped = 0
        last_seq = 0
        while True:
            sql = (f"SELECT e.sequence,e.run_id,e.kind,e.detail_json FROM events e "
                   f"JOIN dag_runs dr ON dr.run_id=e.run_id "
                   f"LEFT JOIN experience_outbox o ON o.event_sequence=e.sequence "
                   f"WHERE o.outbox_id IS NULL AND e.sequence>? AND e.kind IN ({placeholders})")
            args = [last_seq] + kinds
            if project_id is not None:
                sql += " AND dr.project_id=?"; args.append(project_id)
            sql += " ORDER BY e.sequence LIMIT ?"
            args.append(min(limit, 5000))
            with self._db() as db:
                candidates = [dict(r) for r in db.execute(sql, tuple(args)).fetchall()]
            if not candidates:
                break
            last_seq = candidates[-1]["sequence"]
            with self._tx() as db:
                for c in candidates:
                    db.execute("SAVEPOINT exp_backfill")
                    try:
                        detail = loads(c["detail_json"])
                        if type(detail) is not dict:
                            raise ValueError("event detail must be object")
                        inserted = self._experience_enqueue_tx(
                            db, c["sequence"], c["run_id"], c["kind"], detail,
                            historical=True, project_id=project_id)
                        if inserted:
                            backfilled += 1
                        db.execute("RELEASE SAVEPOINT exp_backfill")
                    except Exception:
                        db.execute("ROLLBACK TO SAVEPOINT exp_backfill")
                        db.execute("RELEASE SAVEPOINT exp_backfill")
                        skipped += 1
        return backfilled, skipped

    def compensate_experience_ledger(self, *, project_id=None, limit=2000):
        """Restart compensation: backfill ALL missing outbox rows first, then drain.

        Pure event projection derives Fact slices only from committed events and
        task_attempts (never from PENDING outbox subsets); duplicate events canonicalize
        to first occurrence per slice and never create slices or change spans.
        """
        require(type(limit) is int and 1 <= limit <= 50000, "invalid limit")
        backfilled, skipped = self._backfill_experience_outbox(project_id=project_id, limit=limit)
        drain = self.process_experience_outbox(project_id=project_id, limit=500)
        sql_c = "SELECT COUNT(*) FROM experience_facts" + (" WHERE project_id=?" if project_id else "")
        sql_e = "SELECT COUNT(*) FROM experience_ledger" + (" WHERE project_id=?" if project_id else "")
        args = (project_id,) if project_id else ()
        with self._db() as db:
            facts_total = db.execute(sql_c, args).fetchone()[0]
            exps_total = db.execute(sql_e, args).fetchone()[0]
        return {"backfilled_outbox": backfilled, "skipped_events": skipped, **drain,
                "facts_total": facts_total, "experiences_total": exps_total}

    @staticmethod
    def _assert_experience_scope(db,project_id,run_id=None):
        require(isinstance(project_id,str) and bool(project_id),"project_id required")
        StateStore._one(db,"SELECT id FROM projects WHERE id=?",(project_id,))
        if run_id is not None:
            require(isinstance(run_id,str) and bool(run_id),"run_id must be a non-empty string")
            StateStore._one(db,
                "SELECT r.id FROM runs r JOIN plans p ON p.id=r.plan_id WHERE r.id=? AND p.project_id=?",
                (run_id,project_id))
            dr=db.execute("SELECT project_id FROM dag_runs WHERE run_id=?",(run_id,)).fetchone()
            if dr is not None and dr["project_id"]!=project_id:
                raise KeyError("run belongs to another project")

    def experience_facts(self,project_id,*,run_id=None,task_id=None,attempt=None,settled=None,
                         include_history=False):
        """Project-isolated Fact list (verified immutable Fact version rows).

        Default returns latest version per subject_key; include_history=True returns
        every retained Fact version. Exact historical versions are always fetchable via
        experience_fact(project_id, fact_id).
        """
        self._drain_experience_best_effort(run_id)
        require(run_id is None or (isinstance(run_id,str) and bool(run_id)),"invalid run_id")
        require(task_id is None or (isinstance(task_id,str) and bool(task_id)),"invalid task_id")
        require(attempt is None or (type(attempt) is int and attempt>=0),"invalid attempt")
        require(settled is None or type(settled) is bool,"invalid settled")
        require(type(include_history) is bool,"invalid include_history")
        sql="SELECT * FROM experience_facts WHERE project_id=?"
        args=[project_id]
        if not include_history:
            sql+=(" AND version_index=(SELECT MAX(f2.version_index) FROM experience_facts f2 "
                  "WHERE f2.run_id=experience_facts.run_id AND f2.subject_key=experience_facts.subject_key)")
        if run_id is not None:
            sql+=" AND run_id=?"; args.append(run_id)
        if task_id is not None:
            sql+=" AND task_id=?"; args.append(task_id)
        if attempt is not None:
            sql+=" AND attempt=?"; args.append(attempt)
        if settled is not None:
            sql+=" AND settled=?"; args.append(int(settled))
        sql+=" ORDER BY first_event_sequence,task_id,attempt,version_index,fact_id"
        with self._db() as db:
            self._assert_experience_scope(db,project_id,run_id)
            rows=db.execute(sql,tuple(args)).fetchall()
            out=[]
            for r in rows:
                d=self._stored_fact_from_row(db,r).to_dict()
                d["version_index"]=r["version_index"]
                d["supersedes_fact_id"]=r["supersedes_fact_id"]
                out.append(d)
            return out

    def experience_fact(self,project_id,fact_id):
        """Exact immutable Fact version by project_id + fact_id (any retained version)."""
        self._drain_experience_best_effort()
        with self._db() as db:
            self._assert_experience_scope(db,project_id)
            row=self._one(db,"SELECT * FROM experience_facts WHERE project_id=? AND fact_id=?",
                          (project_id,fact_id))
            d=self._stored_fact_from_row(db,row).to_dict()
            d["version_index"]=row["version_index"]
            d["supersedes_fact_id"]=row["supersedes_fact_id"]
            return d

    def run_experiences(self,project_id,*,run_id=None,plan_digest=None,outcome=None,limit=100):
        """Run-terminal Experience records (newest first), project-isolated and verified."""
        self._drain_experience_best_effort(run_id)
        require(type(limit) is int and 1<=limit<=1000,"invalid limit")
        require(run_id is None or (isinstance(run_id,str) and bool(run_id)),"invalid run_id")
        require(plan_digest is None or (isinstance(plan_digest,str) and bool(plan_digest)),"invalid plan_digest")
        require(outcome is None or outcome in ("SUCCEEDED","FAILED","CANCELLED"),"invalid outcome")
        sql="SELECT * FROM experience_ledger WHERE project_id=?"
        args=[project_id]
        if run_id is not None:
            sql+=" AND run_id=?"; args.append(run_id)
        if plan_digest is not None:
            sql+=" AND plan_digest=?"; args.append(plan_digest)
        if outcome is not None:
            sql+=" AND outcome=?"; args.append(outcome)
        sql+=" ORDER BY created_at DESC,experience_id DESC LIMIT ?"
        args.append(limit)
        with self._db() as db:
            self._assert_experience_scope(db,project_id,run_id)
            rows=db.execute(sql,tuple(args)).fetchall()
            return [self._stored_run_experience_from_row(r) for r in rows]

    def run_experience(self,project_id,experience_id):
        """Single run-terminal Experience by project + experience_id; KeyError cross-project."""
        self._drain_experience_best_effort()
        with self._db() as db:
            self._assert_experience_scope(db,project_id)
            row=self._one(db,"SELECT * FROM experience_ledger WHERE project_id=? AND experience_id=?",
                          (project_id,experience_id))
            return self._stored_run_experience_from_row(row)

    def latest_run_experience(self,project_id,run_id):
        """Latest runTerminal Experience for a run owned by project_id (KeyError otherwise)."""
        self._drain_experience_best_effort(run_id)
        with self._db() as db:
            self._assert_experience_scope(db,project_id,run_id)
            row=self._one(db,"SELECT * FROM experience_ledger WHERE project_id=? AND run_id=? "
                            "ORDER BY terminal_event_sequence DESC LIMIT 1",(project_id,run_id))
            return self._stored_run_experience_from_row(row)

    def experience_outbox_items(self,*,project_id=None,run_id=None,state=None,limit=500):
        """Scoped outbox rows (project_id or run_id required; no auto-drain, no cross-project dump)."""
        require(project_id is not None or run_id is not None,
                "experience_outbox_items requires project_id or run_id scope")
        require(state is None or state in ("PENDING","DONE"),"invalid outbox state")
        require(type(limit) is int and 1<=limit<=10000,"invalid limit")
        sql="SELECT * FROM experience_outbox WHERE 1=1"
        args=[]
        if project_id is not None:
            sql+=" AND project_id=?"; args.append(project_id)
        if run_id is not None:
            sql+=" AND run_id=?"; args.append(run_id)
        if state is not None:
            sql+=" AND state=?"; args.append(state)
        sql+=" ORDER BY event_sequence LIMIT ?"
        args.append(limit)
        with self._db() as db:
            rows=db.execute(sql,tuple(args)).fetchall()
        out=[]
        for r in rows:
            d=dict(r)
            d["payload"]=loads(d.pop("payload_json"))
            out.append(d)
        return out

    def run_experience_analysis(self,project_id=None,*,analyzer=None,limit=50):
        """Optional async LLM analysis over immutable run Experience factual records.

        Runs strictly outside SQLite write transactions and after facts are persisted.
        Offline/timeout preserves facts untouched (LLM_OFFLINE). Core columns protected
        by trigger; never grants admission or changes outcomes.
        """
        require(project_id is None or (isinstance(project_id,str) and bool(project_id)),"invalid project_id")
        require(type(limit) is int and 1<=limit<=500,"invalid limit")
        require(analyzer is None or callable(analyzer),"analyzer must be callable or None")
        now=self.clock()
        if analyzer is None:
            with self._tx() as db:
                if project_id is not None:
                    self._assert_experience_scope(db,project_id)
                sql="SELECT experience_id FROM experience_ledger WHERE analysis_status='PENDING'"
                args=[]
                if project_id is not None:
                    sql+=" AND project_id=?"; args.append(project_id)
                sql+=" ORDER BY created_at,experience_id LIMIT ?"
                args.append(limit)
                ids=[r["experience_id"] for r in db.execute(sql,tuple(args)).fetchall()]
                for eid in ids:
                    db.execute("UPDATE experience_ledger SET analysis_status='LLM_OFFLINE',"
                               "analysis_error=NULL,analysis_updated_at=? WHERE experience_id=? "
                               "AND analysis_status='PENDING'",(now,eid))
            return {"analyzer_configured":False,"offline":len(ids),"completed":0,"failed":0,
                    "processed":len(ids),"facts_preserved":True}

        sql="SELECT * FROM experience_ledger WHERE analysis_status IN ('PENDING','LLM_OFFLINE','FAILED')"
        args=[]
        if project_id is not None:
            sql+=" AND project_id=?"; args.append(project_id)
        sql+=" ORDER BY created_at,experience_id LIMIT ?"
        args.append(limit)
        with self._db() as db:
            if project_id is not None:
                self._assert_experience_scope(db,project_id)
            rows=db.execute(sql,tuple(args)).fetchall()
        counts={"completed":0,"offline":0,"failed":0}
        for row in rows:
            view=self._stored_run_experience_from_row(row)
            factual={k:v for k,v in view.items() if k not in (
                "analysis_status","analysis","analysis_error","analysis_updated_at")}
            eid=row["experience_id"]
            try:
                res=analyzer(loads(canonical(factual).decode("utf-8")))
                if res is None:
                    with self._tx() as db:
                        db.execute("UPDATE experience_ledger SET analysis_status='LLM_OFFLINE',"
                                   "analysis_error=NULL,analysis_updated_at=? WHERE experience_id=? "
                                   "AND analysis_status<>'COMPLETED'",(self.clock(),eid))
                    counts["offline"]+=1
                    continue
                require(isinstance(res,dict),"analyzer result must be a dict or None")
                clean=loads(canonical(res).decode("utf-8"))
                with self._tx() as db:
                    db.execute("UPDATE experience_ledger SET analysis_json=?,analysis_status='COMPLETED',"
                               "analysis_error=NULL,analysis_updated_at=? WHERE experience_id=? "
                               "AND analysis_status IN ('PENDING','LLM_OFFLINE','FAILED')",
                               (canonical(clean).decode("utf-8"),self.clock(),eid))
                counts["completed"]+=1
            except Exception as exc:
                offline=isinstance(exc,(TimeoutError,ConnectionError)) or "offline" in str(exc).lower()
                st="LLM_OFFLINE" if offline else "FAILED"
                msg=None if offline else (type(exc).__name__+": "+str(exc))[:300]
                with self._tx() as db:
                    db.execute("UPDATE experience_ledger SET analysis_status=?,analysis_error=?,"
                               "analysis_updated_at=? WHERE experience_id=? AND analysis_status<>'COMPLETED'",
                               (st,msg,self.clock(),eid))
                counts["offline" if offline else "failed"]+=1
        return {"analyzer_configured":True,**counts,"processed":len(rows),"facts_preserved":True}

    def reconcile_experience_events(self, project_id, run_id):
        """Strict independent event/Fact-version/Experience reconciliation.

        Expected Fact slices and per-terminal expected Fact ID sets are recomputed
        PURELY from events + task_attempts (and immutable verified sources), never
        from outbox PENDING state, outbox links or Experience self-consistency:
        - Table experience_facts must equal the exact expected Fact version ID set
          (no missing expected slice versions and no unexpected extra versions).
        - Every Experience's fact_ids/fact_digests and each task's attempt/observation
          Fact sequences must equal the exact expected sequences at its canonical
          terminal sequence (catches self-consistent digest-valid omissions).
        - Every outbox row must map to its pure expected slice's fact_id (or be PENDING
          when its slice is legitimately unmaterializable for a RUNNING attempt).
        - Every settled task_attempts Fact must be backed by a status evidence event
          sequence inside that Fact version's source_event_sequences.
        """
        self._drain_experience_best_effort(run_id)
        ec = experience_contracts
        with self._db() as db:
            db.execute("BEGIN")
            try:
                self._assert_experience_scope(db, project_id, run_id)
                ctx = self._experience_plan_context_tx(db, run_id)
                info = self._expected_run_facts_tx(db, ctx)
                rrow = self._one(db, "SELECT id,state,plan_id FROM runs WHERE id=?", (run_id,))
                run_events = info["run_events"]
                ev_by_seq = {e["sequence"]: e for e in run_events}
                outbox = [dict(r) for r in db.execute(
                    "SELECT * FROM experience_outbox WHERE run_id=? ORDER BY event_sequence",
                    (run_id,)).fetchall()]
                ob_by_seq = {o["event_sequence"]: o for o in outbox}
                fact_rows = db.execute("SELECT * FROM experience_facts WHERE run_id=? "
                                       "ORDER BY subject_key,version_index", (run_id,)).fetchall()
                exp_rows = db.execute("SELECT * FROM experience_ledger WHERE run_id=?", (run_id,)).fetchall()
                attempts = [dict(r) for r in db.execute(
                    "SELECT attempt_id,task_id,attempt,status FROM task_attempts WHERE run_id=? "
                    "ORDER BY attempt,task_id,attempt_id", (run_id,)).fetchall()]
                table_facts = {}
                all_table_fids = set()
                invalid_facts = 0
                for r in fact_rows:
                    all_table_fids.add(r["fact_id"])
                    try:
                        f = self._stored_fact_from_row(db, r)
                        if f.project_id != project_id or f.run_id != run_id or not f.settled:
                            invalid_facts += 1
                        table_facts[f.fact_id] = (f, r["version_index"])
                    except Exception:
                        invalid_facts += 1
                replay_by_exp = {}
                for er in exp_rows:
                    replay_by_exp[er["experience_id"]] = {
                        t["task_id"]: t for t in
                        self._replay_dag_tasks_at_tx(db, run_id, er["terminal_event_sequence"])}
            finally:
                db.rollback()

        exps = {}
        invalid_exps = 0
        for r in exp_rows:
            try:
                e = self._stored_run_experience_from_row(r)
                if e["project_id"] != project_id or e["run_id"] != run_id:
                    invalid_exps += 1
                exps[e["experience_id"]] = e
            except Exception:
                invalid_exps += 1

        expected_by_fid = {sl["fact"].fact_id: sl for sl in info["slices"]}
        expected_fids = set(expected_by_fid)
        missing_expected_fids = sorted(expected_fids - set(table_facts.keys()))
        unexpected_fids = sorted(all_table_fids - expected_fids)

        # Version order and strictly increasing slice boundaries per subject_key.
        table_by_subj = {}
        for fid, (f, v) in table_facts.items():
            table_by_subj.setdefault(f.data["subject_key"], []).append((v, fid))
        bad_version_order_subjects = set()
        for skey, lst in table_by_subj.items():
            lst.sort(key=lambda x: x[0])
            v_indices = [v for v, _ in lst]
            bounds_seq = []
            for _v, fid in lst:
                sl = expected_by_fid.get(fid)
                if sl is not None:
                    bounds_seq.append(sl["boundary_seq"])
            if v_indices != list(range(1, len(lst) + 1)) or \
                    any(a >= b for a, b in zip(bounds_seq, bounds_seq[1:])) or \
                    len(bounds_seq) != len(lst):
                bad_version_order_subjects.add(skey)

        reset_seqs = sorted(e["sequence"] for e in run_events if e["kind"] in ("QUEUED", "RETRY_QUEUED", "RESUME_QUEUED"))
        def epoch_bounds(seq):
            return (max([0] + [r for r in reset_seqs if r < seq]),
                    min([r for r in reset_seqs if r > seq] or [1 << 62]))
        term_seqs_all = [e["sequence"] for e in run_events if e["kind"] in ec.RUN_TERMINAL_EVENT_KINDS]
        def canon_term_seq(seq):
            es, ee = epoch_bounds(seq)
            cand = [s for s in term_seqs_all if es < s < ee]
            return min(cand) if cand else None

        outbox_mismatch = 0
        outbox_slice_link_mismatch = 0
        done_missing_target = 0
        outbox_seqs_by_fact = {}
        pending_seqs_by_subject = {}
        for o in outbox:
            ev = ev_by_seq.get(o["event_sequence"])
            pure_skey = info["pure_subject_of_seq"].get(o["event_sequence"])
            if (ev is None or ev["kind"] != o["event_kind"] or o["project_id"] != project_id or
                    o["run_id"] != run_id or (pure_skey is not None and o["subject_key"] != pure_skey)):
                outbox_mismatch += 1
            if o["fact_id"]:
                outbox_seqs_by_fact.setdefault(o["fact_id"], []).append(o["event_sequence"])
            if o["state"] == "PENDING":
                pending_seqs_by_subject.setdefault(o["subject_key"], []).append(o["event_sequence"])

        unexpected_pending = []
        for o in outbox:
            o_seq = o["event_sequence"]
            if o["category"] == "ATTEMPT_EVENT":
                exp_fid = info["outbox_expected_fid"].get(o_seq)
                if exp_fid is not None:
                    if not (o["state"] == "DONE" and o["fact_id"] == exp_fid):
                        outbox_slice_link_mismatch += 1
                        if o["state"] == "PENDING":
                            unexpected_pending.append(o_seq)
                else:
                    # Slice legitimately unmaterializable (RUNNING attempt or no evidence):
                    # outbox must stay PENDING without a fabricated Fact link.
                    if o["state"] != "PENDING" or o["fact_id"] is not None:
                        outbox_slice_link_mismatch += 1
            elif o["category"] == "RUN_TERMINAL":
                if o["state"] == "PENDING":
                    unexpected_pending.append(o_seq)
            if o["state"] == "DONE":
                if o["category"] == "ATTEMPT_EVENT" and (not o["fact_id"] or o["fact_id"] not in table_facts):
                    done_missing_target += 1
                if o["category"] == "RUN_TERMINAL" and (not o["experience_id"] or o["experience_id"] not in exps):
                    done_missing_target += 1

        event_links = []
        for ev in run_events:
            kind, seq, detail = ev["kind"], ev["sequence"], ev["detail"]
            is_att = kind in ec.ATTEMPT_FACT_EVENT_KINDS and not (
                kind == "TASK_PAUSED" and not isinstance(detail.get("attempt_id"), str))
            is_term = kind in ec.RUN_TERMINAL_EVENT_KINDS
            if not (is_att or is_term):
                continue
            o = ob_by_seq.get(seq)
            entry = {"sequence": seq, "kind": kind,
                     "category": "ATTEMPT_EVENT" if is_att else "RUN_TERMINAL",
                     "task_id": (detail.get("task_id") or detail.get("stage_id")) if is_att else None,
                     "outbox_id": o["outbox_id"] if o else None,
                     "outbox_state": o["state"] if o else None,
                     "fact_id": o["fact_id"] if o else None,
                     "experience_id": o["experience_id"] if o else None,
                     "deduped_terminal": False, "ok": False}
            if is_att:
                exp_fid = info["outbox_expected_fid"].get(seq)
                if exp_fid is not None:
                    entry["ok"] = (o is not None and o["state"] == "DONE" and
                                   o["fact_id"] == exp_fid and exp_fid in table_facts)
                else:
                    entry["ok"] = (o is not None and o["state"] == "PENDING" and o["fact_id"] is None)
            else:
                if o is not None and o["state"] == "DONE" and o["experience_id"] in exps:
                    ex = exps[o["experience_id"]]
                    ct = canon_term_seq(seq)
                    entry["ok"] = (ex["status"] == kind and ex["terminal_event_sequence"] == ct and ct is not None)
                    entry["deduped_terminal"] = (ex["terminal_event_sequence"] != seq)
            event_links.append(entry)

        att_ev_links = [e for e in event_links if e["category"] == "ATTEMPT_EVENT"]
        term_events = [e for e in event_links if e["category"] == "RUN_TERMINAL"]
        unlinked_attempt_events = [e["sequence"] for e in att_ev_links if not e["ok"]]

        current_terminal_linked = None
        if rrow["state"] in ec.RUN_TERMINAL_EVENT_KINDS:
            last_term_seq = max(term_seqs_all) if term_seqs_all else None
            le = next((e for e in term_events if e["sequence"] == last_term_seq), None) if last_term_seq is not None else None
            current_terminal_linked = bool(le and le["ok"] and le["kind"] == rrow["state"])

        # Fact rows: canonical body/digest verified and equal to independently computed
        # pure expected slice Fact; span min/max == source_event_sequences min/max.
        fact_links = []
        facts_bad_source = 0
        facts_unreferenced = 0
        for fid in sorted(table_facts, key=lambda k: (table_facts[k][0].data["recovery"]["first_event_sequence"], k)):
            f, v = table_facts[fid]
            fd = f.body
            src = list(f.source_event_sequences)
            obs = sorted(outbox_seqs_by_fact.get(fid, []))
            exp_sl = expected_by_fid.get(fid)
            body_ok = (exp_sl is not None and canonical(fd).decode("utf-8") == canonical(exp_sl["fact"].body).decode("utf-8") and
                       f.fact_digest == exp_sl["fact"].fact_digest and f.fact_id == exp_sl["fact"].fact_id)
            span_ok = (bool(src) and min(src) == fd["recovery"]["first_event_sequence"] and
                       max(src) == fd["recovery"]["last_event_sequence"])
            src_linked_ok = (bool(src) and all(s in obs and ob_by_seq.get(s) is not None and
                                              ob_by_seq[s]["state"] == "DONE" and ob_by_seq[s]["fact_id"] == fid
                                              for s in src))
            order_ok = fd["subject_key"] not in bad_version_order_subjects
            ok = (body_ok and span_ok and src_linked_ok and order_ok and
                  fd["project_id"] == project_id and fd["run_id"] == run_id)
            if not (src_linked_ok and span_ok):
                facts_bad_source += 1
            if not obs:
                facts_unreferenced += 1
            fact_links.append({
                "fact_id": fid, "fact_digest": f.fact_digest, "subject_key": fd["subject_key"],
                "version_index": v, "task_id": fd["task_id"], "attempt": fd["attempt"],
                "attempt_id": fd["attempt_id"], "status": fd["status"], "settled": fd["settled"],
                "policy_skip": fd["policy_skip"], "negative_result": fd["metrics"]["negative_result"],
                "source_event_sequences": src, "outbox_event_sequences": obs,
                "linked_outbox_event_sequences": obs,
                "recovery_span": [fd["recovery"]["first_event_sequence"], fd["recovery"]["last_event_sequence"]],
                "span_ok": bool(span_ok), "expected_slice_match": bool(body_ok), "version_order_ok": bool(order_ok),
                "ok": bool(ok),
            })
        # Unexpected Fact rows not in expected_by_fid are audited by unexpected_fact_ids;
        # represent them explicitly as failing fact_links entries for visibility.
        for fid in unexpected_fids:
            if fid not in {x["fact_id"] for x in fact_links}:
                fact_links.append({"fact_id": fid, "ok": False, "unexpected_version": True,
                                   "source_event_sequences": [], "outbox_event_sequences": [],
                                   "span_ok": False, "expected_slice_match": False})

        # Evidence per attempt from canonical events (status evidence, never self-certifying).
        attempts_by_aid = {a["attempt_id"]: a for a in attempts}
        evidence_by_aid = {}
        for ev in run_events:
            s = ev["sequence"]
            kind, d = ev["kind"], ev["detail"]
            for a in attempts:
                if not ec.event_belongs_to_attempt_subject(kind, d, a["attempt_id"], a["attempt"]):
                    continue
                ev_st = ec.evidence_status_for_attempt_event(kind, d, a["attempt_id"], a["attempt"])
                if _exp_receipt_inv(kind, d):
                    ev_st = "FAILED"
                if ev_st is not None:
                    evidence_by_aid.setdefault(a["attempt_id"], []).append((s, ev_st))
        invalidated_attempts = set()
        for ev in run_events:
            if _exp_receipt_inv(ev["kind"], ev["detail"]):
                d = ev["detail"]
                no = d.get("previous_attempt", d.get("attempt"))
                tid = d.get("task_id") or d.get("stage_id")
                for a in attempts:
                    if a["attempt"] == no and a["task_id"] == tid:
                        invalidated_attempts.add(a["attempt_id"])

        latest_table_attempt_fact = {}
        for fid, (f, v) in table_facts.items():
            if f.data["subject_kind"] == "ATTEMPT":
                skey = f.data["subject_key"]
                if skey not in latest_table_attempt_fact or v > latest_table_attempt_fact[skey][1]:
                    latest_table_attempt_fact[skey] = (f, v)

        attempt_links = []
        attempts_without_fact = []
        for a in attempts:
            aid = a["attempt_id"]
            skey = "attempt:" + aid
            exp_slices = info["by_subject"].get(skey, [])
            exp_latest_fid = exp_slices[-1]["fact"].fact_id if exp_slices else None
            entry_f = latest_table_attempt_fact.get(skey)
            f = entry_f[0] if entry_f else None
            exp_status = "FAILED" if aid in invalidated_attempts else a["status"]
            ev_pairs = evidence_by_aid.get(aid, [])
            status_ev = "OBSERVED" if ev_pairs else "UNKNOWN"
            if a["status"] == "RUNNING":
                ok = (f is None and not exp_slices)
                ev_ok = True
            else:
                f_src = f.source_event_sequences if f is not None else []
                ev_ok = any(seq in f_src and st == f.status for seq, st in ev_pairs) if f is not None else False
                ok = (f is not None and exp_latest_fid is not None and f.fact_id == exp_latest_fid and
                      f.status == exp_status and f.settled is True and ev_ok and
                      status_ev == "OBSERVED" and not pending_seqs_by_subject.get(skey))
            if not ok:
                attempts_without_fact.append(aid)
            attempt_links.append({
                "attempt_id": aid, "task_id": a["task_id"], "attempt": a["attempt"],
                "attempt_status": a["status"],
                "expected_fact_status": exp_status if a["status"] != "RUNNING" else "RUNNING",
                "fact_id": f.fact_id if f else None, "fact_status": f.status if f else None,
                "fact_settled": f.settled if f else None, "status_evidence": status_ev,
                "evidence_ok": bool(ev_ok), "ok": bool(ok),
            })

        # Per-terminal exact expected Fact ID set and per-task attempt/observation sequences.
        def expected_slices_at(tseq):
            chosen = []
            for skey in sorted(info["by_subject"]):
                cands = [sl for sl in info["by_subject"][skey] if sl["boundary_seq"] <= tseq]
                if cands:
                    chosen.append(cands[-1])
            return chosen

        experience_links = []
        task_comp_error_total = 0
        all_expected_ref_fids = set()
        all_actual_ref_fids = set()
        for eid in sorted(exps, key=lambda k: exps[k]["terminal_event_sequence"]):
            e = exps[eid]
            tseq = e["terminal_event_sequence"]
            term_ev = ev_by_seq.get(tseq)
            fids = e["fact_ids"]
            all_actual_ref_fids |= set(fids)
            exp_slices = expected_slices_at(tseq)
            exp_ids_set = {sl["fact"].fact_id for sl in exp_slices}
            exp_digest_map = {sl["fact"].fact_id: sl["fact"].fact_digest for sl in exp_slices}
            all_expected_ref_fids |= exp_ids_set

            missing_f = [fid for fid in fids if fid not in table_facts]
            digest_mismatch = [fid for fid in fids if fid in table_facts and
                               table_facts[fid][0].fact_digest != e["fact_digests"].get(fid)]
            direct_ob = [o for o in outbox if o["experience_id"] == eid and o["event_sequence"] == tseq]
            ct = canon_term_seq(tseq)
            comp_errors = []
            replay_map = replay_by_exp.get(eid, {})
            exp_task_ids = set()
            union_task_fids = set()
            exp_tasks_seen = set()
            for t in e["tasks"]:
                tid = t["task_id"]
                exp_task_ids.add(tid)
                tf_set = {a["fact_id"] for a in t["attempts"]} | {o["fact_id"] for o in t["observations"]}
                union_task_fids |= set(t["fact_ids"])
                if set(t["fact_ids"]) != tf_set:
                    comp_errors.append("task_fact_ids_partition:" + tid)
                rs = replay_map.get(tid)
                if rs is None or t["final_status"] != rs["status"] or t["receipt_digest"] != rs["receipt_digest"]:
                    comp_errors.append("snapshot_mismatch:" + tid)

                exp_att_slices = sorted(
                    [sl for sl in exp_slices if sl["subject_kind"] == "ATTEMPT" and sl["task_id"] == tid],
                    key=lambda sl: (sl["fact"].attempt, sl["fact"].fact_id))
                exp_att_ids = [sl["fact"].fact_id for sl in exp_att_slices]
                actual_att_ids = [a["fact_id"] for a in t["attempts"]]
                if actual_att_ids != exp_att_ids:
                    comp_errors.append("task_attempts_seq_not_exact:" + tid)
                exp_obs_ids = sorted([sl["fact"].fact_id for sl in exp_slices
                                     if sl["subject_kind"] == "TASK" and sl["task_id"] == tid])
                actual_obs_ids = [o["fact_id"] for o in t["observations"]]
                if actual_obs_ids != exp_obs_ids:
                    comp_errors.append("task_obs_seq_not_exact:" + tid)

                st_fin = t["final_status"]
                if st_fin == "SUCCEEDED" and (not t["fact_ids"] or not any(
                        a["status"] == "SUCCEEDED" and
                        (t["receipt_digest"] is None or a["receipt_digest"] == t["receipt_digest"])
                        for a in t["attempts"])):
                    comp_errors.append("succeeded_task_missing_fact:" + tid)
            # Ensure tasks expected by slices but absent from Experience tasks are caught.
            for sl in exp_slices:
                exp_tasks_seen.add(sl["task_id"])
            if exp_tasks_seen != exp_task_ids:
                comp_errors.append("experience_task_list_not_exact")
            if set(replay_map.keys()) != exp_task_ids:
                comp_errors.append("task_set_differs_from_replay")
            if set(fids) != exp_ids_set:
                comp_errors.append("fact_ids_not_exact_expected")
            if e["fact_digests"] != exp_digest_map:
                comp_errors.append("fact_digests_not_expected")
            if union_task_fids != set(fids):
                comp_errors.append("experience_fact_ids_not_partitioned")

            task_comp_error_total += len(comp_errors)
            ok = (term_ev is not None and term_ev["kind"] == e["status"] and not missing_f and
                  not digest_mismatch and not comp_errors and ct == tseq and len(direct_ob) == 1 and
                  direct_ob[0]["state"] == "DONE" and e["project_id"] == project_id and e["run_id"] == run_id and
                  set(fids) == exp_ids_set and e["fact_digests"] == exp_digest_map)
            experience_links.append({
                "experience_id": eid, "experience_digest": e["experience_digest"],
                "terminal_event_sequence": tseq, "status": e["status"], "outcome": e["outcome"],
                "fact_ids": list(fids), "analysis_status": e["analysis_status"],
                "missing_fact_ids": missing_f, "fact_digest_mismatch_ids": digest_mismatch,
                "expected_fact_ids": sorted(exp_ids_set),
                "task_completeness_errors": comp_errors, "ok": bool(ok),
            })

        unreferenced_expected = sorted(all_expected_ref_fids - all_actual_ref_fids)
        pending_outbox = sum(1 for o in outbox if o["state"] == "PENDING")
        latest_count = len(table_by_subj)
        ok = (not unlinked_attempt_events and all(e["ok"] for e in term_events) and
              current_terminal_linked is not False and
              all(a["ok"] for a in attempt_links) and all(fl["ok"] for fl in fact_links) and
              all(x["ok"] for x in experience_links) and
              not missing_expected_fids and not unexpected_fids and not unreferenced_expected and
              invalid_facts == 0 and invalid_exps == 0 and outbox_mismatch == 0 and
              outbox_slice_link_mismatch == 0 and done_missing_target == 0 and
              facts_bad_source == 0 and facts_unreferenced == 0 and
              not attempts_without_fact and not unexpected_pending and not bad_version_order_subjects)
        return {
            "project_id": project_id, "run_id": run_id, "ok": bool(ok),
            "summary": {
                "events_total": len(run_events), "attempt_event_count": len(att_ev_links),
                "run_terminal_event_count": len(term_events),
                "run_terminal_linked_count": sum(1 for e in term_events if e["ok"]),
                "fact_count": latest_count, "fact_version_rows": len(fact_rows),
                "expected_fact_version_count": len(expected_by_fid),
                "missing_expected_fact_count": len(missing_expected_fids),
                "missing_expected_fact_ids": list(missing_expected_fids),
                "unexpected_fact_version_count": len(unexpected_fids),
                "unreferenced_expected_fact_count": len(unreferenced_expected),
                "outbox_slice_link_mismatch_count": outbox_slice_link_mismatch,
                "attempt_fact_count": sum(1 for a in attempt_links if a["fact_id"] is not None),
                "task_fact_count": sum(1 for fl in fact_links if fl.get("attempt_id") is None),
                "task_attempts_count": len(attempt_links), "run_experience_count": len(experience_links),
                "outbox_rows": len(outbox), "done_outbox_rows": len(outbox) - pending_outbox,
                "pending_outbox_count": pending_outbox,
                "unexpected_pending_outbox_count": len(unexpected_pending),
                "unlinked_attempt_event_count": len(unlinked_attempt_events),
                "done_outbox_missing_target_count": done_missing_target,
                "outbox_event_mismatch_count": outbox_mismatch,
                "attempts_without_fact_count": len(attempts_without_fact),
                "facts_bad_source_count": facts_bad_source, "facts_unreferenced_count": facts_unreferenced,
                "task_completeness_error_count": task_comp_error_total,
                "invalid_fact_rows": invalid_facts, "invalid_experience_rows": invalid_exps,
                "distinct_subject_count": latest_count, "current_terminal_linked": current_terminal_linked,
            },
            "event_links": event_links, "attempt_links": attempt_links,
            "fact_links": fact_links, "experience_links": experience_links,
        }
