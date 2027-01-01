#!/usr/bin/env python3
"""Hy-MT3 R48/R49 deterministic CPU/GPU two-queue Task DAG scheduler.

Design (hy-mt3-r48-r49-agent.md #3/#4/#5/#6):
  * Four logical queues (R48_CPU, R48_GPU, R49_CPU, R49_GPU) share one host:
    two low-priority CPU workers and one exclusive GPU worker.
  * Every cycle refreshes READY from DONE / legitimately SKIPPED dependencies.
    Ready tasks are ordered by descending number of downstream dependents,
    then logical queue order, then task id.
  * Conditional gates are evaluated only after all dependencies are DONE or
    SKIPPED-by-gate. A closed gate writes SKIPPED with gate, evidence and
    reason. Missing required evidence is BLOCKED; pending review is HOLD;
    a failed task is FAILED and only blocks its own downstream tasks.
  * Per node/seed/attempt directories; atomic receipts; single-writer
    progress.jsonl; per-task and exclusive GPU leases; resumable state.
  * GPU tasks check the existing external GPU lease / nvidia-smi occupancy and
    wait while any foreign process is active.

Pure standard library (Python >= 3.9). Works on Linux (V100) and Windows.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import errno
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SCHEMA = "hy-mt3-r48-r49-scheduler-v1"
DEFAULT_DAG_NAME = "hy-mt3-r48-r49-dag.json"
HANDOFF_MANIFEST_SCHEMA = "hy-mt3-r48-a100-handoff-manifest-v1"
EXPECTED_R47_STAGES = {"a77_80", "a81_84", "a85_88", "a89_92", "a93_96", "a97_100"}
TERMINAL = {"DONE", "SKIPPED"}
BLOCKING = {"FAILED", "BLOCKED", "HOLD"}
RESULT_STATUSES = TERMINAL | BLOCKING


# --------------------------------------------------------------------------- utils
def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    data = json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def append_jsonl(path: Path, obj) -> None:
    """Single-writer append + fsync (progress.jsonl contract)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------- locks
class FileLock:
    """Advisory whole-file lock. POSIX uses fcntl.flock, Windows msvcrt.locking."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.fh = None

    def acquire(self, blocking: bool = False) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+", encoding="utf-8")
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0, os.SEEK_END)
                if fh.tell() == 0:
                    fh.write("0")
                    fh.flush()
                fh.seek(0)
                mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
                msvcrt.locking(fh.fileno(), mode, 1)
            else:
                import fcntl
                flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), flags)
        except OSError as e:
            fh.close()
            if e.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, 35, 36, 13, 11):
                return False
            return False
        self.fh = fh
        return True

    def release(self) -> None:
        if self.fh is not None:
            try:
                if os.name == "nt":
                    import msvcrt
                    self.fh.seek(0)
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            finally:
                self.fh.close()
                self.fh = None

    def __enter__(self):
        if not self.acquire(blocking=False):
            raise FileExistsError(str(self.path))
        return self

    def __exit__(self, *exc):
        self.release()


def pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        # On Windows os.kill(pid, 0) calls TerminateProcess; query the exit code instead.
        import ctypes
        kernel32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return int(code.value) == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# --------------------------------------------------------------------------- DAG
class Dag:
    def __init__(self, spec: dict):
        self.spec = spec
        self.tasks = {t["id"]: t for t in spec["tasks"]}
        self.order = []
        self.queue_order = {}
        for q, ids in spec["queues"].items():
            for i, tid in enumerate(ids):
                self.order.append(tid)
                self.queue_order[tid] = i
        assert set(self.order) == set(self.tasks), "queues and tasks differ"
        self.descendants = {tid: self._downstream(tid) for tid in self.tasks}

    def _downstream(self, tid: str) -> int:
        seen = set()
        stack = [tid]
        while stack:
            cur = stack.pop()
            for other, t in self.tasks.items():
                if cur in t["depends"] and other not in seen:
                    seen.add(other)
                    stack.append(other)
        return len(seen)

    def deps(self, tid: str):
        return [d for d in self.tasks[tid]["depends"] if d in self.tasks]

    def external_deps(self, tid: str):
        return [d for d in self.tasks[tid]["depends"] if d not in self.tasks]

    def sort_key(self, tid: str):
        return (-self.descendants[tid], self.queue_order[tid], tid)


# --------------------------------------------------------------------------- GPU occupancy
def external_gpu_active(lease_dir, own_pid: int | None = None, fail_closed: bool = False):
    """Return (active, detail), checking all lease directories and GPU compute apps.

    Stale leases are removed. When fail_closed is true, a failed nvidia-smi probe
    blocks dispatch instead of silently allowing an unverified GPU start.
    """
    lease_dirs = [Path(p) for p in lease_dir] if isinstance(lease_dir, (list, tuple)) else [Path(lease_dir)]
    details = []
    active = False
    for directory in lease_dirs:
        if not directory.is_dir():
            continue
        for p in sorted(directory.glob("gpu*.json")):
            d = read_json(p, {}) or {}
            pid = int(d.get("pid", 0) or 0)
            if pid and pid != own_pid and pid_alive(pid):
                active = True
                details.append(f"lease:{p}:pid={pid}")
            elif pid and not pid_alive(pid):
                try:
                    p.unlink()
                except OSError:
                    pass
    # nvidia-smi can be absent on CPU-only test hosts; production DAGs fail closed.
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5)
        if out.returncode != 0:
            if fail_closed:
                active = True
                details.append("nvidia-smi-query-failed:" + (out.stderr or str(out.returncode)))
        else:
            for line in out.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = [x.strip() for x in line.split(",")]
                try:
                    pid = int(parts[0])
                except Exception:
                    continue
                if pid != own_pid and pid_alive(pid):
                    active = True
                    details.append("nvidia-smi:" + line)
    except Exception as exc:
        if fail_closed:
            active = True
            details.append("nvidia-smi-unavailable:" + str(exc))
    return active, ";".join(details)


def _hex_digest(value, n):
    return isinstance(value, str) and len(value) == n and re.fullmatch(r"[0-9a-f]+", value) is not None


def handoff_manifest_ready(ready):
    """Structural readiness check for the independent R47.20 handoff manifest.

    A bare status boolean is not accepted: the manifest must bind the result
    commit, final.json sha256/git-blob and all six stage ZIP digests.
    """
    if not isinstance(ready, dict) or ready.get("schema") != HANDOFF_MANIFEST_SCHEMA:
        return False, "not_manifest"
    if ready.get("task") != "A100":
        return False, "task_mismatch"
    if ready.get("r47_result_ref") != "refs/heads/docs/hy-mt3-r47-results":
        return False, "ref_mismatch"
    if not _hex_digest(ready.get("r47_result_sha"), 40):
        return False, "result_sha_missing"
    final_info = ready.get("final_json")
    remote = ready.get("remote")
    if not isinstance(final_info, dict) or not isinstance(remote, dict):
        return False, "final_or_remote_missing"
    if not _hex_digest(final_info.get("sha256"), 64) or not _hex_digest(final_info.get("git_blob_oid"), 40):
        return False, "final_binding_missing"
    if remote.get("commit_sha") != ready.get("r47_result_sha") or remote.get("remote_sha") != ready.get("r47_result_sha"):
        return False, "remote_sha_mismatch"
    if not _hex_digest(remote.get("commit_tree_sha"), 40):
        return False, "remote_tree_missing"
    if remote.get("final_sha256") != final_info.get("sha256") or remote.get("final_git_blob_oid") != final_info.get("git_blob_oid"):
        return False, "remote_final_binding_mismatch"
    for key in ("transport", "final_path", "observed_at_utc"):
        if not remote.get(key):
            return False, "remote_field_missing:" + key
    archives = ready.get("archives")
    if not isinstance(archives, list) or len(archives) != 6:
        return False, "archives_count"
    stages = set()
    for item in archives:
        if not isinstance(item, dict) or not _hex_digest(item.get("sha256"), 64):
            return False, "archive_digest_missing"
        if not isinstance(item.get("member_digests"), dict) or not item["member_digests"]:
            return False, "archive_members_missing"
        stages.add(item.get("stage"))
    if stages != EXPECTED_R47_STAGES:
        return False, "archive_stages_mismatch"
    return True, "manifest_binding_ok"


# --------------------------------------------------------------------------- gates
def default_gates(dag: "Dag", root: Path, state: dict, task: dict):
    """Return (decision, reason, evidence).

    decision: True -> gate open; False -> gate closed (SKIPPED);
              None -> cannot decide (BLOCKED if evidence missing, HOLD if review pending).
    R48/R49 gate semantics are documented in hy-mt3-r48-r49-dag.json "gates".
    """
    gate = task.get("gate", "always")
    # external A100 handoff gate: R48C01 only starts after the orchestrator has staged
    # the verified independent R47 A100 handoff manifest (handoff/A100_READY.json).
    if "A100" in task.get("depends", []):
        ready_path = Path(root) / "handoff" / "A100_READY.json"
        ready = read_json(ready_path)
        if isinstance(ready, dict) and ready.get("schema") == HANDOFF_MANIFEST_SCHEMA:
            ok, why = handoff_manifest_ready(ready)
            if not ok:
                return None, "R47 A100 handoff manifest invalid: " + why, {"task": "A100", "artifact": str(ready_path)}
        elif not ready or ready.get("status") != "DONE" or not _hex_digest(ready.get("r47_result_sha"), 40):
            return None, "R47 A100 handoff not staged", {"task": "A100", "artifact": str(ready_path)}
    if gate == "always":
        return True, "mandatory task", {}

    def status_of(tid):
        return state["tasks"].get(tid, {}).get("status")

    def art(tid, name):
        rec = state["tasks"].get(tid, {})
        if rec.get("status") != "DONE":
            return None
        base = rec.get("attempt_dir")
        if not base:
            return None
        p = Path(base) / name
        return p if p.is_file() else None

    if gate == "rank":
        p = art("R48C13", "gate48.json")
        if p is None:
            return None, "R48C13 gate48.json missing", {"task": "R48C13"}
        d = read_json(p, {})
        if d.get("pending_review"):
            return None, "R48C13 rank decision pending review", {"HOLD": True}
        ok = bool(d.get("rank_supported"))
        return ok, "R48C13 rank_supported=" + str(ok), {"artifact": str(p), "rank_supported": ok}
    if gate == "language":
        p = art("R48C13", "gate48.json")
        if p is None:
            return None, "R48C13 gate48.json missing", {"task": "R48C13"}
        d = read_json(p, {})
        if d.get("pending_review"):
            return None, "R48C13 language decision pending review", {"HOLD": True}
        ok = bool(d.get("language_supported"))
        return ok, "R48C13 language_supported=" + str(ok), {"artifact": str(p), "language_supported": ok}
    if gate == "dict":
        p = art("R48C11", "errors.json")
        if p is None:
            return None, "R48C11 errors.json missing", {"task": "R48C11"}
        d = read_json(p, {})
        if d.get("pending_review"):
            return None, "R48C11 dictionary decision pending review", {"HOLD": True}
        ok = bool(d.get("dict_admitted"))
        return ok, "R48C11 dict_admitted=" + str(ok), {"artifact": str(p), "dict_admitted": ok}
    if gate == "joint":
        if status_of("R49C05") == "SKIPPED":
            return False, "R49C05 SKIPPED by upstream gate", {"task": "R49C05", "upstream": "SKIPPED"}
        p = art("R49C05", "joint-lock.json")
        if p is None:
            return None, "R49C05 joint-lock.json missing", {"task": "R49C05"}
        d = read_json(p, {})
        if d.get("pending_review"):
            return None, "R49C05 admission pending review", {"HOLD": True}
        ok = bool(d.get("any_passed"))
        return ok, "R49C05 any_passed=" + str(ok), {"artifact": str(p), "any_passed": ok}
    if gate == "quant":
        p = art("R49C06", "fp-gate.json")
        if p is None:
            return None, "R49C06 fp-gate.json missing", {"task": "R49C06"}
        d = read_json(p, {})
        ok = bool(d.get("qualified_float_candidate")) and bool(d.get("quant_runtime_supported"))
        return ok, f"qualified={d.get('qualified_float_candidate')} runtime={d.get('quant_runtime_supported')}", {"artifact": str(p)}
    if gate == "device":
        if status_of("R49G11") == "SKIPPED":
            return False, "R49G11 SKIPPED by quant gate", {"task": "R49G11", "upstream": "SKIPPED"}
        p = art("R49G11", "q4.json")
        if p is None:
            return None, "R49G11 q4.json missing", {"task": "R49G11"}
        d = read_json(p, {})
        if d.get("pending_review"):
            return None, "R49G11 pending review", {"HOLD": True}
        ok = bool(d.get("passes")) and bool(d.get("device_available"))
        return ok, f"g11_pass={d.get('passes')} device_available={d.get('device_available')}", {"artifact": str(p)}
    if gate == "test":
        # one-time independent Test admission: default skip, never self-signed.
        auth = Path(root) / "test-authorization.json"
        d = read_json(auth, {}) or {}
        ok = (d.get("status") == "AUTHORIZED" and bool(d.get("independent_executor_sha256"))
              and bool(d.get("one_time_credential_sha256")))
        return ok, "independent Test admission absent or not authorized (default SKIPPED)", {"authorization": str(auth), "status": d.get("status")}
    return None, f"unknown gate {gate}", {}


# --------------------------------------------------------------------------- scheduler
class Scheduler:
    def __init__(self, root: Path, dag_path: Path, runner: Path, cpu_workers: int = 2,
                 gpu_workers: int = 1, gate_fn=None, dry_run: bool = False,
                 nice_cpu: int = 15, poll_s: float = 1.0, max_steps: int | None = None,
                 child_env: dict | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dag = Dag(json.loads(Path(dag_path).read_text(encoding="utf-8")))
        self.dag_path = Path(dag_path)
        self.runner = Path(runner)
        self.cpu_workers = cpu_workers
        self.gpu_workers = gpu_workers
        self.gate_fn = gate_fn or default_gates
        self.dry_run = dry_run
        self.nice_cpu = nice_cpu
        self.poll_s = poll_s
        self.max_steps = max_steps
        self.child_env = child_env or {}
        self.r47_cpu_workers = int(self.dag.spec.get("cpu_workers_while_r47_unfinished", 1))
        self.require_gpu_probe = bool(self.dag.spec.get("require_gpu_probe", False))
        configured_dirs = self.dag.spec.get("gpu_lease_dirs", [])
        env_dirs = os.environ.get("R48R49_GPU_LEASE_DIRS", "")
        self.configured_gpu_lease_dirs = [Path(os.path.expanduser(p)) for p in configured_dirs]
        self.configured_gpu_lease_dirs += [Path(p) for p in env_dirs.split(os.pathsep) if p]
        self.shared_gpu_lock_path = Path(os.path.expanduser(self.dag.spec.get(
            "gpu_shared_lock", str(self.root.parent / "gpu-scheduler.lock"))))
        self.state_path = self.root / "state.json"
        self.progress_path = self.root / "progress.jsonl"
        self.receipts_dir = self.root / "receipts"
        self.logs_dir = self.root / "logs"
        self.locks_dir = self.root / "locks"
        self.tasks_dir = self.root / "tasks"
        for d in (self.receipts_dir, self.logs_dir, self.locks_dir, self.tasks_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.root_lock: FileLock | None = None
        self.state = self._load_state()
        self.procs = {}  # task id -> dict(proc, attempt, pid, queue, log_fh, lease)
        self._task_locks = {}

    def gpu_lease_dirs(self):
        out = []
        for path in [self.locks_dir, *self.configured_gpu_lease_dirs]:
            path = Path(path)
            if path not in out:
                out.append(path)
        return out

    def effective_cpu_workers(self):
        """Reserve one CPU for the active R47 line until its handoff is validated."""
        if "R48C01" not in self.dag.tasks:
            return self.cpu_workers
        handoff_done = self.state["tasks"]["R48C01"].get("status") == "DONE"
        return self.cpu_workers if handoff_done else min(self.cpu_workers, self.r47_cpu_workers)

    def gpu_busy(self):
        return external_gpu_active(self.gpu_lease_dirs(), own_pid=os.getpid(),
                                   fail_closed=self.require_gpu_probe)

    # ----- state
    def _load_state(self):
        st = read_json(self.state_path)
        if not st or st.get("schema") != SCHEMA:
            st = {"schema": SCHEMA, "root": str(self.root), "created": now_utc(),
                  "tasks": {}, "updated": now_utc()}
        for tid in self.dag.tasks:
            st["tasks"].setdefault(tid, {"status": "PENDING", "attempt": 0, "updated": now_utc()})
        # reconcile receipts from earlier runs
        for tid, rec in st["tasks"].items():
            rc = self._read_receipt(tid)
            if rc:
                rec.update({"status": rc["status"] if rc.get("status") in RESULT_STATUSES else "FAILED",
                            "attempt": rc.get("attempt", rec.get("attempt", 1)),
                            "note": rc.get("note", "") if rc.get("status") in RESULT_STATUSES else "invalid receipt status",
                            "attempt_dir": rc.get("attempt_dir"),
                            "metrics": rc.get("metrics", {}), "artifacts": rc.get("artifacts", {}),
                            "updated": rc.get("time_utc", now_utc())})
            elif rec.get("status") == "RUNNING":
                pid = int(rec.get("pid", 0) or 0)
                if not pid_alive(pid):
                    self._adopt_orphan_or_reset(tid, rec)
        return st

    def _adopt_orphan_or_reset(self, tid, rec):
        """Adopt a completed attempt whose scheduler stopped at the node boundary.

        Safe-boundary recovery pauses the old scheduler (SIGSTOP) while its child
        finishes.  The child still writes attempt-N/result.json; a new scheduler
        must ingest that terminal result instead of re-running the node.
        """
        attempt = int(rec.get("attempt", 1) or 1)
        adir = Path(rec.get("attempt_dir") or self._attempt_dir(tid, attempt))
        result = read_json(adir / "result.json")
        if not isinstance(result, dict) or result.get("task") != tid:
            rec["status"] = "PENDING"
            rec["note"] = "resume after dead runner"
            rec["updated"] = now_utc()
            return
        status = result.get("status")
        if status not in RESULT_STATUSES:
            rec["status"] = "PENDING"
            rec["note"] = "resume after dead runner (invalid result)"
            rec["updated"] = now_utc()
            return
        if status == "FAILED" and result.get("retryable_oom") and attempt < 3:
            new_attempt = attempt + 1
            atomic_write_json(self.receipts_dir / f"{tid}.attempt-{attempt}.json",
                              {**result, "time_utc": now_utc()})
            rec.update({"status": "READY", "attempt": new_attempt,
                        "note": f"OOM retry scheduled (attempt {new_attempt})",
                        "attempt_dir": str(self._start_attempt(tid, new_attempt)),
                        "auto_blocked": False, "updated": now_utc(),
                        "adopted_orphan_result": True})
            return
        rec.update({
            "status": status, "attempt": attempt, "attempt_dir": str(adir),
            "note": result.get("note", ""), "metrics": result.get("metrics", {}),
            "artifacts": result.get("artifacts", {}), "auto_blocked": False,
            "updated": result.get("time_utc", now_utc()),
            "adopted_orphan_result": True,
        })
        receipt = {
            "task": tid, "status": status, "attempt": attempt,
            "note": result.get("note", ""), "artifacts": result.get("artifacts", {}),
            "metrics": result.get("metrics", {}), "gate_evidence": result.get("gate_evidence"),
            "error": result.get("error"), "attempt_dir": str(adir),
            "pid": result.get("pid", rec.get("pid")),
            "duration_s": result.get("duration_s"), "exit": 0 if status == "DONE" else 1,
            "time_utc": now_utc(), "code_sha": result.get("code_sha"),
            "resume": result.get("resume"), "adopted_orphan_result": True,
        }
        atomic_write_json(self.receipts_dir / f"{tid}.json", receipt)

    def _save_state(self):
        self.state["updated"] = now_utc()
        atomic_write_json(self.state_path, self.state)

    def _read_receipt(self, tid):
        p = self.receipts_dir / f"{tid}.json"
        return read_json(p)

    def _attempt_dir(self, tid, attempt):
        return self.tasks_dir / tid / f"attempt-{attempt}"

    def _start_attempt(self, tid, attempt):
        d = self._attempt_dir(tid, attempt)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _progress(self, **kw):
        rec = {"time_utc": now_utc(), "scheduler_pid": os.getpid()}
        rec.update(kw)
        append_jsonl(self.progress_path, rec)

    # ----- startup
    def acquire_root_lock(self):
        self.root_lock = FileLock(self.locks_dir / "root.lock")
        if not self.root_lock.acquire(blocking=False):
            raise RuntimeError("LOCK_CONFLICT: another scheduler holds root.lock for " + str(self.root))
        atomic_write_json(self.locks_dir / "root.owner.json", {"pid": os.getpid(), "time": now_utc()})

    def release_root_lock(self):
        if self.root_lock:
            self.root_lock.release()
            self.root_lock = None

    # ----- dependency / gate refresh
    def refresh(self):
        changed = []
        busy = {tid for tid in self.procs}
        for tid in self.dag.order:
            rec = self.state["tasks"][tid]
            if rec["status"] in TERMINAL or rec["status"] == "FAILED" or tid in busy:
                continue
            if rec["status"] in ("BLOCKED", "HOLD") and not rec.get("auto_blocked"):
                continue
            if rec["status"] == "RUNNING":
                continue
            deps = self.dag.deps(tid)
            dep_states = [self.state["tasks"][d]["status"] for d in deps]
            # a dependency that failed/hold/blocked blocks downstream
            if any(s in BLOCKING for s in dep_states):
                if rec["status"] != "BLOCKED" or not rec.get("auto_blocked"):
                    rec["status"] = "BLOCKED"
                    rec["auto_blocked"] = True
                    rec["note"] = "upstream not terminal: " + ",".join(
                        f"{d}={self.state['tasks'][d]['status']}" for d in deps if self.state["tasks"][d]["status"] in BLOCKING)
                    rec["updated"] = now_utc()
                    changed.append(tid)
                continue
            if any(s not in TERMINAL for s in dep_states):
                if rec["status"] != "PENDING":
                    rec["status"] = "PENDING"
                    rec["updated"] = now_utc()
                continue
            # all deps terminal -> evaluate gate
            dec, reason, evidence = self.gate_fn(self.dag, self.root, self.state, self.dag.tasks[tid])
            if dec is False:
                rec["status"] = "SKIPPED"
                rec["note"] = reason
                rec["gate"] = self.dag.tasks[tid].get("gate")
                rec["gate_evidence"] = evidence
                rec["updated"] = now_utc()
                # write a skipped receipt for downstream/tests
                rc = {"task": tid, "status": "SKIPPED", "attempt": rec.get("attempt", 0),
                      "note": reason, "gate": rec["gate"], "gate_evidence": evidence,
                      "artifacts": {}, "metrics": {}, "time_utc": now_utc()}
                atomic_write_json(self.receipts_dir / f"{tid}.json", rc)
                rec["attempt_dir"] = None
                self._progress(event="GATE_SKIP", task=tid, gate=rec["gate"], reason=reason, evidence=evidence)
                changed.append(tid)
            elif dec is None:
                pending = isinstance(evidence, dict) and evidence.get("HOLD")
                st = "HOLD" if pending else "BLOCKED"
                if rec["status"] != st or not rec.get("auto_blocked"):
                    rec["status"] = st
                    rec["auto_blocked"] = True
                    rec["note"] = reason
                    rec["gate"] = self.dag.tasks[tid].get("gate")
                    rec["gate_evidence"] = evidence
                    rec["updated"] = now_utc()
                    self._progress(event="GATE_" + st, task=tid, reason=reason)
                    changed.append(tid)
            else:
                if rec["status"] != "READY":
                    rec["status"] = "READY"
                    rec["auto_blocked"] = False
                    rec["updated"] = now_utc()
                    changed.append(tid)
        if changed:
            self._save_state()
        return changed

    # ----- dispatch
    def ready_tasks(self):
        out = [tid for tid in self.dag.tasks if self.state["tasks"][tid]["status"] == "READY"]
        return sorted(out, key=self.dag.sort_key)

    def _spawn(self, tid, attempt, queue, gpu_locks=None):
        rec = self.state["tasks"][tid]
        d = self._start_attempt(tid, attempt)
        log_path = self.logs_dir / f"{tid}.attempt-{attempt}.log"
        fh = open(log_path, "ab")
        cmd = [sys.executable, str(self.runner), "--task", tid, "--root", str(self.root),
               "--attempt", str(attempt), "--dag", str(self.dag_path)]
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.update(self.child_env)
        if queue == "CPU":
            env["CUDA_VISIBLE_DEVICES"] = ""
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                env[name] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
        elif not env.get("CUDA_VISIBLE_DEVICES"):
            env["CUDA_VISIBLE_DEVICES"] = "0"
        env["R48R49_TASK"] = tid
        env["R48R49_ATTEMPT"] = str(attempt)
        env["R48R49_ROOT"] = str(self.root)

        def preexec():
            if os.name != "nt" and queue == "CPU":
                try:
                    os.nice(self.nice_cpu)
                except Exception:
                    pass

        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                cwd=str(self.root), preexec_fn=(preexec if os.name != "nt" else None))
        lease = None
        if queue == "GPU":
            lease_path = self.locks_dir / f"gpu-{os.getpid()}-{tid}.json"
            atomic_write_json(lease_path, {"pid": proc.pid, "scheduler_pid": os.getpid(), "task": tid,
                                           "attempt": attempt, "queue": queue, "time_utc": now_utc()})
            lease = lease_path
        rec.update({"status": "RUNNING", "attempt": attempt, "pid": proc.pid,
                    "attempt_dir": str(d), "started": now_utc(), "log": str(log_path),
                    "lease": str(lease) if lease else None})
        self.procs[tid] = {"proc": proc, "attempt": attempt, "queue": queue, "log_fh": fh,
                           "pid": proc.pid, "lease": lease, "started": time.time(),
                           "gpu_locks": gpu_locks or []}
        self._save_state()
        self._progress(event="START", task=tid, attempt=attempt, pid=proc.pid, queue=queue,
                       lease=str(lease) if lease else None, resume_from=None)

    def _finish(self, tid):
        info = self.procs.pop(tid)
        proc = info["proc"]
        rc = proc.poll()
        try:
            info["log_fh"].close()
        except Exception:
            pass
        if info.get("lease"):
            try:
                Path(info["lease"]).unlink()
            except FileNotFoundError:
                pass
        for lock in info.get("gpu_locks", []):
            lock.release()
        rec = self.state["tasks"][tid]
        attempt = info["attempt"]
        adir = Path(rec.get("attempt_dir") or self._attempt_dir(tid, attempt))
        result = read_json(adir / "result.json")
        duration = round(time.time() - info["started"], 1)
        if result and result.get("task") == tid:
            status = result.get("status")
            if status not in RESULT_STATUSES:
                status = "FAILED"
                result["note"] = f"invalid result status: {result.get('status')!r}"
                result["error"] = "invalid_status"
            else:
                result.setdefault("note", "")
            # scheduler only ever records DONE for a zero exit; non-zero is FAILED even with a stale result
            if rc != 0 and status == "DONE":
                status = "FAILED"
                result["note"] = (result.get("note") or "") + f" | non-zero exit {rc}"
            # OOM auto-retry: new attempt, microbatch reduced by handler contract
            if status == "FAILED" and result.get("retryable_oom") and attempt < 3:
                new_attempt = attempt + 1
                rec.update({"status": "READY", "attempt": new_attempt, "updated": now_utc(),
                            "note": f"OOM retry scheduled (attempt {new_attempt})",
                            "attempt_dir": str(self._start_attempt(tid, new_attempt))})
                atomic_write_json(self.receipts_dir / f"{tid}.attempt-{attempt}.json",
                                  {**result, "time_utc": now_utc(), "duration_s": duration, "exit": rc})
                self._progress(event="OOM_RETRY", task=tid, attempt=attempt, next_attempt=new_attempt,
                               note=result.get("note"))
                self._save_state()
                return
            receipt = {"task": tid, "status": status, "attempt": attempt, "note": result.get("note", ""),
                       "artifacts": result.get("artifacts", {}), "metrics": result.get("metrics", {}),
                       "gate_evidence": result.get("gate_evidence"), "error": result.get("error"),
                       "attempt_dir": str(adir), "pid": info["pid"], "duration_s": duration,
                       "exit": rc, "time_utc": now_utc(), "code_sha": result.get("code_sha"),
                       "resume": result.get("resume")}
            rec.update({"status": status, "attempt": attempt, "attempt_dir": str(adir),
                        "note": result.get("note", ""), "metrics": result.get("metrics", {}),
                        "artifacts": result.get("artifacts", {}), "duration_s": duration,
                        "auto_blocked": False, "updated": now_utc()})
        else:
            status = "FAILED"
            receipt = {"task": tid, "status": "FAILED", "attempt": attempt,
                       "note": f"runner exit {rc}; result.json missing or invalid",
                       "artifacts": {}, "metrics": {}, "attempt_dir": str(adir), "pid": info["pid"],
                       "duration_s": duration, "exit": rc, "error": "missing_result", "time_utc": now_utc()}
            rec.update({"status": "FAILED", "note": receipt["note"], "updated": now_utc(),
                        "attempt_dir": str(adir)})
        atomic_write_json(self.receipts_dir / f"{tid}.json", receipt)
        if status == "DONE":
            # keep attempt-specific receipt too
            hp = self.receipts_dir / f"{tid}.attempt-{attempt}.json"
            if hp.exists():
                pass
        self._progress(event="FINISH", task=tid, attempt=attempt, status=status, exit=rc,
                       duration_s=duration, note=receipt.get("note", ""))
        self._save_state()

    def poll_children(self):
        finished = []
        for tid, info in list(self.procs.items()):
            if info["proc"].poll() is not None:
                self._finish(tid)
                finished.append(tid)
        return finished

    def reconcile_orphans(self):
        """Adopt results of RUNNING tasks whose child finished while unowned.

        Supports starting the new scheduler while a previous scheduler's node is
        still running (takeover): CPU nodes proceed immediately, GPU nodes stay
        queued by the lease, and the orphaned GPU result is ingested at exit.
        """
        changed = False
        for tid, rec in self.state["tasks"].items():
            if rec.get("status") != "RUNNING" or tid in self.procs:
                continue
            pid = int(rec.get("pid", 0) or 0)
            if pid and pid_alive(pid):
                continue
            self._adopt_orphan_or_reset(tid, rec)
            changed = True
            self._progress(event="ADOPT_ORPHAN", task=tid, status=rec.get("status"),
                           attempt=rec.get("attempt"), note=rec.get("note", ""))
        if changed:
            self._save_state()
        return changed

    def _acquire_gpu_locks(self):
        locks = []
        paths = [self.locks_dir / "gpu-scheduler.lock", self.shared_gpu_lock_path]
        for path in dict.fromkeys(paths):
            lock = FileLock(path)
            if not lock.acquire(blocking=False):
                for held in locks:
                    held.release()
                return None
            locks.append(lock)
        return locks

    def dispatch(self):
        """Start ready tasks within worker limits. Returns list of started ids."""
        started = []
        # count active by queue type
        active_cpu = sum(1 for i in self.procs.values() if i["queue"] == "CPU")
        active_gpu = sum(1 for i in self.procs.values() if i["queue"] == "GPU")
        for tid in self.ready_tasks():
            task = self.dag.tasks[tid]
            q = task.get("queue", "CPU")
            if q == "CPU":
                if active_cpu >= self.effective_cpu_workers():
                    continue
                rec = self.state["tasks"][tid]
                next_attempt = int(rec.get("attempt", 0)) or 1
                # if previous FAILED attempt, next attempt increments? FAILED is terminal unless reset manually;
                # READY retries (OOM) already carry incremented attempt.
                rec["attempt"] = next_attempt
                self._spawn(tid, next_attempt, q)
                active_cpu += 1
                started.append(tid)
                if self.max_steps is not None and len(started) >= self.max_steps:
                    break
            else:
                if active_gpu >= self.gpu_workers:
                    continue
                gpu_locks = self._acquire_gpu_locks()
                if gpu_locks is None:
                    self._progress(event="GPU_QUEUE", task=tid, detail="gpu scheduler lease held")
                    continue
                busy, detail = self.gpu_busy()
                if busy:
                    for lock in gpu_locks:
                        lock.release()
                    self._progress(event="GPU_QUEUE", task=tid, detail=detail)
                    continue
                rec = self.state["tasks"][tid]
                next_attempt = int(rec.get("attempt", 0)) or 1
                rec["attempt"] = next_attempt
                try:
                    self._spawn(tid, next_attempt, q, gpu_locks=gpu_locks)
                except Exception:
                    for lock in gpu_locks:
                        lock.release()
                    raise
                active_gpu += 1
                started.append(tid)
                if self.max_steps is not None and len(started) >= self.max_steps:
                    break
        return started

    def run(self, once: bool = False):
        self.acquire_root_lock()
        self._task_locks = {}
        try:
            # reconcile: if previous RUNNING and alive? kill? we only resume ours
            self.refresh()
            self._save_state()
            if self.dry_run:
                self.refresh()
                plan = {}
                for tid in self.dag.order:
                    rec = self.state["tasks"][tid]
                    if rec["status"] in ("READY", "PENDING", "BLOCKED", "HOLD", "FAILED", "DONE", "SKIPPED"):
                        plan[tid] = {"status": rec["status"], "queue": self.dag.tasks[tid]["queue"],
                                     "depends": self.dag.tasks[tid]["depends"], "gate": self.dag.tasks[tid].get("gate"),
                                     "order_key": list(self.dag.sort_key(tid))}
                print(json.dumps({"dry_run": True, "root": str(self.root), "plan": plan}, ensure_ascii=False, indent=1))
                return 0
            cycles = 0
            while True:
                self.reconcile_orphans()
                self.refresh()
                if not once:
                    # release task locks for finished? finished handled in poll; locks kept until finish
                    pass
                self.poll_children()
                self.reconcile_orphans()
                self.refresh()
                self.dispatch()
                cycles += 1
                if once:
                    break
                statuses = {t: self.state["tasks"][t]["status"] for t in self.dag.tasks}
                if not self.procs:
                    # nothing running: are there any READY/PENDING? dispatch already tried; GPU may be externally busy
                    ready = [t for t, s in statuses.items() if s == "READY"]
                    external_running = [t for t, s in statuses.items() if s == "RUNNING"]
                    if ready or external_running:
                        if ready:
                            busy, _ = self.gpu_busy()
                            if not busy and all(self.dag.tasks[t]["queue"] == "CPU" for t in ready):
                                # CPU ready but not started means locks/limits anomaly
                                pass
                        time.sleep(self.poll_s)
                        continue
                    # no ready/running and no procs -> done or stuck on HOLD/BLOCKED/FAILED
                    break
                time.sleep(self.poll_s)
            self._save_state()
            statuses = {t: self.state["tasks"][t]["status"] for t in self.dag.order}
            return 0 if all(s in TERMINAL for s in statuses.values()) else 4
        finally:
            for lk in getattr(self, "_task_locks", {}).values():
                try:
                    lk.release()
                except Exception:
                    pass
            self.release_root_lock()


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description="Hy-MT3 R48/R49 CPU/GPU Task DAG scheduler")
    p.add_argument("--root", default=os.path.expanduser("~/.cache/mt-pruning/r48-r49-v1"))
    p.add_argument("--dag", default=None)
    p.add_argument("--runner", default=str(Path(__file__).with_name("node_runner.py")))
    p.add_argument("--cpu-workers", type=int, default=2)
    p.add_argument("--gpu-workers", type=int, default=1)
    p.add_argument("--nice", type=int, default=15)
    p.add_argument("--poll", type=float, default=1.0)
    p.add_argument("--once", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--reset-task", default=None, help="reset a FAILED/HOLD/BLOCKED task to PENDING (new attempt)")
    p.add_argument("--reset-tasks", default=None, help="comma-separated tasks to reset in one locked operation")
    a = p.parse_args(argv)
    dag_path = Path(a.dag) if a.dag else Path(__file__).resolve().parent.parent / DEFAULT_DAG_NAME
    sch = Scheduler(Path(a.root), dag_path, Path(a.runner), a.cpu_workers, a.gpu_workers,
                    dry_run=a.dry_run, nice_cpu=a.nice, poll_s=a.poll)
    reset_tasks = []
    if a.reset_task:
        reset_tasks.append(a.reset_task)
    if a.reset_tasks:
        reset_tasks.extend(t.strip() for t in a.reset_tasks.split(",") if t.strip())
    if reset_tasks:
        sch.root_lock = FileLock(sch.locks_dir / "root.lock")
        if not sch.root_lock.acquire(blocking=False):
            print("LOCK_CONFLICT", file=sys.stderr); return 3
        try:
            for tid in reset_tasks:
                if tid not in sch.state["tasks"]:
                    print("UNKNOWN_TASK " + tid, file=sys.stderr); return 2
                rec = sch.state["tasks"][tid]
                if rec.get("status") in TERMINAL:
                    print("REFUSE_RESET_TERMINAL " + tid, file=sys.stderr); return 2
                previous_attempt = int(rec.get("attempt", 0))
                receipt_path = sch.receipts_dir / f"{tid}.json"
                previous_receipt = sch._read_receipt(tid)
                if previous_receipt:
                    archived = sch.receipts_dir / f"{tid}.before-reset-attempt-{previous_attempt}.json"
                    atomic_write_json(archived, previous_receipt)
                    receipt_path.unlink(missing_ok=True)
                rec["status"] = "PENDING"; rec["attempt"] = previous_attempt + 1
                rec["updated"] = now_utc(); rec["note"] = "manual reset; previous receipt archived"
                rec["auto_blocked"] = False
                rec.pop("gate_evidence", None)
            sch._save_state()
        finally:
            sch.release_root_lock()
        return 0
    try:
        return sch.run(once=a.once)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
