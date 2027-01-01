#!/usr/bin/env python3
"""Safe-node-boundary recovery for the Hy-MT3 R48/R49 scheduler.

The previous restorer waited for the whole scheduler to exit, which meant
waiting for every remaining R49 GPU task.  This recovery pauses the scheduler
process (SIGSTOP) so it cannot dispatch another node, lets the currently
running child node finish naturally (no experiment is interrupted), adopts the
child's result.json file, resets only the requested failed tasks, and starts
exactly one new scheduler (using the updated code directory) after verifying
the root lock is free.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
from scheduler import FileLock, read_json, now_utc, pid_alive  # noqa: E402

SIGSTOP = getattr(signal, "SIGSTOP", None)
SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)


def read_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
        return raw.replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


def is_scheduler_pid(pid: int, root: Path | None = None) -> bool:
    cmd = read_cmdline(pid)
    if "scheduler.py" not in cmd:
        return False
    if root is not None and str(root) not in cmd:
        return False
    return True


def running_task_pids(state_path: Path):
    state = read_json(state_path, {}) or {}
    out = []
    for tid, rec in (state.get("tasks") or {}).items():
        if not isinstance(rec, dict) or rec.get("status") != "RUNNING":
            continue
        try:
            pid = int(rec.get("pid", 0) or 0)
        except (TypeError, ValueError):
            pid = 0
        if pid > 0:
            out.append({"task": tid, "pid": pid, "attempt": rec.get("attempt")})
    return out


def stop_scheduler_at_boundary(old_pid: int, state_path: Path, *, timeout_s: float = 12 * 3600,
                               poll_s: float = 2.0, kill_fn=os.kill, alive_fn=pid_alive,
                               wait_children: bool = True):
    """SIGSTOP the scheduler, optionally wait for running child nodes, then kill it.

    With wait_children=False the old scheduler is stopped and killed while a
    child node keeps running; the new scheduler takes over via orphan-result
    reconciliation (CPU work proceeds, GPU work stays queued by the live lease
    until the child finishes).
    """
    events = []
    paused = False
    if old_pid and alive_fn(old_pid):
        if SIGSTOP is not None:
            kill_fn(old_pid, SIGSTOP)
            paused = True
            events.append({"event": "scheduler_sigstop", "pid": old_pid, "time_utc": now_utc()})
        else:
            events.append({"event": "scheduler_pause_not_supported", "pid": old_pid, "time_utc": now_utc()})
    waited = {}
    if wait_children:
        deadline = time.time() + timeout_s
        while True:
            tasks = running_task_pids(state_path)
            alive = [t for t in tasks if alive_fn(t["pid"])]
            if not alive:
                break
            if time.time() > deadline:
                raise TimeoutError("running child did not finish within timeout: " +
                                   ",".join(f"{t['task']}:{t['pid']}" for t in alive))
            time.sleep(poll_s)
        waited = {t["task"]: t for t in running_task_pids(state_path)}
        events.append({"event": "boundary_children_finished", "waited": waited, "time_utc": now_utc()})
    else:
        still_running = [t for t in running_task_pids(state_path) if alive_fn(t["pid"])]
        waited = {t["task"]: t for t in still_running}
        events.append({"event": "takeover_while_running", "running": still_running, "time_utc": now_utc()})
    if old_pid and alive_fn(old_pid):
        kill_fn(old_pid, SIGKILL)
        for _ in range(100):
            if not alive_fn(old_pid):
                break
            time.sleep(0.05)
        if alive_fn(old_pid):
            raise RuntimeError(f"old scheduler {old_pid} still alive after SIGKILL")
        events.append({"event": "scheduler_killed_at_boundary", "pid": old_pid, "time_utc": now_utc()})
    return {"paused": paused, "waited_children": waited, "events": events}


def wait_root_lock_free(root: Path, timeout_s: float = 60.0):
    root = Path(root)
    deadline = time.time() + timeout_s
    lock_path = root / "locks" / "root.lock"
    while True:
        lock = FileLock(lock_path)
        if lock.acquire(blocking=False):
            lock.release()
            return True
        if time.time() > deadline:
            return False
        time.sleep(0.2)


def reset_tasks(root: Path, code_dir: Path, reset_csv: str, python_bin: str):
    code_dir = Path(code_dir)
    cmd = [python_bin, str(code_dir / "scheduler.py"), "--root", str(root),
           "--dag", str(code_dir / "hy-mt3-r48-r49-dag.json"),
           "--runner", str(code_dir / "node_runner.py"), "--reset-tasks", reset_csv]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return {"returncode": proc.returncode, "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-2000:], "cmd": cmd}


def start_new_scheduler(root: Path, code_dir: Path, python_bin: str, log_path: Path,
                        cpu_workers: int = 2, gpu_workers: int = 1, poll_s: float = 2.0):
    code_dir = Path(code_dir)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "ab")
    cmd = [python_bin, str(code_dir / "scheduler.py"), "--root", str(root),
           "--dag", str(code_dir / "hy-mt3-r48-r49-dag.json"),
           "--runner", str(code_dir / "node_runner.py"),
           "--cpu-workers", str(cpu_workers), "--gpu-workers", str(gpu_workers),
           "--poll", str(poll_s)]
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True, cwd=str(root))
    return proc, cmd


def main(argv=None):
    p = argparse.ArgumentParser(description="Safe-node-boundary scheduler recovery")
    p.add_argument("--root", required=True)
    p.add_argument("--old-scheduler-pid", type=int, default=0)
    p.add_argument("--reset-tasks", default="")
    p.add_argument("--code-dir", required=True, help="deployed updated code directory")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--log", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--wait-seconds", type=float, default=10.0,
                   help="post-start observation window to verify the new scheduler is alive")
    p.add_argument("--timeout-seconds", type=float, default=12 * 3600)
    p.add_argument("--takeover-running", action="store_true",
                   help="do not wait for running child nodes; new scheduler adopts their result when they exit")
    a = p.parse_args(argv)
    root = Path(a.root)
    code_dir = Path(a.code_dir)
    out_path = Path(a.out) if a.out else root / "ops" / "recovery-result.json"
    log_path = Path(a.log) if a.log else root / "scheduler-r3-recovery.log"
    started = now_utc()
    result = {"schema": "hy-mt3-r48-r49-recovery-v2",
              "mode": "safe_node_boundary_takeover_running" if a.takeover_running else "safe_node_boundary",
              "started_at_utc": started, "root": str(root), "code_dir": str(code_dir),
              "old_scheduler_pid": a.old_scheduler_pid,
              "old_scheduler_was_valid": bool(a.old_scheduler_pid and is_scheduler_pid(a.old_scheduler_pid, root)),
              "takeover_running": bool(a.takeover_running),
              "reset_tasks_requested": [t for t in a.reset_tasks.split(",") if t.strip()]}
    try:
        before_state = read_json(root / "state.json", {}) or {}
        result["status_before"] = {t: (r or {}).get("status") for t, r in (before_state.get("tasks") or {}).items()}
        boundary = stop_scheduler_at_boundary(a.old_scheduler_pid, root / "state.json",
                                              timeout_s=a.timeout_seconds,
                                              wait_children=not a.takeover_running)
        result["boundary"] = boundary
        if not wait_root_lock_free(root, timeout_s=60):
            raise RuntimeError("root.lock still held after old scheduler stop")
        result["root_lock_free"] = True
        reset_report = None
        if result["reset_tasks_requested"]:
            reset_report = reset_tasks(root, code_dir, ",".join(result["reset_tasks_requested"]), a.python)
            result["reset"] = reset_report
            if reset_report["returncode"] != 0:
                raise RuntimeError("reset failed: " + reset_report["stderr"])
        proc, cmd = start_new_scheduler(root, code_dir, a.python, log_path)
        result["new_scheduler_pid"] = proc.pid
        result["new_scheduler_cmd"] = cmd
        result["log"] = str(log_path)
        deadline = time.time() + max(1.0, a.wait_seconds)
        owner = {}
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"new scheduler exited early rc={proc.returncode}")
            owner = read_json(root / "locks" / "root.owner.json", {}) or {}
            if int(owner.get("pid", 0) or 0) == proc.pid:
                break
            time.sleep(0.2)
        if int(owner.get("pid", 0) or 0) != proc.pid:
            raise RuntimeError("new scheduler did not acquire root lock")
        time.sleep(max(0.1, a.wait_seconds))
        if proc.poll() is not None:
            raise RuntimeError(f"new scheduler exited during observation rc={proc.returncode}")
        state_after = read_json(root / "state.json", {}) or {}
        result["post_start"] = {
            "alive": pid_alive(proc.pid),
            "root_owner_pid": owner.get("pid"),
            "statuses": {t: (r or {}).get("status") for t, r in (state_after.get("tasks") or {}).items()},
            "receipts_present": {t: (root / "receipts" / f"{t}.json").is_file()
                                 for t in [x for x in ("R48G03", "R48G06", "R48C01")]},
        }
        result["code_sha"] = (code_dir / "CODE_SHA").read_text().strip() if (code_dir / "CODE_SHA").is_file() else None
        result["status"] = "STARTED"
    except Exception as exc:
        result["status"] = "FAILED"
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["finished_at_utc"] = now_utc()
    C.write_json_atomic(out_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result["status"] == "STARTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
