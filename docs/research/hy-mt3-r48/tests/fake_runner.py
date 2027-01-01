#!/usr/bin/env python3
"""Fake node runner used by scheduler unit tests. Behaviour driven by FAKE_PLAN env JSON."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scheduler import FileLock, atomic_write_json, read_json, append_jsonl  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--attempt", type=int, required=True)
    p.add_argument("--dag", default=None)
    a = p.parse_args()
    root = Path(a.root)
    plan = json.loads(Path(os.environ["FAKE_PLAN"]).read_text(encoding="utf-8"))
    cfg = plan.get(a.task, {})
    # duplicate-start guard: runner owns locks/runner-<task>.lock
    lk = FileLock(root / "locks" / f"runner-{a.task}.lock")
    if not lk.acquire(blocking=False):
        print("DUPLICATE_START", a.task, file=sys.stderr)
        return 2
    try:
        log = root / "executions.log"
        append_jsonl(log, {"task": a.task, "attempt": a.attempt, "pid": os.getpid(), "t": time.time(),
                           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                           "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                           "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                           "test_marker": os.environ.get("R48R49_TEST_CHILD")})
        sleep_s = cfg.get("sleep", 0.05)
        if cfg.get("hold_lock_file"):
            # hold long enough for another process to collide
            time.sleep(sleep_s)
        time.sleep(sleep_s)
        adir = root / "tasks" / a.task / f"attempt-{a.attempt}"
        adir.mkdir(parents=True, exist_ok=True)
        # resume test: append one unit to a checkpoint/partial if configured
        if cfg.get("resume_mode"):
            ckpt = adir / "checkpoint.json"
            done = read_json(ckpt, {"completed": 0})["completed"]
            # simulate crash before writing final result on first attempt when crash_once is set and no marker
            marker = root / "locks" / f"crashed-{a.task}"
            if cfg.get("crash_once") and not marker.exists():
                marker.write_text("1")
                print("simulated crash after partial", flush=True)
                # leave partial + checkpoint; exit without result
                atomic_write_json(adir / "partial.json", {"done": done})
                return 9
            atomic_write_json(ckpt, {"completed": done + 1})
            cfg = {**cfg, "status": "DONE", "note": f"resumed at {done} then completed {done + 1}"}
        status = cfg.get("status", "DONE")
        if cfg.get("oom_attempts") and a.attempt <= cfg["oom_attempts"]:
            status = "FAILED"
            retry = True
            note = "CUDA out of memory simulated"
        else:
            retry = cfg.get("retryable_oom", False)
            note = cfg.get("note", "ok")
        if status == "DONE" and cfg.get("write_artifact", True):
            (adir / cfg.get("artifact", "out.txt")).write_text("artifact-" + a.task, encoding="utf-8")
        result = {"task": a.task, "status": status, "attempt": a.attempt, "note": note,
                  "retryable_oom": bool(retry), "artifacts": {}, "metrics": {"sleep": sleep_s},
                  "resume": bool(cfg.get("resume_mode"))}
        atomic_write_json(adir / "result.json", result)
        print("done", a.task, status, flush=True)
        return 0 if status == "DONE" else 1
    finally:
        lk.release()


if __name__ == "__main__":
    sys.exit(main())
