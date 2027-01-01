#!/usr/bin/env python3
"""Node runner for the Hy-MT3 R48/R49 DAG.

Invoked by scheduler.py once per node attempt:
  python node_runner.py --task R48C01 --root ~/.cache/mt-pruning/r48-r49-v1 --attempt 1

Writes attempt-local artifacts, then an atomic result.json consumed by the scheduler.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scheduler as S  # noqa: E402
import common as C  # noqa: E402


class Ctx:
    def __init__(self, task, root, attempt, dag_path):
        self.task = task
        self.root = Path(root)
        self.attempt = attempt
        self.dag_path = Path(dag_path)
        dag = C.read_json(self.dag_path, {}) or {}
        task_spec = next((t for t in dag.get("tasks", []) if t.get("id") == task), {})
        self.queue = task_spec.get("queue", "CPU")
        self.attempt_dir = self.root / "tasks" / task / f"attempt-{attempt}"
        self.attempt_dir.mkdir(parents=True, exist_ok=True)
        self.code_dir = HERE
        self.artifacts = {}
        self.metrics = {}
        self.log_path = self.attempt_dir / "node.log"

    def log(self, *a):
        s = " ".join(str(x) for x in a)
        print(f"[{self.task}] {s}", flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    def path(self, name):
        return self.attempt_dir / name

    def write_json(self, name, obj):
        sha = C.write_json_atomic(self.attempt_dir / name, obj)
        self.artifacts[name] = sha
        return sha

    def write_text(self, name, text):
        sha = C.write_text_atomic(self.attempt_dir / name, text)
        self.artifacts[name] = sha
        return sha

    def register_file(self, name, path=None):
        p = Path(path) if path else self.path(name)
        sha = C.sha256_file(p)
        try:
            rel = str(p.relative_to(self.attempt_dir))
        except Exception:
            rel = name
        self.artifacts[rel] = sha
        return sha

    def prev_attempt_dir(self):
        for a in range(self.attempt - 1, 0, -1):
            d = self.root / "tasks" / self.task / f"attempt-{a}"
            if d.is_dir():
                return d
        return None

    def copy_previous(self, patterns):
        """Copy resumable partial files from earlier attempt directories."""
        copied = []
        for a in range(self.attempt - 1, 0, -1):
            d = self.root / "tasks" / self.task / f"attempt-{a}"
            if not d.is_dir():
                continue
            for pat in patterns:
                for src in d.glob(pat):
                    if src.is_file() and not self.path(src.name).exists():
                        shutil.copy2(src, self.path(src.name))
                        copied.append(src.name)
        return copied

    def done_artifact(self, task_id, name):
        """Return the artifact path from a DONE task's latest receipt, or None."""
        rcpt = C.read_json(self.root / "receipts" / f"{task_id}.json")
        if not rcpt or rcpt.get("status") != "DONE":
            return None
        adir = rcpt.get("attempt_dir")
        if not adir:
            return None
        p = Path(adir) / name
        return p if p.is_file() else None

    def done_json(self, task_id, name):
        p = self.done_artifact(task_id, name)
        if p is None:
            raise FileNotFoundError(f"required upstream artifact missing: {task_id}/{name}")
        return C.read_json(p)

    def prior_status(self, task_id):
        rcpt = C.read_json(self.root / "receipts" / f"{task_id}.json")
        return rcpt.get("status") if rcpt else None

    def env_facts(self):
        facts = {"python": platform.python_version(), "platform": platform.platform(),
                 "task": self.task, "attempt": self.attempt, "pid": os.getpid(), "queue": self.queue,
                 "time_utc": C.now_utc(), "plan_sha": C.PLAN_SHA, "planning_branch": C.PLANNING_BRANCH,
                 "code_dir": str(self.code_dir), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
        try:
            facts["torch"] = importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            facts["torch"] = None
        if self.queue == "GPU":
            try:
                import torch
                facts.update({"cuda_available": torch.cuda.is_available(), "cuda_probed": True})
                if torch.cuda.is_available():
                    facts["gpu"] = torch.cuda.get_device_name(0)
            except Exception as exc:
                facts["cuda_probe_error"] = str(exc)
        else:
            facts["cuda_probed"] = False
        return facts


def dispatch(task, ctx):
    if task.startswith("R48"):
        import handlers_r48
        fn = getattr(handlers_r48, "task_" + task, None)
    else:
        import handlers_r49
        fn = getattr(handlers_r49, "task_" + task, None)
    if fn is None:
        raise NotImplementedError("handler missing for " + task)
    return fn(ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--attempt", type=int, required=True)
    ap.add_argument("--dag", default=str(HERE.parent / "hy-mt3-r48-r49-dag.json"))
    a = ap.parse_args()
    root = Path(a.root)
    locks = root / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    lk = S.FileLock(locks / f"task-{a.task}.lock")
    if not lk.acquire(blocking=False):
        print(f"DUPLICATE_START {a.task} (task lock held)", file=sys.stderr)
        return 2
    ctx = Ctx(a.task, root, a.attempt, a.dag)
    started = time.time()
    status, note, err, retry = "FAILED", "", None, False
    try:
        ctx.log("START", json.dumps(ctx.env_facts(), ensure_ascii=False))
        out = dispatch(a.task, ctx)
        if not isinstance(out, dict):
            raise TypeError("handler result must be a dict with an explicit valid status")
        status = out.get("status")
        if status not in S.RESULT_STATUSES:
            status = "FAILED"
            note = f"invalid handler status: {out.get('status')!r}"
            err = note
        else:
            note = out.get("note", "")
        if out.get("metrics"):
            ctx.metrics.update(out["metrics"])
        if out.get("artifacts"):
            ctx.artifacts.update(out["artifacts"])
        retry = bool(out.get("retryable_oom", False))
    except Exception as e:
        tb = traceback.format_exc()
        ctx.log("ERROR", tb)
        msg = str(e)
        is_oom = ("out of memory" in msg.lower()) or e.__class__.__name__ in ("OutOfMemoryError", "CUDAOutOfMemoryError")
        status = "FAILED"
        note = ("OOM: " if is_oom else "exception: ") + msg[:500]
        err = tb[-4000:]
        retry = is_oom
        if ctx.queue == "GPU":
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    # ensure node.log / env recorded as artifacts
    try:
        ctx.register_file("node.log")
        ctx.write_json("environment.json", ctx.env_facts())
    except Exception:
        pass
    duration = round(time.time() - started, 1)
    result = {"task": a.task, "status": status, "attempt": a.attempt, "note": note,
              "retryable_oom": retry, "artifacts": ctx.artifacts, "metrics": ctx.metrics,
              "error": err, "duration_s": duration, "pid": os.getpid(), "time_utc": C.now_utc(),
              "base_sha": C.PLAN_SHA, "r47_result_sha": (C.read_json(root / "handoff" / "A100_READY.json", {}) or {}).get("r47_result_sha")}
    C.write_json_atomic(ctx.path("result.json"), result)
    ctx.log("RESULT", status, note[:200], f"{duration}s")
    lk.release()
    return 0 if status == "DONE" else (1 if status == "FAILED" else 0)


if __name__ == "__main__":
    sys.exit(main())
