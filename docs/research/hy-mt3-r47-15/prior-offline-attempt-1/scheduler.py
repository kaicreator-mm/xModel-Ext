"""Deterministic local CPU scheduler for the R47.15 task DAG.

Rules (hy-mt3-r47-agent.md §2 and hy-mt3-r47-dag.json):
  * dependency unlock only on DONE or explicitly SKIPPED-by-gate;
    BLOCKED / HOLD / IN_PROGRESS never unlock dependents;
  * ready tasks ordered by estimated duration DESCENDING, then id ASCENDING;
  * at most ``cpu_workers`` (2) concurrent workers, low priority (nice 15
    where supported; recorded as unsupported elsewhere — no silent claim);
  * single-writer mutex file with stale detection around a claim window;
  * every transition appended atomically to the private progress.jsonl;
  * gate negatives (G16/G19) apply the DAG ``skip_on_negative`` table.

No model, no network, no credentials. State transitions are pure local files.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from common import (ROUND, append_receipt, canonical_json, read_json,
                    sha256_file, write_json)

HERE = Path(__file__).resolve().parent
DEFAULT_DAG = HERE.parent / "hy-mt3-r47-dag.json"
DEFAULT_STATE = HERE / "state.json"
DEFAULT_PROGRESS = HERE / "progress.jsonl"
TERMINAL = {"DONE", "SKIPPED"}
LOW_PRIORITY_NICE = 15


def lock_file() -> Path:
    return Path(os.environ.get("R47_SCHED_LOCK", str(HERE / "scheduler.lock")))


def ready_tasks(dag: dict, state: dict) -> list[dict]:
    """Ready = not terminal, not claimed, all deps DONE/SKIPPED."""
    st = state["tasks"]
    out = []
    for t in dag["tasks"]:
        s = st.get(t["id"], {})
        if s.get("status") in TERMINAL or s.get("status") == "IN_PROGRESS":
            continue
        deps = t.get("depends", [])
        if all(st.get(d, {}).get("status") in TERMINAL for d in deps):
            out.append(t)
    est = state.get("estimates", {})
    out.sort(key=lambda t: (-est.get(t["id"], 0), t["id"]))
    return out


def apply_gate_skips(dag: dict, state: dict) -> list[str]:
    """Apply skip_on_negative when a recorded gate is NEGATIVE. Returns changed ids."""
    changed = []
    gates = state.get("gates", {})
    for gate, task_ids in dag.get("skip_on_negative", {}).items():
        if gates.get(gate) != "NEGATIVE":
            continue
        for tid in task_ids:
            cur = state["tasks"].get(tid, {}).get("status")
            if cur not in TERMINAL:
                state["tasks"][tid] = {
                    "status": "SKIPPED",
                    "reason": f"gate {gate} NEGATIVE (skip_on_negative)",
                    "by": "scheduler",
                }
                changed.append(tid)
    return changed


def init_state(dag: dict) -> dict:
    tasks = {}
    for t in dag["tasks"]:
        tasks[t["id"]] = {
            "status": "READY" if not t.get("depends") else "LOCKED",
            "depends": t.get("depends", []),
            "round": t.get("round"),
        }
    tasks[dag["entry"]]["status"] = "READY"
    return dict(schema=1, round=ROUND, base_sha=None, gates={}, estimates={},
                tasks=tasks, parallel_work=[])


def acquire_lock(stale_sec: int = 3600) -> dict | None:
    payload = {"pid": os.getpid(), "ts": time.time(), "host": os.uname().nodename
               if hasattr(os, "uname") else "windows"}
    for _ in range(2):
        try:
            fd = os.open(lock_file(), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(canonical_json(payload))
            return payload
        except FileExistsError:
            try:
                age = time.time() - lock_file().stat().st_mtime
            except OSError:
                continue
            if age > stale_sec:
                lock_file().unlink(missing_ok=True)
                continue
            return None
    return None


def release_lock() -> None:
    lock_file().unlink(missing_ok=True)


def apply_low_priority() -> str:
    if hasattr(os, "nice"):
        try:
            os.nice(LOW_PRIORITY_NICE)
            return f"nice+{LOW_PRIORITY_NICE}"
        except OSError as e:
            return f"nice_failed:{e.__class__.__name__}"
    return "priority_not_supported_on_platform"


def plan(dag: dict, state: dict, workers: int) -> dict:
    apply_gate_skips(dag, state)
    ready = ready_tasks(dag, state)
    max_w = min(workers, dag.get("cpu_workers", 2))
    claimed = ready[:max_w]
    waiting = ready[max_w:]
    return {
        "round": state.get("round"),
        "workers_max": max_w,
        "claimed": [t["id"] for t in claimed],
        "waiting": [t["id"] for t in waiting],
        "order": [t["id"] for t in ready],
        "blocked_or_locked": sorted(
            t["id"] for t in dag["tasks"]
            if state["tasks"].get(t["id"], {}).get("status") not in TERMINAL
            and t["id"] not in {r["id"] for r in ready}),
        "estimates": state.get("estimates", {}),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R47.15 deterministic local scheduler")
    ap.add_argument("--dag", default=str(DEFAULT_DAG))
    ap.add_argument("--state", default=str(DEFAULT_STATE))
    ap.add_argument("--progress", default=str(DEFAULT_PROGRESS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--stale-sec", type=int, default=3600)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="create state.json from the DAG")
    sub.add_parser("plan", help="print the ready plan without claiming")
    p_claim = sub.add_parser("claim", help="claim one ready task")
    p_claim.add_argument("task")
    p_release = sub.add_parser("release", help="record a task transition")
    p_release.add_argument("task")
    p_release.add_argument("--status", required=True,
                           choices=["DONE", "BLOCKED", "HOLD", "READY", "LOCKED", "SKIPPED"])
    p_release.add_argument("--reason", default="")
    p_release.add_argument("--blocked-on", action="append", default=[])
    p_release.add_argument("--artifact", action="append", default=[],
                           metavar="NAME=PATH", help="record sha256 of an artifact")
    sub.add_parser("status", help="dump status counts")
    args = ap.parse_args(argv)

    dag = read_json(args.dag)
    state_path = Path(args.state)

    if args.cmd == "init":
        if state_path.exists():
            print(f"refusing to overwrite existing {state_path}", file=sys.stderr)
            return 2
        state = init_state(dag)
        write_json(state_path, state)
        append_receipt(args.progress, dict(ts=time.time(), event="init",
                                           state_sha256=sha256_file(state_path),
                                           round=state["round"]))
        print(json.dumps({"init": True, "tasks": len(state["tasks"])}, indent=1))
        return 0

    if not state_path.exists():
        print(f"missing state {state_path}; run init first", file=sys.stderr)
        return 2
    state = read_json(state_path)

    if args.cmd == "plan":
        print(json.dumps(plan(dag, state, args.workers), ensure_ascii=False, indent=1))
        return 0

    if args.cmd == "status":
        counts: dict[str, int] = {}
        for s in state["tasks"].values():
            counts[s["status"]] = counts.get(s["status"], 0) + 1
        print(json.dumps({"counts": counts, "gates": state.get("gates", {}),
                          "round": state.get("round")}, ensure_ascii=False, indent=1))
        return 0

    if args.cmd == "claim":
        lock = acquire_lock(args.stale_sec)
        if lock is None:
            print(json.dumps({"claimed": None, "reason": "scheduler_locked"}),
                  file=sys.stderr)
            return 4
        try:
            # read-modify-write only under the mutex
            state = read_json(state_path)
            changed = apply_gate_skips(dag, state)
            if changed:
                write_json(state_path, state)
            ready = ready_tasks(dag, state)
            if args.task not in {t["id"] for t in ready}:
                print(json.dumps({"claimed": None, "reason": "not_ready",
                                  "ready": [t["id"] for t in ready],
                                  "gate_skips": changed},
                                 ensure_ascii=False), file=sys.stderr)
                return 3
            max_w = min(args.workers, dag.get("cpu_workers", 2))
            in_progress = [i for i, s in state["tasks"].items()
                           if s.get("status") == "IN_PROGRESS"]
            if len(in_progress) >= max_w:
                print(json.dumps({"claimed": None, "reason": "worker_cap",
                                  "in_progress": in_progress, "max": max_w},
                                 ensure_ascii=False), file=sys.stderr)
                return 5
            prio = apply_low_priority()
            state["tasks"][args.task]["status"] = "IN_PROGRESS"
            state["tasks"][args.task]["claimed_at"] = time.time()
            write_json(state_path, state)
            append_receipt(args.progress, dict(ts=time.time(), event="claim",
                                               task=args.task, priority=prio,
                                               lock=lock, changed_by_gate=changed))
            print(json.dumps({"claimed": args.task, "priority": prio,
                              "gate_skips": changed}, ensure_ascii=False))
            return 0
        finally:
            release_lock()

    if args.cmd == "release":
        lock = acquire_lock(args.stale_sec)
        if lock is None:
            print(json.dumps({"released": None, "reason": "scheduler_locked"}),
                  file=sys.stderr)
            return 4
        try:
            state = read_json(state_path)
            if args.task not in state["tasks"]:
                print(f"unknown task {args.task}", file=sys.stderr)
                return 2
            artifacts = {}
            for spec in args.artifact:
                name, _, path = spec.partition("=")
                artifacts[name] = {"path": path, "sha256": sha256_file(path)}
            rec = {"status": args.status, "reason": args.reason}
            if args.blocked_on:
                rec["blocked_on"] = args.blocked_on
            if artifacts:
                rec["artifacts"] = artifacts
            rec["updated_at"] = time.time()
            state["tasks"][args.task].update(rec)
            write_json(state_path, state)
            append_receipt(args.progress, dict(ts=time.time(), event="release",
                                               task=args.task,
                                               status=args.status,
                                               reason=args.reason,
                                               blocked_on=args.blocked_on,
                                               artifacts=artifacts))
            print(json.dumps({"released": args.task, "status": args.status},
                             ensure_ascii=False))
            return 0
        finally:
            release_lock()

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
