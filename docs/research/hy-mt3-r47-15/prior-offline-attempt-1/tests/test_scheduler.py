"""Scheduler tests: readiness, ordering, worker cap, mutex, receipts, gates."""
import json
import os
import time
from pathlib import Path

import pytest

import scheduler
from common import read_json

ROUND = Path(__file__).resolve().parents[1]
REAL_DAG = ROUND.parent / "hy-mt3-r47-dag.json"

MINI_DAG = {
    "schema": 1,
    "entry": "A",
    "cpu_workers": 2,
    "seeds": [47, 83, 131],
    "skip_on_negative": {"GX": ["D"]},
    "tasks": [
        {"id": "A", "round": "R", "depends": [], "name": "a", "work": "", "accept": ""},
        {"id": "B", "round": "R", "depends": ["A"], "name": "b", "work": "", "accept": ""},
        {"id": "C", "round": "R", "depends": ["A"], "name": "c", "work": "", "accept": ""},
        {"id": "D", "round": "R", "depends": ["A"], "name": "d", "work": "", "accept": ""},
        {"id": "E", "round": "R", "depends": ["B", "C"], "name": "e", "work": "", "accept": ""},
    ],
}


class Env:
    def __init__(self, tmp_path, dag_path, monkeypatch):
        monkeypatch.setenv("R47_SCHED_LOCK", str(tmp_path / "sched.lock"))
        self.state = tmp_path / "state.json"
        self.progress = tmp_path / "progress.jsonl"
        self.dag_path = dag_path
        self.tmp = tmp_path

    def run(self, *args):
        return scheduler.main(["--dag", str(self.dag_path),
                               "--state", str(self.state),
                               "--progress", str(self.progress), *args])

    def receipts(self):
        if not self.progress.exists():
            return []
        return [json.loads(l) for l in
                self.progress.read_text(encoding="utf-8").splitlines() if l.strip()]

    def set_gate(self, gate, value):
        st = read_json(self.state)
        st["gates"][gate] = value
        from common import write_json
        write_json(self.state, st)

    def set_estimates(self, est):
        st = read_json(self.state)
        st["estimates"] = est
        from common import write_json
        write_json(self.state, st)


@pytest.fixture()
def mini(tmp_path, monkeypatch):
    dag = tmp_path / "mini.json"
    dag.write_text(json.dumps(MINI_DAG), encoding="utf-8")
    env = Env(tmp_path, dag, monkeypatch)
    assert env.run("init") == 0
    return env


def test_init_entry_ready_and_receipt(mini):
    st = read_json(mini.state)
    assert len(st["tasks"]) == 5
    assert st["tasks"]["A"]["status"] == "READY"
    assert st["tasks"]["B"]["status"] == "LOCKED"
    recs = mini.receipts()
    assert recs and recs[0]["event"] == "init" and recs[0]["state_sha256"]


def test_plan_claims_entry_only(mini):
    plan = scheduler.plan(json.loads(mini.dag_path.read_text(encoding="utf-8")),
                          read_json(mini.state), 2)
    assert plan["claimed"] == ["A"]
    assert plan["waiting"] == []
    assert plan["workers_max"] == 2


def test_done_unlocks_and_order_is_est_desc_then_id_asc(mini):
    mini.set_estimates({"B": 10, "C": 100, "D": 5})
    assert mini.run("release", "A", "--status", "DONE") == 0
    plan = scheduler.plan(json.loads(mini.dag_path.read_text(encoding="utf-8")),
                          read_json(mini.state), 2)
    assert plan["order"] == ["C", "B", "D"]
    assert plan["claimed"] == ["C", "B"]
    assert plan["waiting"] == ["D"]


def test_worker_cap_blocks_third_claim(mini):
    mini.set_estimates({"B": 10, "C": 100, "D": 5})
    mini.run("release", "A", "--status", "DONE")
    assert mini.run("claim", "C") == 0
    assert mini.run("claim", "B") == 0
    assert mini.run("claim", "D") == 5  # 2 workers already busy
    st = read_json(mini.state)
    assert st["tasks"]["D"]["status"] == "LOCKED" or st["tasks"]["D"]["status"] == "READY"
    assert sum(1 for s in st["tasks"].values()
               if s["status"] == "IN_PROGRESS") == 2


def test_blocked_status_does_not_unlock(mini):
    mini.run("release", "A", "--status", "BLOCKED",
             "--blocked-on", "private_package:x")
    plan = scheduler.plan(json.loads(mini.dag_path.read_text(encoding="utf-8")),
                          read_json(mini.state), 2)
    assert plan["claimed"] == ["A"]  # A is still ready (not terminal)
    st = read_json(mini.state)
    assert st["tasks"]["A"]["status"] == "BLOCKED"
    assert st["tasks"]["A"]["blocked_on"] == ["private_package:x"]
    assert "B" in plan["blocked_or_locked"]


def test_hold_does_not_unlock(mini):
    mini.run("release", "A", "--status", "HOLD")
    st = read_json(mini.state)
    assert st["tasks"]["B"]["status"] == "LOCKED"


def test_skipped_unlocks_dependents_via_gate(mini):
    mini.run("release", "A", "--status", "DONE")
    mini.set_gate("GX", "NEGATIVE")
    plan = scheduler.plan(json.loads(mini.dag_path.read_text(encoding="utf-8")),
                          read_json(mini.state), 2)
    assert "D" not in plan["order"], "gate-negative task must leave the queue"
    assert plan["claimed"] == ["B", "C"]
    # persist via claim on B (applies gate skips under the lock)
    assert mini.run("claim", "B") == 0
    st = read_json(mini.state)
    assert st["tasks"]["D"]["status"] == "SKIPPED"
    assert "NEGATIVE" in st["tasks"]["D"]["reason"]
    # E depends on B and C; D skipped does not satisfy E
    plan2 = scheduler.plan(json.loads(mini.dag_path.read_text(encoding="utf-8")),
                           read_json(mini.state), 2)
    assert plan2["claimed"] == ["C"]
    mini.run("release", "C", "--status", "DONE")
    mini.run("release", "B", "--status", "DONE")
    plan3 = scheduler.plan(json.loads(mini.dag_path.read_text(encoding="utf-8")),
                           read_json(mini.state), 2)
    assert plan3["claimed"] == ["E"]


def test_claim_records_receipt_and_priority(mini):
    assert mini.run("claim", "A") == 0
    st = read_json(mini.state)
    assert st["tasks"]["A"]["status"] == "IN_PROGRESS"
    recs = mini.receipts()
    claim = [r for r in recs if r["event"] == "claim"][-1]
    assert claim["task"] == "A" and "priority" in claim
    assert mini.run("claim", "A") == 3  # already in progress


def test_mutex_rejects_second_claimant(mini, monkeypatch):
    lock = mini.tmp / "sched.lock"
    lock.write_text('{"pid":1,"ts":0}', encoding="utf-8")
    assert mini.run("claim", "A") == 4
    # stale lock is reclaimed
    old = time.time() - 7200
    os.utime(lock, (old, old))
    assert mini.run("claim", "A") == 0


def test_release_writes_artifact_hashes(mini, tmp_path):
    art = tmp_path / "artifact.json"
    art.write_text("{}", encoding="utf-8")
    from common import sha256_file
    assert mini.run("release", "A", "--status", "DONE",
                    "--artifact", f"fit={art}") == 0
    st = read_json(mini.state)
    assert st["tasks"]["A"]["artifacts"]["fit"]["sha256"] == sha256_file(art)
    rec = [r for r in mini.receipts() if r["event"] == "release"][-1]
    assert rec["artifacts"]["fit"]["sha256"] == sha256_file(art)


def test_real_dag_init_and_entry(tmp_path, monkeypatch):
    dag = tmp_path / "real.json"
    dag.write_text(REAL_DAG.read_text(encoding="utf-8"), encoding="utf-8")
    env = Env(tmp_path, dag, monkeypatch)
    assert env.run("init") == 0
    st = read_json(env.state)
    assert len(st["tasks"]) == 24
    assert st["tasks"]["A77"]["status"] == "READY"
    assert all(s["status"] == "LOCKED" for k, s in st["tasks"].items() if k != "A77")
    plan = scheduler.plan(json.loads(dag.read_text(encoding="utf-8")), st, 2)
    assert plan["claimed"] == ["A77"]
