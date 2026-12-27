"""R6 07B queue, device lease and recovery tests (job + deviceUUID -> leaseGeneration).

All GPU, VRAM, process-liveness, systemd unit and SSH interactions here use fake
inspectors or fake subprocess runners (shell=False argv contract). No real SSH,
nvidia-smi, GPU allocation, systemd call, signal to external processes or GitHub call
is performed. One transport-only check runs pure stdlib `python -I -` reading /proc
presence of the test process itself (no GPU or systemctl involved).
"""
import copy
import hashlib
import inspect as py_inspect
import json
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from xmodel_ext.contracts import RunSpec
from xmodel_ext.contracts.legacy import ContractError
from xmodel_ext.workflow import leases as leases_mod
from xmodel_ext.workflow.gpu_slot import (
    DEFAULT_MINIMUM_FREE_BYTES,
    guarded,
    gpu_lease,
    pressure,
    slot,
)
from xmodel_ext.workflow.leases import (
    APPROVAL_REQUIRED,
    CAPABILITY_HOLD,
    CPU_DEVICE_KEY,
    DEADLINE_WINDOW_CLOSED,
    DEPENDENCY_FAILED,
    DEPENDENCY_PENDING,
    DEVICE_MISMATCH,
    DEVICE_NOT_PRESENT,
    EXTERNAL_GPU_PROCESS,
    GPU_LEASE_ACTIVE,
    GPU_MEMORY_LOW,
    LIVE_RESOURCE_UNKNOWN,
    OLD_LEASE_PROCESS_ALIVE,
    OLD_LEASE_UNCERTAIN,
    OLD_LEASE_UNIT_ACTIVE,
    STOP_AFTER_REACHED,
    DeviceLeaseManager,
    DeviceObservation,
    LeaseUnavailable,
    SubprocessLeaseInspector,
    _child_parse_compute_apps,
    _child_parse_systemctl_show,
    build_lease_probe_script,
    build_lease_unit_action_script,
    build_pid_probe_script,
    parse_deadline,
    stale_unit_cleanup_decision,
    stop_after_reached,
)
from xmodel_ext.workflow.recovery import reconcile_device_leases, resume_interrupted_lease_job
from xmodel_ext.workflow.state import StateConflict, StateStore
from xmodel_ext.workflow.environments import (
    EnvironmentRegistry,
    EnvironmentSpec,
    SshConfigRef,
    probe_environment,
)


GPU_A = "GPU-11112222-3333-4444-5555-666677778888"
GPU_B = "GPU-AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE"
GIB = 1024**3


def _absent_unit(name):
    return {
        "name": name, "load_state": "not-found", "active_state": "inactive",
        "sub_state": "dead", "main_pid": 0, "control_group": "",
        "exec_main_status": None, "exec_start": None, "cgroup_pids": [],
    }


def _exited_leftover_unit(name, *, exit_status=0, main_pid=0, control_group="",
                          cgroup_pids=None, exec_start="/usr/bin/python train.py --arm j"):
    if cgroup_pids is None and control_group == "":
        cgroup_pids = []
    return {
        "name": name, "load_state": "loaded", "active_state": "active",
        "sub_state": "exited", "main_pid": main_pid, "control_group": control_group,
        "exec_main_status": exit_status, "exec_start": exec_start, "cgroup_pids": cgroup_pids,
    }


def _running_unit(name, pid):
    return {
        "name": name, "load_state": "loaded", "active_state": "active",
        "sub_state": "running", "main_pid": pid, "control_group": "/system.slice/" + name,
        "exec_main_status": 0, "exec_start": "/usr/bin/python train.py",
        "cgroup_pids": [pid], "main_pid_alive": True,
    }


class FakeInspector:
    """Deterministic programmable DeviceObservation inspector."""

    def __init__(self):
        self.observations = {}
        self.units = {}
        self.alive = {}
        self.default_alive = False
        self.default_free = 16 * GIB
        self.observe_calls = []
        self.cleanup_calls = []
        self.cleanup_hook = None

    def set_device(self, device_uuid, **fields):
        self.observations[device_uuid] = dict(fields)

    def observe(self, device_uuid, *, unit_names=(), pids=(), now=None):
        self.observe_calls.append((device_uuid, tuple(unit_names), tuple(pids)))
        spec = self.observations.get(device_uuid, {})
        if callable(spec):
            spec = spec(unit_names, pids, now)
        spec = dict(spec)
        free = spec.get("free_memory_bytes", self.default_free if "free_memory_bytes" not in spec else None)
        processes = spec.get("processes", [])
        alive_pids = {p: self.alive.get(p, self.default_alive) for p in pids}
        for k, v in (spec.get("alive_pids") or {}).items():
            ik = int(k) if isinstance(k, str) and str(k).isdigit() else k
            alive_pids[ik] = v
        units = {}
        for u in unit_names:
            raw = self.units.get(u, _absent_unit(u))
            uval = copy.deepcopy(raw(u) if callable(raw) else raw)
            units[u] = uval
            mp = uval.get("main_pid")
            if type(mp) is int and mp > 0 and mp not in alive_pids:
                alive_pids[mp] = uval.get("main_pid_alive",
                                          self.alive.get(mp, self.default_alive))
        for k, v in (spec.get("units") or {}).items():
            units[k] = copy.deepcopy(v)
        return DeviceObservation(
            device_uuid=spec.get("device_uuid", device_uuid),
            observed=spec.get("observed", True),
            device_present=spec.get("device_present", True),
            processes_observed=spec.get("processes_observed", True),
            free_memory_bytes=free,
            total_memory_bytes=spec.get("total_memory_bytes", 16 * GIB),
            utilization_percent=spec.get("utilization_percent"),
            processes=processes,
            alive_pids=alive_pids,
            units=units,
            server_time=spec.get("server_time"),
            server_timezone=spec.get("server_timezone"),
            server_utc_offset=spec.get("server_utc_offset"),
            detail=spec.get("detail", {}),
        )

    def process_alive(self, pid):
        return self.alive.get(pid, self.default_alive)

    def cleanup_unit(self, unit_name, *, action="stop"):
        self.cleanup_calls.append((unit_name, action))
        if self.cleanup_hook is not None:
            return self.cleanup_hook(unit_name, action)
        current = self.units.get(unit_name, _absent_unit(unit_name))
        dec = stale_unit_cleanup_decision(current, action)
        if dec["actionable"]:
            new_u = dict(current)
            new_u.update({"active_state": "inactive", "sub_state": "dead", "main_pid": 0,
                          "control_group": "", "exec_main_status": None, "cgroup_pids": []})
            self.units[unit_name] = new_u
            return {"ok": True, "performed": True, "returncode": 0, "reason": dec["reason"]}
        return {"ok": bool(dec.get("absent")), "performed": False, "returncode": None,
                "reason": dec["reason"]}


class FakeRunner:
    """runner(argv, *, input=None, timeout=None) fake for SubprocessLeaseInspector."""

    def __init__(self, handler=None):
        self.handler = handler
        self.calls = []
        self.responses = []

    def __call__(self, argv, *, input=None, timeout=None, **kwargs):
        if kwargs.get("shell"):
            raise AssertionError("shell=True forbidden in runner contract")
        raw_in = input.decode("utf-8") if isinstance(input, (bytes, bytearray)) else input
        self.calls.append({"argv": list(argv), "input": raw_in, "timeout": timeout})
        if self.handler is not None:
            return self.handler(list(argv), raw_in, timeout)
        if self.responses:
            item = self.responses.pop(0)
            if isinstance(item, Exception):
                raise item
            if callable(item):
                return item(list(argv), raw_in, timeout)
            return item
        return subprocess.CompletedProcess(list(argv), 1, stdout=b"", stderr=b"no fake response")


class R6LeaseTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "state.sqlite3"
        self.now = datetime(2026, 12, 26, 11, 0, 0, tzinfo=timezone.utc).timestamp()  # 19:00 Asia/Shanghai
        self.store = StateStore(self.path, clock=lambda: self.now)
        self.p1 = self.store.create_project("project-a", "translation")["id"]
        self.p2 = self.store.create_project("project-b", "translation")["id"]
        self.inspector = FakeInspector()
        self.mgr = DeviceLeaseManager(
            self.store, inspector=self.inspector, clock=lambda: self.now,
            server_timezone="Asia/Shanghai", default_ttl=60)

    def q(self, job_id, project=None, *, kind="gpu", device=GPU_A, **kw):
        kw.setdefault("confirmed", False)
        return self.mgr.enqueue(job_id, project or self.p1, kind=kind,
                                device_uuid=device if kind == "gpu" else kw.pop("device_uuid", None),
                                **kw)

    def acq(self, job_id, owner="w1", *, device=None, project=None, **kw):
        kw.setdefault("approve_gpu", True)
        return self.mgr.acquire(job_id, device, owner=owner, project_id=project, **kw)


class SchemaAndSerializationTests(R6LeaseTestBase):
    def test_legacy_db_snapshot_and_double_open_idempotent(self):
        legacy_path = Path(self.tmp.name) / "legacy.sqlite3"
        with closing(sqlite3.connect(legacy_path)) as db:
            db.execute("CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, domain TEXT NOT NULL)")
            db.execute("INSERT INTO projects VALUES ('old-p','Old','translation')")
            db.commit()
        store = StateStore(legacy_path)
        backup = legacy_path.with_name(legacy_path.name + ".pre-r6-leases")
        self.assertTrue(backup.is_file())
        before_hash = hashlib.sha256(backup.read_bytes()).hexdigest()
        store2 = StateStore(legacy_path)
        self.assertEqual(hashlib.sha256(backup.read_bytes()).hexdigest(), before_hash)
        self.assertEqual(store2.project("old-p")["name"], "Old")
        with closing(sqlite3.connect(legacy_path)) as db:
            names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"device_leases", "device_lease_counters", "job_queue",
                         "job_receipts", "lease_events"} <= names)

    def test_no_torch_or_os_kill_or_shell_true_in_lease_module(self):
        import ast
        src = py_inspect.getsource(leases_mod)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                    self.assertFalse(func.value.id == "os" and func.attr == "kill",
                                     "os.kill must never be used in lease manager")
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant):
                        self.assertIs(kw.value.value, False, "shell=True forbidden")
        self.assertNotIn("import torch", src)


class CrossProjectAndCpuTests(R6LeaseTestBase):
    def test_job_deviceuuid_to_leasegeneration_cross_project_same_card_serial(self):
        self.q("jA", self.p1, device=GPU_A)
        self.q("jB", self.p2, device=GPU_A)
        g1 = self.acq("jA", owner="wA")
        self.assertEqual(g1.lease_generation, 1)
        self.assertEqual(g1.leaseGeneration, 1)
        self.assertEqual(g1["leaseGeneration"], 1)
        self.assertEqual(g1.device_uuid, GPU_A)
        self.assertEqual(g1.server_timezone, "Asia/Shanghai")
        self.assertIn("+08:00", g1.server_time_local)

        # Idempotent re-entry by the same owner returns same lease, not a new generation.
        again = self.acq("jA", owner="wA")
        self.assertEqual(again.lease_id, g1.lease_id)
        self.assertEqual(again.lease_generation, 1)

        # Cross-project second job on the same physical card is blocked.
        with self.assertRaises(LeaseUnavailable) as cm:
            self.acq("jB", owner="wB", project=self.p2)
        exc = cm.exception
        self.assertEqual(exc.code, GPU_LEASE_ACTIVE)
        self.assertEqual(exc.info["blocking_job_id"], "jA")
        self.assertEqual(exc.info["blocking_project_id"], self.p1)
        self.assertEqual(exc.info["server_timezone"], "Asia/Shanghai")
        self.assertIn("GPU_LEASE_ACTIVE", exc.info["retry_log"])
        self.assertIn(exc.info["server_time_local"], exc.info["retry_log"])
        self.assertIn("waited=", exc.info["retry_log"])
        self.assertEqual(self.mgr.evaluate("jB")["wait_reason"], GPU_LEASE_ACTIVE)

        # A second StateStore + manager on the same SQLite file (another workstation/process).
        store_b = StateStore(self.path, clock=lambda: self.now)
        mgr_b = DeviceLeaseManager(store_b, inspector=self.inspector, clock=lambda: self.now)
        with self.assertRaises(LeaseUnavailable):
            mgr_b.acquire("jB", owner="wB2", approve_gpu=True)

        # DB partial unique index enforces physical-card mutual exclusion even on raw SQL.
        with self.assertRaises(sqlite3.IntegrityError):
            with self.store._tx() as db:
                db.execute(
                    "INSERT INTO device_leases(lease_id,device_uuid,resource_kind,job_id,run_id,project_id,"
                    "owner,generation,state,acquired_at,heartbeat_at,expires_at,ttl_seconds) "
                    "VALUES('manual-raw','" + GPU_A + "','gpu','jB',NULL,?, 'wB',99,'ACTIVE',0,0,999999,60)",
                    (self.p2,))

        # Cross-project operations on another project's job are refused.
        with self.assertRaises(StateConflict):
            self.mgr.heartbeat("jA", "wA", 1, project_id=self.p2)
        with self.assertRaises(StateConflict):
            self.mgr.release("jA", "wA", 1, project_id=self.p2)
        with self.assertRaises(StateConflict):
            self.mgr.commit_stage("jA", "wA", 1, "s", {"a": 1}, verify_artifact=lambda r: True,
                                  project_id=self.p2)
        self.assertTrue(self.mgr.can_commit("jA", "wA", 1))

        # Different physical card is not blocked.
        self.q("jA2", self.p1, device=GPU_B)
        g_other = self.acq("jA2", owner="wA2")
        self.assertEqual(g_other.device_uuid, GPU_B)

        # Release A then B acquires on the same physical card with strictly newer generation.
        self.mgr.release("jA", "wA", 1, state="SUCCEEDED")
        self.assertIsNone(self.mgr.get_active_lease(device_uuid=GPU_A))
        gb = self.acq("jB", owner="wB", project=self.p2)
        self.assertGreater(gb.lease_generation, g1.lease_generation)
        # Stale generation 1 can no longer commit or heartbeat.
        with self.assertRaises(StateConflict):
            self.mgr.commit_stage("jA", "wA", 1, "s", {"a": 1}, verify_artifact=lambda r: True)

    def test_cpu_parallel_and_unblocked_by_gpu_lease_or_external_gpu_job(self):
        self.q("gA", self.p1, device=GPU_A)
        self.acq("gA", owner="wg")
        # External process also occupies GPU_A (tested separately after release); CPU runs regardless.
        self.q("c1", self.p1, kind="cpu")
        self.q("c2", self.p1, kind="cpu")
        self.q("c3", self.p2, kind="cpu")
        grants = self.mgr.dispatch("cpu-supervisor", kind="cpu", approve_gpu=True)
        self.assertEqual({g.job_id for g in grants}, {"c1", "c2", "c3"})
        for jid in ("c1", "c2", "c3"):
            self.assertEqual(self.mgr.evaluate(jid)["state"], "RUNNING")
        self.assertEqual(self.mgr.get_active_lease(device_uuid=GPU_A)["job_id"], "gA")

        # External process on GPU blocks GPU acquire while fresh CPU jobs still run in parallel.
        self.mgr.release("gA", "wg", 1, state="SUCCEEDED")
        self.inspector.set_device(GPU_A, processes=[{"pid": 4242, "memory_bytes": 4 * GIB}],
                                  free_memory_bytes=12 * GIB)
        self.q("g2", self.p1, device=GPU_A)
        with self.assertRaises(LeaseUnavailable) as cm:
            self.acq("g2", owner="wg2")
        self.assertEqual(cm.exception.code, EXTERNAL_GPU_PROCESS)
        self.q("c4", self.p2, kind="cpu")
        gc4 = self.mgr.acquire("c4", owner="wc4")
        self.assertEqual(gc4.resource_kind, "cpu")

        # Mixed dispatch claims free-GPU and CPU jobs together (GPU stays externally blocked).
        self.q("g3", self.p1, device=GPU_B)
        self.q("c5", self.p1, kind="cpu")
        mixed = self.mgr.dispatch("mixed-worker", max_jobs=None, approve_gpu=True)
        self.assertIn("g3", {g.job_id for g in mixed})
        self.assertIn("c5", {g.job_id for g in mixed})
        self.assertNotIn("g2", {g.job_id for g in mixed})

    def test_device_status_idle_reason_and_queue_explanation(self):
        # No lease and no queued jobs -> idle with NO_QUEUED_JOBS.
        st = self.mgr.device_status(GPU_A)
        self.assertTrue(st["idle"])
        self.assertEqual(st["idle_reason"], "NO_QUEUED_JOBS")
        # External process occupies GPU while a job is queued -> idle_reason explains why card isn't leased.
        self.inspector.set_device(GPU_A, processes=[{"pid": 99, "memory_bytes": GIB}])
        self.q("q1", device=GPU_A)
        with self.assertRaises(LeaseUnavailable):
            self.acq("q1")
        st2 = self.mgr.device_status(GPU_A)
        self.assertTrue(st2["idle"])
        self.assertEqual(st2["idle_reason"], EXTERNAL_GPU_PROCESS)


class OrderingAndDependencyTests(R6LeaseTestBase):
    def test_priority_created_at_deadline_ordering(self):
        self.q("holder", device=GPU_A)
        self.acq("holder", owner="wh")
        # priority high first; tie -> earlier deadline (EDF); tie -> created_at FIFO.
        self.q("p5_late", priority=5, created_at=self.now - 10, deadline=self.now + 500)
        self.q("p5_early", priority=5, created_at=self.now - 50, deadline=self.now + 500)
        self.q("p5_soon", priority=5, created_at=self.now - 5, deadline=self.now + 100)
        self.q("low", priority=1, created_at=self.now - 500)
        self.q("p0", priority=0, created_at=self.now - 900)
        # Another device's high-priority job does not block this card's order, and is claimable first.
        self.q("other_gpu", device=GPU_B, priority=50)

        self.mgr.release("holder", "wh", 1, state="SUCCEEDED")

        # Global claim picks overall highest priority first (other_gpu priority 50 on GPU_B).
        g_other = self.mgr.claim_next("worker", approve_gpu=True)
        self.assertIsNotNone(g_other)
        self.assertEqual(g_other.job_id, "other_gpu")

        # On GPU_A alone, strict order: p5_soon (EDF tie-break), p5_early, p5_late (FIFO), low, p0.
        expected = ["p5_soon", "p5_early", "p5_late", "low", "p0"]
        got = []
        for _ in range(len(expected)):
            g = self.mgr.claim_next("worker", device_uuid=GPU_A, approve_gpu=True)
            self.assertIsNotNone(g)
            got.append(g.job_id)
            self.mgr.release(g.job_id, "worker", g.lease_generation, state="SUCCEEDED")
        self.assertEqual(got, expected)
        self.assertIsNone(self.mgr.claim_next("worker", device_uuid=GPU_A, approve_gpu=True))

        # While a GPU_A job is leased, non-chosen same-card jobs record wait reason GPU_LEASE_ACTIVE.
        self.q("another_a", device=GPU_A, priority=1)
        self.q("next_a", device=GPU_A, priority=1, created_at=self.now - 200)
        # claim_next for max_jobs=1 leaves the other candidate with its recorded reason on explicit acquire.
        g_hold = self.mgr.claim_next("worker2", device_uuid=GPU_A, approve_gpu=True)
        self.assertIsNotNone(g_hold)
        other_id = "next_a" if g_hold.job_id == "another_a" else "another_a"
        with self.assertRaises(LeaseUnavailable) as cm:
            self.acq(other_id, owner="w3")
        self.assertEqual(cm.exception.code, GPU_LEASE_ACTIVE)
        self.assertEqual(self.mgr.evaluate(other_id)["wait_reason"], GPU_LEASE_ACTIVE)

    def test_depends_on_gating_and_failure_containment(self):
        self.q("A", kind="cpu")
        self.q("B", kind="cpu", priority=0)
        self.q("C", kind="cpu", priority=100, depends_on=["A"])
        self.q("D", kind="cpu", depends_on=["C"])
        self.q("E", kind="cpu", depends_on=["B"])

        with self.assertRaises(LeaseUnavailable) as cm:
            self.mgr.acquire("C", owner="wC")
        self.assertEqual(cm.exception.code, DEPENDENCY_PENDING)
        self.assertEqual(cm.exception.info["pending_dependencies"], ["A"])

        # C has priority 100 but must not jump its dependency A.
        ga = self.mgr.claim_next("w", kind="cpu", approve_gpu=True)
        self.assertEqual(ga.job_id, "A")
        # Self-dependency and non-finite inputs rejected.
        with self.assertRaises(ContractError):
            self.q("selfj", kind="cpu", depends_on=["selfj"])

        # Fail A -> only C and D (transitive dependents) become BLOCKED; B and E continue.
        self.mgr.release("A", "w", ga.lease_generation, state="FAILED", reason="stage failed")
        self.assertEqual(self.mgr.evaluate("C")["state"], "BLOCKED")
        self.assertEqual(self.mgr.evaluate("C")["wait_reason"], DEPENDENCY_FAILED)
        self.assertEqual(self.mgr.evaluate("D")["state"], "BLOCKED")
        self.assertEqual(self.mgr.evaluate("B")["state"], "QUEUED")
        self.assertEqual(self.mgr.evaluate("E")["state"], "QUEUED")
        with self.assertRaises(LeaseUnavailable) as cm2:
            self.mgr.acquire("C", owner="wc")
        self.assertEqual(cm2.exception.code, DEPENDENCY_FAILED)

        gb = self.mgr.acquire("B", owner="wB")
        self.mgr.release("B", "wB", gb.lease_generation, state="SUCCEEDED")
        self.assertTrue(self.mgr.evaluate("E")["depends_satisfied"])
        ge = self.mgr.acquire("E", owner="wE")
        self.assertEqual(ge.resource_kind, "cpu")

    def test_dependency_on_legacy_runs_table(self):
        # A legacy runs row in COMPLETE satisfies depends_on by run id.
        spec = RunSpec.create(self.p1, "engineering_fixture", "a" * 64, {"x": "a" * 64}, {"x": "v1"}, {"steps": 1})
        self.store.save_plan(spec, executable=True)
        run_id = self.store.start(spec.identity, "rk1")["id"]
        with self.store._tx() as db:
            db.execute("UPDATE runs SET state='COMPLETE' WHERE id=?", (run_id,))
        self.q("after-run", kind="cpu", depends_on=[run_id])
        g = self.mgr.acquire("after-run", owner="w1")
        self.assertEqual(g.resource_kind, "cpu")


class DeadlineTimezoneStopAfterTests(R6LeaseTestBase):
    def test_deadline_timezone_and_server_timezone(self):
        # 20:00 Asia/Shanghai == 12:00 UTC == self.now + 3600 (self.now = 11:00 UTC).
        expected_sh = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc).timestamp()
        expected_utc = datetime(2026, 12, 26, 20, 0, 0, tzinfo=timezone.utc).timestamp()
        self.q("dl_sh", device=GPU_A, deadline="2026-12-26T20:00:00", timezone="Asia/Shanghai")
        self.q("dl_utc", device=GPU_B, deadline="2026-12-26T20:00:00", timezone="UTC")
        r_sh = self.mgr.evaluate("dl_sh")
        r_utc = self.mgr.evaluate("dl_utc")
        self.assertAlmostEqual(r_sh["deadline"], expected_sh, places=3)
        self.assertAlmostEqual(r_utc["deadline"], expected_utc, places=3)
        self.assertTrue(r_sh["deadline_local"].startswith("2026-12-26T20:00:00+08:00"))
        self.assertTrue(r_utc["deadline_local"].startswith("2026-12-26T20:00:00+00:00"))

        # Naive deadline without explicit timezone uses server_timezone.
        self.q("dl_srv", device=GPU_A, deadline="2026-12-26T19:30:00")
        self.assertAlmostEqual(self.mgr.evaluate("dl_srv")["deadline"], expected_sh - 1800, places=3)
        mgr_utc = DeviceLeaseManager(self.store, inspector=self.inspector, clock=lambda: self.now,
                                     server_timezone="UTC")
        mgr_utc.enqueue("dl_srv_utc", self.p1, kind="gpu", device_uuid=GPU_B,
                        deadline="2026-12-26T19:30:00")
        self.assertAlmostEqual(mgr_utc.evaluate("dl_srv_utc")["deadline"],
                               expected_utc - 1800, places=3)

        # Fixed-offset timezone string and ISO string with explicit offset.
        self.assertAlmostEqual(parse_deadline("2026-12-26T20:00:00", "+09:00"),
                               expected_sh - 3600, places=3)
        self.assertAlmostEqual(parse_deadline("2026-12-26T20:00:00+09:00", "America/New_York"),
                               expected_sh - 3600, places=3)
        with self.assertRaises(ContractError):
            parse_deadline("2026-03-08T02:30:00", "America/New_York")  # DST gap
        with self.assertRaises(ContractError):
            self.q("bad-tz", deadline="2026-12-26T20:00:00", timezone="Mars/Olympus")

    def test_deadline_dispatch_cutoff_and_running_natural_finish(self):
        self.q("run_default", device=GPU_A, deadline="2026-12-26T20:00:00", timezone="Asia/Shanghai")
        self.q("run_strict", device=GPU_B, deadline="2026-12-26T20:00:00", timezone="Asia/Shanghai",
               allow_finish_after_deadline=False)
        ga = self.acq("run_default", owner="wa", ttl_seconds=3600)
        gb = self.acq("run_strict", owner="wb", ttl_seconds=3600)
        # Another GPU-free job with later deadline to show deadline closes new dispatch per job.
        self.q("new_job", device=GPU_A, deadline="2026-12-26T19:30:00", timezone="Asia/Shanghai")
        # Advance to 19:30 Shanghai (11:30 UTC) -> 19:30 deadline closed, 20:00 deadline still open.
        self.now = datetime(2026, 12, 26, 11, 30, 0, tzinfo=timezone.utc).timestamp()
        # Live owners keep heartbeating their leases (leases stay unexpired past deadlines).
        self.mgr.heartbeat("run_default", "wa", ga.lease_generation, ttl_seconds=3600)
        self.mgr.heartbeat("run_strict", "wb", gb.lease_generation, ttl_seconds=3600)
        with self.assertRaises(LeaseUnavailable) as cm:
            self.acq("new_job", owner="wn")
        self.assertEqual(cm.exception.code, DEADLINE_WINDOW_CLOSED)
        self.assertFalse(cm.exception.info["retryable"])
        t0 = time.monotonic()
        with self.assertRaises(LeaseUnavailable):
            self.mgr.wait_for_lease("new_job", "wn2", approve_gpu=True, timeout=5.0)
        self.assertLess(time.monotonic() - t0, 1.0)

        # Advance past 20:00 Shanghai -> running jobs protected, natural finish flags shown.
        self.now = datetime(2026, 12, 26, 12, 0, 1, tzinfo=timezone.utc).timestamp()
        rep = self.mgr.reconcile()
        self.assertEqual(self.mgr.evaluate("run_default")["state"], "RUNNING")
        self.assertEqual(self.mgr.evaluate("run_strict")["state"], "RUNNING")
        ev_def = self.mgr.evaluate("run_default")
        ev_strict = self.mgr.evaluate("run_strict")
        self.assertTrue(ev_def["deadline_passed"])
        self.assertTrue(ev_def["allow_natural_finish"])
        self.assertFalse(ev_strict["allow_natural_finish"])
        self.assertFalse(self.mgr.should_stop("run_default")["should_stop"])
        stop_strict = self.mgr.should_stop("run_strict")
        self.assertTrue(stop_strict["should_stop"])
        self.assertEqual(stop_strict["reason"], DEADLINE_WINDOW_CLOSED)
        # Even after device lease release, deadline-closed job still cannot newly dispatch.
        self.mgr.release("run_default", "wa", ga.lease_generation, state="SUCCEEDED")
        with self.assertRaises(LeaseUnavailable) as cm2:
            self.mgr.acquire("run_default", owner="wa2", approve_gpu=True)
        self.assertIn(cm2.exception.code, ("JOB_TERMINAL", DEADLINE_WINDOW_CLOSED))

        # Non-deadline job queued on now-free GPU_A starts normally despite other jobs' deadline.
        self.q("no_deadline", device=GPU_A)
        gn = self.acq("no_deadline", owner="nd")
        self.assertEqual(gn.device_uuid, GPU_A)

    def test_stop_after_cooperative_boundary_and_resume(self):
        self.assertFalse(stop_after_reached(400, step=399))
        self.assertTrue(stop_after_reached(400, step=400))
        self.assertFalse(stop_after_reached({"seconds": 60}, elapsed_seconds=59.9))
        self.assertTrue(stop_after_reached({"seconds": 60}, now=1060.0, started_at=1000.0))
        self.assertTrue(stop_after_reached({"at": 1050}, now=1050))

        self.q("sa", device=GPU_A, stop_after=400, resume_ref="ckpt://init")
        g = self.acq("sa", owner="w1")
        self.assertFalse(self.mgr.should_stop("sa", step=399)["should_stop"])
        st = self.mgr.should_stop("sa", step=400)
        self.assertTrue(st["should_stop"])
        self.assertEqual(st["reason"], STOP_AFTER_REACHED)
        # Manager convenience at pause: cooperative worker pauses at boundary with sealed cursor.
        out = self.mgr.pause("sa", "w1", g.lease_generation, seal_cursor=lambda: "ckpt://step-400")
        self.assertEqual(out["state"], "PAUSED")
        self.assertEqual(out["resume_ref"], "ckpt://step-400")
        self.assertTrue(self.mgr.device_status(GPU_A)["idle"])
        self.assertEqual(self.mgr.get_job("sa")["lease_id"], None)

        # Another project uses GPU while first job is paused; resume re-queues with cursor.
        self.q("other", self.p2, device=GPU_A)
        go = self.acq("other", owner="wo", project=self.p2)
        r = self.mgr.resume("sa")
        self.assertEqual(r["state"], "QUEUED")
        self.assertEqual(r["resume_ref"], "ckpt://step-400")
        with self.assertRaises(LeaseUnavailable):
            self.acq("sa", owner="w1")
        self.mgr.release("other", "wo", go.lease_generation, state="SUCCEEDED")
        g2 = self.acq("sa", owner="w1")
        self.assertEqual(g2.lease_generation, go.lease_generation + 1)
        self.assertGreater(g2.lease_generation, g.lease_generation)
        self.assertEqual(g2.resume_ref, "ckpt://step-400")


class ExternalAndLeftoverUnitTests(R6LeaseTestBase):
    def test_external_gpu_process_blocks_without_kill_and_wait_duration_grows(self):
        self.inspector.set_device(GPU_A, processes=[{"pid": 4321, "memory_bytes": 5 * GIB}],
                                  free_memory_bytes=11 * GIB)
        self.q("ext", device=GPU_A)
        with self.assertRaises(LeaseUnavailable) as cm1:
            self.acq("ext", owner="w1")
        self.assertEqual(cm1.exception.code, EXTERNAL_GPU_PROCESS)
        self.assertEqual(cm1.exception.info["blocking_pids"], [4321])
        self.assertEqual(self.inspector.cleanup_calls, [])
        self.assertIsNone(self.mgr.get_active_lease(device_uuid=GPU_A))

        self.now += 120
        with self.assertRaises(LeaseUnavailable) as cm2:
            self.acq("ext", owner="w1")
        self.assertEqual(cm2.exception.info["reason_code"], EXTERNAL_GPU_PROCESS)
        self.assertGreaterEqual(cm2.exception.info["waiting_seconds"], 120)
        self.assertIn("waited=120", cm2.exception.info["retry_log"])
        self.assertIn("EXTERNAL_GPU_PROCESS", cm2.exception.info["retry_log"])

        # Low free VRAM with zero processes is also a clean wait reason, never a kill.
        self.inspector.set_device(GPU_A, processes=[], free_memory_bytes=GIB)
        with self.assertRaises(LeaseUnavailable) as cm3:
            self.acq("ext", owner="w1")
        self.assertEqual(cm3.exception.code, GPU_MEMORY_LOW)

        # External job finishes -> GPU immediately leasable.
        self.inspector.set_device(GPU_A, processes=[], free_memory_bytes=16 * GIB)
        g = self.acq("ext", owner="w1")
        self.assertEqual(g.device_uuid, GPU_A)

    def test_99_active_exited_leftover_unit_verified_and_reclaimed(self):
        unit = "r402-ca97a454b0a4.service"
        self.inspector.units[unit] = _exited_leftover_unit(unit)
        self.q("after99", device=GPU_A, tracked_units=[unit], unit_name=None)
        g = self.acq("after99", owner="w1")
        self.assertEqual(g.device_uuid, GPU_A)
        self.assertEqual(self.inspector.cleanup_calls, [(unit, "stop")])
        self.assertEqual(self.inspector.units[unit]["active_state"], "inactive")
        kinds = [e["kind"] for e in self.mgr.events(job_id="after99")]
        self.assertIn("STALE_UNIT_RECLAIMED", kinds)
        self.assertIn("LEASE_GRANTED", kinds)

        # Variant: non-empty ControlGroup string, but cgroup.procs confirmed empty ([]) -> safe.
        unit2 = "r402-bbbb2222cccc.service"
        self.inspector.units[unit2] = _exited_leftover_unit(
            unit2, control_group="/system.slice/" + unit2, cgroup_pids=[])
        ok_dec = stale_unit_cleanup_decision(self.inspector.units[unit2], "stop")
        self.assertTrue(ok_dec["actionable"])
        self.mgr.release("after99", "w1", g.lease_generation, state="SUCCEEDED")
        self.q("after99c", device=GPU_A, tracked_units=[unit2])
        g2 = self.acq("after99c", owner="w2")
        self.assertIn((unit2, "stop"), self.inspector.cleanup_calls)
        self.assertGreater(g2.lease_generation, g.lease_generation)

    def test_orphan_unit_sweep_via_reconcile_without_new_job(self):
        unit = "r402-orphan12345.service"
        self.inspector.units[unit] = _exited_leftover_unit(unit)
        # Record historical unit association for this device via a released lease row.
        self.q("hist", device=GPU_A)
        gh = self.acq("hist", owner="wh", unit_name=unit)
        self.mgr.release("hist", "wh", gh.lease_generation)
        # Simulate cleanup not run on prior exit (unit leftover again) and reset calls log.
        self.inspector.units[unit] = _exited_leftover_unit(unit)
        self.inspector.cleanup_calls.clear()
        res = reconcile_device_leases(self.mgr, tracked_units=[unit])
        self.assertTrue(res["orphan_units_reclaimed"] or (unit, "stop") in self.inspector.cleanup_calls)
        self.assertEqual(self.inspector.units[unit]["active_state"], "inactive")

    def test_uncertain_or_live_units_block_and_are_never_stopped(self):
        cases = [
            ("mainpid_alive", _exited_leftover_unit("x", main_pid=1234, control_group=""), OLD_LEASE_PROCESS_ALIVE),
            ("mainpid_none", _exited_leftover_unit("x", main_pid=None), OLD_LEASE_UNCERTAIN),
            ("cg_unknown", _exited_leftover_unit("x", control_group="/system.slice/u.service",
                                                cgroup_pids=None), OLD_LEASE_UNCERTAIN),
            ("cg_nonempty", _exited_leftover_unit("x", control_group="", cgroup_pids=[8888]),
             OLD_LEASE_PROCESS_ALIVE),
            ("exit_nonzero", _exited_leftover_unit("x", exit_status=1), OLD_LEASE_UNCERTAIN),
            ("exit_none", _exited_leftover_unit("x", exit_status=None), OLD_LEASE_UNCERTAIN),
            ("running_unit", _running_unit("x", 2222), OLD_LEASE_PROCESS_ALIVE),
            ("activating_unit", {
                "name": "x", "load_state": "loaded", "active_state": "activating",
                "sub_state": "start", "main_pid": 0, "control_group": "",
                "exec_main_status": 0, "cgroup_pids": [], "exec_start": "python x.py",
            }, None),  # must block with either unit/lease active or uncertain code
        ]
        for idx, (label, unit_tpl, expected_code) in enumerate(cases):
            with self.subTest(case=label):
                uname = f"r402-case{idx:08x}.service"
                u = dict(unit_tpl, name=uname)
                self.inspector.units[uname] = u
                jid = f"job-{idx}"
                self.q(jid, device=GPU_A, tracked_units=[uname])
                before_cleanup = len(self.inspector.cleanup_calls)
                with self.assertRaises(LeaseUnavailable) as cm:
                    self.acq(jid, owner="w")
                if expected_code is not None:
                    self.assertEqual(cm.exception.code, expected_code)
                else:
                    self.assertIn(cm.exception.code, (OLD_LEASE_PROCESS_ALIVE, OLD_LEASE_UNIT_ACTIVE,
                                                      OLD_LEASE_UNCERTAIN))
                self.assertEqual(len(self.inspector.cleanup_calls), before_cleanup)
                self.assertIsNone(self.mgr.get_active_lease(device_uuid=GPU_A))
                self.assertEqual(self.inspector.units[uname]["active_state"], u["active_state"])
                # Pure function agrees it is neither absent nor actionable.
                dec = stale_unit_cleanup_decision(u, "stop")
                self.assertFalse(dec["actionable"])
                self.assertFalse(dec.get("absent", False))

    def test_failed_unit_reset_failed_and_cleanup_failure_blocks_grant(self):
        unit = "r402-failedunit01.service"
        self.inspector.units[unit] = {
            "name": unit, "load_state": "loaded", "active_state": "failed", "sub_state": "failed",
            "main_pid": 0, "control_group": "", "exec_main_status": 1,
            "cgroup_pids": [], "exec_start": "python x.py",
        }
        self.q("resetj", device=GPU_A, tracked_units=[unit])
        g = self.acq("resetj")
        self.assertIn((unit, "reset-failed"), self.inspector.cleanup_calls)
        self.mgr.release("resetj", "w1", g.lease_generation)

        # Re-add a leftover unit whose cleanup command fails -> lease acquisition must still wait.
        unit2 = "r402-cleanfail1.service"
        self.inspector.units[unit2] = _exited_leftover_unit(unit2)
        self.inspector.cleanup_hook = lambda u, a: {"ok": False, "performed": True, "returncode": 1,
                                                    "reason": "permission denied"}
        self.q("failclean", device=GPU_A, tracked_units=[unit2])
        with self.assertRaises(LeaseUnavailable) as cm:
            self.acq("failclean")
        self.assertEqual(cm.exception.code, OLD_LEASE_UNCERTAIN)
        self.assertIsNone(self.mgr.get_active_lease(device_uuid=GPU_A))

    def test_probe_unknown_or_device_absent_never_grants(self):
        self.q("u1", device=GPU_A)
        self.inspector.set_device(GPU_A, observed=False, free_memory_bytes=None, processes_observed=False)
        with self.assertRaises(LeaseUnavailable) as cm:
            self.acq("u1")
        self.assertEqual(cm.exception.code, LIVE_RESOURCE_UNKNOWN)
        self.inspector.set_device(GPU_A, observed=True, device_present=False, free_memory_bytes=None)
        with self.assertRaises(LeaseUnavailable) as cm2:
            self.acq("u1")
        self.assertEqual(cm2.exception.code, DEVICE_NOT_PRESENT)
        # Device mismatch on acquire refused.
        with self.assertRaises(LeaseUnavailable) as cm3:
            self.mgr.acquire("u1", GPU_B, owner="w1", approve_gpu=True)
        self.assertEqual(cm3.exception.code, DEVICE_MISMATCH)


class HeartbeatReconcileAndFencingTests(R6LeaseTestBase):
    def test_expired_lease_alive_process_or_unknown_waits_until_clean_exit(self):
        unit = "r402-55500001.service"
        self.q("oldj", device=GPU_A, unit_name=unit, resume_ref="ckpt://old/step-10")
        g_old = self.acq("oldj", owner="old-owner", ttl_seconds=30, workload_pid=555, owner_pid=550)
        self.inspector.alive[555] = True
        self.inspector.units[unit] = _running_unit(unit, 555)
        self.inspector.set_device(GPU_A, processes=[{"pid": 555, "memory_bytes": 8 * GIB}],
                                  free_memory_bytes=8 * GIB)
        self.q("newj", device=GPU_A)

        # Heartbeat still active -> protected even if another job wants GPU.
        self.now += 10
        self.mgr.heartbeat("oldj", "old-owner", g_old.lease_generation, ttl_seconds=30)
        with self.assertRaises(LeaseUnavailable) as cm0:
            self.acq("newj", owner="new-owner")
        self.assertEqual(cm0.exception.code, GPU_LEASE_ACTIVE)

        # Owner wrapper dies (heartbeats stop); lease expires; child process still alive.
        self.now += 40
        before_calls = len(self.inspector.cleanup_calls)
        with self.assertRaises(LeaseUnavailable) as cm1:
            self.acq("newj", owner="new-owner")
        self.assertEqual(cm1.exception.code, OLD_LEASE_PROCESS_ALIVE)
        self.assertEqual(len(self.inspector.cleanup_calls), before_calls)
        self.assertEqual(self.mgr.get_active_lease(device_uuid=GPU_A)["lease_id"], g_old.lease_id)

        # Process liveness unknown -> wait with OLD_LEASE_UNCERTAIN, still no reclaim/kill.
        self.inspector.alive[555] = None
        with self.assertRaises(LeaseUnavailable) as cm2:
            self.acq("newj", owner="new-owner")
        self.assertEqual(cm2.exception.code, OLD_LEASE_UNCERTAIN)

        # Child died but systemd unit still claims MainPID>0 running -> still never reclaim/stop.
        self.inspector.alive[555] = False
        with self.assertRaises(LeaseUnavailable) as cm3:
            self.acq("newj", owner="new-owner")
        self.assertEqual(cm3.exception.code, OLD_LEASE_PROCESS_ALIVE)
        self.assertEqual(len(self.inspector.cleanup_calls), before_calls)

        # Now systemd records clean exit (active/exited MainPID=0 cgroup empty exit 0), VRAM free.
        self.inspector.units[unit] = _exited_leftover_unit(unit)
        self.inspector.set_device(GPU_A, processes=[], free_memory_bytes=16 * GIB)
        g_new = self.acq("newj", owner="new-owner")
        self.assertGreater(g_new.lease_generation, g_old.lease_generation)
        self.assertIn((unit, "stop"), self.inspector.cleanup_calls)
        # Old job interrupted with resume_ref preserved; old generation fenced out.
        old_job = self.mgr.evaluate("oldj")
        self.assertEqual(old_job["state"], "INTERRUPTED")
        self.assertEqual(old_job["resume_ref"], "ckpt://old/step-10")
        with self.assertRaises(StateConflict):
            self.mgr.heartbeat("oldj", "old-owner", g_old.lease_generation)

    def test_heartbeat_extends_ttl_and_crosschecks_process_liveness(self):
        self.q("hbj", device=GPU_A)
        g = self.acq("hbj", owner="whb", ttl_seconds=60, workload_pid=900)
        self.inspector.alive[900] = True
        self.q("other", device=GPU_A)

        self.now += 40
        hb = self.mgr.heartbeat("hbj", "whb", g.lease_generation, ttl_seconds=60)
        self.assertAlmostEqual(hb["expires_at"], self.now + 60, places=3)
        self.assertTrue(hb["process_alive"])
        self.now += 30  # 70s after original grant, but within renewed lease
        with self.assertRaises(LeaseUnavailable):
            self.acq("other", owner="wother")

        # Workload child dies while owner wrapper still tries to heartbeat -> heartbeat refused.
        self.inspector.alive[900] = False
        self.inspector.set_device(GPU_A, processes=[], free_memory_bytes=16 * GIB)
        before_exp = self.mgr.get_active_lease(job_id="hbj")["expires_at"]
        with self.assertRaises(StateConflict):
            self.mgr.heartbeat("hbj", "whb", g.lease_generation, ttl_seconds=60)
        self.assertAlmostEqual(self.mgr.get_active_lease(job_id="hbj")["expires_at"], before_exp)

        # Reconcile cross-checks process/VRAM even before lease expiry -> reclaims orphaned work.
        res = self.mgr.reconcile()
        self.assertTrue(any(r.get("reclaimed") for r in res["results"]))
        self.assertEqual(self.mgr.evaluate("hbj")["state"], "INTERRUPTED")
        with self.assertRaises(StateConflict):
            self.mgr.heartbeat("hbj", "whb", g.lease_generation)

        # Expired lease heartbeat is never resurrected.
        self.q("expj", device=GPU_B)
        ge = self.acq("expj", owner="we", ttl_seconds=10)
        self.now += 11
        with self.assertRaises(StateConflict):
            self.mgr.heartbeat("expj", "we", ge.lease_generation, ttl_seconds=10)

    def test_background_heartbeat_thread_stops_on_lease_loss(self):
        self.q("thj", kind="cpu")
        g = self.acq("thj", owner="wt", ttl_seconds=10)
        beats_seen = threading.Event()

        def on_beat(n):
            if n >= 3:
                beats_seen.set()

        hb = self.mgr.maintain_lease("thj", "wt", g.lease_generation, ttl_seconds=10,
                                     interval=0.05, on_beat=on_beat)
        with hb:
            self.assertTrue(beats_seen.wait(3.0))
            self.assertTrue(hb.running)
            self.mgr.release("thj", "wt", g.lease_generation, state="SUCCEEDED")
            self.assertTrue(hb.stopped.wait(3.0))
            self.assertIsNotNone(hb.lost)
            self.assertIsInstance(hb.lost, StateConflict)

    def test_stale_generation_cannot_commit_and_attempt_history_kept(self):
        self.q("j", device=GPU_A, resume_ref="ckpt://j/0")
        g1 = self.mgr.acquire("j", owner="w1", ttl_seconds=30, workload_pid=1001, approve_gpu=True)

        # Artifact verification is mandatory before any receipt write.
        with self.assertRaises(ContractError):
            self.mgr.commit_stage("j", "w1", g1.lease_generation, "s1", {"step": 10},
                                  verify_artifact=lambda r: False)
        with self.assertRaises(ContractError):
            self.mgr.commit_stage("j", "w1", g1.lease_generation, "s1", {"step": 10},
                                  verify_artifact=None)
        self.assertEqual(self.mgr.job_receipts("j"), [])

        c1 = self.mgr.commit_stage("j", "w1", g1.lease_generation, "s1", {"step": 10},
                                   verify_artifact=lambda r: True, resume_ref="ckpt://j/10")
        self.assertTrue(c1["committed"])
        dup = self.mgr.commit_stage("j", "w1", g1.lease_generation, "s1", {"step": 10},
                                    verify_artifact=lambda r: True)
        self.assertTrue(dup["duplicate"])
        with self.assertRaises(StateConflict):
            self.mgr.commit_stage("j", "w1", g1.lease_generation, "s1", {"step": 11},
                                  verify_artifact=lambda r: True)

        # Power loss / wrapper crash: lease expires, workload pid 1001 confirmed dead.
        self.now += 60
        self.inspector.alive[1001] = False
        rec = self.mgr.reconcile()
        self.assertEqual(rec["reclaimed"], 1)
        self.assertEqual(self.mgr.evaluate("j")["state"], "INTERRUPTED")
        self.assertEqual(self.mgr.evaluate("j")["resume_ref"], "ckpt://j/10")

        # Old generation commit/heartbeat on reclaimed job are refused; release/pause
        # on an ALREADY-released/reclaimed generation are idempotent no-ops that never
        # mutate current state or resume_ref.
        with self.assertRaises(StateConflict):
            self.mgr.commit_stage("j", "w1", g1.lease_generation, "s2", {"x": 1},
                                  verify_artifact=lambda r: True)
        with self.assertRaises(StateConflict):
            self.mgr.heartbeat("j", "w1", g1.lease_generation)
        for op in (
            lambda: self.mgr.release("j", "w1", g1.lease_generation),
            lambda: self.mgr.pause("j", "w1", g1.lease_generation),
            lambda: self.mgr.wait_external("j", "w1", g1.lease_generation, cursor_ref="evil"),
        ):
            out = op()
            self.assertTrue(out["idempotent"])
            self.assertEqual(out["state"], "INTERRUPTED")
        self.assertEqual(self.mgr.get_job("j")["resume_ref"], "ckpt://j/10")

        # Resume from sealed cursor -> new lease generation 2, attempt 2; gen 1 cannot touch it.
        self.mgr.resume("j")
        g2 = self.mgr.acquire("j", owner="w2", approve_gpu=True)
        self.assertEqual(g2.lease_generation, g1.lease_generation + 1)
        self.assertEqual(g2.attempt, 2)
        self.assertEqual(g2.resume_ref, "ckpt://j/10")
        for op in (
            lambda: self.mgr.commit_stage("j", "w1", g1.lease_generation, "s2", {"x": 1},
                                          verify_artifact=lambda r: True),
            lambda: self.mgr.heartbeat("j", "w1", g1.lease_generation),
            lambda: self.mgr.release("j", "w1", g1.lease_generation, expected_lease_id=g1.lease_id),
            lambda: self.mgr.pause("j", "w1", g1.lease_generation),
            lambda: self.mgr.wait_external("j", "w1", g1.lease_generation, cursor_ref="evil"),
        ):
            with self.assertRaises(StateConflict):
                op()
        self.assertTrue(self.mgr.can_commit("j", "w2", g2.lease_generation, lease_id=g2.lease_id))
        self.mgr.commit_stage("j", "w2", g2.lease_generation, "s1", {"step": 20},
                              verify_artifact=lambda r: True)
        receipts = self.mgr.job_receipts("j")
        self.assertEqual([(r["attempt"], r["receipt"]["step"]) for r in receipts], [(1, 10), (2, 20)])

    def test_statestore_stage_and_finish_lease_generation_fence(self):
        spec = RunSpec.create(self.p1, "engineering_fixture", "b" * 64, {"x": "b" * 64}, {"x": "v1"}, {"steps": 2})
        self.store.save_plan(spec, executable=True)
        run_id = self.store.start(spec.identity, "rk-lease")["id"]
        self.store.claim(run_id, "run-owner", ttl=600)
        self.q("queuejob", device=GPU_A, run_id=run_id)
        g = self.mgr.acquire("queuejob", owner="w1", approve_gpu=True)
        # Run's own generation is 1; queue lease generation is g.lease_generation.
        self.store.stage(run_id, "run-owner", 1, "st", {"v": 1}, verify_artifact=lambda r: True,
                         lease_generation=g.lease_generation)
        with self.assertRaises(StateConflict):
            self.store.stage(run_id, "run-owner", 1, "st2", {"v": 2}, verify_artifact=lambda r: True,
                             lease_generation=g.lease_generation + 5)
        with self.assertRaises(StateConflict):
            self.store.finish(run_id, "run-owner", 1, "FAILED", lease_generation=g.lease_generation + 5)
        # Releasing device lease makes run-backed commit with lease_generation refuse immediately.
        self.mgr.release("queuejob", "w1", g.lease_generation, state="PAUSED")
        with self.assertRaises(StateConflict):
            self.store.stage(run_id, "run-owner", 1, "st3", {"v": 3}, verify_artifact=lambda r: True,
                             lease_generation=g.lease_generation)
        self.store.finish(run_id, "run-owner", 1, "FAILED")  # legacy unfenced path still works when unfenced

    def test_pause_and_external_wait_release_lease_cursor_and_retry_only(self):
        # Seal cursor must run BEFORE lease release.
        seal_checked = []

        def seal_cursor():
            active = self.mgr.get_active_lease(job_id="pj")
            seal_checked.append(active is not None and active["state"] == "ACTIVE")
            return "ckpt://sealed/55"

        self.q("pj", device=GPU_A)
        g = self.acq("pj", owner="w1")
        out = self.mgr.pause("pj", "w1", g.lease_generation, seal_cursor=seal_cursor)
        self.assertEqual(seal_checked, [True])
        self.assertEqual(out["state"], "PAUSED")
        self.assertEqual(out["resume_ref"], "ckpt://sealed/55")
        lease_rows = [l for l in self.mgr.lease_history(job_id="pj") if l["lease_id"] == g.lease_id]
        self.assertEqual(lease_rows[0]["state"], "RELEASED")
        self.assertEqual(lease_rows[0]["release_reason"], "PAUSED")

        # Another project immediately leases the freed card.
        self.q("otherp", self.p2, device=GPU_A)
        go = self.acq("otherp", owner="wo", project=self.p2)
        self.assertEqual(go.device_uuid, GPU_A)

        # Retry-only pause with NO checkpoint/snapshot: resume refused, retry allowed.
        self.q("nosnap", kind="cpu")
        gn = self.mgr.acquire("nosnap", owner="wn")
        pn = self.mgr.pause("nosnap", "wn", gn.lease_generation)
        self.assertEqual(pn["state"], "PAUSED")
        self.assertTrue(pn["retry_only"])
        with self.assertRaises(StateConflict):
            self.mgr.resume("nosnap")
        rt = self.mgr.retry("nosnap")
        self.assertEqual(rt["state"], "QUEUED")
        self.assertIsNone(rt["resume_ref"])
        gn2 = self.mgr.acquire("nosnap", owner="wn2")
        self.assertEqual(gn2.attempt, 2)

        # WAITING_EXTERNAL seals cursor and releases GPU lease.
        self.q("extj", device=GPU_B)
        ge = self.acq("extj", owner="we")
        we = self.mgr.wait_external("extj", "we", ge.lease_generation,
                                    seal_cursor=lambda: "handoff://batch-9/cursor.json")
        self.assertEqual(we["state"], "WAITING_EXTERNAL")
        self.assertEqual(we["resume_ref"], "handoff://batch-9/cursor.json")
        self.assertTrue(self.mgr.device_status(GPU_B)["idle"])
        with self.assertRaises(ContractError):
            self.mgr.resume("extj", verify_cursor=lambda r: False)
        self.assertEqual(self.mgr.get_job("extj")["state"], "WAITING_EXTERNAL")
        self.mgr.resume("extj", verify_cursor=lambda r: r["resume_ref"] == "handoff://batch-9/cursor.json")
        self.assertEqual(self.mgr.get_job("extj")["state"], "QUEUED")


class IdleWakeupAndPowerLossTests(R6LeaseTestBase):
    def test_idle_wakeup_releases_waiting_thread_without_polling_timeout(self):
        self.q("hold", self.p1, device=GPU_A)
        g = self.acq("hold", owner="wA")
        self.q("waiter", self.p2, device=GPU_A)

        mgr2 = DeviceLeaseManager(StateStore(self.path, clock=lambda: self.now),
                                  inspector=self.inspector, clock=lambda: self.now)
        first_wait_info = threading.Event()
        infos = []
        result = {}
        done = threading.Event()

        def on_wait(info):
            infos.append(info)
            first_wait_info.set()

        def worker():
            try:
                result["grant"] = mgr2.wait_for_lease(
                    "waiter", "wB", approve_gpu=True, timeout=5.0, poll_interval=5.0, on_wait=on_wait)
            except BaseException as exc:
                result["error"] = exc
            finally:
                done.set()

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        self.assertTrue(first_wait_info.wait(2.0))
        time.sleep(0.05)
        self.assertFalse(done.is_set(), "waiter should still be blocked before release")
        info0 = infos[0]
        self.assertEqual(info0["reason_code"], GPU_LEASE_ACTIVE)
        self.assertIn("server_time_local", info0)
        self.assertIn("server_timezone", info0)

        t0 = time.monotonic()
        self.mgr.release("hold", "wA", g.lease_generation, state="SUCCEEDED")
        self.assertTrue(done.wait(2.0), "waiter must be woken promptly on idle release")
        elapsed = time.monotonic() - t0
        t.join(timeout=1.0)
        self.assertNotIn("error", result, repr(result.get("error")))
        self.assertIsNotNone(result.get("grant"))
        self.assertLess(elapsed, 1.5, "idle wakeup should not wait for 5s poll interval")

    def test_wait_timeout_reports_server_time_reason_and_duration(self):
        self.inspector.set_device(GPU_A, processes=[{"pid": 888, "memory_bytes": 6 * GIB}])
        self.q("tw", device=GPU_A)
        t0 = time.monotonic()
        with self.assertRaises(LeaseUnavailable) as cm:
            self.mgr.wait_for_lease("tw", "w1", approve_gpu=True, timeout=0.3, poll_interval=0.05)
        self.assertGreaterEqual(time.monotonic() - t0, 0.25)
        info = cm.exception.info
        self.assertTrue(info["wait_timed_out"])
        self.assertEqual(info["reason_code"], EXTERNAL_GPU_PROCESS)
        self.assertIn("+08:00", info["server_time_local"])
        self.assertIn("EXTERNAL_GPU_PROCESS", info["retry_log"])
        self.assertIn("waited=", info["retry_log"])

    def test_power_loss_timeline_two_workstations_and_event_order(self):
        unit = "r402-deadbeef1234.service"
        # Workstation 1 acquires and commits durable stage cursor.
        self.q("jobA", self.p1, device=GPU_A, unit_name=unit, resume_ref="ckpt://A/init")
        store1 = self.store
        mgr1 = self.mgr
        g1 = self.acq("jobA", owner="owner-1", ttl_seconds=60, workload_pid=4321, owner_pid=4300)
        mgr1.commit_stage("jobA", "owner-1", g1.lease_generation, "stage1", {"loss": 1.0},
                          verify_artifact=lambda r: True, resume_ref="ckpt://A/step-20")
        self.inspector.alive[4321] = True

        # Power cut: wrapper and child die without cleanup; systemd --remain-after-exit
        # leaves unit active/exited (MainPID=0, ControlGroup='', exit 0) and GPU idle.
        self.inspector.alive[4321] = False
        self.inspector.units[unit] = _exited_leftover_unit(unit)
        self.inspector.set_device(GPU_A, processes=[], free_memory_bytes=16 * GIB)
        self.q("jobB", self.p2, device=GPU_A, priority=0)
        self.now += 20  # still inside original 60s TTL after reboot

        # Workstation 2 reopens the SAME SQLite DB after power restore.
        store2 = StateStore(self.path, clock=lambda: self.now)
        mgr2 = DeviceLeaseManager(store2, inspector=self.inspector, clock=lambda: self.now,
                                  server_timezone="Asia/Shanghai")
        # Unexpired lease not stolen via fast-path acquire (explicit reconcile cross-checks child).
        with self.assertRaises(LeaseUnavailable):
            mgr2.acquire("jobB", owner="owner-2", approve_gpu=True)

        # Explicit verified recovery pass via recovery.py entry point:
        rec = reconcile_device_leases(mgr2)
        self.assertTrue(any(r.get("reclaimed") for r in rec["results"]))
        self.assertIn((unit, "stop"), self.inspector.cleanup_calls)
        jA_view = mgr2.evaluate("jobA")
        self.assertEqual(jA_view["state"], "INTERRUPTED")
        self.assertEqual(jA_view["resume_ref"], "ckpt://A/step-20")

        # Project B now acquires cleanly with a newer generation; old gen cannot write.
        gB = mgr2.acquire("jobB", owner="owner-2", approve_gpu=True)
        self.assertGreater(gB.lease_generation, g1.lease_generation)
        with self.assertRaises(StateConflict):
            mgr1.commit_stage("jobA", "owner-1", g1.lease_generation, "stage2", {"loss": 0.5},
                              verify_artifact=lambda r: True)

        evs = store2.leases.events(device_uuid=GPU_A)
        kinds = [e["kind"] for e in evs]
        self.assertLess(kinds.index("STAGE_COMMITTED"), kinds.index("LEASE_RECLAIMED"))
        self.assertLess(kinds.index("LEASE_RECLAIMED"), kinds.index("STALE_UNIT_RECLAIMED"))
        self.assertLess(kinds.index("STALE_UNIT_RECLAIMED"),
                        len(kinds) - 1 - kinds[::-1].index("LEASE_GRANTED"))
        times = [e["server_time"] for e in evs]
        self.assertEqual(times, sorted(times))
        for e in evs:
            self.assertTrue(e["server_timezone"])
            self.assertIn("+08:00", e["server_time_local"])

    def test_power_loss_unknown_then_alive_then_clean_recovery_timeline(self):
        unit = "r402-recovery777.service"
        self.q("jobA", device=GPU_B, unit_name=unit, resume_ref="ckpt://A/ckpt0")
        g1 = self.acq("jobA", owner="owner-A", ttl_seconds=20, workload_pid=777)
        self.inspector.alive[777] = True
        self.now += 30  # lease now expired

        # 1) Probe unreachable after reboot -> uncertain -> wait, never reclaim.
        self.inspector.set_device(GPU_B, observed=False, free_memory_bytes=None, processes_observed=False)
        rec1 = self.mgr.reconcile()
        self.assertEqual(rec1["reclaimed"], 0)
        self.assertEqual(rec1["results"][0]["reason_code"], LIVE_RESOURCE_UNKNOWN)
        self.q("jobB", self.p2, device=GPU_B)
        with self.assertRaises(LeaseUnavailable) as cm:
            self.acq("jobB", owner="owner-B", project=self.p2)
        self.assertEqual(cm.exception.code, LIVE_RESOURCE_UNKNOWN)
        self.assertEqual(self.inspector.cleanup_calls, [])

        # 2) Probe recovers but workload child 777 is STILL alive on the GPU -> still wait, no kill.
        self.inspector.set_device(GPU_B, observed=True, device_present=True, processes_observed=True,
                                  processes=[{"pid": 777, "memory_bytes": 8 * GIB}], free_memory_bytes=8 * GIB)
        self.inspector.alive[777] = True
        self.inspector.units[unit] = _running_unit(unit, 777)
        rec2 = self.mgr.reconcile()
        self.assertEqual(rec2["reclaimed"], 0)
        self.assertEqual(rec2["results"][0]["reason_code"], OLD_LEASE_PROCESS_ALIVE)
        with self.assertRaises(LeaseUnavailable) as cm2:
            self.acq("jobB", owner="owner-B", project=self.p2)
        self.assertEqual(cm2.exception.code, OLD_LEASE_PROCESS_ALIVE)
        self.assertEqual(self.inspector.cleanup_calls, [])
        self.assertTrue(self.inspector.alive[777])

        # 3) Child finally exits cleanly, VRAM free, unit active/exited -> reconcile(auto_requeue=True)
        # reclaims and requeues job A (has resume_ref) without overwriting history.
        self.inspector.alive[777] = False
        self.inspector.units[unit] = _exited_leftover_unit(unit)
        self.inspector.set_device(GPU_B, processes=[], free_memory_bytes=16 * GIB)
        rec3 = self.mgr.reconcile(auto_requeue=True)
        self.assertTrue(any(r.get("reclaimed") for r in rec3["results"]))
        jA = self.mgr.evaluate("jobA")
        self.assertEqual(jA["state"], "QUEUED")
        self.assertEqual(jA["resume_ref"], "ckpt://A/ckpt0")

        # Auto-recovery dispatch picks job A back up from sealed cursor with newer generation.
        grants = self.mgr.dispatch("recovery-supervisor", device_uuid=GPU_B, max_jobs=1, approve_gpu=True)
        # job A priority 0 created earlier than job B -> job A wins tie on created_at FIFO.
        self.assertEqual(grants[0].job_id, "jobA")
        self.assertGreater(grants[0].lease_generation, g1.lease_generation)
        self.assertEqual(grants[0].resume_ref, "ckpt://A/ckpt0")


class SubprocessInspectorFakeRunnerTests(unittest.TestCase):
    def _payload(self, device_uuid=GPU_A):
        return {
            "device_uuid": device_uuid, "observed": True, "device_present": True,
            "processes_observed": True, "free_memory_bytes": 16 * GIB, "total_memory_bytes": 16 * GIB,
            "processes": [], "alive_pids": {"123": True, "456": False},
            "units": {"r402-abcd123456.service": _exited_leftover_unit("r402-abcd123456.service")},
            "server_time": 1780000000.0, "server_timezone": "Asia/Shanghai",
            "server_utc_offset": "+08:00", "detail": {},
        }

    def test_local_and_ssh_argv_and_json_parsing(self):
        fake = FakeRunner(lambda argv, raw_in, timeout: subprocess.CompletedProcess(
            argv, 0, stdout=json.dumps(self._payload()).encode("utf-8"), stderr=b""))
        spec_local = EnvironmentSpec.local("p1", "env-local", python_executable="python3")
        insp = SubprocessLeaseInspector(runner=fake, environment=spec_local)
        obs = insp.observe(GPU_A, unit_names=["r402-abcd123456.service"], pids=[123, 456])
        self.assertIsInstance(obs, DeviceObservation)
        self.assertEqual(obs.free_memory_bytes, 16 * GIB)
        self.assertEqual(obs.alive_pids, {123: True, 456: False})
        call = fake.calls[0]
        self.assertEqual(call["argv"], ["python3", "-I", "-"])
        self.assertIn("_child_lease_collect", call["input"])
        self.assertNotIn("os.kill", call["input"])
        self.assertNotIn("systemctl stop", call["input"])  # probe script is strictly read-only

        ssh_ref = SshConfigRef(hostname="v100.example.internal", user="cc", port=2222,
                               identity_file="/home/cc/.ssh/id_ed25519", remote_python="python3")
        spec_ssh = EnvironmentSpec.for_ssh("p1", "env-ssh", ssh=ssh_ref)
        insp_ssh = SubprocessLeaseInspector(runner=fake, environment=spec_ssh)
        obs2 = insp_ssh.observe(GPU_A, unit_names=[], pids=[])
        self.assertTrue(obs2.observed)
        argv = fake.calls[-1]["argv"]
        self.assertEqual(argv[0], "ssh")
        self.assertIn("-T", argv)
        self.assertIn("BatchMode=yes", argv)
        self.assertIn("StrictHostKeyChecking=yes", argv)
        self.assertIn("ForwardAgent=no", argv)
        self.assertEqual(argv[-4:], ["-p", "2222", "cc@v100.example.internal", "python3 -I -"])
        self.assertNotIn("password", " ".join(argv).lower())

    def test_unit_action_script_and_fake_runner_cleanup_and_validation(self):
        uname = "r402-abcd123456.service"

        def handler(argv, raw_in, timeout):
            self.assertIn("_child_reclaim_unit", raw_in)
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({
                "ok": True, "performed": True, "returncode": 0, "reason": "cleaned",
                "before": _exited_leftover_unit(uname),
                "after": _absent_unit(uname),
            }).encode("utf-8"), stderr=b"")

        fake = FakeRunner(handler)
        insp = SubprocessLeaseInspector(runner=fake)
        res = insp.cleanup_unit(uname, action="stop")
        self.assertTrue(res["ok"])
        self.assertTrue(res["performed"])

        for bad in ("bad; rm -rf /.service", "-rf.service", "$(id).service", "a b.service", "", "foo.timer"):
            n_before = len(fake.calls)
            with self.assertRaises(ContractError):
                insp.cleanup_unit(bad, action="stop")
            self.assertEqual(len(fake.calls), n_before)

    def test_runner_timeout_or_nonzero_or_bad_json_returns_unknown_observation(self):
        for behavior in (
            subprocess.TimeoutExpired(cmd=["ssh"], timeout=5),
            subprocess.CompletedProcess(["python3"], 255, stdout=b"", stderr=b"ssh unreachable"),
            subprocess.CompletedProcess(["python3"], 0, stdout=b"not-json", stderr=b""),
        ):
            def make_handler(item):
                def handler(argv, raw_in, timeout):
                    if isinstance(item, Exception):
                        raise item
                    return item
                return handler
            fake = FakeRunner(make_handler(behavior))
            insp = SubprocessLeaseInspector(runner=fake)
            obs = insp.observe(GPU_A)
            self.assertFalse(obs.observed)
            self.assertFalse(obs.processes_observed)

        # End-to-end through DeviceLeaseManager: runner fails -> GPU lease never granted.
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "s.sqlite3")
            proj = store.create_project("p", "d")["id"]

            def timeout_runner(argv, raw_in, timeout):
                raise subprocess.TimeoutExpired(cmd=argv, timeout=timeout)

            mgr = DeviceLeaseManager(store, runner=FakeRunner(timeout_runner))
            mgr.enqueue("j", proj, kind="gpu", device_uuid=GPU_A)
            with self.assertRaises(LeaseUnavailable) as cm:
                mgr.acquire("j", owner="w", approve_gpu=True)
            self.assertEqual(cm.exception.code, LIVE_RESOURCE_UNKNOWN)

    def test_pure_parsers_fail_closed_and_script_sources_compile(self):
        csv_text = f"{GPU_A}, 101, 2048\nGPU-OTHER-UUID, 202, 1024\nN/A, 303, N/A\n"
        parsed = _child_parse_compute_apps(csv_text, GPU_A, True)
        self.assertTrue(parsed["ok"])
        self.assertEqual([p["pid"] for p in parsed["processes"]], [101, 303])  # unmapped N/A kept (fail closed)
        self.assertEqual(parsed["processes"][0]["memory_bytes"], 2048 * 1024**2)
        self.assertIsNone(parsed["processes"][1]["memory_bytes"])

        bad = _child_parse_compute_apps(f"{GPU_A}, not-a-pid, 100\n", GPU_A, True)
        self.assertFalse(bad["ok"])
        no_uuid = _child_parse_compute_apps("101, 512\n", GPU_A, False)
        self.assertTrue(no_uuid["ok"])
        self.assertEqual(no_uuid["processes"][0]["pid"], 101)

        show_text = (
            "Id=r402-x.service\nLoadState=loaded\nActiveState=active\nSubState=exited\n"
            "MainPID=0\nControlGroup=\nExecMainStatus=0\n"
            "ExecStart=/usr/bin/python -c 'a=b;c=d' --foo=bar\n"
        )
        u = _child_parse_systemctl_show(show_text, "r402-x.service")
        self.assertEqual(u["main_pid"], 0)
        self.assertEqual(u["control_group"], "")
        self.assertIn("a=b;c=d", u["exec_start"])
        u_missing = _child_parse_systemctl_show(
            "ActiveState=active\nSubState=exited\nMainPID=0\n", "u.service")
        self.assertIsNone(u_missing["control_group"])
        self.assertFalse(stale_unit_cleanup_decision(u_missing, "stop")["actionable"])

        for script in (
            build_lease_probe_script({"device_uuid": GPU_A, "unit_names": ["r402-a1b2c3d4e5.service"],
                                      "pids": [1]}),
            build_lease_unit_action_script("r402-a1b2c3d4e5.service", "stop"),
            build_pid_probe_script([os.getpid()]),
        ):
            compile(script, "<embedded-probe>", "exec")

        # Execute pure stdlib PID probe via real `python -I -` (no GPU, no SSH, no systemctl).
        pid = os.getpid()
        proc = subprocess.run([sys.executable, "-I", "-"], input=build_pid_probe_script([pid]).encode("utf-8"),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr[:200])
        out = json.loads(proc.stdout.decode("utf-8"))
        self.assertIn(str(pid), out["alive"])


class CapabilityAdmissionTests(R6LeaseTestBase):
    def _healthy_snapshot(self):
        payload = {
            "cpu": {"ok": True, "logical_cores": 32, "physical_cores": 16, "model": "Xeon"},
            "gpu": {
                "ok": True, "nvidia_smi_available": True, "torch_installed": True,
                "torch_version": "2.10.0", "cuda_available": True, "device_count": 1,
                "devices": [{
                    "index": 0, "uuid": GPU_A, "name": "Tesla V100S", "capability": [7, 0],
                    "compute_capability": "7.0", "driver_version": "550.54.15",
                    "total_memory_bytes": 16 * GIB, "free_memory_bytes": 15 * GIB,
                }],
            },
            "storage": {"ok": True, "items": []},
            "cache": {"ok": True, "items": []},
            "driver": {"ok": True, "nvidia_smi_available": True, "nvidia_driver_version": "550.54.15"},
            "framework": {"ok": True, "python_version": "3.12.0", "packages": {}},
        }

        def fake_runner(argv, *, input=None, timeout=None):
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload).encode("utf-8"),
                                               stderr=b"")

        reg = EnvironmentRegistry()
        spec = EnvironmentSpec.local(self.p1, "env7a", python_executable="python3")
        rec = reg.register(spec)
        snap = probe_environment(rec.ref, reg, runner=fake_runner, clock=lambda: self.now,
                                 now=self.now, ttl_seconds=60)
        self.assertEqual(snap.state, "READY")
        return snap

    def test_07a_capability_snapshot_and_explicit_approval_required(self):
        snap = self._healthy_snapshot()
        self.q("needapproval", device=GPU_A)
        with self.assertRaises(LeaseUnavailable) as cm:
            self.mgr.acquire("needapproval", owner="w", approve_gpu=False, capability_snapshot=snap)
        self.assertEqual(cm.exception.code, APPROVAL_REQUIRED)

        self.q("confirmedjob", device=GPU_A, confirmed=True)
        g0 = self.mgr.acquire("confirmedjob", owner="w0", approve_gpu=False, capability_snapshot=snap)
        self.mgr.release("confirmedjob", "w0", g0.lease_generation)

        self.q("wrongcard", device=GPU_B)
        with self.assertRaises(LeaseUnavailable) as cm2:
            self.mgr.acquire("wrongcard", owner="w", approve_gpu=True, capability_snapshot=snap)
        self.assertEqual(cm2.exception.code, CAPABILITY_HOLD)

        self.now += 120
        with self.assertRaises(LeaseUnavailable) as cm3:
            self.mgr.acquire("needapproval", owner="w", approve_gpu=True, capability_snapshot=snap)
        self.assertEqual(cm3.exception.code, CAPABILITY_HOLD)

        self.now = datetime(2026, 12, 26, 11, 0, 0, tzinfo=timezone.utc).timestamp()
        snap2 = self._healthy_snapshot()
        g = self.mgr.acquire("needapproval", owner="w", approve_gpu=True, capability_snapshot=snap2)
        self.assertEqual(g.device_uuid, GPU_A)


class GpuSlotGuardTests(R6LeaseTestBase):
    def test_pressure_and_legacy_slot_checks(self):
        pressure({"free_memory_bytes": 3 * GIB}, 2 * GIB)
        for bad in ({"free_memory_bytes": None}, {"free_memory_bytes": 1}, {"free_memory_bytes": True}):
            with self.assertRaises(ContractError):
                pressure(bad, 2 * GIB)

        lock_file = Path(self.tmp.name) / "slot.lock"
        with self.assertRaises(ContractError):
            with slot(2 * GIB, lock_path=lock_file, peek={"device_count": 1, "free_memory_bytes": 4 * GIB},
                      runner=lambda argv, timeout: subprocess.CompletedProcess(
                          argv, 0, stdout=str(os.getpid() + 999).encode(), stderr=b"")):
                self.fail("external compute job must block slot")
        with slot(2 * GIB, lock_path=lock_file, peek={"device_count": 1, "free_memory_bytes": 4 * GIB},
                  runner=lambda argv, timeout: subprocess.CompletedProcess(
                      argv, 0, stdout=(str(os.getpid()) + "\n").encode(), stderr=b"")) as p:
            self.assertEqual(p["device_count"], 1)

    def test_guarded_cpu_passthrough_and_gpu_exception_releases_lease(self):
        self.inspector.observe_calls.clear()

        @guarded
        def cpu_fn(x, *, device="cuda"):
            return x * 2

        self.assertEqual(cpu_fn(21, device="cpu"), 42)
        self.assertEqual(self.inspector.observe_calls, [])

        @guarded
        def execute_native_bounded(**kwargs):
            return "explicit refusal preserved"

        self.assertEqual(execute_native_bounded(device="cuda"), "explicit refusal preserved")

        self.q("decj", device=GPU_A)

        @guarded(store=self.store, inspector=self.inspector, device_uuid=GPU_A)
        def crashing_job(*, device="cuda", **_kw):
            self.assertIsNotNone(self.mgr.get_active_lease(device_uuid=GPU_A))
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            crashing_job(device="cuda", lease_job_id="decj", lease_owner="wg", approve_gpu=True)
        self.assertIsNone(self.mgr.get_active_lease(device_uuid=GPU_A))
        self.assertEqual(self.mgr.evaluate("decj")["state"], "INTERRUPTED")

    def test_gpu_lease_context_explicit_finish_unfinished_and_sigterm_handler(self):
        self.q("ctx1", device=GPU_A)
        with gpu_lease(self.store, "ctx1", "w1", device_uuid=GPU_A, project_id=self.p1,
                       inspector=self.inspector, approve_gpu=True, auto_heartbeat=False) as ex:
            self.assertEqual(ex.leaseGeneration, ex.lease_generation)
            ex.commit_stage("s1", {"step": 5}, verify_artifact=lambda r: True, resume_ref="ckpt://ctx/5")
            ex.finish("SUCCEEDED")
        self.assertEqual(self.mgr.evaluate("ctx1")["state"], "SUCCEEDED")
        self.assertIsNone(self.mgr.get_active_lease(device_uuid=GPU_A))

        self.q("ctx2", device=GPU_A)
        with gpu_lease(self.store, "ctx2", "w2", device_uuid=GPU_A, project_id=self.p1,
                       inspector=self.inspector, approve_gpu=True, auto_heartbeat=False,
                       seal_cursor=lambda: "ckpt://ctx2/sealed"):
            pass
        self.assertEqual(self.mgr.evaluate("ctx2")["state"], "INTERRUPTED")
        self.assertEqual(self.mgr.get_job("ctx2")["resume_ref"], "ckpt://ctx2/sealed")

        # SIGTERM opt-in handler raises KeyboardInterrupt and releases attributable lease.
        calls = []

        def fake_signal_calls(sig, handler):
            calls.append(handler)
            return "ORIGINAL_HANDLER"

        self.q("termj", device=GPU_B)
        term_info = {}

        def seal_for_term():
            term_info["active_at_seal"] = self.mgr.can_commit("termj", "wt", 1)
            return "ckpt://term/sealed"

        with patch("signal.signal", side_effect=fake_signal_calls):
            with self.assertRaises(KeyboardInterrupt):
                with gpu_lease(self.store, "termj", "wt", device_uuid=GPU_B, project_id=self.p1,
                               inspector=self.inspector, approve_gpu=True, auto_heartbeat=False,
                               handle_term=True, seal_cursor=seal_for_term):
                    term_handler = calls[0]
                    self.assertTrue(callable(term_handler))
                    term_handler(signal.SIGTERM, None)

        self.assertTrue(term_info.get("active_at_seal"), "cursor must seal while lease still active")
        self.assertIsNone(self.mgr.get_active_lease(device_uuid=GPU_B))
        self.assertEqual(self.mgr.get_job("termj")["resume_ref"], "ckpt://term/sealed")
        self.assertEqual(calls[-1], "ORIGINAL_HANDLER")


class ExtraSafetyAndTimezoneTests(R6LeaseTestBase):
    def test_expired_lease_vram_low_or_external_process_blocks_reclaim(self):
        # Case 1: workload process dead, no compute-app rows, but VRAM still occupied below min_free.
        self.q("oldv", device=GPU_A)
        g = self.acq("oldv", owner="wo", ttl_seconds=20, workload_pid=400)
        self.inspector.alive[400] = False
        self.now += 30
        self.inspector.set_device(GPU_A, processes=[], free_memory_bytes=1 * GIB)
        rec = self.mgr.reconcile()
        self.assertEqual(rec["reclaimed"], 0)
        self.assertEqual(rec["results"][0]["reason_code"], GPU_MEMORY_LOW)
        self.assertIsNotNone(self.mgr.get_active_lease(device_uuid=GPU_A))
        self.q("newv", device=GPU_A)
        with self.assertRaises(LeaseUnavailable) as cm:
            self.acq("newv", owner="wn")
        self.assertEqual(cm.exception.code, GPU_MEMORY_LOW)
        self.assertEqual(self.inspector.cleanup_calls, [])

        # Free VRAM returns to normal -> verified reclaim succeeds.
        self.inspector.set_device(GPU_A, processes=[], free_memory_bytes=16 * GIB)
        rec2 = self.mgr.reconcile()
        self.assertTrue(any(r.get("reclaimed") for r in rec2["results"]))

        # Case 2: old process dead, but a foreign process now occupies the GPU -> never reclaim/kill.
        self.q("oldw", device=GPU_B)
        gw = self.acq("oldw", owner="wow", ttl_seconds=20, workload_pid=401)
        self.inspector.alive[401] = False
        self.now += 30
        self.inspector.set_device(GPU_B, processes=[{"pid": 5000, "memory_bytes": 3 * GIB}],
                                  free_memory_bytes=12 * GIB)
        self.q("neww", device=GPU_B)
        with self.assertRaises(LeaseUnavailable) as cm2:
            self.acq("neww", owner="wn2")
        self.assertEqual(cm2.exception.code, EXTERNAL_GPU_PROCESS)
        self.assertEqual(cm2.exception.info["blocking_pids"], [5000])
        self.assertEqual(self.inspector.cleanup_calls, [])

    def test_target_server_timezone_and_untracked_foreign_unit_untouched(self):
        own_unit = "r402-own1234567.service"
        foreign_unit = "research-priority-unit.service"
        self.inspector.units[own_unit] = _exited_leftover_unit(own_unit)
        self.inspector.units[foreign_unit] = _exited_leftover_unit(foreign_unit)
        self.inspector.set_device(
            GPU_A, server_timezone="America/New_York", server_utc_offset="-05:00")
        self.q("tzj", device=GPU_A, tracked_units=[own_unit])
        g = self.acq("tzj", owner="wtz")
        self.assertEqual(g.server_timezone, "-05:00")
        self.assertTrue(g.server_time_local.endswith("-05:00"))
        granted = [e for e in self.mgr.events(job_id="tzj") if e["kind"] == "LEASE_GRANTED"][0]
        self.assertEqual(granted["server_timezone"], "-05:00")
        self.assertTrue(granted["server_time_local"].endswith("-05:00"))

        # Only the tracked unit was cleaned; unrelated foreign unit never touched.
        self.assertIn((own_unit, "stop"), self.inspector.cleanup_calls)
        self.assertNotIn((foreign_unit, "stop"), self.inspector.cleanup_calls)
        self.assertEqual(self.inspector.units[foreign_unit]["active_state"], "active")
        self.assertNotIn((foreign_unit, "reset-failed"), self.inspector.cleanup_calls)

    def test_toctou_heartbeat_during_probe_aborts_unexpired_reclaim(self):
        self.q("toctou", device=GPU_A)
        g = self.acq("toctou", owner="wT", ttl_seconds=60, workload_pid=321)
        self.inspector.alive[321] = False  # unexpired reconcile would probe to reclaim dead child
        state = {"fired": False}

        def on_observe(unit_names, pids, now):
            if not state["fired"]:
                state["fired"] = True
                # Simulate live owner heartbeat + child still alive landing DURING our probe.
                self.inspector.alive[321] = True
                self.now += 1.0
                self.mgr.heartbeat("toctou", "wT", g.lease_generation, ttl_seconds=60)
            return {"free_memory_bytes": 16 * GIB, "processes": []}

        self.inspector.observations[GPU_A] = on_observe
        rec = self.mgr.reconcile()
        # Heartbeat happened during probe, but cleanup_unit / reclaim used old observation;
        # our _reclaim_old_lease_record heartbeat_at guard must refuse to reclaim.
        self.assertEqual(rec["reclaimed"], 0)
        self.assertIsNotNone(self.mgr.get_active_lease(device_uuid=GPU_A))
        self.assertEqual(self.mgr.evaluate("toctou")["state"], "RUNNING")


if __name__ == "__main__":
    unittest.main()
