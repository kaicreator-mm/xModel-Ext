"""R4.5 T03A service integration and real Popen worker supervisor tests.

Covers project-scoped submit/replay/conflict, single-resource serial queueing with
lease heartbeats during blocking run_graph stages, real child process kill / exit 0
without native terminal, supervisor/service restart and lease reconciliation,
half-written checkpoints, plan and preflight tamper/drift, exact resume step/token
progression without duplicate stage writes, cancel cleanup, and real native CPU
fixture training through the supervised worker (not simulated).

Controlled test_worker runs are explicitly labeled fault-injection harness runs and
are never claimed as model training evidence. Real training evidence is limited to
the native engineering_fixture LoRA run on synthetic fixture data (or marked
NOT_RUN/skipped when the optional native runtime is absent).
"""
import copy
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections import Counter
from pathlib import Path

from xmodel_ext.contracts import canonical, digest, loads
from xmodel_ext.workflow import ApplicationService, StateConflict
from xmodel_ext.workflow import service as service_mod
from xmodel_ext.workflow.service import (
    PREFLIGHT_VERSION,
    RunSupervisor,
    _make_terminal_verifier,
    evaluate_preflight_freshness,
)

HAS_NATIVE = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "trl", "peft", "datasets"))
STEP_TOKENS = {str(i): t for i, t in enumerate([12, 14, 13, 15, 11, 16], start=1)}
STAGE_STEPS = {"stage_a": 2, "stage_b": 4, "stage_c": 6}


class ServiceRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.svc = ApplicationService(self.root / "state", approved_roots=[self.assets])
        self._services = [self.svc]
        self._threads = []
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        for s in self._services:
            try:
                s.stop_run_supervisor(timeout=15.0)
            except Exception:
                pass
        for t in self._threads:
            t.join(timeout=5.0)
        self.tmp.cleanup()

    def _new_service(self):
        s = ApplicationService(self.root / "state", approved_roots=[self.assets])
        self._services.append(s)
        return s

    def _start_thread(self, target):
        t = threading.Thread(target=target, daemon=True)
        t.start()
        self._threads.append(t)
        return t

    @staticmethod
    def _wait(cond, timeout=30.0, message="condition not reached"):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            last = cond()
            if last:
                return last
            time.sleep(0.03)
        raise AssertionError(f"{message} (last={last!r})")

    def project(self, name="svc-recovery"):
        return self.svc.create_project(name, "translation")["id"]

    def _test_cfg(self, shift=0):
        return {
            "stage_steps": dict(STAGE_STEPS),
            "step_tokens": dict(STEP_TOKENS),
            "overrides": {"tokens_a": 2 + shift},
        }

    def pf_test(self, pid, shift=0):
        pf = self.svc.run_plan_preflight(pid, kind="test_worker", _test_binding=self._test_cfg(shift))
        self.assertEqual(pf["state"], "PLANNABLE", pf.get("reasons"))
        return pf

    def submit_test(self, pid, key, shift=0, *, pf=None, background=False, confirmed=True, expected_plan=None, expected_pf=None):
        pf = pf or self.pf_test(pid, shift)
        return self.svc.submit_run(
            pid, key, expected_plan_digest=expected_plan or pf["plan_digest"],
            expected_preflight_digest=expected_pf or pf["preflight_digest"],
            confirmed=confirmed, background=background)

    def run_dir(self, run_id):
        return Path(self.svc.root) / "runs" / run_id

    def stage_calls(self, run_id):
        rd = self.run_dir(run_id)
        calls = []
        for f in sorted(rd.glob("stage-calls-gen-*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    calls.append(json.loads(line))
        return calls

    def run_updates(self, run_id):
        p = self.run_dir(run_id) / "updates.jsonl"
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_worker_subprocess_env_and_package_root_work_without_editable_install(self):
        import unittest.mock as mock
        repo_root = Path(service_mod.__file__).resolve().parents[3]
        # Simulate inherited relative PYTHONPATH=src from a parent whose cwd differs from child cwd.
        with mock.patch.dict(os.environ, {"PYTHONPATH": "src"}, clear=False):
            env = service_mod._worker_subprocess_env()
            pkg_root = Path(env["PYTHONPATH"].split(os.pathsep)[0])
            self.assertTrue(pkg_root.is_absolute())
            self.assertEqual(pkg_root, (repo_root / "src").resolve())
            self.assertEqual(service_mod._worker_package_root(), (repo_root / "src").resolve())
            self.assertTrue((pkg_root / "xmodel_ext" / "__init__.py").is_file())
            self.assertTrue((pkg_root / "xmodel_ext" / "workflow" / "service.py").is_file())
            for entry in env["PYTHONPATH"].split(os.pathsep):
                if entry:
                    self.assertTrue(Path(entry).is_absolute(), f"relative PYTHONPATH entry leaked: {entry}")
            # Spawning from an unrelated cwd must still import xmodel_ext from this checkout root.
            out = subprocess.run(
                [sys.executable, "-c", "import xmodel_ext.workflow.service as s; print(s.__file__)"],
                cwd=str(self.root), env=env, capture_output=True, text=True, timeout=30, check=True)
            self.assertEqual(Path(out.stdout.strip()).resolve(), (pkg_root / "xmodel_ext" / "workflow" / "service.py").resolve())

    # ------------------------------------------------------------------
    # 1. Duplicate submit / replay / summary conflict / project scoping
    # ------------------------------------------------------------------

    def test_same_key_same_summary_replay_and_changed_summary_conflict(self):
        pid = self.project()
        pf_a = self.pf_test(pid, 0)
        r1 = self.svc.submit_run(pid, "dup-key", pf_a["plan_digest"], pf_a["preflight_digest"],
                                 confirmed=True, background=False)
        self.assertEqual(r1["state"], "QUEUED")
        self.assertIs(r1["replayed"], False)
        self.assertEqual(r1["request_key"], "dup-key")
        self.assertEqual(r1["expected_plan_digest"], pf_a["plan_digest"])
        self.assertEqual(r1["preflight_digest"], pf_a["preflight_digest"])

        # Exact retry returns same run without adding events or resetting state.
        r2 = self.svc.submit_run(pid, "dup-key", pf_a["plan_digest"], pf_a["preflight_digest"],
                                 confirmed=True, background=False)
        self.assertEqual(r2["run_id"], r1["run_id"])
        self.assertIs(r2["replayed"], True)
        self.assertEqual(r2["state"], "QUEUED")
        self.assertEqual(len(r2["events"]), len(r1["events"]))

        # A refreshed preflight of the SAME plan summary (new instantaneous preflight_digest)
        # still replays the existing run with its original preflight binding.
        pf_a2 = self.pf_test(pid, 0)
        self.assertEqual(pf_a2["plan_digest"], pf_a["plan_digest"])
        r3 = self.svc.submit_run(pid, "dup-key", pf_a2["plan_digest"], pf_a2["preflight_digest"],
                                 confirmed=True, background=False)
        self.assertEqual(r3["run_id"], r1["run_id"])
        self.assertIs(r3["replayed"], True)
        self.assertEqual(r3["preflight_digest"], pf_a["preflight_digest"])

        # Same request key with a different plan summary -> conflict, original untouched.
        pf_b = self.pf_test(pid, shift=3)
        self.assertNotEqual(pf_b["plan_digest"], pf_a["plan_digest"])
        with self.assertRaises(StateConflict):
            self.svc.submit_run(pid, "dup-key", pf_b["plan_digest"], pf_b["preflight_digest"],
                                confirmed=True, background=False)
        self.assertEqual(self.svc.project_run_status(pid, r1["run_id"])["state"], "QUEUED")

        # request_key is project-scoped: same string in another project gets its own run.
        pid2 = self.project("other-project")
        pf_other = self.pf_test(pid2, 0)
        other = self.svc.submit_run(pid2, "dup-key", pf_other["plan_digest"], pf_other["preflight_digest"],
                                    confirmed=True, background=False)
        self.assertNotEqual(other["run_id"], r1["run_id"])
        with self.assertRaises(KeyError):
            self.svc.project_run_status(pid, other["run_id"])
        with self.assertRaises(KeyError):
            self.svc.cancel_project_run(pid, other["run_id"])
        self.assertEqual(self.svc.project_run_status(pid2, other["run_id"])["state"], "QUEUED")

        # Replay after execution returns the same run in its current persisted state.
        fin = self.svc.supervise_run(r1["run_id"], expected_plan_id=r1["plan_id"])
        self.assertEqual(fin["state"], "COMPLETE")
        r4 = self.svc.submit_run(pid, "dup-key", pf_a["plan_digest"], pf_a["preflight_digest"],
                                 confirmed=True, background=False)
        self.assertEqual(r4["run_id"], r1["run_id"])
        self.assertEqual(r4["state"], "COMPLETE")
        # T05B explicit contract migration: candidate-only runs capability, never SUPPORTED.
        caps = self.svc.workspace()["capabilities"]
        self.assertEqual(caps["runs"], "CANDIDATE")
        self.assertNotEqual(caps["runs"], "SUPPORTED")
        self.assertEqual(caps["evaluation"], "PENDING")

    # ------------------------------------------------------------------
    # 2. Single resource busy / queue wait without preemption + lease heartbeat
    # ------------------------------------------------------------------

    def test_resource_busy_queue_waits_and_lease_maintained_during_blocking_run_graph(self):
        pid = self.project()
        pf = self.pf_test(pid, 0)
        ra = self.svc.submit_run(pid, "busy-a", pf["plan_digest"], pf["preflight_digest"],
                                 confirmed=True, background=False)
        rb = self.svc.submit_run(pid, "busy-b", pf["plan_digest"], pf["preflight_digest"],
                                 confirmed=True, background=False)
        self.assertNotEqual(ra["run_id"], rb["run_id"])
        self.svc._set_test_faults(ra["run_id"], {"block_stage": "stage_a"})

        sup = RunSupervisor(self.svc, lease_ttl=2)
        self.addCleanup(sup.stop, 10.0)
        out = []
        t = self._start_thread(lambda: out.append(sup.supervise_run(ra["run_id"], lease_ttl=2, timeout=60)))

        rd_a = self.run_dir(ra["run_id"])
        self._wait(lambda: (rd_a / "blocked-stage_a-gen-1.json").is_file(), message="stage_a block marker missing")
        row_a = self.svc.store.run(ra["run_id"])
        initial_expires = row_a["expires"]
        # Heartbeat extends lease while run_graph handler is blocked on marker file.
        self._wait(lambda: self.svc.store.run(ra["run_id"])["expires"] > initial_expires,
                   message="lease was not renewed during blocking run_graph stage")

        # Another service instance (post-disconnect / second process) still sees RUNNING and busy.
        svc_b = self._new_service()
        svc_b.store.reconcile()
        self.assertEqual(svc_b.store.run(ra["run_id"])["state"], "RUNNING")
        self.assertTrue(svc_b.store.busy())
        # Competing claim of queued run b is refused and never preempts run a.
        with self.assertRaises(StateConflict):
            svc_b.supervise_run(rb["run_id"])
        self.assertIsNone(svc_b.store.claim_next("intruder-owner"))
        rb_now = self.svc.project_run_status(pid, rb["run_id"])
        self.assertEqual((rb_now["state"], rb_now["owner"], rb_now["generation"]), ("QUEUED", None, 0))
        self.assertEqual(self.svc.store.run(ra["run_id"])["owner"], row_a["owner"])

        # Release block -> run a finishes with verified native terminal -> FIFO run b can run.
        (rd_a / "release-stage_a").write_bytes(b"release")
        t.join(timeout=30)
        self.assertFalse(t.is_alive())
        self.assertEqual(out[-1]["state"], "COMPLETE", out[-1].get("detail"))
        fin_b = svc_b.supervise_next_run(lease_ttl=10, timeout=60)
        self.assertEqual(fin_b["run_id"], rb["run_id"])
        self.assertEqual(fin_b["state"], "COMPLETE")
        self.assertFalse(svc_b.store.busy())

    # ------------------------------------------------------------------
    # 3. Exit 0 without native terminal is INTERRUPTED; bad terminals rejected
    # ------------------------------------------------------------------

    def test_exit_zero_without_native_terminal_and_tampered_terminal_verifier(self):
        pid = self.project()
        r = self.submit_test(pid, "exit-zero")
        self.svc._set_test_faults(r["run_id"], {"exit_zero_without_terminal": True})
        out = self.svc.supervise_run(r["run_id"], expected_plan_id=r["plan_id"], timeout=60)
        self.assertEqual(out["state"], "INTERRUPTED")
        self.assertIsNone(out["owner"])
        self.assertIsNone(out["expires"])
        self.assertFalse(out["terminal"])
        self.assertTrue(out["recovery_required"])
        exits = [e for e in out["events"] if e["kind"] == "WORKER_EXITED"]
        self.assertEqual(len(exits), 1)
        self.assertEqual(exits[0]["detail"]["exit_code"], 0)
        self.assertIs(exits[0]["detail"]["native_terminal_verified"], False)
        self.assertFalse(any(e["kind"] == "COMPLETE" for e in out["events"]))
        self.assertEqual(len(out["stages"]), 3)
        self.assertFalse(self.svc.store.busy())

        # Resume after fault cleared skips all 3 committed stages -> COMPLETE with native terminal.
        self.svc._set_test_faults(r["run_id"], {})
        res = self.svc.resume_project_run(pid, r["run_id"], expected_plan_digest=r["expected_plan_digest"],
                                          background=False)
        self.assertEqual(res["state"], "QUEUED")
        fin = self.svc.supervise_run(r["run_id"], expected_plan_id=r["plan_id"], timeout=60)
        self.assertEqual(fin["state"], "COMPLETE")
        self.assertIn("native_terminal_digest", fin)
        self.assertEqual(sum(1 for e in fin["events"] if e["kind"] == "STAGE_COMMITTED"), 3)
        # Attempt 2 invoked zero stage handlers because all 3 stages were verified complete.
        self.assertFalse((self.run_dir(r["run_id"]) / "stage-calls-gen-2.jsonl").exists())

        # Direct server terminal-verifier checks: completed run released ownership so its terminal
        # receipt cannot be replayed against a non-owned run; wrong owner/generation also rejected.
        nt_path = self.run_dir(r["run_id"]) / "native-terminal-receipt-2.json"
        nt = loads(nt_path.read_text(encoding="utf-8"))
        claims = [e["detail"] for e in fin["events"] if e["kind"] == "CLAIMED"]
        g2_owner, g2_gen = claims[-1]["owner"], claims[-1]["generation"]
        good_v = _make_terminal_verifier(self.svc.store, self.run_dir(r["run_id"]), r["plan_id"],
                                         r["run_id"], g2_owner, g2_gen, list(fin["stage_order"]))
        self.assertIs(good_v(nt), False)
        other_run = self.submit_test(pid, "verify-other-run", shift=2)
        other_v = _make_terminal_verifier(self.svc.store, self.run_dir(other_run["run_id"]), other_run["plan_id"],
                                          other_run["run_id"], g2_owner, g2_gen, list(other_run["stage_order"]))
        self.assertIs(other_v(nt), False)
        tampered_nt = dict(nt)
        tampered_nt["step"] = int(tampered_nt["step"]) + 1
        self.assertIs(good_v(tampered_nt), False)
        wrong_name_nt = dict(nt)
        wrong_name_nt["path"] = "native-terminal-1.json"
        self.assertIs(good_v(wrong_name_nt), False)

    # ------------------------------------------------------------------
    # 4. External process kill -> record_worker_exit with real exit code -> resume
    # ------------------------------------------------------------------

    def test_external_process_kill_records_exit_code_and_resume_exact_steps_no_duplicate_writes(self):
        pid = self.project()
        ctrl = self.submit_test(pid, "ctrl-run", shift=4)
        ctrl_fin = self.svc.supervise_run(ctrl["run_id"], expected_plan_id=ctrl["plan_id"], timeout=60)
        self.assertEqual(ctrl_fin["state"], "COMPLETE")
        ctrl_updates = [(u["step"], u["tokens"]) for u in self.run_updates(ctrl["run_id"])]
        self.assertEqual(ctrl_updates, [(i, STEP_TOKENS[str(i)]) for i in range(1, 7)])

        r = self.submit_test(pid, "kill-run", shift=4)
        self.svc._set_test_faults(r["run_id"], {"block_stage": "stage_b"})
        sup = RunSupervisor(self.svc)
        self.addCleanup(sup.stop, 10.0)
        out_box, err_box = [], []

        def run_first():
            try:
                out_box.append(sup.supervise_run(r["run_id"], lease_ttl=30, timeout=90))
            except BaseException as exc:
                err_box.append(exc)

        t = self._start_thread(run_first)
        rd = self.run_dir(r["run_id"])
        self._wait(lambda: (rd / "blocked-stage_b-gen-1.json").is_file(), message="stage_b block marker missing")
        # stage_a must be committed before entering stage_b.
        mid = self.svc.store.run(r["run_id"])
        self.assertEqual([s["stage_id"] for s in mid["stages"]], ["stage_a"])
        stage_a_path = rd / mid["stages"][0]["receipt"]["path"]
        stage_a_bytes_before = stage_a_path.read_bytes()

        proc_entry = self._wait(lambda: sup._active.get(r["run_id"]), message="active child process handle missing")
        proc = proc_entry["proc"]
        self.assertIsNone(proc.poll(), "worker exited before external kill")
        proc.kill()
        observed_rc = proc.wait(timeout=15)
        t.join(timeout=30)
        self.assertFalse(t.is_alive())
        self.assertEqual(err_box, [])
        interrupted = out_box[-1]
        self.assertEqual(interrupted["state"], "INTERRUPTED")
        self.assertIsNone(interrupted["owner"])
        exits = [e["detail"] for e in interrupted["events"] if e["kind"] == "WORKER_EXITED"]
        self.assertEqual(len(exits), 1)
        self.assertEqual(exits[0]["exit_code"], observed_rc)
        self.assertEqual(exits[0]["exit_code"], sup.exit_codes[r["run_id"]])
        self.assertIs(exits[0]["native_terminal_verified"], False)

        # Leftover uncommitted files exist from killed process; clear faults and resume on a new service instance.
        svc_restart = self._new_service()
        self.svc._set_test_faults(r["run_id"], {})
        resumed = svc_restart.resume_project_run(pid, r["run_id"],
                                                 expected_plan_digest=r["expected_plan_digest"], background=False)
        self.assertEqual(resumed["state"], "QUEUED")
        self.assertEqual(resumed["generation"], 1)
        fin = svc_restart.supervise_run(r["run_id"], expected_plan_id=r["plan_id"], timeout=60)
        self.assertEqual(fin["state"], "COMPLETE", fin.get("detail"))
        self.assertEqual(fin["step"], 6)
        self.assertEqual(fin["supervised_tokens"], 81)
        self.assertEqual([(u["step"], u["tokens"]) for u in self.run_updates(r["run_id"])], ctrl_updates)
        self.assertEqual(stage_a_path.read_bytes(), stage_a_bytes_before, "stage_a file was rewritten on resume")
        self.assertEqual([s["stage_id"] for s in fin["stages"]], ["stage_a", "stage_b", "stage_c"])
        self.assertEqual(sum(1 for e in fin["events"] if e["kind"] == "STAGE_COMMITTED"), 3)
        counts = Counter(c["stage_id"] for c in self.stage_calls(r["run_id"]))
        self.assertEqual(counts, {"stage_a": 1, "stage_b": 2, "stage_c": 1})

        # Stage b is only in committed receipts from attempt 2, never from killed attempt 1.
        self.assertTrue(fin["stages"][1]["receipt"]["path"].startswith("stages/attempt-2/"), fin["stages"][1]["receipt"]["path"])
        for s in fin["stages"]:
            self.assertNotIn(".partial", s["receipt"]["path"])

        # Final native checkpoint manifest seals exact update and token sequence.
        from xmodel_ext.workflow.state import load_checkpoint
        latest = loads((rd / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        manifest = load_checkpoint(rd / "checkpoints" / latest["directory"], expected_plan_id=r["plan_id"])
        self.assertEqual(manifest["components"]["sampler"]["updates"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(sum(manifest["components"]["sampler"]["tokens_per_step"]), 81)

    # ------------------------------------------------------------------
    # 5. Internal fault kill mid-stage + restart resume step/token parity
    # ------------------------------------------------------------------

    def test_fault_kill_after_step_checkpoint_and_resume_parity_with_control(self):
        pid = self.project()
        ctrl = self.submit_test(pid, "parity-ctrl", shift=1)
        ctrl_fin = self.svc.supervise_run(ctrl["run_id"], expected_plan_id=ctrl["plan_id"], timeout=60)
        self.assertEqual(ctrl_fin["state"], "COMPLETE")

        r = self.submit_test(pid, "parity-kill", shift=1)
        self.svc._set_test_faults(r["run_id"], {"kill_stage": "stage_b", "kill_step": 3, "half_write_on_stage": "stage_b"})
        out = self.svc.supervise_run(r["run_id"], expected_plan_id=r["plan_id"], timeout=60)
        self.assertEqual(out["state"], "INTERRUPTED")
        self.assertEqual(out["completed_stages"], ["stage_a"])
        # Committed-stage progress reflects stage_a (step 2); latest mid-stage checkpoint sealed step 3.
        self.assertEqual((out["step"], out["supervised_tokens"]), (2, 26))
        latest = loads((self.run_dir(r["run_id"]) / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        self.assertEqual(latest["step"], 3)
        self.assertEqual(latest["supervised_tokens"], 39)
        rd = self.run_dir(r["run_id"])
        self.assertTrue(list((rd / "checkpoints").glob(".staging-*")), "staging leftovers expected for negative case")

        # Resume via a fresh ApplicationService (restart semantics).
        svc2 = self._new_service()
        self.svc._set_test_faults(r["run_id"], {})
        svc2.resume_project_run(pid, r["run_id"], expected_plan_digest=r["expected_plan_digest"], background=False)
        fin = svc2.supervise_run(r["run_id"], expected_plan_id=r["plan_id"], timeout=60)
        self.assertEqual(fin["state"], "COMPLETE", fin.get("detail"))
        self.assertEqual((fin["step"], fin["supervised_tokens"]), (ctrl_fin["step"], ctrl_fin["supervised_tokens"]))
        self.assertEqual([(u["step"], u["tokens"]) for u in self.run_updates(r["run_id"])],
                         [(u["step"], u["tokens"]) for u in self.run_updates(ctrl["run_id"])])
        self.assertTrue(list((rd / "stages").glob("uncommitted-*.partial")), "killed run should leave an uncommitted partial file")
        self.assertTrue(isinstance(fin.get("native_terminal_digest"), str) and fin["native_terminal_digest"])
        self.assertNotEqual(fin["native_terminal_digest"], ctrl_fin["native_terminal_digest"])
        self.assertEqual(len(fin["stages"]), 3)
        self.assertFalse(self.svc.store.busy())

    # ------------------------------------------------------------------
    # 6. Restart persistence, expired lease orphan reaping without preemption,
    #    and no-resume without complete checkpoint (new attempt required)
    # ------------------------------------------------------------------

    def test_restart_persistence_orphan_liveness_and_no_checkpoint_resume_fails_closed(self):
        pid = self.project()
        ra = self.submit_test(pid, "restart-a", shift=2)
        rb = self.submit_test(pid, "restart-b", shift=2)
        # New ApplicationService on same SQLite root sees persisted QUEUED runs.
        svc_b = self._new_service()
        self.assertEqual(svc_b.project_run_status(pid, ra["run_id"])["state"], "QUEUED")
        self.assertEqual(svc_b.project_run_status(pid, rb["run_id"])["state"], "QUEUED")

        # Simulate an older supervisor that claimed run A and then disappeared, leaving a real child process.
        owner = "crashed-supervisor-owner"
        gen = svc_b.store.claim(ra["run_id"], owner, ttl=30, expected_plan_id=ra["plan_id"])
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        try:
            info = {"run_id": ra["run_id"], "owner": owner, "generation": gen,
                    "pid": sleeper.pid, "started_at": time.time()}
            (self.run_dir(ra["run_id"]) / "worker-process.json").write_bytes(canonical(info))

            real_clock = svc_b.store.clock
            try:
                svc_b.store.clock = lambda: real_clock() + 120.0
                svc_b.store.reconcile()
            finally:
                svc_b.store.clock = real_clock

            row_a = svc_b.store.run(ra["run_id"])
            self.assertEqual(row_a["state"], "RECOVERY_REQUIRED")
            self.assertTrue(svc_b.store.busy(), "RECOVERY_REQUIRED must keep resource busy")
            # Live orphan worker cannot be preempted or acknowledged reaped.
            rep1 = svc_b.reap_orphans()
            self.assertEqual(rep1["reaped"], [])
            self.assertTrue(any(x["run_id"] == ra["run_id"] for x in rep1["still_running"]))
            self.assertEqual(svc_b.store.run(ra["run_id"])["state"], "RECOVERY_REQUIRED")
            with self.assertRaises(StateConflict):
                svc_b.store.claim(rb["run_id"], "next-worker", ttl=30)
            self.assertIsNone(svc_b.store.claim_next("next-worker"))

            # Kill the orphan process -> verified dead PID lets reaper acknowledge and release resource.
            sleeper.kill()
            sleeper.wait(timeout=15)
            self.assertFalse(sleeper.poll() is None)
            rep2 = svc_b.reap_orphans()
            self.assertTrue(any(x["run_id"] == ra["run_id"] for x in rep2["reaped"]), rep2)
            row_a2 = svc_b.store.run(ra["run_id"])
            self.assertEqual(row_a2["state"], "INTERRUPTED")
            self.assertIsNone(row_a2["owner"])
            self.assertIsNone(row_a2["expires"])
            self.assertFalse(svc_b.store.busy())

            # Run A never produced a complete checkpoint -> resume fails closed; NEW attempt via new request_key works.
            with self.assertRaises(ValueError):
                svc_b.resume_project_run(pid, ra["run_id"], expected_plan_digest=ra["expected_plan_digest"],
                                         background=False)
            self.assertEqual(svc_b.store.run(ra["run_id"])["state"], "INTERRUPTED")

            fresh = self.submit_test(pid, "fresh-after-no-checkpoint", shift=2)
            self.assertEqual(fresh["stages"], [])
            fin_b = svc_b.supervise_run(rb["run_id"], expected_plan_id=rb["plan_id"], timeout=60)
            self.assertEqual(fin_b["state"], "COMPLETE")
        finally:
            if sleeper.poll() is None:
                sleeper.kill()
                sleeper.wait(timeout=10)

    # ------------------------------------------------------------------
    # 7. Half-written checkpoint fail-closed matrix + new attempt allowed
    # ------------------------------------------------------------------

    def test_half_written_checkpoints_fail_resume_closed_and_new_attempt_allowed(self):
        from xmodel_ext.contracts import canonical as canon
        pid = self.project()
        modes = ["manifest_truncated", "payload_corrupt", "payload_missing",
                 "extra_partial_file", "plan_drift_manifest", "moved_to_staging"]
        for idx, mode in enumerate(modes):
            with self.subTest(mode=mode):
                r = self.submit_test(pid, f"ckpt-{mode}", shift=10 + idx)
                self.svc._set_test_faults(r["run_id"], {"kill_stage": "stage_b", "kill_step": 3})
                out = self.svc.supervise_run(r["run_id"], expected_plan_id=r["plan_id"], timeout=60)
                self.assertEqual(out["state"], "INTERRUPTED")
                rd = self.run_dir(r["run_id"])
                latest = loads((rd / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
                ck = (rd / "checkpoints" / latest["directory"]).resolve()

                if mode == "manifest_truncated":
                    raw = (ck / "manifest.json").read_bytes()
                    (ck / "manifest.json").write_bytes(raw[:len(raw) // 2])
                elif mode == "payload_corrupt":
                    (ck / "checkpoint_meta.json").write_bytes(b"corrupted-not-json")
                elif mode == "payload_missing":
                    (ck / "checkpoint_meta.json").unlink()
                elif mode == "extra_partial_file":
                    (ck / "manifest.json.partial").write_bytes(b"partial")
                elif mode == "plan_drift_manifest":
                    m = loads((ck / "manifest.json").read_text(encoding="utf-8"))
                    m["plan_id"] = self.pf_test(pid, shift=99)["plan_digest"]
                    (ck / "manifest.json").write_bytes(canon(m) + b"\n")
                elif mode == "moved_to_staging":
                    os.rename(str(ck), str(ck.parent / (".staging-moved-" + ck.name)))

                before_events = len(self.svc.store.run(r["run_id"])["events"])
                with self.assertRaises(ValueError, msg=mode):
                    self.svc.resume_project_run(pid, r["run_id"],
                                                expected_plan_digest=r["expected_plan_digest"], background=False)
                after = self.svc.store.run(r["run_id"])
                self.assertEqual(after["state"], "INTERRUPTED")
                self.assertEqual(len(after["events"]), before_events)
                self.assertFalse(any(e["kind"] == "RESUME_QUEUED" for e in after["events"]))
                with self.assertRaises(StateConflict):
                    self.svc.store.claim(r["run_id"], "cannot-claim")

                # Without complete verified checkpoint only a NEW attempt (new request key) is allowed.
                fresh = self.submit_test(pid, f"new-attempt-{mode}", shift=50 + idx)
                self.assertEqual(fresh["state"], "QUEUED")
                self.assertEqual(fresh["stages"], [])
                self.svc.cancel_project_run(pid, fresh["run_id"])

    # ------------------------------------------------------------------
    # 8. Plan drift on resume / retry / submit, DB tamper, preflight tamper
    # ------------------------------------------------------------------

    def test_plan_drift_and_tamper_fail_closed_on_resume_retry_and_submit(self):
        pid = self.project()
        r = self.submit_test(pid, "drift-run", shift=1)
        self.svc._set_test_faults(r["run_id"], {"kill_stage": "stage_b", "kill_step": 3})
        self.svc.supervise_run(r["run_id"], expected_plan_id=r["plan_id"], timeout=60)
        self.assertEqual(self.svc.store.run(r["run_id"])["state"], "INTERRUPTED")

        pf_other = self.pf_test(pid, shift=2)
        with self.assertRaises(ValueError):
            self.svc.resume_project_run(pid, r["run_id"], expected_plan_digest=pf_other["plan_digest"],
                                        background=False)
        self.assertEqual(self.svc.store.run(r["run_id"])["state"], "INTERRUPTED")

        # Cancelled -> retry plan drift rejected before checkpoint verify; valid retry runs cleanly.
        c_run = self.submit_test(pid, "retry-drift-run", shift=3)
        self.svc.cancel_project_run(pid, c_run["run_id"])
        with self.assertRaises(ValueError):
            self.svc.retry_project_run(pid, c_run["run_id"], expected_plan_digest=pf_other["plan_digest"],
                                       background=False)
        self.assertEqual(self.svc.store.run(c_run["run_id"])["state"], "CANCELLED")
        # Non-failed/non-cancelled run cannot be retried.
        with self.assertRaises(StateConflict):
            self.svc.retry_project_run(pid, r["run_id"], expected_plan_digest=r["expected_plan_digest"],
                                       background=False)

        # Stored RunSpec spec_json tamper in SQLite is caught by plan identity recompute on resume.
        with self.svc.store._db() as db:
            spec_row = loads(db.execute("SELECT spec_json FROM plans WHERE id=?", (r["plan_id"],)).fetchone()[0])
        spec_row["parameters_json"] = canonical({"tokens_a": 999, "tokens_b": 3, "tokens_c": 4}).decode()
        with self.svc.store._tx() as db:
            db.execute("UPDATE plans SET spec_json=? WHERE id=?", (canonical(spec_row).decode(), r["plan_id"]))
        with self.assertRaises(ValueError):
            self.svc.resume_project_run(pid, r["run_id"], expected_plan_digest=r["expected_plan_digest"],
                                        background=False)
        self.assertEqual(self.svc.store.run(r["run_id"])["state"], "INTERRUPTED")

        # Issued preflight tamper in server SQLite store is caught on submit (never trusts body).
        pf_t = self.pf_test(pid, shift=7)
        db_path = Path(self.svc.root) / "run-preflights.sqlite3"
        db = sqlite3.connect(db_path)
        try:
            orig_rj = db.execute("SELECT receipt_json FROM preflight_issuances WHERE preflight_digest=?",
                                 (pf_t["preflight_digest"],)).fetchone()[0]
            bad_r = loads(orig_rj)
            bad_r["state"] = "HOLD"
            db.execute("UPDATE preflight_issuances SET receipt_json=? WHERE preflight_digest=?",
                       (canonical(bad_r).decode(), pf_t["preflight_digest"]))
            db.commit()
        finally:
            db.close()
        with self.assertRaises((StateConflict, ValueError)):
            self.svc.submit_run(pid, "tampered-preflight", pf_t["plan_digest"], pf_t["preflight_digest"],
                                confirmed=True, background=False)
        self.assertFalse(any(x["request_key"] == "tampered-preflight" for x in self.svc.list_project_runs(pid)))

        # Unknown preflight digest (never issued by server, even self-minted PLANNABLE structure) rejected.
        fake_digest = "f" * 64
        with self.assertRaises(StateConflict):
            self.svc.submit_run(pid, "unknown-pf", fake_digest, fake_digest, confirmed=True, background=False)

    # ------------------------------------------------------------------
    # 9. Cancel cleanup for QUEUED and RUNNING runs (incl. legacy cancel route method)
    # ------------------------------------------------------------------

    def test_cancellation_cleanup_for_queued_and_running_and_next_queue_drain(self):
        pid = self.project()
        q = self.submit_test(pid, "cancel-q")
        cq = self.svc.cancel_project_run(pid, q["run_id"])
        self.assertEqual(cq["state"], "CANCELLED")
        self.assertIsNone(cq["owner"])
        self.assertEqual(cq["completed"], 0)
        self.assertFalse((self.run_dir(q["run_id"]) / "worker-process.json").exists())
        self.assertFalse(self.svc.store.busy())

        # Running cancel while blocked in run_graph stage.
        r1 = self.submit_test(pid, "cancel-running-1", shift=1)
        r2 = self.submit_test(pid, "cancel-running-2", shift=1)
        self.svc._set_test_faults(r1["run_id"], {"block_stage": "stage_b"})
        svc_bg = self._new_service()  # separate service instance = API process perspective
        svc_bg.start_run_supervisor()
        rd1 = self.run_dir(r1["run_id"])
        self._wait(lambda: (rd1 / "blocked-stage_b-gen-1.json").is_file(),
                   timeout=40, message="background worker never blocked")
        # Both submitted runs: first claimed by background supervisor FIFO, second remains QUEUED.
        row1 = self.svc.store.run(r1["run_id"])
        self.assertEqual(row1["state"], "RUNNING")
        self.assertEqual(self.svc.store.run(r2["run_id"])["state"], "QUEUED")

        # Cancel via legacy unscoped store path too (exercises cancel_requested polling in supervisor).
        self.svc.store.request_cancel(r1["run_id"])
        self.assertTrue(self.svc.store.run(r1["run_id"])["cancel_requested"])
        self.assertTrue(self.svc.store.busy(), "resource stays busy until running worker acknowledges cancel")

        self._wait(lambda: self.svc.store.run(r1["run_id"])["state"] == "CANCELLED" and
                   self.svc.store.run(r2["run_id"])["state"] == "COMPLETE", timeout=60,
                   message="cancelled run did not settle or next queued run did not run")
        f1 = svc_bg.project_run_status(pid, r1["run_id"])
        self.assertEqual(f1["state"], "CANCELLED")
        self.assertIsNone(f1["owner"])
        self.assertIsNone(f1["expires"])
        self.assertEqual(f1["cancel_requested"], 1)
        self.assertEqual(f1["completed_stages"], ["stage_a"])
        exits = [e for e in f1["events"] if e["kind"] == "WORKER_EXITED"]
        self.assertEqual(len(exits), 1, "cancelled worker exit must still be recorded via record_worker_exit")
        self.assertFalse(svc_bg.store.busy())
        svc_bg.stop_run_supervisor(timeout=20)

    # ------------------------------------------------------------------
    # 10. Preflight authenticity: server issuance store, live env, admission,
    #     M1 / L4 / L5 / L7 review regressions, asset_id ownership
    # ------------------------------------------------------------------

    def test_preflight_issuance_authenticity_live_env_and_diagnostic_not_submittable(self):
        pid_a = self.project("auth-a")
        pid_b = self.project("auth-b")
        # Stateless diagnostic plan_preflight receipts are NOT in issuance store -> not submittable.
        diag = self.svc.plan_preflight(template_id="teacher-assisted-lora", overrides={"rank": 4}, project_id=pid_a)
        with self.assertRaises(StateConflict):
            self.svc.submit_run(pid_a, "diag-submit", diag["plan_digest"], diag["preflight_digest"],
                                confirmed=True, background=False)

        # Explicit confirmation flag is mandatory even for a PLANNABLE issued preflight.
        pf = self.pf_test(pid_a, 0)
        with self.assertRaises(ValueError):
            self.svc.submit_run(pid_a, "unconfirmed", pf["plan_digest"], pf["preflight_digest"],
                                confirmed=False, background=False)
        self.assertEqual(self.svc.list_project_runs(pid_a), [])

        # Cross-project preflight digest submission fails and queues nothing for either project.
        with self.assertRaises(StateConflict):
            self.svc.submit_run(pid_b, "cross-pf", pf["plan_digest"], pf["preflight_digest"],
                                confirmed=True, background=False)
        self.assertEqual(self.svc.list_project_runs(pid_b), [])

        # Caller-supplied environment snapshot (CALLER_SUPPLIED_SNAPSHOT) never satisfies live confirmation.
        pf_snap = self.svc.run_plan_preflight(pid_a, kind="fixture", environment={"cuda": None},
                                              overrides={"rank": 4, "max_steps": 4})
        if pf_snap["state"] == "PLANNABLE":
            self.assertEqual(pf_snap["environment"]["source"], "CALLER_SUPPLIED_SNAPSHOT")
            with self.assertRaises(StateConflict):
                self.svc.submit_run(pid_a, "snapshot-pf", pf_snap["plan_digest"], pf_snap["preflight_digest"],
                                    confirmed=True, background=False)
            self.assertEqual(self.svc.list_project_runs(pid_a), [])

        # HOLD preflight (fixture rank limit exceeded) fails closed on submit.
        pf_hold = self.svc.run_plan_preflight(pid_a, kind="fixture", overrides={"rank": 32})
        self.assertEqual(pf_hold["state"], "HOLD")
        self.assertIs(pf_hold["plannable"], False)
        with self.assertRaises(StateConflict):
            self.svc.submit_run(pid_a, "hold-pf", pf_hold["plan_digest"], pf_hold["preflight_digest"],
                                confirmed=True, background=False)

        # Application admission cannot be self-declared via Python submit arguments either.
        with self.assertRaises(TypeError):
            self.svc.submit_run(pid_a, "forged-kw", pf["plan_digest"], pf["preflight_digest"],
                                confirmed=True, training_authorized=True)

    def test_review_regressions_m1_l4_l5_l7_and_model_asset_ownership(self):
        from xmodel_ext.models.registry.artifacts import ArtifactRegistry
        pid_a = self.project("review-a")
        pid_b = self.project("review-b")

        # Use a real PLANNABLE preflight receipt if native deps present, else controlled preflight for structure.
        if HAS_NATIVE:
            pf = self.svc.run_plan_preflight(pid_a, kind="fixture", overrides={"rank": 4, "max_steps": 4})
            self.assertEqual(pf["state"], "PLANNABLE", pf.get("reasons"))
        else:
            pf = self.pf_test(pid_a, 0)

        # M1: preflight_version carries PREFLIGHT_VERSION while template version retained; exact version required.
        self.assertEqual(pf.get("preflight_version"), PREFLIGHT_VERSION)
        self.assertIn("version", pf)
        bad_v = copy.deepcopy(pf)
        bad_v["preflight_version"] = "wrong-preflight-version"
        bad_v["preflight_digest"] = digest({k: v for k, v in bad_v.items() if k != "preflight_digest"})
        fv = evaluate_preflight_freshness(bad_v, project_id=pid_a)
        self.assertIs(fv["valid"], False)
        self.assertIn("PREFLIGHT_VERSION_MISMATCH", fv["reasons"])
        missing_v = {k: v for k, v in pf.items() if k != "preflight_version"}
        missing_v["preflight_digest"] = digest({k: v for k, v in missing_v.items() if k != "preflight_digest"})
        fv_missing = evaluate_preflight_freshness(missing_v, project_id=pid_a)
        self.assertIs(fv_missing["valid"], False)
        self.assertIn("PREFLIGHT_VERSION_MISMATCH", fv_missing["reasons"])

        # L4: verify_plan_preflight rejects receipt project_id != caller project (even with valid self-digest).
        if pf.get("scope") == "STUDIO_PLAN_PREFLIGHT":
            v_other = self.svc.verify_plan_preflight(pf, project_id=pid_b)
            self.assertIs(v_other["valid"], False)
            self.assertIn("PROJECT_ID_MISMATCH", v_other["reasons"])
            fv_other = evaluate_preflight_freshness(pf, project_id=pid_b)
            self.assertIs(fv_other["valid"], False)
            self.assertIn("PROJECT_ID_MISMATCH", fv_other["reasons"])

            # L5: deleting model_content_digest and re-signing self-digest must fail closed, not skip recheck.
            no_cd = copy.deepcopy(pf)
            no_cd["bindings"].pop("model_content_digest", None)
            no_cd.pop("preflight_digest", None)
            no_cd["preflight_digest"] = digest(no_cd)
            fv_nc = evaluate_preflight_freshness(no_cd, project_id=pid_a)
            self.assertIs(fv_nc["valid"], False)
            self.assertIn("MODEL_CONTENT_DIGEST_MISSING", fv_nc["reasons"])
            self.assertIs(fv_nc["model_changed"], True)

        # L7: MAPPING / controls / parameters NaN and Infinity produce structured HOLD, never raise.
        for bad_plan in (
            {"controls": {"learning_rate": float("nan")}},
            {"parameters": {"learning_rate": float("nan")}},
            {"learning_rate": float("inf"), "evaluation_protocol": {"x": float("-inf")}},
            {"overrides": {"rank": 4}, "parameters": {"max_steps": float("nan")}},
        ):
            r = self.svc.plan_preflight(bad_plan, project_id=pid_a)
            self.assertEqual(r["state"], "HOLD")
            self.assertIs(r["plannable"], False)
            self.assertTrue(r["field_errors"])
            self.assertIs(r["training_authorized"], False)
            self.assertIs(r["runnable"], False)
            self.assertEqual(digest({k: v for k, v in r.items() if k != "preflight_digest"}),
                             r["preflight_digest"])

        # model_ref asset_id ownership check against ArtifactRegistry.
        asset_root = self.assets / "artifact-root"
        asset_root.mkdir()
        weight_dir = asset_root / "model-b"
        weight_dir.mkdir()
        (weight_dir / "config.json").write_text("{}", encoding="utf-8")
        (weight_dir / "model.safetensors").write_bytes(b"\x00" * 16)
        (weight_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        reg = ArtifactRegistry(Path(self.svc.root) / "artifact-index.sqlite3", asset_root)
        rec_b = reg.register(pid_b, weight_dir, "BASE_MODEL")
        aid = rec_b["asset_id"]

        from xmodel_ext.contracts.recipe import FieldError
        with self.assertRaises(FieldError) as ctx:
            self.svc.studio_resolve_template(pid_a, "teacher-assisted-lora", {},
                                             model_ref={"asset_id": aid})
        self.assertIn("CROSS_PROJECT", ctx.exception.code)
        # Same project's own asset_id is not flagged as foreign.
        own = self.svc.studio_resolve_template(pid_b, "teacher-assisted-lora", {},
                                               model_ref={"asset_id": aid})
        self.assertEqual(own["scope"], "STUDIO_TEMPLATE_RESOLUTION")

    # ------------------------------------------------------------------
    # 11. Real native fixture training through Popen supervisor + external kill resume
    # ------------------------------------------------------------------

    @unittest.skipUnless(HAS_NATIVE, "native CPU training runtime not installed")
    def test_real_native_fixture_supervised_and_external_kill_resume(self):
        import torch
        torch.set_num_threads(1)
        pid = self.project("native-fixture")

        pf1 = self.svc.run_plan_preflight(pid, kind="fixture", overrides={"rank": 4, "max_steps": 4, "learning_rate": 1e-4})
        self.assertEqual(pf1["state"], "PLANNABLE", pf1.get("blocking_fields"))
        self.assertEqual(pf1["plan_digest_basis"], "RUN_SPEC_IDENTITY")
        self.assertEqual(pf1["preflight_version"], PREFLIGHT_VERSION)
        self.assertEqual(pf1["environment"]["source"], "LIVE_OBSERVED")
        self.assertIs(pf1["training_authorized"], False)

        # Model file drift after preflight invalidates confirmation before any run is queued.
        model_dir = Path(pf1["model"]["path"])
        weight_file = model_dir / "model.safetensors"
        orig_bytes = weight_file.read_bytes()
        try:
            weight_file.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0x01]))
            with self.assertRaises((StateConflict, ValueError)):
                self.svc.submit_run(pid, "model-drift", pf1["plan_digest"], pf1["preflight_digest"],
                                    confirmed=True, background=False)
        finally:
            weight_file.write_bytes(orig_bytes)
        self.assertEqual(self.svc.list_project_runs(pid), [])

        # Fresh live preflight after restoring model bytes -> control run COMPLETE.
        pf_ctrl = self.svc.run_plan_preflight(pid, kind="fixture", overrides={"rank": 4, "max_steps": 4, "learning_rate": 1e-4})
        self.assertEqual(pf_ctrl["state"], "PLANNABLE")
        r_ctrl = self.svc.submit_run(pid, "fixture-control", pf_ctrl["plan_digest"], pf_ctrl["preflight_digest"],
                                     confirmed=True, background=False)
        # Fault harness refuses real training runs.
        with self.assertRaises(ValueError):
            self.svc._set_test_faults(r_ctrl["run_id"], {"exit_zero_without_terminal": True})
        ctrl = self.svc.supervise_run(r_ctrl["run_id"], expected_plan_id=r_ctrl["plan_id"], timeout=180)
        self.assertEqual(ctrl["state"], "COMPLETE", ctrl.get("detail"))
        self.assertEqual(len(ctrl["stages"]), 11)
        self.assertTrue(ctrl.get("native_terminal_digest"))
        self.assertTrue(ctrl["native_training"])
        self.assertIs(ctrl["application_training_evidence"], False)

        # Second real fixture run: kill actual worker process externally after reference_sft commits.
        pf2 = self.svc.run_plan_preflight(pid, kind="fixture", overrides={"rank": 4, "max_steps": 4, "learning_rate": 1e-4})
        self.assertEqual(pf2["state"], "PLANNABLE")
        r2 = self.svc.submit_run(pid, "fixture-kill", pf2["plan_digest"], pf2["preflight_digest"],
                                 confirmed=True, background=False)
        sup = RunSupervisor(self.svc)
        self.addCleanup(sup.stop, 10.0)
        errs = []
        def run_rec():
            try:
                sup.supervise_run(r2["run_id"], expected_plan_id=r2["plan_id"], timeout=180)
            except BaseException as exc:
                errs.append(exc)

        t = self._start_thread(run_rec)
        deadline = time.monotonic() + 120.0
        killed = False
        proc = None
        while time.monotonic() < deadline:
            row = self.svc.store.run(r2["run_id"])
            committed = [s["stage_id"] for s in row["stages"]]
            if "reference_sft" in committed and row["state"] == "RUNNING":
                entry = sup._active.get(r2["run_id"])
                if entry is not None and entry["proc"].poll() is None:
                    proc = entry["proc"]
                    proc.kill()
                    killed = True
                    break
            time.sleep(0.02)
        self.assertTrue(killed, "fixture worker never reached reference_sft commit for external kill")
        t.join(timeout=60)
        self.assertFalse(t.is_alive(), f"killed fixture worker supervisor did not settle: {errs}")
        self.assertEqual(errs, [])
        mid = self.svc.project_run_status(pid, r2["run_id"])
        self.assertEqual(mid["state"], "INTERRUPTED")
        committed_before = [s["stage_id"] for s in mid["stages"]]
        self.assertIn("reference_sft", committed_before)

        # Resume with expected plan + checkpoint verification; skips all committed stages.
        self.svc.resume_project_run(pid, r2["run_id"], expected_plan_digest=r2["expected_plan_digest"],
                                    background=False)
        fin = self.svc.supervise_run(r2["run_id"], expected_plan_id=r2["plan_id"], timeout=180)
        self.assertEqual(fin["state"], "COMPLETE", fin.get("detail"))
        st_committed_events = [e["detail"]["stage_id"] for e in fin["events"] if e["kind"] == "STAGE_COMMITTED"]
        self.assertEqual(len(st_committed_events), 11)
        self.assertEqual(len(set(st_committed_events)), 11, "a completed stage was committed twice")
        self.assertEqual(sorted(committed_before), sorted(st_committed_events[:len(committed_before)]))

        ctrl_tr = {s["stage_id"]: s["receipt"]["evidence"] for s in ctrl["stages"]
                   if s["stage_id"] in ("reference_sft", "teacher_sft")}
        fin_tr = {s["stage_id"]: s["receipt"]["evidence"] for s in fin["stages"]
                  if s["stage_id"] in ("reference_sft", "teacher_sft")}
        for arm in ("reference_sft", "teacher_sft"):
            self.assertEqual(fin_tr[arm]["native_step"], ctrl_tr[arm]["native_step"])
            self.assertEqual(fin_tr[arm]["native_tokens"], ctrl_tr[arm]["native_tokens"])
        self.assertFalse(self.svc.store.busy())
        # T05B explicit contract migration: candidate-only runs capability, never SUPPORTED.
        caps = self.svc.workspace()["capabilities"]
        self.assertEqual(caps["runs"], "CANDIDATE")
        self.assertNotEqual(caps["runs"], "SUPPORTED")
        self.assertEqual(caps["evaluation"], "PENDING")


if __name__ == "__main__":
    unittest.main()
