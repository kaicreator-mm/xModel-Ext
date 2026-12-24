"""R4.5 T03A service-independent run/recovery core tests.

Real SQLite files, real stage/native-receipt/checkpoint files in temp dirs and
deterministic threading Events (no sleep-based synchronization).
"""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest
from unittest import mock

from xmodel_ext.contracts import (
    DatasetManifest, EvaluationProtocol, EvaluationReport, ModelRef, RecipeDefinition,
    RunSpec, StageReceipt, canonical, digest, loads, record_identity, require,
)
from xmodel_ext.workflow import StateConflict, StateStore
from xmodel_ext.workflow import engine as workflow_engine
from xmodel_ext.workflow import state as workflow_state
from xmodel_ext.workflow.engine import StageResult, Value, run_graph

H = "a" * 64
B = "b" * 64
C = "c" * 64
CAP = "evaluation.generate_score"
STAGE_TARGETS = {"stage_a": 2, "stage_b": 4, "stage_c": 6}
STEP_TOKENS = {1: 12, 2: 14, 3: 13, 4: 15, 5: 11, 6: 16}


class _SimulatedCrash(Exception):
    pass


def _fixture_recipe():
    stages = []
    for sid, pname in (("stage_a", "tokens_a"), ("stage_b", "tokens_b"), ("stage_c", "tokens_c")):
        stages.append({
            "id": sid, "capability": CAP, "tool_group": "METRIC",
            "inputs": {"model": "input.student", "data": "input.dev", "protocol": "input.evaluation_protocol"},
            "outputs": {"report": "EvaluationReport"},
            "parameters": {"max_new_tokens": "param." + pname},
        })
    raw = {
        "schema_version": 1, "recipe_id": "r45-recovery-fixture", "revision": "1.0.0",
        "title": "R4.5 recovery core fixture", "objective": "domain_specialization",
        "method_refs": [],
        "inputs": {
            "student": {"type": "ModelRef", "role": "student"},
            "dev": {"type": "DatasetManifest", "role": "DEV_SELECTION", "view": "DEV_SELECTION_EVAL_ONLY"},
            "evaluation_protocol": {"type": "EvaluationProtocol"},
        },
        "parameters": {
            "tokens_a": {"type": "integer", "default": 2, "minimum": 1},
            "tokens_b": {"type": "integer", "default": 3, "minimum": 1},
            "tokens_c": {"type": "integer", "default": 4, "minimum": 1},
        },
        "stages": stages,
        "execution": {
            "gpu_policy": "serial_resource_admission", "acquisition_policy": "NEVER",
            "on_error": "stop_affected_dependents", "approval": "explicit_run",
            "resume": "verified_stage_or_native_checkpoint",
        },
        "status": "CONTRACT_VALIDATED_NOT_EXECUTABLE",
    }
    return RecipeDefinition.from_json(canonical(raw).decode())


class RunRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "state.sqlite3"
        self.s = StateStore(self.path)
        self.p = self.s.create_project("r45-recovery", "translation")
        self.recipe = _fixture_recipe()
        self.records = {
            "student": ModelRef("fixture", H, B, "student"),
            "dev": DatasetManifest(C, "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY", "engineering_fixture"),
            "evaluation_protocol": EvaluationProtocol(H, "DEV_SELECTION"),
        }
        self.adapters = {CAP: "native-recovery-test-v1"}
        self.plan = self.recipe.build_plan(
            self.p["id"], "engineering_fixture", self.records, self.adapters,
            {"tokens_a": 2, "tokens_b": 3, "tokens_c": 4})
        self.s.save_plan(self.plan, executable=True)
        self.inputs = {k: Value(v) for k, v in self.records.items()}
        self.handlers_version = self.adapters[CAP]

    # ----- durable stage / checkpoint / native terminal test fixtures -----

    def _run_dir(self, run_id):
        d = self.root / "runs" / run_id
        (d / "stages").mkdir(parents=True, exist_ok=True)
        (d / "checkpoints").mkdir(parents=True, exist_ok=True)
        return d

    def _write_stage_file(self, run_dir, plan, sid, input_digest, upstream, result):
        identities = {k: record_identity(v.record) for k, v in result.outputs.items()}
        raw = canonical({
            "output_identities": identities,
            "outputs": {k: asdict(v.record) for k, v in result.outputs.items()},
            "evidence": result.evidence,
            "input_digest": input_digest,
        })
        path = run_dir / "stages" / (sid + ".json")
        # Exclusive create: any duplicate write to a committed stage path raises.
        with path.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        artifact = hashlib.sha256(raw).hexdigest()
        receipt = StageReceipt(plan.identity, plan.namespace, sid, input_digest,
                               self.handlers_version, tuple(upstream), (artifact,), "COMPLETE")
        return path, {
            "path": str(path.relative_to(run_dir)),
            "sha256": artifact,
            "bytes": len(raw),
            "input_digest": input_digest,
            "identities": identities,
            "adapter_version": self.handlers_version,
            "evidence": result.evidence,
            "stage_receipt": asdict(receipt),
            "receipt_digest": receipt.identity,
        }

    def _verify_stage_artifact(self, run_dir, plan, entry):
        try:
            if type(entry) is not dict or type(entry.get("sha256")) is not str:
                return False
            p = (run_dir / entry["path"]).resolve()
            if not p.is_relative_to(run_dir.resolve()) or not p.is_file() or p.is_symlink():
                return False
            raw = p.read_bytes()
            if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                return False
            body = loads(raw.decode("utf-8"))
            sr = entry["stage_receipt"]
            if sr["status"] != "COMPLETE" or sr["run_digest"] != plan.identity:
                return False
            if sr["stage_input_digest"] != entry["input_digest"] or sr["adapter_version"] != self.handlers_version:
                return False
            if tuple(sr["artifact_digests"]) != (entry["sha256"],) or body["input_digest"] != entry["input_digest"]:
                return False
            if body["output_identities"] != entry["identities"] or entry.get("evidence") != body["evidence"]:
                return False
            ev = body["evidence"]
            return bool(ev["updates"]) and ev["updates"] == list(range(ev["start_step"] + 1, ev["step"] + 1)) and \
                sum(ev["tokens_per_step"]) == ev["stage_tokens"]
        except Exception:
            return False

    def _verify_completed_stage(self, run_dir, plan):
        def verify(sid, entry):
            if not self._verify_stage_artifact(run_dir, plan, entry):
                return False
            return entry["stage_receipt"]["stage_id"] == sid and Path(entry["path"]).as_posix() == "stages/" + sid + ".json"
        return verify

    def _restore_stage(self, run_dir, sid, entry):
        raw = loads((run_dir / entry["path"]).read_text(encoding="utf-8"))
        report = EvaluationReport(**raw["outputs"]["report"])
        require(record_identity(report) == entry["identities"]["report"], "restored report identity drift")
        return workflow_engine.CompletedStage(entry["input_digest"], entry["receipt_digest"],
                              StageResult({"report": Value(report)}, raw["evidence"]))

    def _write_ckpt(self, run_dir, plan, *, step, supervised_tokens, tag="main"):
        components = {
            "model": {"base_digest": H, "adapter_digest": digest({"adapter": step, "tag": tag})},
            "data": {"manifest_digest": C, "role": "FIT"},
            "backend": {"version": self.handlers_version, "device": "cpu"},
            "optimizer": {"step": step, "state_digest": digest({"optim": step, "tag": tag})},
            "scheduler": {"last_epoch": step, "state_digest": digest({"sched": step, "tag": tag})},
            "rng": {"state_digest": digest({"rng": step, "tag": tag})},
            "sampler": {"consumed_samples": step, "cursor": step % 3, "position_digest": digest({"s": step})},
        }
        files = {
            "adapter.bin": ("adapter-%s-%d" % (tag, step)).encode(),
            "optimizer.pt": ("optimizer-%s-" % tag).encode() * (step + 1),
            "scheduler.pt": ("scheduler-%s-%d" % (tag, step)).encode(),
            "rng.pt": ("rng-%s-%d" % (tag, step)).encode(),
            "sampler.json": canonical({"consumed_samples": step}),
        }
        record = {"plan_id": plan.identity, "step": step, "supervised_tokens": supervised_tokens,
                  "components": components}
        directory = run_dir / "checkpoints" / ("step-%d-%s" % (step, tag))
        return workflow_state.save_checkpoint(directory, record, files=files)

    def _ckpt_verify_cb(self, directory, *, expected_plan_id=None, expect_step=None, return_bool=True):
        def verify(row):
            try:
                if type(row) is not dict:
                    return False
                plan_id = expected_plan_id if expected_plan_id is not None else row.get("plan_id")
                m = workflow_state.load_checkpoint(directory, expected_plan_id=plan_id)
                if row.get("plan_id") != m["plan_id"]:
                    return False
                if expect_step is not None and m["step"] != expect_step:
                    return False
                return True
            except Exception:
                if return_bool:
                    return False
                raise
        return verify

    def _latest_checkpoint_dir(self, run_dir, row):
        self.assertTrue(row["stages"], "no committed stage checkpoint to verify")
        rel = row["stages"][-1]["receipt"]["evidence"]["checkpoint"]
        p = (run_dir / rel).resolve()
        require(p.is_relative_to(run_dir.resolve()), "checkpoint outside run root")
        return p

    def _receipt_checkpoint_verifier(self, run_dir, plan, seen=None):
        def verify(row):
            try:
                if row["plan_id"] != plan.identity or not row["stages"]:
                    return False
                d = self._latest_checkpoint_dir(run_dir, row)
                m = workflow_state.load_checkpoint(d, expected_plan_id=plan.identity)
                ev = row["stages"][-1]["receipt"]["evidence"]
                ok = (m["step"] == ev["step"] and m["supervised_tokens"] == ev["supervised_tokens"] and
                      m["components"]["backend"]["version"] == self.handlers_version)
                if ok and seen is not None:
                    seen.append((d, m))
                return ok
            except Exception:
                return False
        return verify

    def _make_stage_handler(self, run_dir, plan, progress, calls, *, before_stage=None, label="main"):
        def handler(sid, values, params):
            calls[sid] = calls.get(sid, 0) + 1
            if before_stage is not None:
                before_stage(sid)
            target = STAGE_TARGETS[sid]
            start = progress["step"]
            steps = list(range(start + 1, target + 1))
            require(bool(steps), "stage would re-run already completed updates")
            tokens_per_step = [STEP_TOKENS[n] for n in steps]
            stage_tokens = sum(tokens_per_step)
            tokens = progress["tokens"] + stage_tokens
            progress["step"] = target
            progress["tokens"] = tokens
            m = self._write_ckpt(run_dir, plan, step=target, supervised_tokens=tokens, tag=label)
            ckpt_rel = str((run_dir / "checkpoints" / ("step-%d-%s" % (target, label))).relative_to(run_dir))
            report = EvaluationReport("engineering_fixture", "DEV_SELECTION", H, B, C,
                                      digest({"stage": sid, "step": target, "tokens": tokens}))
            evidence = {"stage_id": sid, "start_step": start, "step": target, "updates": steps,
                        "tokens_per_step": tokens_per_step, "stage_tokens": stage_tokens,
                        "supervised_tokens": tokens, "checkpoint": ckpt_rel,
                        "checkpoint_digest": digest(m)}
            return StageResult({"report": Value(report)}, evidence)
        return handler

    def _native_terminal(self, run_dir, plan, run_id, *, step, tokens, status="COMPLETE"):
        payload = {"run_id": run_id, "plan_id": plan.identity, "status": status, "exit_code": 0,
                   "step": step, "supervised_tokens": tokens,
                   "artifact_sha256": hashlib.sha256(("native-artifact-%s" % run_id).encode()).hexdigest()}
        raw = canonical(payload)
        path = run_dir / "native-terminal.json"
        with path.open("wb") as f:
            f.write(raw)
        receipt = {**payload, "path": path.name, "sha256": hashlib.sha256(raw).hexdigest(),
                   "bytes": len(raw)}
        def verify(x):
            try:
                p = (run_dir / x["path"]).resolve()
                return p.is_relative_to(run_dir.resolve()) and p.is_file() and \
                    hashlib.sha256(p.read_bytes()).hexdigest() == x["sha256"] and \
                    p.read_bytes() == canonical({k: x[k] for k in payload})
            except Exception:
                return False
        return receipt, verify

    def _commit_one_stage(self, s, rid, owner, g, run_dir, plan, sid="stage_a"):
        progress = {"step": 0, "tokens": 0}
        calls = {}
        handler = self._make_stage_handler(run_dir, plan, progress, calls)
        result = handler(sid, {}, {})
        input_digest = digest({"seed": sid, "plan": plan.identity})
        _, stored = self._write_stage_file(run_dir, plan, sid, input_digest, (), result)
        s.stage(rid, owner, g, sid, stored, verify_artifact=lambda x: self._verify_stage_artifact(run_dir, plan, x))
        return stored

    # ----- 1. request key replay / conflict -----

    def test_request_key_plan_replay_and_conflict_regression(self):
        plan2 = self.recipe.build_plan(self.p["id"], "engineering_fixture", self.records, self.adapters,
                                      {"tokens_a": 5, "tokens_b": 3, "tokens_c": 4})
        self.s.save_plan(plan2, executable=True)
        a = self.s.start(self.plan.identity, "req-1", expected_plan_id=self.plan.identity)
        self.assertEqual(a["state"], "QUEUED")
        self.assertEqual(a["id"], self.s.start(self.plan.identity, "req-1")["id"])
        with self.assertRaises(StateConflict):
            self.s.start(plan2.identity, "req-1")
        with self.assertRaises(ValueError):
            self.s.start(self.plan.identity, "req-1", expected_plan_id=plan2.identity)
        with self.assertRaises(ValueError):
            self.s.start(self.plan.identity, "req-new", expected_plan_id=plan2.identity)
        # Non-executable plan cannot start even on replay key.
        plan3 = self.recipe.build_plan(self.p["id"], "engineering_fixture", self.records, self.adapters,
                                      {"tokens_a": 6, "tokens_b": 3, "tokens_c": 4})
        self.s.save_plan(plan3, executable=False)
        with self.assertRaises(StateConflict):
            self.s.start(plan3.identity, "req-3")

        # Replay after claim still returns the same run without resetting state.
        g = self.s.claim(a["id"], "w1", ttl=60, expected_plan_id=self.plan.identity)
        again = self.s.start(self.plan.identity, "req-1")
        self.assertEqual(again["id"], a["id"])
        self.assertEqual(again["state"], "RUNNING")
        self.assertEqual(again["owner"], "w1")
        self.assertEqual(again["generation"], g)

        # Survives store restart and key remains bound across runs.
        reopened = StateStore(self.path)
        self.assertEqual(reopened.start(self.plan.identity, "req-1")["id"], a["id"])
        with self.assertRaises(StateConflict):
            reopened.start(plan2.identity, "req-1")
        self.assertEqual(self.s.run(a["id"])["state"], "RUNNING")

    # ----- 2. process exit without native terminal receipt never COMPLETE -----

    def test_process_exit_without_native_terminal_receipt_never_completes(self):
        for code in (0, 1, -15):
            with self.subTest(exit_code=code):
                key = "exit-%s" % code
                rid = self.s.start(self.plan.identity, key)["id"]
                run_dir = self._run_dir(rid)
                g = self.s.claim(rid, "worker-%s" % code, ttl=60)
                self._commit_one_stage(self.s, rid, "worker-%s" % code, g, run_dir, self.plan)
                row = self.s.record_worker_exit(rid, "worker-%s" % code, g, code)
                self.assertEqual(row["state"], "INTERRUPTED")
                self.assertIsNone(row["owner"])
                self.assertIsNone(row["expires"])
                full = self.s.run(rid)
                self.assertEqual(full["state"], "INTERRUPTED")
                self.assertFalse(self.s.busy())
                exits = [e for e in full["events"] if e["kind"] == "WORKER_EXITED"]
                self.assertEqual(len(exits), 1)
                self.assertEqual(exits[0]["detail"]["exit_code"], code)
                self.assertFalse(exits[0]["detail"]["native_terminal_verified"])
                self.assertEqual(len(full["stages"]), 1)
                # Dead worker cannot write or finish; interrupted run cannot be claimed without verified resume.
                with self.assertRaises(StateConflict):
                    self.s.finish(rid, "worker-%s" % code, g, "COMPLETE")
                with self.assertRaises(StateConflict):
                    self.s.claim(rid, "new-worker")
                with self.assertRaises(ValueError):
                    self.s.resume(rid, verify_checkpoint=lambda r: False, expected_plan_id=self.plan.identity)
                self.assertEqual(self.s.run(rid)["state"], "INTERRUPTED")

    def test_exit_zero_with_bad_or_unverified_native_terminal_stays_interrupted(self):
        cases = ("verify_false", "verify_raises", "wrong_status", "wrong_plan", "nonzero_exit", "file_corrupted")
        for mode in cases:
            with self.subTest(mode=mode):
                rid = self.s.start(self.plan.identity, "bad-term-" + mode)["id"]
                run_dir = self._run_dir(rid)
                g = self.s.claim(rid, "w", ttl=60)
                receipt, verify = self._native_terminal(run_dir, self.plan, rid, step=6, tokens=81)
                code = 0
                if mode == "verify_false":
                    receipt = dict(receipt)
                    verify_cb = lambda x: False
                elif mode == "verify_raises":
                    verify_cb = lambda x: (_ for _ in ()).throw(ValueError("hash mismatch"))
                elif mode == "wrong_status":
                    receipt, verify_cb = self._native_terminal(run_dir, self.plan, rid, step=6, tokens=81, status="PAUSED")
                elif mode == "wrong_plan":
                    receipt, verify_cb = self._native_terminal(run_dir, self.plan, rid, step=6, tokens=81)
                    receipt["plan_id"] = B
                elif mode == "nonzero_exit":
                    code = 2
                    verify_cb = verify
                else:
                    verify_cb = verify
                    (run_dir / receipt["path"]).write_bytes(b"corrupted")

                row = self.s.record_worker_exit(rid, "w", g, code, native_terminal=receipt, verify_artifact=verify_cb)
                self.assertEqual(row["state"], "INTERRUPTED", mode)
                self.assertIsNone(row["owner"])
                self.assertNotEqual(row["state"], "COMPLETE")

        # Supplying a native terminal without mandatory verify_artifact callback is rejected up front.
        rid = self.s.start(self.plan.identity, "missing-verify-cb")["id"]
        run_dir = self._run_dir(rid)
        g = self.s.claim(rid, "w", ttl=60)
        receipt, _ = self._native_terminal(run_dir, self.plan, rid, step=6, tokens=81)
        with self.assertRaises(ValueError):
            self.s.record_worker_exit(rid, "w", g, 0, native_terminal=receipt)
        self.assertEqual(self.s.run(rid)["state"], "RUNNING")

        # Worker-side finish with native_terminal also enforces mandatory server verification.
        with self.assertRaises(ValueError):
            self.s.finish(rid, "w", g, "COMPLETE", native_terminal=receipt, verify_artifact=None)
        with self.assertRaises(ValueError):
            self.s.finish(rid, "w", g, "COMPLETE", native_terminal=receipt, verify_artifact=lambda _: False)
        self.assertEqual(self.s.run(rid)["state"], "RUNNING")

    def test_exit_with_verified_native_terminal_receipt_completes(self):
        rid = self.s.start(self.plan.identity, "good-term")["id"]
        run_dir = self._run_dir(rid)
        g = self.s.claim(rid, "w", ttl=60)
        receipt, verify = self._native_terminal(run_dir, self.plan, rid, step=6, tokens=81)
        row = self.s.record_worker_exit(rid, "w", g, 0, native_terminal=receipt, verify_artifact=verify,
                                       expected_plan_id=self.plan.identity)
        self.assertEqual(row["state"], "COMPLETE")
        self.assertIsNone(row["owner"])
        complete_events = [e for e in self.s.run(rid)["events"] if e["kind"] == "COMPLETE"]
        self.assertEqual(len(complete_events), 1)
        self.assertIn("native_terminal_digest", complete_events[0]["detail"])

        rid2 = self.s.start(self.plan.identity, "good-term-finish")["id"]
        run_dir2 = self._run_dir(rid2)
        g2 = self.s.claim(rid2, "w2", ttl=60)
        rec2, verify2 = self._native_terminal(run_dir2, self.plan, rid2, step=6, tokens=81)
        self.s.finish(rid2, "w2", g2, "COMPLETE", native_terminal=rec2, verify_artifact=verify2,
                      expected_plan_id=self.plan.identity)
        self.assertEqual(self.s.run(rid2)["state"], "COMPLETE")

    def test_restart_expired_lease_recovery_and_stale_worker_fencing(self):
        now = [1000.0]
        s = StateStore(self.path, clock=lambda: now[0])
        rid = s.start(self.plan.identity, "exp-restart")["id"]
        run_dir = self._run_dir(rid)
        g = s.claim(rid, "old-worker", ttl=5)
        self._commit_one_stage(s, rid, "old-worker", g, run_dir, self.plan)
        now[0] += 6
        reopened = StateStore(self.path, clock=lambda: now[0])
        reopened.reconcile()
        self.assertEqual(reopened.run(rid)["state"], "RECOVERY_REQUIRED")
        self.assertTrue(reopened.busy())
        with self.assertRaises(StateConflict):
            reopened.finish(rid, "old-worker", g, "COMPLETE")
        reopened.acknowledge_reaped(rid, "old-worker", g)
        interrupted = reopened.run(rid)
        self.assertEqual(interrupted["state"], "INTERRUPTED")
        self.assertIsNone(interrupted["owner"])
        with self.assertRaises(ValueError):
            reopened.resume(rid, verify_checkpoint=None)
        with self.assertRaises(ValueError):
            reopened.resume(rid, verify_checkpoint=lambda r: False)
        self.assertEqual(reopened.run(rid)["state"], "INTERRUPTED")
        ckpt = run_dir / "checkpoints" / "step-2-main"
        verifier = self._ckpt_verify_cb(ckpt, expected_plan_id=self.plan.identity, expect_step=2)
        reopened.resume(rid, verify_checkpoint=verifier, expected_plan_id=self.plan.identity)
        g2 = reopened.claim(rid, "new-worker", ttl=60, expected_plan_id=self.plan.identity)
        self.assertEqual(g2, g + 1)
        with self.assertRaises(StateConflict):
            reopened.heartbeat(rid, "old-worker", g)
        with self.assertRaises(StateConflict):
            reopened.stage(rid, "old-worker", g, "late", {"x": 1}, verify_artifact=lambda _: True)
        self.assertEqual(reopened.run(rid)["stages"][0]["stage_id"], "stage_a")

    # ----- 3. resource busy stays queued / no preemption -----

    def test_resource_busy_remains_queued_without_preemption(self):
        a = self.s.start(self.plan.identity, "q-a")["id"]
        b = self.s.start(self.plan.identity, "q-b")["id"]
        ga = self.s.claim(a, "owner-a", ttl=60)
        with self.assertRaises(StateConflict):
            self.s.claim(b, "owner-b", ttl=60)
        self.assertIsNone(self.s.claim_next("owner-b", ttl=60))
        self.assertEqual(self.s.run(a)["owner"], "owner-a")
        rb = self.s.run(b)
        self.assertEqual((rb["state"], rb["owner"], rb["generation"]), ("QUEUED", None, 0))

        # Queue survives restart and still never preempts an active lease.
        reopened = StateStore(self.path)
        with self.assertRaises(StateConflict):
            reopened.claim(b, "owner-b", ttl=60)
        self.assertIsNone(reopened.claim_next("owner-b"))
        self.assertEqual(reopened.run(b)["state"], "QUEUED")
        self.assertEqual(reopened.run(a)["state"], "RUNNING")

        # Even after lease expiry, RECOVERY_REQUIRED blocks takeover until previous worker is reaped.
        with reopened._db() as db:
            db.execute("UPDATE runs SET expires=0 WHERE id=?", (a,))
        reopened.reconcile()
        self.assertEqual(reopened.run(a)["state"], "RECOVERY_REQUIRED")
        with self.assertRaises(StateConflict):
            reopened.claim(b, "owner-b")
        self.assertIsNone(reopened.claim_next("owner-b"))
        self.assertEqual(reopened.run(b)["state"], "QUEUED")

        reopened.acknowledge_reaped(a, "owner-a", ga)
        claimed = reopened.claim_next("owner-b", ttl=60, expected_plan_id=self.plan.identity)
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["id"], b)
        self.assertEqual(claimed["state"], "RUNNING")
        self.assertEqual(reopened.run(a)["state"], "INTERRUPTED")
        self.assertEqual(reopened.run(a)["generation"], ga)

    def test_claim_expected_plan_drift_rejected(self):
        other = self.recipe.build_plan(self.p["id"], "engineering_fixture", self.records, self.adapters,
                                      {"tokens_a": 7, "tokens_b": 3, "tokens_c": 4})
        self.s.save_plan(other, executable=True)
        a = self.s.start(self.plan.identity, "claim-drift")["id"]
        with self.assertRaises(ValueError):
            self.s.claim(a, "w", ttl=60, expected_plan_id=other.identity)
        self.assertEqual(self.s.run(a)["state"], "QUEUED")
        self.assertEqual(self.s.claim(a, "w", ttl=60, expected_plan_id=self.plan.identity), 1)

    # ----- 4 & 5. half-written checkpoint and plan drift fail closed -----

    def test_half_written_checkpoints_fail_resume_closed(self):
        other_plan = self.recipe.build_plan(self.p["id"], "engineering_fixture", self.records, self.adapters,
                                           {"tokens_a": 9, "tokens_b": 3, "tokens_c": 4})
        modes = ("truncated_manifest", "missing_manifest", "noncanonical_manifest", "missing_optimizer",
                 "missing_rng", "missing_sampler", "missing_payload", "corrupt_payload", "extra_partial_file",
                 "plan_drift", "staging_dir")
        for mode in modes:
            with self.subTest(mode=mode):
                rid = self.s.start(self.plan.identity, "ckpt-" + mode)["id"]
                run_dir = self._run_dir(rid)
                owner = "worker-" + mode
                g = self.s.claim(rid, owner, ttl=60)
                stored = self._commit_one_stage(self.s, rid, owner, g, run_dir, self.plan)
                ckpt = (run_dir / stored["evidence"]["checkpoint"]).resolve()
                self.s.record_worker_exit(rid, owner, g, 0)
                self.assertEqual(self.s.run(rid)["state"], "INTERRUPTED")
                reopened = StateStore(self.path)

                if mode == "truncated_manifest":
                    raw = (ckpt / "manifest.json").read_bytes()
                    (ckpt / "manifest.json").write_bytes(raw[:len(raw) // 2])
                elif mode == "missing_manifest":
                    (ckpt / "manifest.json").unlink()
                elif mode == "noncanonical_manifest":
                    m = json.loads((ckpt / "manifest.json").read_text())
                    (ckpt / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
                elif mode in ("missing_optimizer", "missing_rng", "missing_sampler"):
                    comp = {"missing_optimizer": "optimizer", "missing_rng": "rng", "missing_sampler": "sampler"}[mode]
                    m = loads((ckpt / "manifest.json").read_text())
                    del m["components"][comp]
                    (ckpt / "manifest.json").write_bytes(canonical(m) + b"\n")
                elif mode == "missing_payload":
                    (ckpt / "optimizer.pt").unlink()
                elif mode == "corrupt_payload":
                    (ckpt / "scheduler.pt").write_bytes(b"part")
                elif mode == "extra_partial_file":
                    (ckpt / "optimizer.pt.partial").write_bytes(b"uncommitted")
                elif mode == "plan_drift":
                    m = loads((ckpt / "manifest.json").read_text())
                    m["plan_id"] = other_plan.identity
                    (ckpt / "manifest.json").write_bytes(canonical(m) + b"\n")
                else:
                    staging = ckpt.parent / (".staging-" + ckpt.name + "-test")
                    shutil.move(str(ckpt), str(staging))
                    ckpt = staging

                with self.assertRaises(ValueError, msg=mode):
                    workflow_state.load_checkpoint(ckpt, expected_plan_id=self.plan.identity)
                before_events = len(self.s.run(rid)["events"])
                # Bool-returning server verifier: fails closed without changing state.
                verifier = self._ckpt_verify_cb(ckpt, expected_plan_id=self.plan.identity)
                with self.assertRaises(ValueError, msg=mode):
                    reopened.resume(rid, verify_checkpoint=verifier, expected_plan_id=self.plan.identity)
                self.assertEqual(self.s.run(rid)["state"], "INTERRUPTED")
                self.assertEqual(len(self.s.run(rid)["events"]), before_events)
                with self.assertRaises(StateConflict):
                    reopened.claim(rid, "next-worker")

        # A non-resumable interrupted run without complete checkpoint allows a NEW attempt via a new request key.
        rid_new = self.s.start(self.plan.identity, "fresh-attempt-after-bad-ckpt")["id"]
        self.assertEqual(self.s.run(rid_new)["state"], "QUEUED")
        self.assertEqual(self.s.run(rid_new)["stages"], [])
        self.assertEqual(self.s.claim(rid_new, "fresh-worker"), 1)

    def test_half_written_checkpoints_and_exceptions_fail_retry_closed(self):
        rid = self.s.start(self.plan.identity, "retry-bad-ckpt")["id"]
        run_dir = self._run_dir(rid)
        g = self.s.claim(rid, "w", ttl=60)
        stored = self._commit_one_stage(self.s, rid, "w", g, run_dir, self.plan)
        ckpt = (run_dir / stored["evidence"]["checkpoint"]).resolve()
        self.s.record_failure(rid, "w", g, "stage_b", {"step": 2, "supervised_tokens": 26})
        self.s.finish(rid, "w", g, "FAILED", "boom")
        # Damage checkpoint after failure.
        (ckpt / "optimizer.pt").unlink()
        self.assertEqual(self.s.run(rid)["state"], "FAILED")
        with self.assertRaises(ValueError):
            self.s.retry(rid, verify_checkpoint=self._ckpt_verify_cb(ckpt))
        # Verifier raising instead of returning False must also leave state unchanged (fail closed).
        with self.assertRaises(Exception):
            self.s.retry(rid, verify_checkpoint=self._ckpt_verify_cb(ckpt, return_bool=False))
        with self.assertRaises(ValueError):
            self.s.retry(rid, verify_checkpoint=None)
        self.assertEqual(self.s.run(rid)["state"], "FAILED")
        self.assertFalse(any(e["kind"] == "RETRY_QUEUED" for e in self.s.run(rid)["events"]))
        # Resume-style valid checkpoint only if files are repaired from a fresh sealed directory.
        m = self._write_ckpt(run_dir, self.plan, step=2, supervised_tokens=26, tag="repaired")
        repaired_dir = (run_dir / "checkpoints" / ("step-2-repaired")).resolve()
        self.s.retry(rid, verify_checkpoint=self._ckpt_verify_cb(repaired_dir, expected_plan_id=self.plan.identity))
        self.assertEqual(self.s.run(rid)["state"], "QUEUED")
        self.assertEqual(m["step"], 2)

    def test_resume_retry_reject_expected_plan_digest_drift_and_tamper(self):
        other = self.recipe.build_plan(self.p["id"], "engineering_fixture", self.records, self.adapters,
                                      {"tokens_a": 11, "tokens_b": 3, "tokens_c": 4})
        self.s.save_plan(other, executable=True)

        # resume drift rejected before verify_checkpoint is even invoked.
        r1 = self.s.start(self.plan.identity, "drift-resume")["id"]
        run_dir = self._run_dir(r1)
        g1 = self.s.claim(r1, "w", ttl=60)
        self._commit_one_stage(self.s, r1, "w", g1, run_dir, self.plan)
        self.s.record_worker_exit(r1, "w", g1, 0)
        calls = []
        with self.assertRaises(ValueError):
            self.s.resume(r1, verify_checkpoint=lambda row: calls.append(row) or True,
                          expected_plan_id=other.identity)
        self.assertEqual(calls, [])
        self.assertEqual(self.s.run(r1)["state"], "INTERRUPTED")
        ckpt = self._latest_checkpoint_dir(run_dir, self.s.run(r1))
        self.s.resume(r1, verify_checkpoint=self._ckpt_verify_cb(ckpt, expected_plan_id=self.plan.identity),
                      expected_plan_id=self.plan.identity)
        self.assertEqual(self.s.run(r1)["state"], "QUEUED")

        # retry drift rejected.
        r2 = self.s.start(self.plan.identity, "drift-retry")["id"]
        g2 = self.s.claim(r2, "w2", ttl=60)
        self.s.finish(r2, "w2", g2, "FAILED", "failed")
        calls2 = []
        with self.assertRaises(ValueError):
            self.s.retry(r2, verify_checkpoint=lambda row: calls2.append(row) or True,
                         expected_plan_id=other.identity)
        self.assertEqual(calls2, [])
        self.assertEqual(self.s.run(r2)["state"], "FAILED")

        # TOCTOU: run changes during verify_checkpoint -> fail closed without clobbering.
        def racing_verifier(row):
            with self.s._db() as db:
                db.execute("UPDATE runs SET generation=generation+10 WHERE id=?", (row["id"],))
            return True
        r3 = self.s.start(self.plan.identity, "drift-toctou")["id"]
        g3 = self.s.claim(r3, "w3", ttl=60)
        self.s.record_worker_exit(r3, "w3", g3, 0)
        with self.assertRaises((StateConflict, ValueError)):
            self.s.resume(r3, verify_checkpoint=racing_verifier, expected_plan_id=self.plan.identity)
        self.assertEqual(self.s.run(r3)["state"], "INTERRUPTED")

        # Stored plan spec_json tampered in SQLite while id kept -> identity recompute fails closed.
        r4 = self.s.start(self.plan.identity, "drift-db-tamper")["id"]
        g4 = self.s.claim(r4, "w4", ttl=60)
        self.s.record_worker_exit(r4, "w4", g4, 0)
        spec_row = dict(loads(self._plan_spec_json(self.s, self.plan.identity)))
        spec_row["parameters_json"] = canonical({"tokens_a": 99, "tokens_b": 3, "tokens_c": 4}).decode()
        with self.s._tx() as db:
            db.execute("UPDATE plans SET spec_json=? WHERE id=?", (canonical(spec_row).decode(), self.plan.identity))
        with self.assertRaises(ValueError):
            self.s.start(self.plan.identity, "after-tamper")
        with self.assertRaises(ValueError):
            self.s.resume(r4, verify_checkpoint=lambda row: True, expected_plan_id=self.plan.identity)
        self.assertEqual(self.s.run(r4)["state"], "INTERRUPTED")

    @staticmethod
    def _plan_spec_json(s, plan_id):
        with s._db() as db:
            return db.execute("SELECT spec_json FROM plans WHERE id=?", (plan_id,)).fetchone()[0]

    # ----- 6. automatic lease heartbeat during long blocking stage -----

    def test_automatic_heartbeat_during_long_blocking_stage_without_overlapping_owners(self):
        a = self.s.start(self.plan.identity, "hb-a")["id"]
        b = self.s.start(self.plan.identity, "hb-b")["id"]
        owner, ttl = "hb-owner", 1
        g = self.s.claim(a, owner, ttl=ttl)
        initial_expires = self.s.run(a)["expires"]
        entered = threading.Event()
        release = threading.Event()
        finished_handler = threading.Event()
        past_initial_expiry = threading.Event()

        def on_beat(beats):
            if beats >= 1 and self.s.clock() >= initial_expires:
                past_initial_expiry.set()

        def handler(sid, values, params):
            entered.set()
            if not release.wait(15):
                raise RuntimeError("test never released blocking stage")
            finished_handler.set()
            report = EvaluationReport("engineering_fixture", "DEV_SELECTION", H, B, C, digest({"ok": True}))
            return StageResult({"report": Value(report)}, {"step": 1})

        handlers = {CAP: handler}
        with self.s.maintain_lease(a, owner, g, ttl=ttl, interval=0.05, on_beat=on_beat) as lease:
            # run_graph executes a blocking stage; main thread coordinates via Events from a runner thread.
            errors = []

            def run_worker():
                try:
                    run_graph(self.recipe, self.plan, self.inputs, handlers,
                              check=lambda: None, persist=lambda *args: H)
                except BaseException as exc:
                    errors.append(exc)

            t = threading.Thread(target=run_worker, daemon=True)
            t.start()
            self.assertTrue(entered.wait(5), f"stage handler never entered: {errors}")
            # Wait until wall clock has passed the ORIGINAL lease expiry and heartbeats extended it.
            self.assertTrue(past_initial_expiry.wait(5), "lease was not extended past initial expiry")
            self.assertFalse(finished_handler.is_set(), "blocking stage finished before assertions")

            # Reconcile from this and a restarted store: still RUNNING, never RECOVERY_REQUIRED.
            self.s.reconcile()
            self.assertEqual(self.s.run(a)["state"], "RUNNING")
            reopened = StateStore(self.path)
            reopened.reconcile()
            ra = reopened.run(a)
            self.assertEqual(ra["state"], "RUNNING")
            self.assertEqual(ra["owner"], owner)
            self.assertEqual(ra["generation"], g)
            self.assertGreater(ra["expires"], reopened.clock())
            self.assertIsNone(lease.lost)

            # No overlapping owners: same run, other run, heartbeat, stage, finish all fenced.
            with self.assertRaises(StateConflict):
                reopened.claim(a, "intruder", ttl=60)
            with self.assertRaises(StateConflict):
                reopened.claim(b, "intruder", ttl=60)
            with self.assertRaises(StateConflict):
                reopened.heartbeat(a, "intruder", g)
            with self.assertRaises(StateConflict):
                reopened.heartbeat(a, owner, g + 1)
            with self.assertRaises(StateConflict):
                reopened.stage(a, "intruder", g, "evil", {"x": 1}, verify_artifact=lambda _: True)
            with self.assertRaises(StateConflict):
                reopened.finish(a, "intruder", g, "FAILED", "steal")
            self.assertIsNone(reopened.claim_next("intruder"))

            release.set()
            t.join(10)
            self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            self.assertTrue(finished_handler.is_set())
            term_a, tv_a = self._native_terminal(self._run_dir(a), self.plan, a, step=1, tokens=12)
            self.s.finish(a, owner, g, "COMPLETE", native_terminal=term_a, verify_artifact=tv_a)

        # Context exit stopped heartbeat thread and join completed synchronously.
        self.assertTrue(lease.stopped.is_set())
        self.assertFalse(lease.running)
        ra = self.s.run(a)
        self.assertEqual((ra["state"], ra["owner"], ra["expires"]), ("COMPLETE", None, None))
        # Resource is now available for queued run b with a fresh non-overlapping owner.
        self.assertEqual(self.s.claim(b, "next-owner", ttl=60), 1)

    def test_lease_heartbeat_stops_on_ownership_loss_without_overwriting_state(self):
        a = self.s.start(self.plan.identity, "hb-lost")["id"]
        g = self.s.claim(a, "w", ttl=5)
        beat_seen = threading.Event()
        with self.s.maintain_lease(a, "w", g, ttl=5, interval=0.05,
                                   on_beat=lambda beats: beat_seen.set()) as lease:
            self.assertTrue(beat_seen.wait(5))
            with self.s._db() as db:
                db.execute("UPDATE runs SET expires=0 WHERE id=?", (a,))
            self.s.reconcile()
            self.assertEqual(self.s.run(a)["state"], "RECOVERY_REQUIRED")
            self.assertTrue(lease.stopped.wait(5), "heartbeat thread did not stop after losing ownership")
        self.assertFalse(lease.running)
        self.assertIsInstance(lease.lost, StateConflict)
        row = self.s.run(a)
        self.assertEqual(row["state"], "RECOVERY_REQUIRED")
        with self.assertRaises(StateConflict):
            self.s.stage(a, "w", g, "stale", {"x": 1}, verify_artifact=lambda _: True)
        with self.assertRaises(StateConflict):
            self.s.finish(a, "w", g, "COMPLETE")

    # ----- 7. run_graph resume skips verified stages, exact step/token progression -----

    def test_run_graph_resume_skips_verified_stages_and_preserves_step_token_progression(self):
        rid = self.s.start(self.plan.identity, "recover-main")["id"]
        run_dir = self._run_dir(rid)
        owner1 = "owner-attempt-1"
        g1 = self.s.claim(rid, owner1, ttl=60)
        progress1 = {"step": 0, "tokens": 0}
        calls = {"stage_a": 0, "stage_b": 0, "stage_c": 0}
        crash_stage_b = {"pending": True}

        def before_stage(sid):
            if sid == "stage_b" and crash_stage_b["pending"]:
                # Leave a partial uncommitted temp artifact on disk, then die mid-stage.
                tmp = run_dir / "stages" / "stage_b.partial.tmp"
                tmp.write_bytes(b'{"incomplete":')
                raise _SimulatedCrash("injected crash during stage_b")

        handler1 = self._make_stage_handler(run_dir, self.plan, progress1, calls, before_stage=before_stage)

        def make_persist(owner, gen):
            def persist(sid, input_digest, version, upstream, identities, result):
                _, stored = self._write_stage_file(run_dir, self.plan, sid, input_digest, upstream, result)
                self.s.stage(rid, owner, gen, sid, stored,
                             verify_artifact=lambda x: self._verify_stage_artifact(run_dir, self.plan, x))
                return stored["receipt_digest"]
            return persist

        with self.assertRaises(_SimulatedCrash):
            run_graph(self.recipe, self.plan, self.inputs, {CAP: handler1},
                      check=lambda: None, persist=make_persist(owner1, g1),
                      expected_plan_id=self.plan.identity)

        # Process exit with exit_code=0 and NO native terminal receipt must become INTERRUPTED, never COMPLETE.
        exited = self.s.record_worker_exit(rid, owner1, g1, 0)
        self.assertEqual(exited["state"], "INTERRUPTED")
        self.assertNotEqual(exited["state"], "COMPLETE")
        mid = self.s.run(rid)
        self.assertEqual([s["stage_id"] for s in mid["stages"]], ["stage_a"])
        stage_a_bytes = (run_dir / "stages" / "stage_a.json").read_bytes()
        prog_mid = self.s.progress(rid, stage_order=list(self.recipe.order))
        self.assertEqual(prog_mid["state"], "INTERRUPTED")
        self.assertTrue(prog_mid["recovery_required"])
        self.assertEqual((prog_mid["completed"], prog_mid["total"], prog_mid["next"]), (1, 3, "stage_b"))
        self.assertEqual((prog_mid["step"], prog_mid["supervised_tokens"]), (2, 26))

        # Restart on the same SQLite DB, verify checkpoint via mandatory server callback and resume.
        reopened = StateStore(self.path)
        seen = []
        verifier = self._receipt_checkpoint_verifier(run_dir, self.plan, seen=seen)
        reopened.resume(rid, verify_checkpoint=verifier, expected_plan_id=self.plan.identity)
        self.assertEqual(reopened.run(rid)["state"], "QUEUED")
        self.assertEqual(len(seen), 1, "verify_checkpoint callback must actually verify checkpoint")
        ckpt_dir, manifest = seen[0]
        self.assertEqual((manifest["step"], manifest["supervised_tokens"]), (2, 26))
        self.assertEqual(set(workflow_state.CHECKPOINT_COMPONENTS), set(manifest["components"]))

        owner2, g2 = "owner-attempt-2", reopened.claim(rid, "owner-attempt-2", ttl=60, expected_plan_id=self.plan.identity)
        self.assertEqual(g2, g1 + 1)
        progress2 = {"step": manifest["step"], "tokens": manifest["supervised_tokens"]}

        def before_attempt2(sid):
            # Any attempt to re-run stage_a would run steps 3..2 (empty) and fail closed; assert call count too.
            self.assertNotEqual(sid, "stage_a", "verified completed stage_a was not skipped")

        handler2 = self._make_stage_handler(run_dir, self.plan, progress2, calls, before_stage=before_attempt2,
                                            label="resume2")
        completed_entries = {s["stage_id"]: s["receipt"] for s in reopened.run(rid)["stages"]}
        out2 = run_graph(self.recipe, self.plan, self.inputs, {CAP: handler2},
                         check=lambda: None, persist=make_persist(owner2, g2),
                         completed=completed_entries,
                         verify_completed=self._verify_completed_stage(run_dir, self.plan),
                         restore=lambda sid, entry: self._restore_stage(run_dir, sid, entry),
                         expected_plan_id=self.plan.identity)
        self.assertEqual(list(out2), ["stage_a", "stage_b", "stage_c"])
        self.assertEqual(calls["stage_a"], 1, "stage_a handler ran twice")
        self.assertEqual(calls["stage_b"], 2)  # attempt-1 crashed entry + attempt-2 real execution
        self.assertEqual(calls["stage_c"], 1)

        # Native terminal receipt + verified finish completes the run.
        term, term_verify = self._native_terminal(run_dir, self.plan, rid, step=progress2["step"],
                                                  tokens=progress2["tokens"])
        reopened.finish(rid, owner2, g2, "COMPLETE", native_terminal=term, verify_artifact=term_verify,
                        expected_plan_id=self.plan.identity)
        final = reopened.run(rid)
        self.assertEqual(final["state"], "COMPLETE")
        self.assertEqual(final["owner"], None)
        self.assertEqual([s["stage_id"] for s in final["stages"]], ["stage_a", "stage_b", "stage_c"])
        self.assertEqual(sum(1 for e in final["events"] if e["kind"] == "STAGE_COMMITTED"), 3)
        self.assertEqual(sum(1 for e in final["events"] if e["kind"] == "RESUME_QUEUED"), 1)
        self.assertEqual((run_dir / "stages" / "stage_a.json").read_bytes(), stage_a_bytes)
        # Partial uncommitted file from attempt 1 was never registered as a committed receipt.
        self.assertFalse(any(s["stage_id"] == "stage_b" and "partial" in s["receipt"].get("path", "") for s in final["stages"]))

        recovered_steps = [n for s in final["stages"] for n in s["receipt"]["evidence"]["updates"]]
        recovered_tokens = [s["receipt"]["evidence"]["supervised_tokens"] for s in final["stages"]]
        self.assertEqual(recovered_steps, [1, 2, 3, 4, 5, 6])
        self.assertEqual(recovered_tokens, [26, 54, 81])

        # Uninterrupted control run on a fresh request key: exact same step and supervised-token sequence.
        ctrl_id = reopened.start(self.plan.identity, "recover-control")["id"]
        ctrl_dir = self._run_dir(ctrl_id)
        cg = reopened.claim(ctrl_id, "ctrl-owner", ttl=60)
        cprog = {"step": 0, "tokens": 0}
        ccalls = {}
        chandler = self._make_stage_handler(ctrl_dir, self.plan, cprog, ccalls, label="ctrl")

        def cpersist(sid, input_digest, version, upstream, identities, result):
            _, stored = self._write_stage_file(ctrl_dir, self.plan, sid, input_digest, upstream, result)
            reopened.stage(ctrl_id, "ctrl-owner", cg, sid, stored,
                           verify_artifact=lambda x: self._verify_stage_artifact(ctrl_dir, self.plan, x))
            return stored["receipt_digest"]

        run_graph(self.recipe, self.plan, self.inputs, {CAP: chandler},
                  check=lambda: None, persist=cpersist, expected_plan_id=self.plan.identity)
        term_c, tv_c = self._native_terminal(ctrl_dir, self.plan, ctrl_id, step=cprog["step"], tokens=cprog["tokens"])
        reopened.finish(ctrl_id, "ctrl-owner", cg, "COMPLETE", native_terminal=term_c, verify_artifact=tv_c)
        ctrl = reopened.run(ctrl_id)
        ctrl_steps = [n for s in ctrl["stages"] for n in s["receipt"]["evidence"]["updates"]]
        ctrl_tokens = [s["receipt"]["evidence"]["supervised_tokens"] for s in ctrl["stages"]]
        self.assertEqual((recovered_steps, recovered_tokens), (ctrl_steps, ctrl_tokens))
        self.assertEqual(progress2["tokens"], cprog["tokens"])

        pf = reopened.progress(rid, stage_order=list(self.recipe.order))
        self.assertEqual((pf["completed"], pf["total"], pf["next"]), (3, 3, None))
        self.assertEqual((pf["step"], pf["supervised_tokens"]), (6, 81))
        self.assertTrue(pf["terminal"])
        self.assertFalse(pf["recovery_required"])

    def test_run_graph_resume_rejects_unverified_or_tampered_completed_stages(self):
        rid = self.s.start(self.plan.identity, "skip-verify")["id"]
        run_dir = self._run_dir(rid)
        g = self.s.claim(rid, "w", ttl=60)
        progress = {"step": 0, "tokens": 0}
        calls = {}
        handler = self._make_stage_handler(run_dir, self.plan, progress, calls)

        def persist(sid, input_digest, version, upstream, identities, result):
            _, stored = self._write_stage_file(run_dir, self.plan, sid, input_digest, upstream, result)
            self.s.stage(rid, "w", g, sid, stored,
                         verify_artifact=lambda x: self._verify_stage_artifact(run_dir, self.plan, x))
            return stored["receipt_digest"]

        run_graph(self.recipe, self.plan, self.inputs, {CAP: handler},
                  check=lambda: None, persist=persist, expected_plan_id=self.plan.identity)
        self.assertEqual(list(calls), ["stage_a", "stage_b", "stage_c"])
        entries = {s["stage_id"]: s["receipt"] for s in self.s.run(rid)["stages"]}
        restore = lambda sid, entry: self._restore_stage(run_dir, sid, entry)
        verify_ok = self._verify_completed_stage(run_dir, self.plan)

        # 1. verify_completed is mandatory when skipping stages.
        for kw in (
            {"completed": entries, "restore": restore, "verify_completed": None},
            {"completed": entries, "restore": restore, "verify_completed": lambda s, e: False},
            {"completed": entries, "restore": restore, "verify_completed": lambda s, e: 1},
        ):
            later_calls = []
            with self.assertRaises(ValueError):
                run_graph(self.recipe, self.plan, self.inputs,
                          {CAP: lambda sid, v, p: later_calls.append(sid)}, check=lambda: None,
                          persist=lambda *a: H, **kw)
            self.assertEqual(later_calls, [])

        # 2. input_digest drift on a claimed completed stage fails closed before handlers run.
        drifted = {k: dict(v) for k, v in entries.items()}
        drifted["stage_b"]["input_digest"] = B
        later_calls = []
        with self.assertRaises(ValueError):
            run_graph(self.recipe, self.plan, self.inputs,
                      {CAP: lambda sid, v, p: later_calls.append(sid)}, check=lambda: None,
                      persist=lambda *a: H, completed=drifted, verify_completed=verify_ok, restore=restore)
        # stage_a was verified and skipped; stage_b failed input_digest check before any handler ran.
        self.assertEqual(later_calls, [])

        # 3. Corrupted durable stage artifact fails verification closed.
        (run_dir / entries["stage_c"]["path"]).write_bytes(b"tampered stage file")
        later_calls = []
        with self.assertRaises(ValueError):
            run_graph(self.recipe, self.plan, self.inputs,
                      {CAP: lambda sid, v, p: later_calls.append(sid)}, check=lambda: None,
                      persist=lambda *a: H, completed=entries, verify_completed=verify_ok, restore=restore)
        self.assertEqual(later_calls, [])

        # 4. expected_plan_id drift on run_graph rejected before any handler or persist.
        later_calls = []
        with self.assertRaises(ValueError):
            run_graph(self.recipe, self.plan, self.inputs,
                      {CAP: lambda sid, v, p: later_calls.append(sid)}, check=lambda: None,
                      persist=lambda *a: H, expected_plan_id=B)
        self.assertEqual(later_calls, [])

    def test_direct_stage_mandatory_verify_and_conflict_protection(self):
        rid = self.s.start(self.plan.identity, "stage-guards")["id"]
        g = self.s.claim(rid, "w", ttl=60)
        with self.assertRaises(ValueError):
            self.s.stage(rid, "w", g, "s", {"digest": H}, verify_artifact=None)
        with self.assertRaises(ValueError):
            self.s.stage(rid, "w", g, "s", {"digest": H}, verify_artifact=lambda _: 1)
        self.s.stage(rid, "w", g, "s", {"digest": H}, verify_artifact=lambda _: True)
        # Identical replay does not duplicate receipt rows or STAGE_COMMITTED events.
        self.s.stage(rid, "w", g, "s", {"digest": H}, verify_artifact=lambda _: True)
        with self.assertRaises(StateConflict):
            self.s.stage(rid, "w", g, "s", {"digest": B}, verify_artifact=lambda _: True)
        row = self.s.run(rid)
        self.assertEqual(len(row["stages"]), 1)
        self.assertEqual(sum(1 for e in row["events"] if e["kind"] == "STAGE_COMMITTED"), 1)

    # ----- 8. cancel releases ownership and no further stage executes -----

    def test_cancel_queued_run_releases_queue_immediately(self):
        a = self.s.start(self.plan.identity, "cq-a")["id"]
        b = self.s.start(self.plan.identity, "cq-b")["id"]
        self.s.request_cancel(a)
        ra = self.s.run(a)
        self.assertEqual(ra["state"], "CANCELLED")
        self.assertIsNone(ra["owner"])
        self.assertFalse(self.s.busy())
        with self.assertRaises(StateConflict):
            self.s.claim(a, "w")
        self.assertEqual(self.s.claim(b, "w"), 1)

    def test_cancel_during_blocking_stage_stops_further_stages_and_releases_ownership(self):
        rid = self.s.start(self.plan.identity, "cancel-run")["id"]
        other = self.s.start(self.plan.identity, "cancel-next")["id"]
        owner, g = "cancel-owner", self.s.claim(rid, "cancel-owner", ttl=60)
        run_dir = self._run_dir(rid)
        entered_b = threading.Event()
        release_b = threading.Event()
        done = threading.Event()
        calls = {"stage_a": 0, "stage_b": 0, "stage_c": 0}
        errors = []

        def check():
            if self.s.cancelled(rid, owner, g):
                raise StateConflict("cancel requested")

        def before_stage(sid):
            if sid == "stage_b":
                entered_b.set()
                if not release_b.wait(15):
                    raise RuntimeError("release_b never set")

        progress = {"step": 0, "tokens": 0}
        raw_handler = self._make_stage_handler(run_dir, self.plan, progress, calls, before_stage=before_stage)

        def handler(sid, values, params):
            return raw_handler(sid, values, params)

        def persist(sid, input_digest, version, upstream, identities, result):
            _, stored = self._write_stage_file(run_dir, self.plan, sid, input_digest, upstream, result)
            self.s.stage(rid, owner, g, sid, stored,
                         verify_artifact=lambda x: self._verify_stage_artifact(run_dir, self.plan, x))
            return stored["receipt_digest"]

        def worker():
            try:
                run_graph(self.recipe, self.plan, self.inputs, {CAP: handler}, check=check, persist=persist)
                self.s.finish(rid, owner, g, "COMPLETE")
            except StateConflict as exc:
                try:
                    is_cancel = self.s.cancelled(rid, owner, g)
                    self.s.finish(rid, owner, g, "CANCELLED" if is_cancel else "FAILED", type(exc).__name__)
                except BaseException as inner:
                    errors.append(inner)
            except BaseException as exc:
                errors.append(exc)
            finally:
                done.set()

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        self.assertTrue(entered_b.wait(5), f"stage_b never entered: {errors}")
        self.assertEqual(calls["stage_a"], 1)

        # Cancel via a separate StateStore connection (like an API request in another process).
        api_store = StateStore(self.path)
        api_store.request_cancel(rid)
        self.assertEqual(api_store.run(rid)["state"], "RUNNING")
        self.assertEqual(api_store.run(rid)["cancel_requested"], 1)
        self.assertTrue(self.s.cancelled(rid, owner, g))
        # Live worker still owns resource until it acknowledges cancel (no preemption).
        self.assertTrue(self.s.busy())
        # Even a direct stage commit attempt after cancel is refused by StateStore.
        with self.assertRaises(StateConflict):
            self.s.stage(rid, owner, g, "stage_c", {"digest": H}, verify_artifact=lambda _: True)

        release_b.set()
        self.assertTrue(done.wait(10), f"worker did not acknowledge cancel: {errors}")
        t.join(5)
        self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])

        final = self.s.run(rid)
        self.assertEqual(final["state"], "CANCELLED")
        self.assertIsNone(final["owner"])
        self.assertIsNone(final["expires"])
        self.assertFalse(self.s.busy())
        self.assertEqual([s["stage_id"] for s in final["stages"]], ["stage_a"])
        self.assertEqual(calls, {"stage_a": 1, "stage_b": 1, "stage_c": 0})
        self.assertEqual(sum(1 for e in final["events"] if e["kind"] == "STAGE_COMMITTED"), 1)

        # Old ownership is fenced out after release, and the next queued run can claim immediately.
        with self.assertRaises(StateConflict):
            self.s.stage(rid, owner, g, "late", {"x": 1}, verify_artifact=lambda _: True)
        with self.assertRaises(StateConflict):
            self.s.heartbeat(rid, owner, g)
        with self.assertRaises(StateConflict):
            self.s.finish(rid, owner, g, "COMPLETE")
        self.assertEqual(self.s.claim(other, "next-owner"), 1)

    # ----- review regressions: M3/L1/L6/L9 -----

    def test_bare_complete_refused_for_native_and_df13_plans(self):
        # Native/application plan cannot use bare finish(COMPLETE).
        native_spec = RunSpec.create(self.p["id"], "application", H, {"student": H},
                                     {CAP: "native-training-v1"}, {"max_steps": 4})
        df13_spec = RunSpec.create(self.p["id"], "engineering_fixture", H, {"student": H},
                                   {"train": "t03b-native"}, {"max_steps": 4})
        df13_param_spec = RunSpec.create(self.p["id"], "engineering_fixture", H, {"student": H},
                                         {CAP: "v1"}, {"scope": "DF13_MATCHED_ARMS_PLAN", "max_steps": 4})
        for label, spec, opt_in in (
            ("native-application-bare", native_spec, False),
            ("native-application-legacy-optin", native_spec, True),
            ("df13-adapter-bare", df13_spec, False),
            ("df13-adapter-legacy-optin", df13_spec, True),
            ("df13-params-legacy-optin", df13_param_spec, True),
            ("fixture-bare-no-optin", self.plan, False),
        ):
            with self.subTest(label=label):
                self.s.save_plan(spec, executable=True)
                rid = self.s.start(spec.identity, "bare-" + label)["id"]
                g = self.s.claim(rid, "w", ttl=60)
                with self.assertRaises(StateConflict):
                    if opt_in:
                        self.s.finish(rid, "w", g, "COMPLETE", legacy_fixture=True)
                    else:
                        self.s.finish(rid, "w", g, "COMPLETE")
                row = self.s.run(rid)
                self.assertEqual(row["state"], "RUNNING")
                self.assertEqual(row["owner"], "w")
                self.assertFalse(any(e["kind"] == "COMPLETE" for e in row["events"]))
                # Release CPU cleanly for the next subtest; COMPLETE must never be emitted.
                self.s.finish(rid, "w", g, "FAILED", "end subtest")

        # Exact legacy fixture opt-in still works for fixture plans (namespace engineering_fixture, non-DF13).
        legacy_plan = RunSpec.create(self.p["id"], "engineering_fixture", H, {"x": H}, {"x": "v1"}, {"steps": 4})
        self.s.save_plan(legacy_plan, executable=True)
        rid = self.s.start(legacy_plan.identity, "legacy-optin-ok")["id"]
        g = self.s.claim(rid, "w", ttl=60)
        self.s.finish(rid, "w", g, "COMPLETE", legacy_fixture=True)
        self.assertEqual(self.s.run(rid)["state"], "COMPLETE")

        # legacy_fixture flag must be strictly boolean.
        rid2 = self.s.start(legacy_plan.identity, "legacy-flag-type")["id"]
        g2 = self.s.claim(rid2, "w", ttl=60)
        with self.assertRaises(ValueError):
            self.s.finish(rid2, "w", g2, "COMPLETE", legacy_fixture=1)
        self.assertEqual(self.s.run(rid2)["state"], "RUNNING")

    def test_record_worker_exit_honors_cancel_requested_over_complete(self):
        for mode in ("verified_terminal", "no_terminal"):
            with self.subTest(mode=mode):
                rid = self.s.start(self.plan.identity, "exit-cancel-" + mode)["id"]
                run_dir = self._run_dir(rid)
                g = self.s.claim(rid, "w", ttl=60)
                self._commit_one_stage(self.s, rid, "w", g, run_dir, self.plan)
                # Cancel requested while worker still running, then process exits.
                self.s.request_cancel(rid)
                self.assertTrue(self.s.cancelled(rid, "w", g))
                if mode == "verified_terminal":
                    receipt, verify = self._native_terminal(run_dir, self.plan, rid, step=6, tokens=81)
                    row = self.s.record_worker_exit(rid, "w", g, 0, native_terminal=receipt, verify_artifact=verify)
                else:
                    row = self.s.record_worker_exit(rid, "w", g, 0)
                self.assertEqual(row["state"], "CANCELLED")
                self.assertEqual(row["cancel_requested"], 1)
                self.assertIsNone(row["owner"])
                self.assertIsNone(row["expires"])
                self.assertFalse(self.s.busy())
                full = self.s.run(rid)
                kinds = [e["kind"] for e in full["events"]]
                self.assertIn("CANCELLED", kinds)
                self.assertNotIn("COMPLETE", kinds)
                exits = [e for e in full["events"] if e["kind"] == "WORKER_EXITED"]
                self.assertTrue(exits[-1]["detail"]["cancel_requested"])
                # Cancelled run cannot be claimed directly.
                with self.assertRaises(StateConflict):
                    self.s.claim(rid, "other")

        # Also cancel + nonzero exit stays CANCELLED.
        rid = self.s.start(self.plan.identity, "exit-cancel-code1")["id"]
        g = self.s.claim(rid, "w", ttl=60)
        self.s.request_cancel(rid)
        row = self.s.record_worker_exit(rid, "w", g, 1)
        self.assertEqual(row["state"], "CANCELLED")
        self.assertIsNone(row["owner"])

    def test_checkpoint_rejects_colon_names_and_dir_fsync_windows_safe(self):
        ckpt_parent = self.root / "colon-checkpoints"
        ckpt_parent.mkdir(parents=True, exist_ok=True)
        record = {"plan_id": self.plan.identity, "step": 1, "supervised_tokens": 10,
                  "components": {k: {"d": H} for k in workflow_state.CHECKPOINT_COMPONENTS}}
        for i, name in enumerate(("adapter.bin:stream", "C:evil.pt", "sub/:bad.pt", "a:b/c.pt")):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    workflow_state.save_checkpoint(ckpt_parent / ("ck-%d" % i), record, files={name: b"payload"})
        # Rejection happens before any staging directory is created.
        self.assertEqual(list(ckpt_parent.iterdir()), [])

        # load_checkpoint also refuses colon manifest paths before touching filesystem entries.
        forged = ckpt_parent / "forged-colon"
        forged.mkdir()
        manifest = {**record, "schema_version": 1,
                    "files": {"adapter.bin:stream": hashlib.sha256(b"x").hexdigest()}}
        (forged / "manifest.json").write_bytes(canonical(manifest) + b"\n")
        with self.assertRaises(ValueError):
            workflow_state.load_checkpoint(forged)

        # Directory fsync helper is Windows-safe and survives unsupported directory fsync errors.
        workflow_state._fsync_dir(self.root)
        with mock.patch.object(workflow_state.os, "open", side_effect=PermissionError(13, "dir open denied")):
            workflow_state._fsync_dir(self.root)

        # save_checkpoint fsyncs the published (staging) directory and its parent after rename.
        valid_files = {"adapter.bin": b"adapter-bytes"}
        published = ckpt_parent / "valid-fsync"
        with mock.patch.object(workflow_state, "_fsync_dir", wraps=workflow_state._fsync_dir) as spy:
            workflow_state.save_checkpoint(published, record, files=valid_files)
        synced = [Path(c.args[0]).resolve() for c in spy.call_args_list]
        self.assertIn(published.resolve(), synced)
        self.assertIn(published.parent.resolve(), synced)
        self.assertTrue(workflow_state.load_checkpoint(published, expected_plan_id=self.plan.identity))
    # ----- review regression: Windows transient rename lock hardening in save_checkpoint -----

    def _ckpt_payload(self):
        record = {"plan_id": self.plan.identity, "step": 2, "supervised_tokens": 26,
                  "components": {k: {"d": H, "step": 2} for k in workflow_state.CHECKPOINT_COMPONENTS}}
        files = {"adapter.bin": b"adapter-payload", "optimizer.pt": b"optimizer-payload"}
        return record, files

    def test_save_checkpoint_retries_transient_permission_error_reusing_staging(self):
        parent = self.root / "ckpt-transient"
        published = parent / "step-2"
        record, files = self._ckpt_payload()
        real_rename = os.rename
        limit = getattr(workflow_state, "_CHECKPOINT_RENAME_ATTEMPTS", 6)

        for fail_times in (2, limit - 1):
            with self.subTest(fail_times=fail_times):
                target = published if fail_times == 2 else (parent / ("step-2-limit-%d" % fail_times))
                seen_src, seen_dst = [], []
                state = {"n": 0}

                def flaky_rename(src, dst):
                    state["n"] += 1
                    seen_src.append(Path(src))
                    seen_dst.append(Path(dst))
                    if state["n"] <= fail_times:
                        raise PermissionError(13, "Access is denied", str(src), 5)
                    return real_rename(src, dst)

                with mock.patch.object(workflow_state.os, "rename", side_effect=flaky_rename), \
                        mock.patch.object(workflow_state.time, "sleep") as sleep_spy:
                    manifest = workflow_state.save_checkpoint(target, record, files=files)
                self.assertEqual(state["n"], fail_times + 1)
                # Same already-written staging directory reused across retries (no re-staging).
                self.assertEqual(len(set(seen_src)), 1)
                self.assertEqual(set(seen_dst), {target})
                # Bounded small sleeps (mocked, zero real sleep).
                self.assertEqual(sleep_spy.call_count, fail_times)
                for c in sleep_spy.call_args_list:
                    self.assertGreater(c.args[0], 0)
                    self.assertLessEqual(c.args[0], 0.5)
                self.assertEqual(list(parent.glob(".staging-*")), [])
                self.assertTrue(workflow_state.load_checkpoint(target, expected_plan_id=self.plan.identity))
                self.assertEqual(manifest["step"], 2)

    def test_save_checkpoint_persistent_failure_cleans_staging_and_never_overwrites(self):
        parent = self.root / "ckpt-persistent"
        published = parent / "step-2"
        record, files = self._ckpt_payload()
        limit = getattr(workflow_state, "_CHECKPOINT_RENAME_ATTEMPTS", 6)

        # Persistent PermissionError: bounded attempts, staging removed, PermissionError raised.
        with mock.patch.object(workflow_state.os, "rename",
                               side_effect=PermissionError(13, "Access is denied")) as rename_spy, \
                mock.patch.object(workflow_state.time, "sleep") as sleep_spy:
            with self.assertRaises(PermissionError):
                workflow_state.save_checkpoint(published, record, files=files)
        self.assertEqual(rename_spy.call_count, limit)
        self.assertEqual(sleep_spy.call_count, limit - 1)
        total_sleep = sum(c.args[0] for c in sleep_spy.call_args_list)
        self.assertLess(total_sleep, 2.0)
        self.assertFalse(published.exists())
        self.assertEqual(list(parent.glob(".staging-*")), [])

        # After lock clears, retrying to the same path succeeds cleanly (no residue conflict).
        m = workflow_state.save_checkpoint(published, record, files=files)
        self.assertEqual(m["step"], 2)

        # Never overwrite existing final directory (original bytes intact).
        other_dir = parent / "already-published"
        m_first = workflow_state.save_checkpoint(other_dir, record, files=files)
        with self.assertRaises(ValueError):
            workflow_state.save_checkpoint(other_dir, record, files={"adapter.bin": b"other"})
        loaded = workflow_state.load_checkpoint(other_dir)
        self.assertEqual(loaded, m_first)

        # Race: another publisher's dir appears while rename reports PermissionError -> no overwrite,
        # immediate FileExistsError (not PermissionError -> no outer busy retry), own staging cleaned.
        race_target = parent / "race-target"

        def racing_rename(src, dst):
            Path(dst).mkdir(parents=True, exist_ok=False)
            (Path(dst) / "other-writer.marker").write_bytes(b"winner")
            raise PermissionError(13, "Access is denied", str(src), 5)

        with mock.patch.object(workflow_state.os, "rename", side_effect=racing_rename) as r_spy, \
                mock.patch.object(workflow_state.time, "sleep") as r_sleep:
            with self.assertRaises(FileExistsError):
                workflow_state.save_checkpoint(race_target, record, files=files)
        self.assertEqual(r_spy.call_count, 1)
        self.assertEqual(r_sleep.call_count, 0)
        self.assertEqual((race_target / "other-writer.marker").read_bytes(), b"winner")
        self.assertEqual(list(parent.glob(".staging-*")), [])

        # Non-PermissionError OSError is never retried and also cleans staging.
        os_error_target = parent / "oserror-target"
        with mock.patch.object(workflow_state.os, "rename",
                               side_effect=OSError(22, "Invalid argument")) as o_spy, \
                mock.patch.object(workflow_state.time, "sleep") as o_sleep:
            with self.assertRaises(OSError):
                workflow_state.save_checkpoint(os_error_target, record, files=files)
        self.assertEqual(o_spy.call_count, 1)
        self.assertEqual(o_sleep.call_count, 0)
        self.assertFalse(os_error_target.exists())
        self.assertEqual(list(parent.glob(".staging-*")), [])

        # PermissionError before rename (payload write/fsync) is not rename-retried and cleans staging.
        write_target = parent / "write-permission-error"
        with mock.patch.object(workflow_state.os, "fsync",
                               side_effect=PermissionError(13, "Access is denied")), \
                mock.patch.object(workflow_state.os, "rename", wraps=os.rename) as w_rspy, \
                mock.patch.object(workflow_state.time, "sleep") as w_sleep:
            with self.assertRaises(PermissionError):
                workflow_state.save_checkpoint(write_target, record, files=files)
        self.assertEqual(w_rspy.call_count, 0)
        self.assertEqual(w_sleep.call_count, 0)
        self.assertEqual(list(parent.glob(".staging-*")), [])

    def test_transient_checkpoint_lock_does_not_cascade_into_busy_claim(self):
        # Full run path: transient rename PermissionError inside stage checkpoint is absorbed;
        # run completes and next queued run can claim without resource-busy stall.
        rid_a = self.s.start(self.plan.identity, "ckpt-lock-run-a")["id"]
        rid_b = self.s.start(self.plan.identity, "ckpt-lock-run-b")["id"]
        ga = self.s.claim(rid_a, "owner-a", ttl=60)
        run_dir_a = self._run_dir(rid_a)
        progress = {"step": 0, "tokens": 0}
        calls = {}
        record, files = self._ckpt_payload()
        real_rename = os.rename
        locks = {"remaining": 2}

        def flaky_once(src, dst):
            if locks["remaining"] > 0:
                locks["remaining"] -= 1
                raise PermissionError(13, "Access is denied", str(src), 5)
            return real_rename(src, dst)

        def before_stage(sid):
            if sid == "stage_a":
                target = run_dir_a / "checkpoints" / "step-2-locked"
                workflow_state.save_checkpoint(target, record, files=files)

        handler = self._make_stage_handler(run_dir_a, self.plan, progress, calls, before_stage=before_stage,
                                           label="lock-test")

        def persist(sid, input_digest, version, upstream, identities, result):
            _, stored = self._write_stage_file(run_dir_a, self.plan, sid, input_digest, upstream, result)
            self.s.stage(rid_a, "owner-a", ga, sid, stored,
                         verify_artifact=lambda x: self._verify_stage_artifact(run_dir_a, self.plan, x))
            return stored["receipt_digest"]

        with mock.patch.object(workflow_state.time, "sleep"), \
                mock.patch.object(workflow_state.os, "rename", side_effect=flaky_once):
            run_graph(self.recipe, self.plan, self.inputs, {CAP: handler}, check=lambda: None, persist=persist)
        term, tv = self._native_terminal(run_dir_a, self.plan, rid_a, step=6, tokens=81)
        self.s.finish(rid_a, "owner-a", ga, "COMPLETE", native_terminal=term, verify_artifact=tv)
        self.assertEqual(self.s.run(rid_a)["state"], "COMPLETE")
        self.assertFalse(self.s.busy())
        # Next queued run claims immediately without busy preemption/conflict.
        gb = self.s.claim(rid_b, "owner-b", ttl=60)
        self.assertEqual(gb, 1)
        self.s.finish(rid_b, "owner-b", gb, "FAILED", "done")


if __name__ == "__main__":
    unittest.main()
