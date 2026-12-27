"""R6 07C resource monitoring & ETA tests (telemetry -> ETA range).

All GPU / VRAM / process liveness here use an in-memory fake DeviceObservation
inspector and temporary SQLite stores. No real GPU, nvidia-smi, subprocess GPU
training, external process signal or queue modification is performed.

Covers L3 07C mandatory scenarios:
  cold start, pause/queue accounting, input-length differences, insufficient
  samples UNKNOWN, stale telemetry / old lease generation, crash/restart & cursor
  resume, hardware/precision/batch calibration, prediction error arithmetic.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path

from xmodel_ext.contracts import canonical
from xmodel_ext.contracts.legacy import ContractError
from xmodel_ext.workflow.leases import (
    DEPENDENCY_PENDING,
    GPU_LEASE_ACTIVE,
    DeviceLeaseManager,
    DeviceObservation,
    LeaseUnavailable,
)
from xmodel_ext.workflow.recovery import (
    ETA_SCOPE,
    collect_device_resource_monitor,
    collect_job_resource_eta,
    collect_job_telemetry,
    estimate_resource_eta,
    evaluate_prediction_error,
    idle_reason_label,
    reconcile_device_leases,
)
from xmodel_ext.workflow.state import StateStore

GIB = 1024 ** 3
GPU_A = "GPU-07C-AAAA-1111"
GPU_B = "GPU-07C-BBBB-2222"


class FakeInspector:
    """Programmable in-memory inspector; never spawns nvidia-smi / systemctl."""

    def __init__(self):
        self.free = 16 * GIB
        self.total = 16 * GIB
        self.processes = []
        self.alive = {}
        self.default_alive = False

    def observe(self, device_uuid, *, unit_names=(), pids=(), now=None):
        alive = {int(p): self.alive.get(int(p), self.default_alive) for p in pids}
        for pid in list(self.alive):
            alive[int(pid)] = self.alive[pid]
        units = {
            u: {
                "name": u, "load_state": "not-found", "active_state": "inactive",
                "sub_state": "dead", "main_pid": 0, "control_group": "",
                "exec_main_status": None, "exec_start": None, "cgroup_pids": [],
            }
            for u in unit_names
        }
        return DeviceObservation(
            device_uuid=device_uuid, observed=True, device_present=True,
            processes_observed=True, free_memory_bytes=self.free, total_memory_bytes=self.total,
            utilization_percent=None, processes=list(self.processes), alive_pids=alive,
            units=units, server_timezone="Asia/Shanghai", server_utc_offset="+08:00", detail={},
        )

    def process_alive(self, pid):
        return self.alive.get(int(pid), self.default_alive)


class MutableClock:
    def __init__(self, t=1000.0):
        self.t = float(t)

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += float(dt)
        return self.t


class TempStoreBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="r6-07c-test-")
        self.root = Path(self._tmp.name)
        self.clock = MutableClock(1000.0)
        self.store = StateStore(self.root / "workspace.sqlite3", clock=self.clock)
        self.inspector = FakeInspector()
        self.mgr = DeviceLeaseManager(
            self.store, inspector=self.inspector, clock=self.clock, server_timezone="Asia/Shanghai")
        self.p1 = self.store.create_project("07C P1", "translation")["id"]
        self.p2 = self.store.create_project("07C P2", "translation")["id"]

    def tearDown(self):
        self._tmp.cleanup()

    def db_digest(self):
        with closing(sqlite3.connect(self.store.path)) as db:
            text = "\n".join(db.iterdump())
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def enqueue_gpu(self, jid, project=None, **kw):
        return self.mgr.enqueue(
            jid, project or self.p1, kind="gpu", device_uuid=kw.pop("device_uuid", GPU_A),
            confirmed=True, **kw)

    def acq(self, jid, owner="w1", **kw):
        return self.mgr.acquire(jid, owner=owner, approve_gpu=True, ttl_seconds=kw.pop("ttl_seconds", 60.0), **kw)


def make_history(n=6, *, activity="training", hw="Tesla V100S", dtype="float16", lq=None,
                 lengths=(128, 256, 384), batches=(1, 2, 4), unit="tokens", run_id="hist-run",
                 base_now=900.0, noise=0.0):
    """Synthetic window observations from a smooth physical-style step model.

    seconds_per_batch(L, B) = 0.4 + 0.0015*(B*L) + 2e-6*(B*L)^2  (for tokens: rate=(B*L)/T).
    For unit='samples'/'steps' rate = B / T(L,B) scaled. Deterministic optional noise.
    """
    out = []
    for i in range(n):
        L = lengths[i % len(lengths)]
        B = batches[i % len(batches)]
        n_tok = B * L
        t_step = 0.4 + 0.0015 * n_tok + 0.000002 * n_tok * n_tok
        if noise:
            t_step *= (1.0 + noise * math.sin(i * 1.7))
        if unit == "tokens":
            units = n_tok * 4
            active = (units / n_tok) * t_step
        elif unit == "steps":
            units = 4.0
            active = 4.0 * t_step
        else:
            units = B * 4
            active = 4.0 * t_step
        item = {
            "sample_id": f"{run_id}-{i}",
            "activity": activity,
            "hardware": hw,
            "dtype": dtype,
            "load_quantization": lq,
            "input_length": L,
            "batch_size": B,
            "unit": unit,
            "units": units,
            "active_seconds": active,
            "observed_at": base_now + i * 10.0,
            "run_id": run_id if i % 2 == 0 else run_id + "-b",
            "peak_memory_bytes": int(4 * GIB + L * B * 1024),
        }
        out.append(item)
    return out


class PureEtaContractTests(unittest.TestCase):
    def test_cold_start_queued_unknown_and_elapsed_queue_time(self):
        now = 5000.0
        out = estimate_resource_eta({
            "now": now,
            "job": {"job_id": "j-cold", "project_id": "p1", "state": "QUEUED", "created_at": now - 45.0,
                    "effective_wait_reason": "APPROVAL_REQUIRED"},
            "hardware": "Tesla V100S",
            "context": {"activity": "training", "dtype": "float16", "input_length": 256, "batch_size": 4,
                        "total_units": 100000, "unit": "tokens"},
        })
        self.assertEqual(out["scope"], ETA_SCOPE)
        self.assertEqual(out["eta"]["status"], "UNKNOWN")
        self.assertIsNone(out["eta"]["low_seconds"])
        self.assertIsNone(out["eta"]["high_seconds"])
        self.assertIsNone(out["eta"]["point_seconds"])
        self.assertIn("JOB_QUEUED_WAIT_UNKNOWN", out["eta"]["reason_codes"])
        self.assertIn("INSUFFICIENT_SAMPLES", out["eta"]["reason_codes"])
        self.assertEqual(out["eta"]["sample_count"], 0)
        self.assertIsNone(out["observed"]["throughput"])
        self.assertIsNone(out["observed"]["peak_memory_bytes"])
        self.assertAlmostEqual(out["accounts"]["wait"]["queue_seconds"], 45.0)
        self.assertAlmostEqual(out["accounts"]["wall_seconds"], 45.0)
        self.assertEqual(out["accounts"]["training"]["elapsed_seconds"], 0.0)
        self.assertEqual(out["idle"]["idle_reason_code"], "APPROVAL_REQUIRED")
        self.assertFalse(out["training_authorized"])
        self.assertFalse(out["queue_mutated"])
        self.assertFalse(out["gpu_allocated"])
        canonical(out)

    def test_cold_start_running_zero_samples_never_fabricates_throughput(self):
        now = 1000.0
        out = estimate_resource_eta({
            "now": now,
            "job": {"job_id": "j", "state": "RUNNING", "created_at": now - 10, "started_at": now - 8,
                    "lease_generation": 1, "heartbeat_at": now - 1, "expires_at": now + 60},
            "hardware": "Tesla V100S",
            "context": {"activity": "training", "dtype": "float16", "input_length": 128, "batch_size": 2,
                        "total_units": 10000, "completed_units": 0, "unit": "tokens"},
        })
        self.assertEqual(out["eta"]["status"], "UNKNOWN")
        self.assertIn("INSUFFICIENT_SAMPLES", out["eta"]["reason_codes"])
        self.assertIsNone(out["observed"]["throughput"])
        self.assertIsNone(out["observed"]["peak_memory_bytes"])
        self.assertAlmostEqual(out["accounts"]["wait"]["queue_seconds"], 2.0)
        self.assertAlmostEqual(out["accounts"]["training"]["elapsed_seconds"], 8.0)

    def test_insufficient_samples_boundary_and_rejected_reconciliation(self):
        now = 10_000.0
        base = {
            "activity": "training", "hardware": "V100", "dtype": "float16",
            "input_length": 128, "batch_size": 2, "unit": "tokens", "units": 256, "active_seconds": 2.0,
        }
        samples = []
        for i in range(3):
            s = dict(base, sample_id=f"s{i}", observed_at=now - 5 + i)
            samples.append(s)
        # Add noise/indistinguishable? Use non-collinear lengths/batches so fit is well-conditioned.
        samples[0]["input_length"] = 128
        samples[1]["input_length"] = 256
        samples[2]["input_length"] = 128
        samples[2]["batch_size"] = 4

        for n, expect_known in ((0, False), (1, False), (2, False), (3, True)):
            out = estimate_resource_eta({
                "now": now,
                "hardware": "V100",
                "context": {"activity": "training", "dtype": "float16", "input_length": 192,
                            "batch_size": 2, "unit": "tokens", "total_units": 4096, "completed_units": 1024,
                            "progress_observed_at": now},
                "samples": samples[:n],
            })
            self.assertEqual(out["eta"]["status"], "KNOWN" if expect_known else "UNKNOWN")
            self.assertEqual(out["eta"]["sample_count"], n)
            self.assertEqual(
                sum(out["eta"]["sample_count_breakdown"].values()), n)
            if not expect_known:
                self.assertIn("INSUFFICIENT_SAMPLES", out["eta"]["reason_codes"])
                self.assertIsNone(out["eta"]["low_seconds"])

        # Rejected dimensions never inflate sample_count; every rejection counted once.
        bad = [
            dict(base, sample_id="r1", hardware="A100", observed_at=now - 1),          # hardware
            dict(base, sample_id="r2", dtype="bfloat16", observed_at=now - 1),         # precision
            dict(base, sample_id="r3", activity="generation", observed_at=now - 1),    # category
            dict(base, sample_id="r4", unit="steps", units=2, observed_at=now - 1),    # unit
            dict(base, sample_id="r5", input_length=None, observed_at=now - 1),        # length
            dict(base, sample_id="r6", units=0, observed_at=now - 1),                  # invalid rate
            dict(samples[0], sample_id="dup", observed_at=now - 1),                    # duplicate of s0? different id -> not dup
        ]
        # Exact duplicate by sample_id of samples[0]:
        bad[-1] = dict(samples[0])
        ctx = {"activity": "training", "dtype": "float16", "input_length": 128, "batch_size": 2,
               "unit": "tokens", "total_units": 4096, "completed_units": 0, "progress_observed_at": now}
        out = estimate_resource_eta({"now": now, "hardware": "V100", "context": ctx, "samples": samples + bad})
        eta = out["eta"]
        self.assertEqual(eta["status"], "KNOWN")
        self.assertEqual(eta["sample_count"], 3)
        rj = eta["rejected_samples"]
        self.assertEqual(rj["hardware_mismatch"], 1)
        self.assertEqual(rj["precision_mismatch"], 1)
        self.assertEqual(rj["category_mismatch"], 1)
        self.assertEqual(rj["unit_mismatch"], 1)
        self.assertEqual(rj["length_or_batch_missing"], 1)
        self.assertEqual(rj["invalid_rate"], 1)
        self.assertEqual(rj["total"], 6)
        self.assertEqual(rj["total"] + eta["sample_count"], 9)  # 10 unique - 1 duplicate = 9
        self.assertEqual(eta["calibration"]["duplicates_removed"], 1)

    def test_calibration_hardware_precision_batch_input_length_matching(self):
        now = 50_000.0
        # History only in fp32 / other hardware -> all rejected for fp16 V100 target.
        other = make_history(5, hw="A100", dtype="float32")
        out = estimate_resource_eta({
            "now": now, "hardware": "Tesla V100S",
            "context": {"activity": "training", "dtype": "float16", "load_quantization": "nf4",
                        "input_length": 256, "batch_size": 2, "total_units": 100000,
                        "completed_units": 0, "progress_observed_at": now},
            "history": other,
        })
        self.assertEqual(out["eta"]["status"], "UNKNOWN")
        self.assertEqual(out["eta"]["sample_count"], 0)
        self.assertEqual(out["eta"]["rejected_samples"]["hardware_mismatch"], 5)

        hist_match = make_history(9, hw="Tesla V100S", dtype="float16", lq="nf4")
        hist_plain_fp16 = make_history(5, hw="Tesla V100S", dtype="float16", lq=None, run_id="plain")
        out2 = estimate_resource_eta({
            "now": now, "hardware": "Tesla V100S",
            "context": {"activity": "training", "dtype": "float16", "load_quantization": "nf4",
                        "input_length": 256, "batch_size": 2, "total_units": 100000,
                        "completed_units": 0, "progress_observed_at": now},
            "history": hist_match + hist_plain_fp16,
        })
        self.assertEqual(out2["context"]["precision_key"], "float16+nf4")
        self.assertEqual(out2["eta"]["sample_count"], 9)
        self.assertEqual(out2["eta"]["rejected_samples"]["precision_mismatch"], 5)
        self.assertEqual(out2["eta"]["status"], "KNOWN")

    def test_input_length_differences_calibrated_and_extrapolation_widens_interval(self):
        now = 100_000.0
        hist = make_history(18, lengths=(64, 128, 256), batches=(1, 2, 4), unit="samples", noise=0.04)
        ctx = {"activity": "training", "dtype": "float16", "input_length": 128, "batch_size": 2,
               "unit": "samples", "total_units": 2000, "completed_units": 0, "progress_observed_at": now}
        out_mid = estimate_resource_eta({"now": now, "hardware": "Tesla V100S", "context": ctx, "history": hist})
        ctx64 = dict(ctx, input_length=64)
        ctx256 = dict(ctx, input_length=256)
        ctx1024 = dict(ctx, input_length=1024)
        out64 = estimate_resource_eta({"now": now, "hardware": "Tesla V100S", "context": ctx64, "history": hist})
        out256 = estimate_resource_eta({"now": now, "hardware": "Tesla V100S", "context": ctx256, "history": hist})
        out1024 = estimate_resource_eta({"now": now, "hardware": "Tesla V100S", "context": ctx1024, "history": hist})

        self.assertEqual(out_mid["eta"]["status"], "KNOWN")
        # Longer sequences take longer per sample -> larger remaining time for same sample count.
        self.assertGreater(out256["eta"]["point_seconds"], out_mid["eta"]["point_seconds"])
        self.assertGreater(out_mid["eta"]["point_seconds"], out64["eta"]["point_seconds"])
        # Interval encloses point and has low<=point<=high.
        for o in (out64, out_mid, out256):
            e = o["eta"]
            self.assertLessEqual(e["low_seconds"], e["point_seconds"])
            self.assertLessEqual(e["point_seconds"], e["high_seconds"])
            self.assertEqual(e["confidence_level"], 0.9)
            self.assertGreater(e["sample_count"], 0)
        # Extrapolation far outside observed support widens relative half-width and warns.
        e1024 = out1024["eta"]
        self.assertIn("EXTRAPOLATED_INPUT_LENGTH", e1024["warnings"])
        self.assertGreater(e1024["interval_log_half_width"], out_mid["eta"]["interval_log_half_width"])

        # Smoothness: nearby lengths do not jump between hard buckets.
        c127 = dict(ctx, input_length=127)
        c129 = dict(ctx, input_length=129)
        t127 = estimate_resource_eta({"now": now, "hardware": "Tesla V100S", "context": c127, "history": hist})["eta"]["point_seconds"]
        t129 = estimate_resource_eta({"now": now, "hardware": "Tesla V100S", "context": c129, "history": hist})["eta"]["point_seconds"]
        self.assertLess(abs(t129 - t127) / t127, 0.05)

        # Missing target length is UNKNOWN, never defaulted silently.
        cmiss = dict(ctx)
        cmiss.pop("input_length")
        out_miss = estimate_resource_eta({"now": now, "hardware": "Tesla V100S", "context": cmiss, "history": hist})
        self.assertEqual(out_miss["eta"]["status"], "UNKNOWN")
        self.assertIn("INPUT_LENGTH_UNKNOWN", out_miss["eta"]["reason_codes"])

    def test_stale_telemetry_expired_lease_clock_skew_and_fresh_explicit_cursor(self):
        now = 20_000.0
        hist = make_history(8, lengths=(128, 256), batches=(2,), noise=0.03)
        base = {
            "now": now,
            "job": {"job_id": "j1", "state": "RUNNING", "lease_generation": 1, "created_at": now - 500,
                    "started_at": now - 490, "heartbeat_at": now - 100, "expires_at": now + 30,
                    "device_uuid": GPU_A, "kind": "gpu"},
            "hardware": "Tesla V100S",
            "context": {"activity": "training", "dtype": "float16", "input_length": 192, "batch_size": 2,
                        "total_units": 50000, "unit": "tokens"},
            "device": {"device_uuid": GPU_A, "idle": False, "idle_reason": GPU_LEASE_ACTIVE,
                       "active_lease": {"generation": 1, "expires_at": now + 30}},
            "samples": [],
        }
        for s in hist[:3]:
            s2 = dict(s, observed_at=now - 300)  # 300s old > ttl 60s
            s2["completed_units"] = 12000 + int(s["units"])
            base["samples"].append(s2)

        out_stale = estimate_resource_eta(base)
        self.assertEqual(out_stale["eta"]["status"], "UNKNOWN")
        self.assertIn("STALE_TELEMETRY", out_stale["eta"]["reason_codes"])
        self.assertEqual(out_stale["freshness"]["state"], "STALE")
        self.assertIsNone(out_stale["eta"]["low_seconds"])
        # Last known throughput is still displayed, explicitly tagged STALE (not hidden or faked fresh).
        self.assertIsNotNone(out_stale["observed"]["throughput"])
        self.assertEqual(out_stale["observed"]["throughput"]["freshness"], "STALE")

        # Fresh explicit cursor overrides stale window timestamps for progress only.
        base2 = json.loads(json.dumps(base))
        base2["context"]["completed_units"] = 12000
        base2["context"]["progress_observed_at"] = now - 2
        out2 = estimate_resource_eta(base2)
        self.assertEqual(out2["eta"]["status"], "KNOWN")

        # Expired lease while RUNNING -> UNKNOWN even with fresh samples.
        base3 = json.loads(json.dumps(base2))
        base3["job"]["expires_at"] = now - 1
        base3["device"]["active_lease"]["expires_at"] = now - 1
        out3 = estimate_resource_eta(base3)
        self.assertEqual(out3["eta"]["status"], "UNKNOWN")
        self.assertIn("LEASE_EXPIRED", out3["eta"]["reason_codes"])

        # Device has no active lease while job claims RUNNING -> UNKNOWN.
        base4 = json.loads(json.dumps(base2))
        base4["device"]["active_lease"] = None
        base4["device"]["idle"] = True
        base4["device"]["idle_reason"] = "NO_QUEUED_JOBS"
        out4 = estimate_resource_eta(base4)
        self.assertEqual(out4["eta"]["status"], "UNKNOWN")
        self.assertIn("NO_ACTIVE_DEVICE_LEASE", out4["eta"]["reason_codes"])

        # Future timestamp clock skew -> UNKNOWN.
        base5 = json.loads(json.dumps(base2))
        base5["context"]["progress_observed_at"] = now + 60
        out5 = estimate_resource_eta(base5)
        self.assertEqual(out5["eta"]["status"], "UNKNOWN")
        self.assertIn("TIMESTAMP_CLOCK_SKEW", out5["eta"]["reason_codes"])

    def test_four_way_time_and_metric_accounting_with_overlap_protection(self):
        now = 500.0
        ivs = [
            {"start": 0, "end": 100, "state": "RUNNING", "activity": "training"},
            {"start": 100, "end": 150, "state": "RUNNING", "activity": "generation"},
            {"start": 150, "end": 180, "state": "RUNNING", "activity": "scoring"},
            {"start": 180, "end": 220, "state": "QUEUED", "reason_code": GPU_LEASE_ACTIVE},
            {"start": 220, "end": 240, "state": "PAUSED"},
            {"start": 240, "end": 300, "state": "WAITING_EXTERNAL"},
            {"start": 300, "end": 310, "state": "BLOCKED", "reason_code": DEPENDENCY_PENDING},
            # Overlapping duplicate of 0..50 RUNNING must not double-count wall time.
            {"start": 0, "end": 50, "state": "RUNNING", "activity": "training"},
        ]
        samples = [
            {"activity": "training", "units": 1000, "active_seconds": 100, "peak_memory_bytes": 8 * GIB, "unit": "tokens"},
            {"activity": "training", "units": 1000, "active_seconds": 100, "peak_memory_bytes": 6 * GIB, "unit": "tokens"},
            {"activity": "generation", "units": 400, "active_seconds": 50, "peak_memory_bytes": 5 * GIB, "unit": "generated_tokens"},
            {"activity": "scoring", "units": 300, "active_seconds": 30, "unit": "samples"},
        ]
        out = estimate_resource_eta({"now": now, "intervals": ivs, "samples": samples,
                                     "job": {"state": "RUNNING", "created_at": 0}})
        a = out["accounts"]
        self.assertAlmostEqual(a["training"]["elapsed_seconds"], 100.0)
        self.assertAlmostEqual(a["generation"]["elapsed_seconds"], 50.0)
        self.assertAlmostEqual(a["scoring"]["elapsed_seconds"], 30.0)
        w = a["wait"]
        self.assertAlmostEqual(w["elapsed_seconds"], 130.0)
        self.assertAlmostEqual(w["queue_seconds"], 40.0)
        self.assertAlmostEqual(w["pause_seconds"], 20.0)
        self.assertAlmostEqual(w["external_seconds"], 60.0)
        self.assertAlmostEqual(w["blocked_seconds"], 10.0)
        self.assertAlmostEqual(a["wall_seconds"], 310.0)
        total_sum = (a["training"]["elapsed_seconds"] + a["generation"]["elapsed_seconds"]
                     + a["scoring"]["elapsed_seconds"] + w["elapsed_seconds"] + a["unclassified_seconds"])
        self.assertAlmostEqual(total_sum, a["wall_seconds"])
        self.assertAlmostEqual(a["training"]["throughput"], 10.0)  # 2000 units / 200 active s
        self.assertAlmostEqual(a["training"]["peak_memory_bytes"], 8 * GIB)  # max, never sum
        self.assertIsNone(a["scoring"]["peak_memory_bytes"])
        self.assertEqual(idle_reason_label(GPU_LEASE_ACTIVE)[:2], "设备")
        self.assertIn("GPU_LEASE_ACTIVE", w["by_reason"])


    def test_running_unknown_activity_goes_to_unclassified_and_conserves_wall(self):
        now = 1000.0
        out = estimate_resource_eta({
            "now": now,
            "job": {"state": "RUNNING", "created_at": 900.0, "started_at": 900.0},
            "intervals": [
                {"start": 900.0, "end": 950.0, "state": "RUNNING"},  # no activity tag
                {"start": 950.0, "end": 1000.0, "state": "RUNNING", "activity": "scoring"},
            ],
            "samples": [],
        })
        a = out["accounts"]
        self.assertAlmostEqual(a["unclassified_seconds"], 50.0)
        self.assertAlmostEqual(a["scoring"]["elapsed_seconds"], 50.0)
        self.assertAlmostEqual(a["training"]["elapsed_seconds"], 0.0)
        total = (a["training"]["elapsed_seconds"] + a["generation"]["elapsed_seconds"]
                 + a["scoring"]["elapsed_seconds"] + a["wait"]["elapsed_seconds"] + a["unclassified_seconds"])
        self.assertAlmostEqual(total, a["wall_seconds"])
        self.assertAlmostEqual(a["wall_seconds"], 100.0)


    def test_unit_inferred_from_history_when_unit_omitted_on_cold_job(self):
        now = 10000.0
        hist = make_history(6, activity="scoring", dtype="float16", unit="samples")
        out = estimate_resource_eta({
            "now": now, "hardware": "Tesla V100S",
            "context": {"activity": "scoring", "dtype": "float16", "input_length": 128, "batch_size": 2,
                        "total_units": 500, "completed_units": 50, "progress_observed_at": now},
            "history": hist,
        })
        self.assertEqual(out["context"]["unit"], "samples")
        self.assertEqual(out["eta"]["rejected_samples"]["unit_mismatch"], 0)
        self.assertEqual(out["eta"]["status"], "KNOWN")

    def test_prediction_error_arithmetic_and_empty_unknown(self):
        empty = evaluate_prediction_error([])
        self.assertEqual(empty["count"], 0)
        self.assertIsNone(empty["coverage_rate"])
        self.assertIsNone(empty["mean_absolute_percentage_error"])
        rep = evaluate_prediction_error([
            {"low_seconds": 8, "high_seconds": 12, "point_seconds": 10, "actual_seconds": 11},
            {"low_seconds": 8, "high_seconds": 12, "point_seconds": 10, "actual_seconds": 15},
        ])
        self.assertEqual(rep["count"], 2)
        self.assertEqual(rep["within_interval_count"], 1)
        self.assertAlmostEqual(rep["coverage_rate"], 0.5)
        self.assertAlmostEqual(rep["mean_absolute_percentage_error"], (1 / 11 + 5 / 15) / 2)


class LeaseStoreIntegrationTests(TempStoreBase):
    def _history_for_job(self, job_id, run_id=None):
        h = make_history(8, lengths=(128, 256), batches=(2,), noise=0.02, run_id=run_id or "other-run")
        for item in h:
            item.pop("run_id", None)  # cross-run history without run_id tagged; still hardware-matched
        return h

    def test_real_lease_pause_resume_queue_accounting_and_idle_reasons(self):
        # Holder takes the physical card so our target job queues with GPU_LEASE_ACTIVE.
        self.enqueue_gpu("holder", priority=10)
        h_acq = self.acq("holder", owner="holder-w")

        self.enqueue_gpu("target", depends_on=[], metadata={"activity": "training", "dtype": "float16", "max_steps": 1000})
        self.clock.advance(30.0)  # 1000 -> 1030 initial queue with contention
        # Record wait reason via real acquire attempt (raises LeaseUnavailable GPU_LEASE_ACTIVE).
        with self.assertRaises(LeaseUnavailable) as cm:
            self.acq("target", owner="tw", now=self.clock())
        self.assertEqual(cm.exception.code, GPU_LEASE_ACTIVE)

        # Release holder so target can acquire at t=1040 (total initial queue = 40s).
        self.mgr.release("holder", "holder-w", h_acq.lease_generation, now=self.clock())
        self.clock.advance(10.0)
        g1 = self.acq("target", owner="tw", now=self.clock())
        self.assertGreaterEqual(g1.lease_generation, 1)  # device-wide 07B lease generation

        self.clock.advance(50.0)  # run 50s (1040 -> 1090)
        self.mgr.pause("target", "tw", g1.lease_generation, resume_ref={"cursor_step": 400}, now=self.clock())
        paused_snapshot = self.mgr.get_job("target")
        self.assertEqual(paused_snapshot["state"], "PAUSED")

        # While paused for 200s, no compute runs; remaining compute estimate is conditional.
        self.clock.advance(200.0)
        gpu_snap = {"name": "Tesla V100S", "uuid": GPU_A, "total_memory_bytes": 16 * GIB, "free_memory_bytes": 15 * GIB}
        eta_paused = collect_job_resource_eta(
            self.store, "target", now=self.clock(), gpu_snapshot=gpu_snap,
            history=self._history_for_job("target"),
            context={"activity": "training", "dtype": "float16", "input_length": 128, "batch_size": 2, "total_units": 5000, "unit": "tokens", "completed_units": 1500})
        self.assertEqual(eta_paused["job_state"], "PAUSED")
        self.assertEqual(eta_paused["eta"]["status"], "UNKNOWN")
        self.assertIn("JOB_PAUSED_RESUME_TIME_UNKNOWN", eta_paused["eta"]["reason_codes"])
        self.assertIsNone(eta_paused["eta"]["low_seconds"])
        self.assertEqual(eta_paused["eta"]["conditional_compute_eta"]["status"], "KNOWN")
        self.assertAlmostEqual(eta_paused["accounts"]["wait"]["pause_seconds"], 200.0)
        self.assertAlmostEqual(eta_paused["accounts"]["training"]["elapsed_seconds"], 50.0)
        self.assertAlmostEqual(eta_paused["accounts"]["wait"]["queue_seconds"], 40.0)
        self.assertAlmostEqual(eta_paused["accounts"]["wall_seconds"], 290.0)
        self.assertEqual(eta_paused["idle"]["idle_reason_code"], "PAUSED")
        self.assertIn("暂停", eta_paused["idle"]["idle_reason_label"])

        # Resume -> queue 20s -> acquire gen 2 -> run 40s.
        self.mgr.resume("target", now=self.clock(), verify_cursor=lambda r: True)
        self.clock.advance(20.0)
        g2 = self.acq("target", owner="tw", now=self.clock())
        self.assertGreater(g2.lease_generation, g1.lease_generation)
        self.clock.advance(40.0)
        now = self.clock()
        tel = collect_job_telemetry(self.store, "target", now=now, project_id=self.p1, gpu_snapshot=gpu_snap,
                                    history=self._history_for_job("target"),
                                    context={"activity": "training", "dtype": "float16", "input_length": 128, "batch_size": 2, "total_units": 5000,
                                             "unit": "tokens", "completed_units": 2600,
                                             "progress_observed_at": now})
        self.assertEqual(tel["device"]["idle_reason"], GPU_LEASE_ACTIVE)
        self.assertFalse(tel["device"]["idle"])
        eta_run = estimate_resource_eta(tel, now=now)
        a = eta_run["accounts"]
        self.assertAlmostEqual(a["training"]["elapsed_seconds"], 90.0)  # 50 + 40, pause excluded
        self.assertAlmostEqual(a["wait"]["pause_seconds"], 200.0)
        self.assertAlmostEqual(a["wait"]["queue_seconds"], 60.0)  # 40 initial + 20 resume
        # Exact wall: created at 1000, now = 1000+30+10+50+200+20+40 = 1350 -> 350s wall.
        self.assertAlmostEqual(a["wall_seconds"], now - 1000.0)
        self.assertAlmostEqual(a["wall_seconds"], 350.0)
        self.assertAlmostEqual(
            a["training"]["elapsed_seconds"] + a["wait"]["elapsed_seconds"] + a["unclassified_seconds"],
            a["wall_seconds"])
        self.assertEqual(a["attempt_count"], 2)
        self.assertEqual(a["restart_count"], 1)
        self.assertEqual(eta_run["eta"]["status"], "KNOWN")
        self.assertIn("by_reason", a["wait"])

        # DB must be byte-for-byte logically untouched by read-only collectors.
        before = self.db_digest()
        _ = collect_job_resource_eta(self.store, "target", now=now, project_id=self.p1)
        _ = collect_device_resource_monitor(self.mgr, GPU_A, now=now, gpu_snapshot=gpu_snap)
        after = self.db_digest()
        self.assertEqual(before, after)

        # Cross-project read is refused.
        with self.assertRaises(ContractError):
            collect_job_telemetry(self.store, "target", project_id=self.p2, now=now)

    def test_waiting_external_and_device_idle_reason_from_07b_device_status(self):
        self.enqueue_gpu("j-ext", metadata={"activity": "generation"})
        self.acq("j-ext", owner="w")
        self.clock.advance(25.0)
        self.mgr.wait_external("j-ext", "w", 1, resume_ref={"handoff": "h1"}, now=self.clock())
        self.clock.advance(45.0)
        now = self.clock()
        res = collect_job_resource_eta(self.store, "j-ext", now=now, project_id=self.p1)
        self.assertEqual(res["job_state"], "WAITING_EXTERNAL")
        self.assertAlmostEqual(res["accounts"]["wait"]["external_seconds"], 45.0)
        self.assertAlmostEqual(res["accounts"]["training"]["elapsed_seconds"], 0.0)
        self.assertAlmostEqual(res["accounts"]["generation"]["elapsed_seconds"], 25.0)
        self.assertIn("WAITING_EXTERNAL_DURATION_UNKNOWN", res["eta"]["reason_codes"])

        # Queued job behind external holder's device block -> device idle_reason from 07B.
        self.inspector.processes = [{"pid": 424242, "gpu_uuid": GPU_A, "used_memory_bytes": 2 * GIB, "name": "external.py"}]
        self.inspector.alive[424242] = True
        self.enqueue_gpu("j-blocked", device_uuid=GPU_B, depends_on=["j-missing"])
        dev_status = self.mgr.device_status(GPU_B, now=now)
        mon = collect_device_resource_monitor(self.mgr, GPU_B, now=now)
        self.assertTrue(mon["idle"]["idle"])
        self.assertEqual(mon["idle"]["idle_reason_code"], dev_status["idle_reason"])
        self.assertTrue(mon["idle"]["idle_reason_label"])
        self.assertEqual(mon["jobs"][0]["idle"]["job_wait_reason_code"], DEPENDENCY_PENDING)

    def test_restart_new_lease_generation_ignores_old_generation_progress(self):
        self.enqueue_gpu("j-res", metadata={"activity": "training", "dtype": "float16", "max_steps": 1000})
        self.acq("j-res", owner="w", ttl_seconds=30.0, now=self.clock())
        # Simulate worker telemetry from generation 1 reporting cumulative 800 steps.
        gen1_samples = [
            {"activity": "training", "input_length": 128, "batch_size": 2, "units": 100, "active_seconds": 2.0,
             "observed_at": 1010.0 + i, "completed_units": 700 + i * 50, "lease_generation": 1, "attempt": 1}
            for i in range(3)
        ]
        # Lease expires (ttl=30, now advanced to 1060 without heartbeat); worker confirmed dead in inspector.
        self.clock.t = 1060.0
        rep = reconcile_device_leases(self.mgr, now=self.clock(), auto_requeue=False)
        self.assertIsInstance(rep, dict)
        job_after = self.mgr.evaluate("j-res", now=self.clock())
        self.assertEqual(job_after["state"], "INTERRUPTED")
        self.assertTrue(job_after["retry_only"])  # no sealed cursor -> retry-only

        # Retry-only restart: conditional compute accounts full total_units (restart from zero).
        res_int = estimate_resource_eta({
            "now": self.clock(), "job": job_after, "hardware": "Tesla V100S",
            "context": {"activity": "training", "dtype": "float16", "input_length": 128, "batch_size": 2,
                        "unit": "tokens", "total_units": 50000, "completed_units": 50000 * 0.8},
            "samples": gen1_samples, "history": make_history(6),
        })
        self.assertEqual(res_int["eta"]["status"], "UNKNOWN")
        self.assertIn("JOB_INTERRUPTED_RESUME_UNKNOWN", res_int["eta"]["reason_codes"])
        c_est = res_int["eta"]["conditional_compute_eta"]
        self.assertIn("RESTARTS_FROM_ZERO_RETRY_ONLY", c_est["warnings"])
        self.assertEqual(res_int["context"]["remaining_units"], 50000)

        # Retry -> acquire new generation 2; new samples resume from checkpoint 400 steps.
        self.mgr.retry("j-res", now=self.clock())
        self.clock.advance(5.0)
        g2 = self.acq("j-res", owner="w2", ttl_seconds=60.0, now=self.clock())
        self.assertEqual(g2.lease_generation, 2)
        self.clock.advance(10.0)
        now = self.clock()
        gen2_samples = [
            {"activity": "training", "input_length": 128, "batch_size": 2, "units": 200, "active_seconds": 2.5,
             "observed_at": now - 6 + i * 2, "completed_units": 400 + i * 25, "lease_generation": 2, "attempt": 2}
            for i in range(3)
        ]
        # Also a bogus sample claiming generation 3 (ahead of job row generation 2).
        future_sample = dict(gen2_samples[-1], lease_generation=3, completed_units=9999, sample_id="future")

        out = estimate_resource_eta({
            "now": now,
            "job": self.mgr.get_job("j-res"),
            "hardware": "Tesla V100S",
            "context": {"activity": "training", "dtype": "float16", "input_length": 128, "batch_size": 2,
                        "unit": "tokens", "total_units": 1600},
            "samples": gen1_samples + gen2_samples + [future_sample],
            "history": make_history(6),
        })
        # Progress comes from gen 2 latest (450), NOT gen 1 stale 800 nor future gen 9999.
        self.assertEqual(out["context"]["completed_units"], 450)
        self.assertEqual(out["context"]["remaining_units"], 1150)
        self.assertEqual(out["eta"]["status"], "KNOWN")
        self.assertEqual(out["eta"]["rejected_samples"]["lease_generation_ahead"], 1)
        # Live throughput uses only gen-2 windows: 3 windows of 200/2.5 = 80 units/s.
        self.assertAlmostEqual(out["observed"]["throughput"]["value"], 80.0)
        self.assertAlmostEqual(out["observed"]["throughput"]["sample_count"], 3)
        self.assertGreaterEqual(out["eta"]["sample_count_breakdown"]["prior_attempts"], 3)

        # Counter regression within same generation is flagged and forces UNKNOWN.
        bad_same_gen = list(gen2_samples)
        bad_same_gen.append(dict(gen2_samples[-1], completed_units=100, observed_at=now + 0.5))
        out_bad = estimate_resource_eta({
            "now": now, "job": self.mgr.get_job("j-res"), "hardware": "Tesla V100S",
            "context": {"activity": "training", "dtype": "float16", "input_length": 128, "batch_size": 2,
                        "unit": "tokens", "total_units": 1600},
            "samples": bad_same_gen, "history": make_history(6),
        })
        self.assertEqual(out_bad["eta"]["status"], "UNKNOWN")
        self.assertIn("PROGRESS_COUNTER_RESET", out_bad["eta"]["reason_codes"])

    def test_task_attempt_receipt_extraction_and_commit_history(self):
        # Insert a realistic 06A task_attempts row in the temp DB with native receipt fields.
        self.enqueue_gpu("j-rcpt", metadata={"activity": "training", "dtype": "float16", "micro_batch_size": 2, "max_length": 256})
        self.acq("j-rcpt", owner="w", now=self.clock())
        with self.store._tx() as db:
            db.execute("INSERT INTO plans(id,project_id,spec_json,executable) VALUES(?,?,?,0)",
                       ("plan-07c-1", self.p1, "{}"))
            db.execute("INSERT INTO runs(id,plan_id,request_key,state) VALUES(?,?,?,?)",
                       ("run-07c-1", "plan-07c-1", "rk-07c-1", "RUNNING"))
            db.execute(
                "INSERT INTO dag_runs(run_id,project_id,plan_digest,plan_id,public_request_key,request_digest,"
                "graph_digest,graph_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                ("run-07c-1", self.p1, "b" * 64, "plan-07c-1", "pk-07c-1", "c" * 64, "d" * 64, "{}", 1000.0, 1000.0))
            db.execute(
                "INSERT INTO task_attempts(attempt_id,run_id,task_id,attempt,status,worker_owner,worker_generation,"
                "lease_owner,lease_generation,job_id,resource_kind,input_digest,started_at,finished_at,receipt_json) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("att-07c-1", "run-07c-1", "train", 1, "SUCCEEDED", "owner-1", 1, "w", 1, "j-rcpt", "gpu",
                 "a" * 64, 1000.0, 1010.0, json.dumps({
                     "step": 10, "actual_tokens": 5120, "wall_seconds": 8.0, "peak_allocated_bytes": 9 * GIB,
                     "dtype": "float16", "actual_controls": {"max_length": 256, "micro_batch_size": 2},
                 })))
            # Link run_id on job_queue for receipt lookup by run_id.
            db.execute("UPDATE job_queue SET run_id='run-07c-1' WHERE job_id='j-rcpt'", ())

        # job_queue row's run_id must be consistent (job is RUNNING from before update).
        tel = collect_job_telemetry(self.store, "j-rcpt", now=1010.0)
        # Receipt gives 5120 tokens / 8s = 640 tokens/s and peak 9 GiB after normalization.
        res = estimate_resource_eta(tel, now=1010.0)
        self.assertAlmostEqual(res["accounts"]["training"]["peak_memory_bytes"], 9 * GIB)
        self.assertAlmostEqual(res["accounts"]["training"]["throughput"], 640.0)
        self.assertAlmostEqual(res["observed"]["peak_memory_bytes"], 9 * GIB)
        self.assertEqual(res["context"]["batch_size"], 2)
        self.assertEqual(res["context"]["input_length"], 256)
        canonical(tel)

    def test_pure_07b_job_receipts_peer_history_and_cross_project_isolation(self):
        # Commit real 07B job_receipts via DeviceLeaseManager.commit_stage on completed peer jobs in P1 and P2.
        for idx, (jid, proj, act_tok, wall) in enumerate((
                ("peer-p1-a", self.p1, 4000, 4.0), ("peer-p1-b", self.p1, 9000, 9.0),
                ("peer-p1-c", self.p1, 16000, 16.5), ("peer-p2-secret", self.p2, 64000, 8.0))):
            self.enqueue_gpu(jid, project=proj, metadata={"activity": "training", "dtype": "float16", "max_length": 256, "micro_batch_size": 2})
            g = self.acq(jid, owner="peer-" + str(idx), now=self.clock())
            self.mgr.commit_stage(
                jid, "peer-" + str(idx), g.lease_generation, "train",
                {"step": 10, "actual_tokens": act_tok, "wall_seconds": wall, "peak_allocated_bytes": 7 * GIB,
                 "dtype": "float16"},
                verify_artifact=lambda r: True, resume_ref={"step": 10}, now=self.clock())
            self.mgr.release(jid, "peer-" + str(idx), g.lease_generation, state="SUCCEEDED", now=self.clock())
            self.clock.advance(5.0)

        # Active P1 job on same device with no telemetry samples of its own yet.
        self.enqueue_gpu("active-p1", project=self.p1, metadata={"activity": "training", "dtype": "float16", "max_length": 256, "micro_batch_size": 2})
        g_act = self.acq("active-p1", owner="act-owner", now=self.clock())
        now = self.clock()
        # Give active job fresh progress from a live sample on gen 2? Instead pass explicit context cursor.
        res = collect_job_resource_eta(
            self.mgr, "active-p1", now=now, project_id=self.p1,
            include_history_from_same_device=True,
            context={"input_length": 256, "batch_size": 2, "unit": "tokens", "total_units": 50000,
                     "completed_units": 5000, "progress_observed_at": now})
        # Peers in P1: lengths from metadata max_length=256 (input_length from metadata; batch 2).
        self.assertEqual(res["hardware"]["hardware_key"], GPU_A)
        self.assertGreaterEqual(res["eta"]["sample_count"], 3)
        self.assertEqual(res["eta"]["status"], "KNOWN")
        # P2 secret job's rate (8000 tok/s) must NOT be present: all P1 peer rates ~1000 tok/s -> eta range modest.
        self.assertIsNotNone(res["eta"]["high_seconds"])
        self.assertLess(res["eta"]["high_seconds"], 200.0)
        # Without include_history_from_same_device, job has 0 samples -> UNKNOWN (no fabrication).
        res_cold = collect_job_resource_eta(
            self.mgr, "active-p1", now=now, project_id=self.p1, include_history_from_same_device=False,
            context={"input_length": 256, "batch_size": 2, "unit": "tokens", "total_units": 50000,
                     "completed_units": 5000, "progress_observed_at": now})
        self.assertEqual(res_cold["eta"]["status"], "UNKNOWN")
        self.assertEqual(res_cold["eta"]["sample_count"], 0)
        self.assertEqual(self.mgr.get_job("active-p1")["lease_generation"], g_act.lease_generation)


class R6ResourceEtaReviewP2Tests(unittest.TestCase):
    """07C review P2 regressions: terminal record, attempt/restart counts, frozen parity."""

    def _sum_components(self, a):
        return (a["active_seconds"] + a["wait"]["elapsed_seconds"] + a["unclassified_seconds"])

    def test_terminal_state_without_finished_at_record_not_presented_as_terminal(self):
        now = 5000.0
        missing = estimate_resource_eta({
            "now": now,
            "job": {"job_id": "tm", "project_id": "p1", "state": "SUCCEEDED",
                    "created_at": 4900.0, "started_at": 4910.0, "attempt": 1},
            "context": {"activity": "training", "dtype": "float16", "input_length": 128, "batch_size": 2},
        })
        self.assertEqual(missing["eta"]["status"], "UNKNOWN")
        self.assertEqual(missing["eta"]["basis"], "TERMINAL_RECORD_MISSING")
        self.assertIsNone(missing["eta"]["low_seconds"])
        self.assertIsNone(missing["eta"]["high_seconds"])
        self.assertIsNone(missing["eta"]["point_seconds"])
        self.assertIn("TERMINAL_RECORD_MISSING", missing["eta"]["reason_codes"])
        self.assertIsNone(missing["eta"]["expected_finish"]["low_at"])
        self.assertFalse(missing["idle"]["idle_reason_label"].startswith("任务已结束"))
        self.assertAlmostEqual(self._sum_components(missing["accounts"]), missing["accounts"]["wall_seconds"])
        # No lease_events and no finished_at -> never fabricate a SUCCEEDED span up to now.
        self.assertEqual(missing["accounts"]["wall_seconds"], 0.0)

        with_rec = estimate_resource_eta({
            "now": now,
            "job": {"job_id": "tm-ok", "project_id": "p1", "state": "SUCCEEDED",
                    "created_at": 4900.0, "started_at": 4910.0, "finished_at": 4950.0, "attempt": 1},
            "context": {"activity": "training"},
        })
        self.assertEqual(with_rec["eta"]["status"], "KNOWN")
        self.assertEqual(with_rec["eta"]["basis"], "TERMINAL")
        self.assertEqual(with_rec["eta"]["low_seconds"], 0.0)
        self.assertEqual(with_rec["eta"]["expected_finish"]["low_at"], 4950.0)
        self.assertAlmostEqual(self._sum_components(with_rec["accounts"]), with_rec["accounts"]["wall_seconds"])

    def test_terminal_interval_and_overlap_preserve_wall_conservation(self):
        out = estimate_resource_eta({
            "now": 1000.0,
            "job": {"state": "SUCCEEDED", "created_at": 0.0, "finished_at": 120.0},
            "intervals": [
                {"start": 0, "end": 100, "state": "RUNNING", "activity": "training"},
                {"start": 80, "end": 120, "state": "FAILED"},
            ],
        })
        a = out["accounts"]
        self.assertAlmostEqual(self._sum_components(a), a["wall_seconds"])
        self.assertAlmostEqual(a["wall_seconds"], 120.0)

    def test_attempt_restart_counts_not_inflated_by_segments_without_lease_gen(self):
        out = estimate_resource_eta({
            "now": 1000.0,
            "job": {"state": "RUNNING", "created_at": 900.0, "started_at": 900.0},
            "context": {"activity": "training"},
            "intervals": [
                {"start": 900.0, "end": 940.0, "state": "RUNNING", "activity": "training"},
                {"start": 940.0, "end": 960.0, "state": "PAUSED"},
                {"start": 960.0, "end": 1000.0, "state": "RUNNING", "activity": "training"},
            ],
        })
        self.assertEqual(out["accounts"]["attempt_count"], 1)
        self.assertEqual(out["accounts"]["restart_count"], 0)
        # Real multi-attempt job (attempt=3, two lease gens observed) -> 3 attempts, 2 restarts.
        out3 = estimate_resource_eta({
            "now": 1000.0,
            "job": {"state": "RUNNING", "created_at": 900.0, "attempt": 3},
            "context": {"activity": "training"},
            "intervals": [
                {"start": 900.0, "end": 940.0, "state": "RUNNING", "activity": "training", "lease_generation": 12},
                {"start": 940.0, "end": 960.0, "state": "PAUSED"},
                {"start": 960.0, "end": 1000.0, "state": "RUNNING", "activity": "training", "lease_generation": 15},
            ],
        })
        self.assertEqual(out3["accounts"]["attempt_count"], 3)
        self.assertEqual(out3["accounts"]["restart_count"], 2)

    def test_frozen_parity_fixture_regenerates_byte_identically_from_python(self):
        import importlib.util
        repo = Path(__file__).resolve().parents[2]
        script = repo / "tests" / "ui" / "integration" / "export_r6_07c_parity.py"
        spec = importlib.util.spec_from_file_location("export_r6_07c_parity", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fresh = json.dumps(mod.build_cases(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + chr(10)
        committed = (repo / "tests" / "ui" / "integration" / "fixtures" / "r6_07c_parity_cases.json").read_text(encoding="utf-8")
        self.assertEqual(committed, fresh, "frozen parity fixture stale; run export_r6_07c_parity.py")


if __name__ == "__main__":
    unittest.main()
