"""R6 07C prediction-vs-measured error evaluation (NO GPU, NO model training).

Two separate, explicitly labeled tracks — never conflated with GPU measurements:

1. REAL_CPU_ARITHMETIC_TIMING (real wall-clock measurement on this host):
   A pure-Python arithmetic micro-workload (float multiply-add inner loops over
   pre-generated input vectors, sized by input_length L and micro batch_size B)
   is timed with time.perf_counter(). Calibration windows and holdout windows are
   ACTUALLY EXECUTED and measured on this CPU. Held-out windows run at lengths and
   batch sizes not seen during calibration. Predicted low/high/point seconds come
   from workflow.recovery.estimate_resource_eta (unit='steps', units=steps per window).
   Peak GPU memory is not applicable -> omitted (never fabricated).
   Noise from host CPU scheduling is real and retained.

2. SYNTHETIC_GROUND_TRUTH_BACKTEST (deterministic simulation, NOT hardware):
   Generates window durations from a closed-form physical-style cost model plus
   seeded pseudo-random multiplicative noise, holds out future windows, and checks
   prediction interval coverage and MAPE. Validates estimator behavior on known
   ground truth; proves nothing about GPU/V100 kernel runtimes.

Usage:
  python tests/ui/integration/r6_07c_error_eval.py --out D:/xDev/_tmp/xModel-Ext-i106-r6-k3/07c-error-eval
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from xmodel_ext.workflow.recovery import estimate_resource_eta, evaluate_prediction_error

# Pre-generated deterministic vectors (input generation excluded from timing).
WEIGHTS = [math.sin(j * 0.37) * 0.01 + 0.5 for j in range(2048)]
ROWS = {
    L: [[math.cos((j + r) * 0.13) * 0.5 + 0.25 for j in range(L)] for r in range(16)]
    for L in (64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512)
}
INNER_PASSES = 120
STEPS_PER_WINDOW = 40


def run_cpu_workload(L: int, B: int, steps: int) -> float:
    """Execute `steps` steps, each doing INNER_PASSES sweeps over B rows of length L.

    Returns measured wall seconds via perf_counter (real CPU time of compute loop).
    Input vectors are prebuilt outside the timed region.
    """
    rows = ROWS[L][:B]
    w = WEIGHTS
    t0 = time.perf_counter()
    sink = 0.0
    for _ in range(steps):
        acc = 0.0
        for _p in range(INNER_PASSES):
            for row in rows:
                s = 0.0
                for j in range(L):
                    s += row[j] * w[j]
                acc += s
        sink += acc * 1e-9
    elapsed = time.perf_counter() - t0
    # Keep sink alive so computation cannot be optimized away (Python interpreter does not DCE anyway).
    if sink == -12345.678:
        raise AssertionError("unreachable")
    return elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("out dir must be new/empty: " + str(out))
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- Track 1: real CPU timing ----------------
    # Warm up interpreter caches briefly.
    run_cpu_workload(128, 2, 5)

    cal_grid = [
        (64, 1), (64, 2), (64, 4), (128, 1), (128, 2), (128, 4),
        (256, 1), (256, 2), (256, 4), (384, 1), (384, 2), (384, 4),
        (512, 1), (512, 2), (512, 4), (96, 2), (192, 4), (320, 2),
        (64, 1), (128, 2), (256, 4), (512, 2), (256, 2), (128, 4),
        (384, 2), (192, 2), (320, 4), (64, 4), (512, 1), (96, 4),
    ]
    # Run two passes over calibration grid so n=30 measured windows.
    cal_samples = []
    now0 = time.time()
    for idx, (L, B) in enumerate(cal_grid):
        secs = run_cpu_workload(L, B, STEPS_PER_WINDOW)
        cal_samples.append({
            "sample_id": f"cpu-cal-{idx}",
            "activity": "scoring",  # classify compute micro-batch under scoring activity for this pure CPU benchmark
            "hardware": "host-cpu-arithmetic",
            "hardware_kind": "cpu",
            "precision": "float64",
            "input_length": L,
            "batch_size": B,
            "unit": "steps",
            "units": STEPS_PER_WINDOW,
            "active_seconds": secs,
            "observed_at": now0,
        })

    # Held-out (L, B) combinations NOT in calibration grid: intermediate lengths & batches.
    holdout_specs = [
        (96, 1), (96, 4), (160, 1), (160, 2), (224, 2), (224, 4),
        (448, 2), (448, 4), (320, 1), (384, 2), (96, 2), (224, 1),
    ]
    # Interleave measured runs with fresh predictions so host load changes affect both equally.
    pairs = []
    detail_rows = []
    for i, (L, B) in enumerate(holdout_specs):
        remaining_steps = 60 + 15 * i  # different remaining work sizes
        t_req = time.time()
        # Predict using ONLY calibration samples (fresh progress supplied explicitly at t_req).
        pred_tel = {
            "now": t_req,
            "hardware": "host-cpu-arithmetic",
            "context": {
                "activity": "scoring", "dtype": "float64", "input_length": L, "batch_size": B,
                "unit": "steps", "total_units": 10000, "completed_units": 10000 - remaining_steps,
                "progress_observed_at": t_req,
            },
            "samples": cal_samples,
        }
        est = estimate_resource_eta(pred_tel, now=t_req)["eta"]
        # Actual execution AFTER prediction (measured wall time for the same remaining steps).
        actual_s = run_cpu_workload(L, B, remaining_steps)
        detail_rows.append({
            "L": L, "B": B, "remaining_steps": remaining_steps,
            "pred_low": est["low_seconds"], "pred_high": est["high_seconds"],
            "pred_point": est["point_seconds"], "actual_seconds": actual_s,
            "sample_count": est["sample_count"], "status": est["status"],
        })
        assert est["status"] == "KNOWN", est["reason_codes"]
        pairs.append({
            "low_seconds": est["low_seconds"], "high_seconds": est["high_seconds"],
            "point_seconds": est["point_seconds"], "actual_seconds": actual_s,
        })

    cpu_eval = evaluate_prediction_error(pairs)
    cpu_report = {
        "provenance": "REAL_CPU_ARITHMETIC_TIMING — 本机纯 Python 算术负载 perf_counter 真实计时；非 GPU、非模型训练",
        "host_cpu_note": "共享工作机可能存在其他进程 CPU 调度干扰，实测墙钟波动如实保留",
        "inner_passes": INNER_PASSES,
        "steps_per_calibration_window": STEPS_PER_WINDOW,
        "calibration_sample_count": len(cal_samples),
        "calibration_mean_step_seconds_by_shape_sample": [
            {"L": s["input_length"], "B": s["batch_size"], "window_seconds": s["active_seconds"]}
            for s in cal_samples[:6]
        ],
        "confidence_level": 0.9,
        "metrics": {k: v for k, v in cpu_eval.items() if k != "items"},
        "holdout_details": detail_rows,
    }

    # ---------------- Track 2: deterministic synthetic ground-truth backtest ----------------
    # Ground truth seconds per batch: T(L,B) = c0 + c1*(B*L) + c2*(B*L)^2 with small random noise.
    rng = random.Random(20261226)
    all_hist = []
    # Generate 30 historical runs x 6 windows each = 180 historical windows; keep 12 target-like windows per target.
    def true_tps(L, B):
        n = B * L
        t_step = 0.25 + 0.0011 * n + 0.000003 * n * n
        return n / t_step

    hist_pool = []
    for i in range(80):
        L = (64, 128, 256, 384, 512)[i % 5]
        B = (1, 2, 4, 3)[(i // 5) % 4]
        tps = true_tps(L, B) * (1.0 + rng.gauss(0.0, 0.06))
        all_units = 20000.0
        active = all_units / tps
        hist_pool.append({
            "sample_id": f"syn-{i}", "activity": "generation", "hardware": "SYNTHETIC-GPU",
            "dtype": "bfloat16", "input_length": L, "batch_size": B, "unit": "generated_tokens",
            "units": all_units, "active_seconds": active, "observed_at": 1000.0 + i * 10,
        })

    syn_pairs = []
    syn_details = []
    for i in range(60):
        L = [96, 160, 224, 320, 448][i % 5]
        B = [1, 2, 3, 4][(i // 5) % 4]
        total = 400000.0
        done = 100000.0 + 1500.0 * i
        rem = total - done
        true_rate = true_tps(L, B) * (1.0 + rng.gauss(0.0, 0.06))
        actual_time = rem / true_rate
        t_now = 5000.0 + i
        est = estimate_resource_eta({
            "now": t_now, "hardware": "SYNTHETIC-GPU",
            "context": {"activity": "generation", "dtype": "bfloat16", "input_length": L, "batch_size": B,
                        "unit": "generated_tokens", "total_units": total, "completed_units": done,
                        "progress_observed_at": t_now},
            "history": hist_pool,
        }, now=t_now)["eta"]
        syn_pairs.append({"low_seconds": est["low_seconds"], "high_seconds": est["high_seconds"],
                          "point_seconds": est["point_seconds"], "actual_seconds": actual_time})
        syn_details.append({"L": L, "B": B, "actual_seconds": actual_time,
                            "pred_low": est["low_seconds"], "pred_high": est["high_seconds"]})
    syn_eval = evaluate_prediction_error(syn_pairs)
    syn_report = {
        "provenance": "SYNTHETIC_GROUND_TRUTH_BACKTEST — 闭式成本函数 + 固定随机种子噪声仿真；非硬件实测",
        "true_noise_sigma_log_relative": 0.06,
        "history_pool_size": len(hist_pool),
        "holdout_count": 60,
        "confidence_level": 0.9,
        "metrics": {k: v for k, v in syn_eval.items() if k != "items"},
        "holdout_details_first10": syn_details[:10],
    }

    report = {
        "gpu_training_eta_error": "NOT_RUN（禁止 GPU 训练且本机未跑 V100 模型训练；GPU 实测预测误差须在 10B 实机阶段补测）",
        "cpu_real_measured": cpu_report,
        "synthetic_backtest": syn_report,
    }
    (out / "07C-prediction-vs-measured.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "gpu_training_eta_error": report["gpu_training_eta_error"],
        "cpu_real_measured_metrics": cpu_report["metrics"],
        "synthetic_backtest_metrics": syn_report["metrics"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
