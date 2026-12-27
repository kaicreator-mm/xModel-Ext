"""Real Chromium 1280/390 verification for R6 07C official standalone components.

Mounts the official exported components from apps/web/src/environments
(ResourceEtaPanel / ResourceMonitorPanel / ResourceEtaView) built by Vite
production build, served same-origin by a REAL FastAPI app + uvicorn server backed
by a REAL SQLite StateStore and real 07B DeviceLeaseManager (lease_events,
device_status, job_queue, job_receipts persisted via real 07B enqueue / acquire /
commit_stage / pause / release APIs).

Safety boundaries:
- Device inspector is an in-memory FakeInspector (no nvidia-smi, no systemctl, no
  SSH, no CUDA, no real GPU process, no external/research queue is touched).
- No GPU training runs. Telemetry window values and receipt numbers seeded here
  are deterministic FIXTURE inputs (labeled SYNTHETIC_TELEMETRY_FIXTURE), never
  claimed as hardware measurements; lease intervals, idle reasons, generations
  and queue states in SQLite are produced by the real 07B manager code.

Usage (pass Windows-style D:/ paths when invoking Windows Python from Git Bash):
  python tests/ui/integration/r6_07c_browser.py \
      --evidence D:/xDev/_tmp/xModel-Ext-i106-r6-k3/07c-browser-report
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import uvicorn
from fastapi import Body
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from playwright.sync_api import sync_playwright

from xmodel_ext.api import create_app
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.workflow.leases import DeviceLeaseManager, LeaseUnavailable
from xmodel_ext.workflow.recovery import (
    collect_device_resource_monitor, collect_job_resource_eta,
    collect_job_telemetry, estimate_resource_eta,
)

GIB = 1024 ** 3

MAIN_TSX_TEMPLATE = r'''
import {useEffect, useState} from "react";
import {createRoot} from "react-dom/client";
import {
  ResourceEtaPanel, ResourceMonitorPanel, createResourceEtaClient, estimateResourceEta,
} from "__TS_ENTRY__";
import type {ResourceEtaResult} from "__ETA_TS__";

const client = createResourceEtaClient();

type Meta = {
  project_id: string;
  other_project_id: string;
  now: number;
  job_run: string;
  job_paused: string;
  job_cold: string;
  job_stale: string;
  job_contention: string;
  gpu_main: string;
  gpu_stale: string;
  gpu_idle: string;
};

function LocalParityBox({telemetry, server, nowSeconds}: {
  telemetry: Record<string, unknown>; server: ResourceEtaResult; nowSeconds: number;
}) {
  const tsRes = estimateResourceEta(telemetry, nowSeconds);
  return (
    <div data-testid="r07c-local-wrap"
         data-ts-low={tsRes.eta.low_seconds ?? ""}
         data-ts-high={tsRes.eta.high_seconds ?? ""}
         data-server-low={server.eta.low_seconds ?? ""}
         data-server-high={server.eta.high_seconds ?? ""}>
      <ResourceEtaPanel telemetry={telemetry} nowSeconds={nowSeconds} testId="r07c-local-telemetry"
        title="纯 telemetry prop → 浏览器本地 TS estimateResourceEta"/>
    </div>
  );
}

export function MountApp() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [view, setView] = useState<"all" | "local">("all");
  const [rawTel, setRawTel] = useState<Record<string, unknown> | null>(null);
  const [serverRes, setServerRes] = useState<ResourceEtaResult | null>(null);
  const [taskDetailLike, setTaskDetailLike] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    let cancelled = false;
    const ctl = new AbortController();
    fetch("/__07c/meta", {signal: ctl.signal}).then(r => r.json()).then((m: Meta) => {
      if (!cancelled) setMeta(m);
    });
    return () => { cancelled = true; ctl.abort(); };
  }, []);

  useEffect(() => {
    if (!meta || view !== "local") return;
    let cancelled = false;
    const ctl = new AbortController();
    Promise.all([
      fetch(`/__07c/telemetry/${encodeURIComponent(meta.job_run)}`, {signal: ctl.signal}).then(r => r.json()),
      fetch(`/api/v1/projects/${encodeURIComponent(meta.project_id)}/jobs/${encodeURIComponent(meta.job_run)}/resource-eta`, {signal: ctl.signal}).then(r => r.json()),
      fetch(`/__07c/task-detail-like/${encodeURIComponent(meta.job_run)}`, {signal: ctl.signal}).then(r => r.json()),
    ]).then(([tel, srv, td]) => {
      if (!cancelled) { setRawTel(tel); setServerRes(srv); setTaskDetailLike(td); }
    }).catch(() => {});
    return () => { cancelled = true; ctl.abort(); };
  }, [meta, view]);

  if (!meta) return <div style={{padding: 16}}>loading meta...</div>;
  const pid = meta.project_id;

  return (
    <div style={{padding: "12px", maxWidth: 1200, margin: "0 auto", boxSizing: "border-box"}} data-testid="r07c-harness-root">
      <header style={{marginBottom: 12}}>
        <h1 style={{fontSize: 20, margin: "0 0 8px", wordBreak: "break-word"}}>R6 07C 正式组件挂载验证（真实 07B SQLite + FastAPI，无 GPU）</h1>
        <div style={{display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", marginBottom: 6}}>
          <button data-testid="nav-all" onClick={() => setView("all")} disabled={view === "all"}>全部资源监控场景</button>
          <button data-testid="nav-local" onClick={() => setView("local")} disabled={view === "local"}>纯 telemetry / taskDetail 挂载模式</button>
          <span data-testid="meta-now">server clock={meta.now.toFixed(2)}</span>
        </div>
      </header>

      {view === "all" ? (
        <div style={{display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: 16}}>
          <section data-testid="section-monitor-gpu1">
            <ResourceMonitorPanel
              projectId={pid} deviceUuid={meta.gpu_main} client={client}
              pollIntervalMs={120000} testId="r07c-monitor-gpu1"
              title="GPU 主卡：队列、空闲原因与逐任务 ETA（HTTP → 07B device_status）"
            />
          </section>

          <section data-testid="section-run-known">
            <ResourceEtaPanel
              projectId={pid} jobId={meta.job_run} client={client} pollIntervalMs={120000}
              testId="r07c-card-run" title="运行中校准任务（07B 活跃租约 + 实时窗口样本 + 同卡历史回执）"
            />
          </section>

          <section data-testid="section-paused">
            <ResourceEtaPanel
              projectId={pid} jobId={meta.job_paused} client={client} pollIntervalMs={120000}
              testId="r07c-card-paused" title="暂停任务（封存游标已释放租约：完成 ETA 未知 + 恢复后条件区间）"
            />
          </section>

          <section data-testid="section-cold">
            <ResourceEtaPanel
              projectId={pid} jobId={meta.job_cold} client={client} pollIntervalMs={120000}
              testId="r07c-card-cold" title="冷启动排队任务（未批准、0 遥测样本：样本不足 UNKNOWN）"
            />
          </section>

          <section data-testid="section-stale">
            <ResourceEtaPanel
              projectId={pid} jobId={meta.job_stale} client={client} pollIntervalMs={120000}
              testId="r07c-card-stale" title="旧遥测任务（租约未过期但进度遥测超 TTL：STALE UNKNOWN）"
            />
          </section>

          <section data-testid="section-idle-device">
            <ResourceMonitorPanel
              projectId={pid} deviceUuid={meta.gpu_idle} client={client}
              pollIntervalMs={120000} testId="r07c-monitor-idle-gpu"
              title="无任务空闲设备（07B NO_QUEUED_JOBS）"
            />
          </section>
        </div>
      ) : (
        <div style={{display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: 16}}>
          <section data-testid="section-local-telemetry">
            {rawTel && serverRes ? (
              <LocalParityBox telemetry={rawTel} server={serverRes} nowSeconds={Number(rawTel.now)}/>
            ) : <div>loading local telemetry...</div>}
          </section>
          <section data-testid="section-taskdetail-mode">
            {taskDetailLike ? (
              <ResourceEtaPanel
                projectId={pid} taskDetail={taskDetailLike} nowSeconds={meta.now}
                environmentDetail={{latest_snapshot: {gpu: {state: "OBSERVED", devices: [{name: "Tesla V100S (FIXTURE 非实测卡)", uuid: meta.gpu_main, total_memory_bytes: 17179869184, free_memory_bytes: 14000000000}]}}}}
                testId="r07c-taskdetail-mode" title="taskDetail 适配挂载模式（06B 只读任务详情直挂，无需新路由）"
              />
            ) : <div>loading task detail...</div>}
          </section>
        </div>
      )}
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<MountApp />);
'''


def _load_unit_helpers():
    spec = importlib.util.spec_from_file_location(
        "r6_07c_unit_helpers", str(REPO_ROOT / "tests" / "workflow" / "test_r6_resource_eta.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _find_chromium(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("CHROME_PATH"):
        candidates.append(Path(os.environ["CHROME_PATH"]))
    base = Path.home() / "AppData" / "Local" / "ms-playwright"
    if base.is_dir():
        for folder in sorted(base.glob("chromium-*"), reverse=True):
            candidates.append(folder / "chrome-win64" / "chrome.exe")
            candidates.append(folder / "chrome-win" / "chrome.exe")
    candidates.append(Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"))
    candidates.append(Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"))
    for c in candidates:
        if c and c.is_file():
            return str(c)
    return None


def _default_tmp_root() -> Path:
    preferred = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        if preferred.is_dir():
            return preferred
    except Exception:
        pass
    return Path(tempfile.gettempdir())


def _build_mount_page(mount_src: Path, mount_dist: Path, app_css_rel: str):
    env_dir = (REPO_ROOT / "apps/web/src/environments").as_posix()
    main_tsx = (MAIN_TSX_TEMPLATE
                .replace("__TS_ENTRY__", env_dir + "/index.ts")
                .replace("__ETA_TS__", env_dir + "/resourceEta.ts"))
    mount_src.mkdir(parents=True, exist_ok=True)
    (mount_src / "main.tsx").write_text(main_tsx, encoding="utf-8")
    (mount_src / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>R6 07C Resource Monitor &amp; ETA</title>'
        '</head><body><div id="root"></div><script type="module" src="/main.tsx"></script></body></html>',
        encoding="utf-8")

    nm = (REPO_ROOT / "apps/web/node_modules").as_posix()
    vite_cfg = f'''
export default {{
  root: {json.dumps(mount_src.as_posix())},
  base: "/",
  esbuild: {{jsx: "automatic"}},
  resolve: {{
    alias: [
      {{find: "react-dom", replacement: {json.dumps(nm + "/react-dom")}}},
      {{find: "react", replacement: {json.dumps(nm + "/react")}}},
      {{find: "antd", replacement: {json.dumps(nm + "/antd")}}},
    ],
    modules: [{json.dumps(nm)}, "node_modules"],
    dedupe: ["react", "react-dom"],
  }},
  build: {{
    outDir: {json.dumps(mount_dist.as_posix())},
    emptyOutDir: true,
    rollupOptions: {{input: {json.dumps((mount_src / "index.html").as_posix())}}},
  }},
  logLevel: "warn",
}};
'''
    (mount_src / "vite.config.mjs").write_text(vite_cfg, encoding="utf-8")

    vite_js = REPO_ROOT / "apps/web/node_modules/vite/bin/vite.js"
    if not vite_js.is_file():
        raise SystemExit("vite not installed in apps/web/node_modules: " + str(vite_js))
    node_exe = shutil.which("node.exe") or shutil.which("node") or "node"
    proc = subprocess.run(
        [node_exe, str(vite_js), "build", "--config", str(mount_src / "vite.config.mjs")],
        cwd=str(mount_src), capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        raise SystemExit(f"Vite mount build failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    built_index = mount_dist / "index.html"
    html = built_index.read_text(encoding="utf-8")
    link_tag = f'<link rel="stylesheet" href="/app-assets/{app_css_rel}">'
    html = html.replace("</head>", link_tag + "</head>")
    built_index.write_text(html, encoding="utf-8")


def meta_summary(jid_run, jid_paused, jid_cold, jid_stale, jid_contention, GPU_MAIN, GPU_STALE, GPU_IDLE, p1, p2):
    return {
        "job_run": jid_run, "job_paused": jid_paused, "job_cold": jid_cold,
        "job_stale": jid_stale, "job_contention": jid_contention,
        "gpu_main": GPU_MAIN, "gpu_stale": GPU_STALE, "gpu_idle": GPU_IDLE,
        "project_main": p1, "project_other": p2,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--widths", default="1280,390")
    args = parser.parse_args()

    out = args.evidence.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("evidence dir must be new/empty: " + str(out))
    out.mkdir(parents=True, exist_ok=True)

    tmp_parent = _default_tmp_root()
    work_root = Path(tempfile.mkdtemp(prefix="07c-browser-state-", dir=str(tmp_parent)))
    mount_src = work_root / "mount-src"
    mount_dist = work_root / "mount-dist"

    app_dist = REPO_ROOT / "apps/web/dist"
    css_files = sorted((app_dist / "assets").glob("*.css")) if (app_dist / "assets").is_dir() else []
    if not css_files:
        raise SystemExit("apps/web/dist/assets/*.css missing; run npm --prefix apps/web build first")
    app_css_rel = css_files[0].name

    print("Building official component mount bundle with Vite...", flush=True)
    _build_mount_page(mount_src, mount_dist, app_css_rel)

    svc = ApplicationService(str(work_root / "app"), approved_roots=[str(work_root)])

    def forbidden_probe(*a, **kw):
        raise AssertionError("07C browser journey must never call environment/GPU probe")
    svc.environment_probe = forbidden_probe
    svc.environments.probe = forbidden_probe

    store = svc.store
    u = _load_unit_helpers()
    fake_inspector = u.FakeInspector()
    fake_inspector.default_alive = False
    clock = u.MutableClock(time.time() - 1500.0)
    mgr = DeviceLeaseManager(store, inspector=fake_inspector, clock=clock, server_timezone="Asia/Shanghai")

    p1 = store.create_project("07C 主项目", "translation")["id"]
    p2 = store.create_project("07C 相邻项目（队列物理争用）", "translation")["id"]

    GPU_MAIN = "GPU-07C-MAIN-0001"
    GPU_STALE = "GPU-07C-STALE-0003"
    GPU_IDLE = "GPU-07C-IDLE-0004"
    GPU_NAME_FIXTURE = "Tesla V100S (FIXTURE 非实测卡)"

    def gpu_snap(uuid):
        return {"name": GPU_NAME_FIXTURE, "uuid": uuid, "total_memory_bytes": 16 * GIB,
                "free_memory_bytes": 14 * GIB, "utilization_percent": None, "fixture": True}

    pairs = [(L, B) for L in (128, 256, 384, 512) for B in (1, 2, 4)]
    for i, (L, B) in enumerate(pairs):
        jid = f"hist-peer-{i:02d}"
        mgr.enqueue(jid, p1, kind="gpu", device_uuid=GPU_MAIN, confirmed=True,
                    metadata={"activity": "training", "dtype": "float16", "max_length": L, "micro_batch_size": B},
                    now=clock.t)
        clock.advance(5.0)
        g = mgr.acquire(jid, owner=f"hist-owner-{i}", approve_gpu=True, ttl_seconds=120.0, now=clock.t)
        n_tok = L * B
        t_batch = 0.35 + 0.0012 * n_tok + 0.000004 * n_tok * n_tok
        units = int(8 * n_tok)
        wall = round(8 * t_batch, 4)
        clock.advance(20.0)
        mgr.commit_stage(
            jid, f"hist-owner-{i}", g.lease_generation, "train",
            {"step": 8, "actual_tokens": units, "wall_seconds": wall,
             "peak_allocated_bytes": int(4 * GIB + n_tok * 6_000_000), "dtype": "float16"},
            verify_artifact=lambda r: True, resume_ref={"step": 8}, now=clock.t)
        clock.advance(1.0)
        mgr.release(jid, f"hist-owner-{i}", g.lease_generation, state="SUCCEEDED", now=clock.t)
        clock.advance(2.0)

    base = time.time() + 20.0

    jid_paused = "job-paused-01"
    clock.t = base - 480.0
    mgr.enqueue(jid_paused, p1, kind="gpu", device_uuid=GPU_MAIN, confirmed=True,
                metadata={"activity": "training", "dtype": "float16", "max_length": 256, "micro_batch_size": 2},
                now=clock.t)
    g_p = mgr.acquire(jid_paused, owner="owner-paused", approve_gpu=True, ttl_seconds=120.0, now=clock.t)
    clock.advance(60.0)
    mgr.commit_stage(jid_paused, "owner-paused", g_p.lease_generation, "train",
                     {"step": 60, "actual_tokens": 30720, "wall_seconds": 118.0, "peak_allocated_bytes": int(8.4 * GIB), "dtype": "float16"},
                     verify_artifact=lambda r: True, resume_ref={"step": 60}, now=clock.t)
    mgr.pause(jid_paused, "owner-paused", g_p.lease_generation, resume_ref={"step": 60}, now=clock.t)

    jid_run = "job-run-cal-01"
    clock.t = base - 188.0
    mgr.enqueue(jid_run, p1, kind="gpu", device_uuid=GPU_MAIN, confirmed=True,
                metadata={"activity": "training", "dtype": "float16", "max_length": 256, "micro_batch_size": 2,
                          "total_units": 200000},
                now=clock.t)
    clock.advance(12.0)
    g_run = mgr.acquire(jid_run, owner="owner-run", approve_gpu=True, ttl_seconds=3600.0, now=clock.t)

    jid_contention = "job-contention-p2"
    clock.t = base - 40.0
    mgr.enqueue(jid_contention, p2, kind="gpu", device_uuid=GPU_MAIN, confirmed=True,
                metadata={"activity": "generation", "dtype": "bfloat16", "max_length": 512, "micro_batch_size": 1, "total_units": 50000},
                now=clock.t)
    try:
        mgr.acquire(jid_contention, owner="owner-other-project", approve_gpu=True, ttl_seconds=60.0, now=clock.t)
        raise AssertionError("contention acquire should have been blocked")
    except LeaseUnavailable as exc:
        assert exc.code == "GPU_LEASE_ACTIVE", exc.code

    jid_cold = "job-cold-queued"
    clock.t = base - 45.0
    mgr.enqueue(jid_cold, p1, kind="gpu", device_uuid=GPU_MAIN, confirmed=False,
                metadata={"activity": "training", "dtype": "float16", "max_length": 128, "micro_batch_size": 2, "total_units": 80000},
                now=clock.t)
    try:
        mgr.acquire(jid_cold, owner="owner-cold", approve_gpu=False, ttl_seconds=60.0, now=clock.t)
        raise AssertionError("unapproved job should raise APPROVAL_REQUIRED")
    except LeaseUnavailable as exc:
        assert exc.code == "APPROVAL_REQUIRED", exc.code

    jid_stale = "job-stale-telemetry"
    clock.t = base - 400.0
    mgr.enqueue(jid_stale, p1, kind="gpu", device_uuid=GPU_STALE, confirmed=True,
                metadata={"activity": "training", "dtype": "float16", "max_length": 256, "micro_batch_size": 2, "total_units": 100000},
                now=clock.t)
    clock.advance(10.0)
    g_stale = mgr.acquire(jid_stale, owner="owner-stale", approve_gpu=True, ttl_seconds=3600.0, now=clock.t)

    now_fixed = base
    clock.t = now_fixed

    run_extra_samples = [
        {"sample_id": f"live-run-{i}", "activity": "training", "dtype": "float16", "input_length": 256,
         "micro_batch_size": 2, "unit": "tokens", "units": 755 + i * 3, "active_seconds": 3.0,
         "observed_at": now_fixed - 12 + i * 3, "completed_units": 44200 + i * 26,
         "peak_allocated_bytes": int(7.2 * GIB) + i * 50_000_000,
         "lease_generation": g_run.lease_generation, "attempt": g_run.attempt,
         "fixture": "SYNTHETIC_TELEMETRY_FIXTURE"}
        for i in range(4)
    ]
    stale_extra_samples = [
        {"sample_id": f"stale-win-{i}", "activity": "training", "dtype": "float16",
         "input_length": (128, 256, 384, 512)[i], "micro_batch_size": (1, 2, 2, 4)[i],
         "unit": "tokens", "units": 400 + i * 100, "active_seconds": 2.5 + i * 0.4,
         "observed_at": now_fixed - 300 + i, "completed_units": 1000 + i * 120,
         "peak_allocated_bytes": int(6 * GIB),
         "lease_generation": g_stale.lease_generation, "attempt": g_stale.attempt,
         "fixture": "SYNTHETIC_TELEMETRY_FIXTURE"}
        for i in range(4)
    ]

    job_extras = {
        jid_run: {
            "extra_samples": run_extra_samples,
            "context": {"input_length": 256, "batch_size": 2, "total_units": 200000, "unit": "tokens", "dtype": "float16"},
        },
        jid_stale: {
            "extra_samples": stale_extra_samples,
            "context": {"input_length": 256, "batch_size": 2, "total_units": 100000, "unit": "tokens", "dtype": "float16"},
        },
        jid_paused: {
            "context": {"input_length": 256, "batch_size": 2, "total_units": 100000, "completed_units": 30000,
                        "unit": "tokens", "dtype": "float16"},
        },
        jid_cold: {
            "context": {"input_length": 128, "batch_size": 2, "total_units": 80000, "unit": "tokens", "dtype": "float16"},
        },
        jid_contention: {
            "context": {"activity": "generation", "input_length": 512, "batch_size": 1, "total_units": 50000,
                        "unit": "generated_tokens", "dtype": "bfloat16"},
        },
    }

    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))

    def job_gpu_uuid(job_id: str):
        return mgr.get_job(job_id).get("device_uuid")

    @app.get("/api/v1/projects/{pid}/jobs/{job_id}/resource-eta")
    def job_resource_eta(pid: str, job_id: str):
        ex = job_extras.get(job_id, {})
        return collect_job_resource_eta(
            mgr, job_id, project_id=pid, now=clock(),
            extra_samples=ex.get("extra_samples", ()), context=ex.get("context"),
            gpu_snapshot=gpu_snap(job_gpu_uuid(job_id)), include_history_from_same_device=True)

    @app.get("/api/v1/projects/{pid}/resource-devices/{device_uuid}/monitor")
    def device_monitor(pid: str, device_uuid: str):
        ctx_by_job = {}
        xs_by_job = {}
        for q in mgr.queue_snapshot(device_uuid=device_uuid, now=clock()):
            jid = q["job_id"]
            ex = job_extras.get(jid, {})
            if ex.get("context"):
                ctx_by_job[jid] = ex["context"]
            if ex.get("extra_samples"):
                xs_by_job[jid] = ex["extra_samples"]
        return collect_device_resource_monitor(
            mgr, device_uuid, project_id=pid, now=clock(), gpu_snapshot=gpu_snap(device_uuid),
            context_by_job=ctx_by_job, extra_samples_by_job=xs_by_job,
            include_history_from_same_device=True)

    @app.post("/api/v1/projects/{pid}/resource-eta/estimate")
    def post_estimate(pid: str, telemetry: dict = Body(...)):
        if isinstance(telemetry, dict) and isinstance(telemetry.get("project_id"), str):
            from xmodel_ext.contracts import require
            require(telemetry["project_id"] == pid, "cross-project telemetry rejected")
        return estimate_resource_eta(telemetry, now=clock())

    @app.get("/__07c/meta")
    def meta_ep():
        return {
            "project_id": p1, "other_project_id": p2, "now": clock(),
            "job_run": jid_run, "job_paused": jid_paused, "job_cold": jid_cold,
            "job_stale": jid_stale, "job_contention": jid_contention,
            "gpu_main": GPU_MAIN, "gpu_stale": GPU_STALE, "gpu_idle": GPU_IDLE,
        }

    @app.get("/__07c/telemetry/{job_id}")
    def raw_telemetry_ep(job_id: str):
        ex = job_extras.get(job_id, {})
        return collect_job_telemetry(
            mgr, job_id, project_id=p1, now=clock(),
            extra_samples=ex.get("extra_samples", ()), context=ex.get("context"),
            gpu_snapshot=gpu_snap(job_gpu_uuid(job_id)), include_history_from_same_device=True)

    @app.get("/__07c/task-detail-like/{job_id}")
    def task_detail_like_ep(job_id: str):
        job = mgr.get_job(job_id)
        evs = mgr.events(job_id=job_id, limit=5000)
        intervals_attempts = []
        open_g = None
        for e in evs:
            if e["kind"] == "LEASE_GRANTED":
                open_g = (e["server_time"], e["generation"])
            elif e["kind"] in ("LEASE_RELEASED", "JOB_INTERRUPTED") and open_g is not None:
                intervals_attempts.append({
                    "attempt": len(intervals_attempts) + 1, "status": "SUCCEEDED",
                    "started_at": open_g[0], "finished_at": e["server_time"],
                    "lease_generation": open_g[1],
                })
                open_g = None
        if open_g is not None:
            intervals_attempts.append({
                "attempt": len(intervals_attempts) + 1, "status": "RUNNING",
                "started_at": open_g[0], "finished_at": None, "lease_generation": open_g[1],
            })
        meta = job.get("metadata") or {}
        return {
            "run_id": job_id, "project_id": job["project_id"], "task_id": job_id,
            "status": job["state"], "attempt": job["attempt"],
            "task": {"task_id": job_id, "status": job["state"], "attempt": job["attempt"],
                     "lease_generation": job["lease_generation"], "wait_reason": job.get("wait_reason"),
                     "updated_at": job.get("updated_at")},
            "parameters": {**meta, "max_steps": 1000},
            "node": {"id": job_id, "capability": "training.sft", "parameters": meta},
            "attempts": intervals_attempts,
        }

    if (mount_dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(mount_dist / "assets")), name="07c-mount-assets")
    app.mount("/app-assets", StaticFiles(directory=str(app_dist / "assets")), name="07c-app-assets")

    @app.get("/", include_in_schema=False)
    def root_page():
        return FileResponse(str(mount_dist / "index.html"))

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_page(full_path: str):
        if full_path.startswith("api/") or full_path.startswith("__07c/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        return FileResponse(str(mount_dist / "index.html"))

    # The unified integration (6bfd3f1) registers the production 07C routes inside
    # create_app and FastAPI matches the first registered route, which silently shadowed
    # this component journey's fixture-fed routes (synthetic telemetry for the seeded
    # store). Move them to the front; the production routes stay covered by
    # tests/workflow/test_r6_resource_eta.py, r6-resource-eta.test.tsx and
    # r6_unified_web_browser.py (cold/UNKNOWN, cross-project, estimate negatives).
    fixture_first = (
        "/api/v1/projects/{pid}/jobs/{job_id}/resource-eta",
        "/api/v1/projects/{pid}/resource-eta/estimate",
        "/api/v1/projects/{pid}/resource-devices/{device_uuid}/monitor",
    )
    app.router.routes.sort(key=lambda r: 0 if getattr(r, "path", None) in fixture_first else 1)

    port_box = []

    async def serve_runner():
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", access_log=False, loop="asyncio"))
        task = asyncio.create_task(server.serve())
        for _ in range(600):
            if server.started and getattr(server, "servers", None):
                sockets = server.servers[0].sockets
                if sockets:
                    port_box.append(sockets[0].getsockname()[1])
                    break
            await asyncio.sleep(0.05)
        await task

    def thread_main():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(serve_runner())

    th = threading.Thread(target=thread_main, daemon=True)
    th.start()
    deadline = time.monotonic() + 30.0
    while not port_box and time.monotonic() < deadline:
        time.sleep(0.05)
    if not port_box:
        raise RuntimeError("uvicorn did not bind port")
    base_url = f"http://127.0.0.1:{port_box[0]}"

    def get_json(path):
        with urllib.request.urlopen(base_url + path, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    server_eta = get_json(f"/api/v1/projects/{p1}/jobs/{jid_run}/resource-eta")
    assert server_eta["eta"]["status"] == "KNOWN", f"seeded active job must have KNOWN ETA: {server_eta['eta']['reason_codes']}"

    report = {
        "schema": "xmodel.r6.07c-browser.v1",
        "state": "FAIL",
        "base_url": base_url,
        "chromium_executable": _find_chromium(args.chromium),
        "chromium_version": None,
        "project_id": p1,
        "jobs": meta_summary(jid_run, jid_paused, jid_cold, jid_stale, jid_contention, GPU_MAIN, GPU_STALE, GPU_IDLE, p1, p2),
        "backend_verification": {},
        "widths": {},
        "gpu": "NOT_RUN (no CUDA, no nvidia-smi, no real GPU process; FakeInspector + real 07B SQLite lease/receipt logic)",
        "training": "NOT_RUN",
        "telemetry_provenance": "lease_events / job_queue / device_status / job_receipts are real 07B manager outputs in isolated temp SQLite; live worker window samples and historical receipt values are explicitly labeled SYNTHETIC_TELEMETRY_FIXTURE inputs, not hardware measurements.",
    }

    try:
        xproj_status = None
        try:
            urllib.request.urlopen(base_url + f"/api/v1/projects/{p2}/jobs/{jid_run}/resource-eta", timeout=10)
        except urllib.error.HTTPError as e:
            xproj_status = e.code
        assert xproj_status == 400, f"cross-project job ETA must return 400, got {xproj_status}"
        report["backend_verification"]["cross_project_http_status"] = xproj_status

        raw_tel = get_json(f"/__07c/telemetry/{jid_run}")
        req = urllib.request.Request(
            base_url + f"/api/v1/projects/{p1}/resource-eta/estimate",
            data=json.dumps(raw_tel).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": base_url}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            post_res = json.loads(resp.read().decode("utf-8"))
        assert post_res["eta"]["status"] == server_eta["eta"]["status"] == "KNOWN"
        assert abs(post_res["eta"]["low_seconds"] - server_eta["eta"]["low_seconds"]) < 1e-6
        report["backend_verification"]["post_estimate_matches_job_collect"] = True

        stale_srv = get_json(f"/api/v1/projects/{p1}/jobs/{jid_stale}/resource-eta")
        assert stale_srv["eta"]["status"] == "UNKNOWN" and "STALE_TELEMETRY" in stale_srv["eta"]["reason_codes"], stale_srv["eta"]
        report["backend_verification"]["stale_job_server_status"] = stale_srv["eta"]["status"]
        report["backend_verification"]["stale_job_reasons"] = stale_srv["eta"]["reason_codes"]

        paused_srv = get_json(f"/api/v1/projects/{p1}/jobs/{jid_paused}/resource-eta")
        assert paused_srv["eta"]["status"] == "UNKNOWN"
        assert paused_srv["eta"]["conditional_compute_eta"]["status"] == "KNOWN", paused_srv["eta"]
        report["backend_verification"]["paused_conditional_compute_status"] = paused_srv["eta"]["conditional_compute_eta"]["status"]

        cold_srv = get_json(f"/api/v1/projects/{p1}/jobs/{jid_cold}/resource-eta")
        assert cold_srv["eta"]["status"] == "UNKNOWN" and cold_srv["eta"]["sample_count"] == 0
        report["backend_verification"]["cold_sample_count"] = cold_srv["eta"]["sample_count"]

        mon_srv = get_json(f"/api/v1/projects/{p1}/resource-devices/{GPU_IDLE}/monitor")
        assert mon_srv["idle"]["idle"] is True and mon_srv["idle"]["idle_reason_code"] == "NO_QUEUED_JOBS"
        report["backend_verification"]["idle_device_reason"] = mon_srv["idle"]["idle_reason_code"]

        assert server_eta["eta"]["sample_count"] >= 12, server_eta["eta"]["sample_count"]
        report["backend_verification"]["active_job_server_eta"] = {
            "status": server_eta["eta"]["status"],
            "low_seconds": server_eta["eta"]["low_seconds"],
            "high_seconds": server_eta["eta"]["high_seconds"],
            "point_seconds": server_eta["eta"]["point_seconds"],
            "sample_count": server_eta["eta"]["sample_count"],
            "observed_throughput": server_eta["observed"]["throughput"]["value"],
            "peak_memory_bytes": server_eta["observed"]["peak_memory_bytes"],
        }

        print("Backend HTTP checks passed. Launching real Chromium...", flush=True)

        with sync_playwright() as pw:
            launch_kw = {"headless": True}
            if report["chromium_executable"]:
                launch_kw["executable_path"] = report["chromium_executable"]
            browser = pw.chromium.launch(**launch_kw)
            report["chromium_version"] = browser.version
            print("Chromium version:", browser.version, flush=True)
            try:
                for width, height in [(1280, 900), (390, 844)]:
                    tag = str(width)
                    if tag not in args.widths.split(","):
                        continue
                    wr = {
                        "viewport": {"width": width, "height": height},
                        "checks": [], "console_errors_unexpected": [], "page_errors": [],
                        "request_failures_unexpected": [], "screenshots": {},
                    }
                    report["widths"][tag] = wr

                    def check(name, detail=True):
                        wr["checks"].append({"name": name, "state": "PASS", "detail": detail})
                        print(f"  [{tag}] [PASS] {name}", flush=True)

                    ctx = browser.new_context(viewport={"width": width, "height": height})
                    page = ctx.new_page()
                    fault_active = {"on": False}
                    fault_windows = []

                    def mark_fault(duration_s=8.0):
                        t = time.time()
                        fault_windows.append((t - 0.5, t + duration_s))

                    def in_fault():
                        t = time.time()
                        return any(a <= t <= b for a, b in fault_windows)

                    def on_console(msg):
                        if msg.type != "error":
                            return
                        txt = msg.text
                        if in_fault() and ("Failed to load resource" in txt or "net::ERR_" in txt):
                            return
                        wr["console_errors_unexpected"].append(txt)

                    def on_pageerror(err):
                        wr["page_errors"].append(str(err))

                    def on_req_failed(req):
                        if in_fault():
                            return
                        if req.failure and "ERR_ABORTED" in str(req.failure):
                            return
                        wr["request_failures_unexpected"].append(f"{req.method} {req.url} {req.failure}")

                    page.on("console", on_console)
                    page.on("pageerror", on_pageerror)
                    page.on("requestfailed", on_req_failed)

                    def route_handler(route):
                        if fault_active["on"]:
                            mark_fault(3.0)
                            route.abort("failed")
                        else:
                            route.continue_()
                    page.route("**/api/v1/projects/*/jobs/*/resource-eta", route_handler)

                    page.goto(base_url + "/", wait_until="networkidle", timeout=60000)
                    page.locator('[data-testid="r07c-card-run"] [data-testid="r07c-eta-known"]').wait_for(timeout=30000)
                    check("page loaded and active job ETA rendered")

                    mon_text = page.locator('[data-testid="r07c-monitor-gpu1"]').inner_text()
                    assert "GPU_LEASE_ACTIVE" in mon_text and "租约" in mon_text, mon_text[:500]
                    assert jid_run in mon_text and jid_contention in mon_text, "monitor table must list running and cross-project queued jobs"
                    check("monitor card shows 07B device idle/lease reason and cross-project queue rows")

                    run_card = page.locator('[data-testid="r07c-card-run"]')
                    range_text = run_card.locator('[data-testid="r07c-eta-range"]').inner_text()
                    assert range_text and ("–" in range_text or "0 秒" in range_text), range_text
                    conf_text = run_card.locator('[data-testid="r07c-confidence-note"]').inner_text()
                    assert "样本数 n=" in conf_text and "置信水平" in conf_text, conf_text
                    acc_text = run_card.locator('[data-testid="r07c-accounts"]').inner_text()
                    assert "训练" in acc_text and "生成" in acc_text and "打分" in acc_text and "等待" in acc_text
                    check("KNOWN card shows ETA interval, confidence level, sample count and 4-way time accounts",
                          {"range": range_text, "confidence": conf_text[:140]})

                    paused_card = page.locator('[data-testid="r07c-card-paused"]')
                    ptext = paused_card.inner_text()
                    assert "ETA UNKNOWN" in ptext and "暂停" in ptext and "恢复时间未知" in ptext, ptext[:800]
                    assert paused_card.locator('[data-testid="r07c-cond-eta"] [data-testid="r07c-cond-known"]').count() == 1
                    pcond_range = paused_card.locator('[data-testid="r07c-cond-eta"] [data-testid="r07c-cond-range"]').inner_text()
                    check("PAUSED card shows completion UNKNOWN with reasons and conditional resume compute range", {"cond_range": pcond_range})

                    cold_card = page.locator('[data-testid="r07c-card-cold"]')
                    ctext = cold_card.inner_text()
                    assert "ETA UNKNOWN" in ctext and "APPROVAL_REQUIRED" in ctext, ctext[:800]
                    assert "匹配样本 0" in ctext and "样本不足" in ctext, ctext[:800]
                    assert "45.0 秒" in ctext, f"expected exact 45.0s initial queue elapsed in cold card: {ctext[:500]}"
                    check("COLD START card shows UNKNOWN (0 samples, insufficient samples) and 07B APPROVAL_REQUIRED + 45s queue time")

                    stale_card = page.locator('[data-testid="r07c-card-stale"]')
                    stext = stale_card.inner_text()
                    assert "ETA UNKNOWN" in stext and "STALE_TELEMETRY" in stext, stext[:800]
                    assert "STALE" in stext
                    check("STALE telemetry card shows UNKNOWN (STALE_TELEMETRY) and tags observed throughput STALE")

                    idle_text = page.locator('[data-testid="r07c-monitor-idle-gpu"]').inner_text()
                    assert "设备空闲" in idle_text and "NO_QUEUED_JOBS" in idle_text, idle_text[:600]
                    check("idle device monitor shows 设备空闲 and NO_QUEUED_JOBS")

                    summary_el = page.locator('[data-testid="section-monitor-gpu1"] summary').first
                    summary_el.click()
                    page.locator('[data-testid="r07c-active-job-card"]').wait_for(state="visible", timeout=10000)
                    assert page.locator('[data-testid="r07c-active-job-card"]').is_visible()
                    check("<details> active lease detail expands and renders ResourceEtaView")

                    shot_full = out / f"07C-resource-{width}-full.png"
                    page.screenshot(path=str(shot_full), full_page=True)
                    summary_el.click()
                    page.evaluate("window.scrollTo(0, 0)")
                    shot_vp = out / f"07C-resource-{width}.png"
                    page.screenshot(path=str(shot_vp), full_page=False)
                    wr["screenshots"]["full"] = str(shot_full)
                    wr["screenshots"]["viewport"] = str(shot_vp)
                    check("screenshots captured")

                    before_range = run_card.locator('[data-testid="r07c-eta-range"]').inner_text()
                    fault_active["on"] = True
                    mark_fault(10.0)
                    page.locator('[data-testid="r07c-card-run-refresh"]').click()
                    run_card.locator('[data-testid="r07c-offline-alert"]').wait_for(state="visible", timeout=15000)
                    after_fault_range = run_card.locator('[data-testid="r07c-eta-range"]').inner_text()
                    assert after_fault_range == before_range, (before_range, after_fault_range)
                    assert "最后已同步" in run_card.locator('[data-testid="r07c-offline-alert"]').inner_text()
                    check("route-abort failure shows offline banner and preserves last synced ETA range verbatim")

                    fault_active["on"] = False
                    page.locator('[data-testid="r07c-card-run-refresh"]').click()
                    page.wait_for_function(
                        "() => !document.querySelector('[data-testid=\"r07c-card-run\"] [data-testid=\"r07c-offline-alert\"]')",
                        timeout=15000)
                    assert run_card.locator('[data-testid="r07c-eta-range"]').inner_text() == before_range
                    check("recovery after route fault clears offline alert and refreshes same calibrated range")

                    mark_fault(10.0)
                    ctx.set_offline(True)
                    page.locator('[data-testid="r07c-card-run-refresh"]').click()
                    run_card.locator('[data-testid="r07c-offline-alert"]').wait_for(state="visible", timeout=15000)
                    assert run_card.locator('[data-testid="r07c-eta-range"]').inner_text() == before_range
                    ctx.set_offline(False)
                    check("Chromium native offline mode preserves last data and shows offline alert")
                    page.locator('[data-testid="r07c-card-run-refresh"]').click()
                    page.wait_for_function(
                        "() => !document.querySelector('[data-testid=\"r07c-card-run\"] [data-testid=\"r07c-offline-alert\"]')",
                        timeout=15000)
                    check("Chromium online recovery restores live sync")

                    page.locator('[data-testid="nav-local"]').click()
                    page.locator('[data-testid="r07c-local-telemetry"] [data-testid="r07c-eta-known"]').wait_for(timeout=20000)
                    attrs = page.locator('[data-testid="r07c-local-wrap"]').evaluate(
                        "el => ({tsLow: Number(el.getAttribute('data-ts-low')), tsHigh: Number(el.getAttribute('data-ts-high')), "
                        "srvLow: Number(el.getAttribute('data-server-low')), srvHigh: Number(el.getAttribute('data-server-high'))})")
                    assert attrs["tsLow"] > 0 and attrs["tsHigh"] >= attrs["tsLow"], attrs
                    assert abs(attrs["tsLow"] - attrs["srvLow"]) <= 1e-6 * max(1.0, attrs["srvLow"]), attrs
                    assert abs(attrs["tsHigh"] - attrs["srvHigh"]) <= 1e-6 * max(1.0, attrs["srvHigh"]), attrs
                    check("browser-local TS estimateResourceEta on telemetry prop matches Python server ETA within 1e-6", attrs)

                    td_text = page.locator('[data-testid="r07c-taskdetail-mode"]').inner_text()
                    assert "taskDetail" in td_text, td_text[:400]
                    check("taskDetail prop mounting mode renders without new backend routes")

                    shot_local = out / f"07C-resource-local-{width}.png"
                    page.screenshot(path=str(shot_local), full_page=False)
                    wr["screenshots"]["local_mode"] = str(shot_local)

                    page.locator('[data-testid="nav-all"]').click()
                    page.locator('[data-testid="r07c-card-run"] [data-testid="r07c-eta-known"]').wait_for(timeout=20000)
                    check("switching back to HTTP poller view remounts and re-syncs cleanly")

                    page.wait_for_timeout(800)
                    metrics = page.evaluate("({sw: document.documentElement.scrollWidth, bw: document.body.scrollWidth, iw: window.innerWidth})")
                    wr["layout_metrics"] = metrics
                    assert metrics["sw"] <= width, f"horizontal overflow at {width}: {metrics}"
                    assert metrics["bw"] <= width, f"body overflow at {width}: {metrics}"
                    check(f"no horizontal page overflow at viewport {width}px", metrics)

                    assert not wr["page_errors"], f"page errors: {wr['page_errors']}"
                    assert not wr["console_errors_unexpected"], f"unexpected console errors: {wr['console_errors_unexpected']}"
                    assert not wr["request_failures_unexpected"], f"unexpected request failures: {wr['request_failures_unexpected']}"
                    check("0 pageerror, 0 unexpected console error, 0 unexpected request failure outside fault windows")

                    ctx.close()

                report["state"] = "PASS"
            finally:
                browser.close()
    finally:
        report_path = out / "07C-resource-browser-report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Report written:", report_path, flush=True)

    for w, info in report["widths"].items():
        print(f"width {w}: checks={len(info['checks'])} all PASS")
    print("BROWSER VERIFICATION PASS")


if __name__ == "__main__":
    main()
