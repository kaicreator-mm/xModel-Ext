"""R6 unified formal Web integration — real Chromium 1280/390 smoke on the official `App`.

What is real here:
- Real Vite production build of `apps/web/index.html` -> `main.tsx` -> `App.tsx` (the official
  shell, NOT a harness page). Build output goes ONLY to this run's `--work` dir under
  `D:\\xDev\\_tmp\\xModel-Ext-i106-r6-k3\\integration-browser-*`; `apps/web/dist` is never
  read or overwritten.
- Real `ApplicationService` + SQLite stores + `create_app(svc)` (candidate router and the
  three 07C resource-eta routes come from production `create_app` itself; this script does
  NOT call `include_router` for them) served over loopback TCP via uvicorn, with `/assets`
  and SPA fallback from the built dist.
- Real 02A model imports (tiny local safetensors), real 06A durable external `gemini_exchange`
  tasks parked at `WAITING_EXTERNAL` with sealed handoffs, and real 07B `job_queue` rows
  (seeded via in-memory FakeInspector; never probes GPU or runs nvidia-smi).
- Real Playwright Chromium at widths 1280 and 390, zero route mocks, zero network mocks.

Usage (repo root, .venv python):
  .venv/Scripts/python.exe tests/ui/integration/r6_unified_web_browser.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import uvicorn  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from playwright.sync_api import expect, sync_playwright  # noqa: E402

from xmodel_ext.api import create_app  # noqa: E402
from xmodel_ext.contracts.template_graph import TemplateRevision  # noqa: E402
from xmodel_ext.workflow.data_factory import (  # noqa: E402
    generation_exchange_dag_nodes,
    normalize_generation_plan,
)
from xmodel_ext.workflow.leases import DeviceLeaseManager  # noqa: E402
from xmodel_ext.workflow.service import ApplicationService  # noqa: E402

TMP_PARENT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3") if os.name == "nt" else Path(tempfile.gettempdir())
GPU_BW = "GPU-BW-TEST-0001"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_07c_inspector_cls():
    path = REPO_ROOT / "tests" / "workflow" / "test_r6_resource_eta.py"
    spec = importlib.util.spec_from_file_location("r6_07c_inspector_for_bw", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FakeInspector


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
            candidates.append(folder / "chrome-linux" / "chrome")
    candidates.append(Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"))
    candidates.append(Path("/usr/bin/chromium"))
    for c in candidates:
        if c and c.is_file():
            return str(c)
    return None


def _build_web_dist(out_dir: Path):
    node = shutil.which("node")
    if not node:
        raise SystemExit("node binary not found on PATH")
    web_dir = REPO_ROOT / "apps" / "web"
    vite_js = web_dir / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite_js.is_file():
        raise SystemExit("apps/web/node_modules vite missing")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / "vite-build.log"
    cmd = [node, str(vite_js), "build", "--outDir", str(out_dir), "--emptyOutDir"]
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(web_dir), stdout=lf, stderr=subprocess.STDOUT, timeout=300)
    if proc.returncode != 0 or not (out_dir / "index.html").is_file():
        raise SystemExit(f"vite build failed ({proc.returncode}); see {log_path}\n{log_path.read_text(encoding='utf-8')[-3000:]}")
    return {"command": cmd, "dist": str(out_dir), "index_sha256": _sha256_file(out_dir / "index.html")}


def _http_json(base_url, path, body=None, method=None, expect_status=None):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base_url + path, data=data, headers=headers,
                                 method=method or ("POST" if data is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            status, parsed = resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            status, parsed = exc.code, json.loads(raw)
        except Exception:
            status, parsed = exc.code, {"raw": raw[:500]}
    if expect_status is not None and status != expect_status:
        raise AssertionError(f"{method or 'GET'} {path} -> {status} != {expect_status}: {str(parsed)[:400]}")
    return status, parsed


def _write_safetensors(path):
    header = {"model.embed_tokens.weight": {"dtype": "F16", "shape": [2, 4], "data_offsets": [0, 16]}}
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 16)


def make_tiny_model_dir(approved_root: Path, name: str):
    p = approved_root / name
    p.mkdir(parents=True, exist_ok=True)
    (p / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": 2, "hidden_size": 4,
    }), encoding="utf-8")
    _write_safetensors(p / "model.safetensors")
    (p / "tokenizer.json").write_text(json.dumps({"version": "1.0", "name": name}), encoding="utf-8")
    return p


def import_model_http(base_url, pid, approved_root, name):
    mdir = make_tiny_model_dir(approved_root, f"{name}-{pid[:6]}")
    _, prev = _http_json(base_url, f"/api/v1/projects/{pid}/imports/preview",
                         {"kind": "model", "source": str(mdir), "license": "apache-2.0"}, expect_status=200)
    _, committed = _http_json(base_url, f"/api/v1/projects/{pid}/imports/commit",
                              {"kind": "model", "preview_digest": prev["preview_digest"],
                               "request_key": "bw-commit-" + name + pid[:8], "license": "apache-2.0"},
                              expect_status=200)
    return committed


def seed_external_http(base_url, svc: ApplicationService, pid, tag, draft_ttl_seconds=3600):
    b = f"/api/v1/projects/{pid}"
    plan = {"project_id": pid, "kind": "translation", "method": "external_gemini",
            "brief": "统一入口浏览器外部生成 " + tag, "direction": "zh-my", "count": 6}
    pv = normalize_generation_plan(plan, project_id=pid)
    nodes = generation_exchange_dag_nodes(pv, draft_ttl_seconds=draft_ttl_seconds)
    t = TemplateRevision(
        project_id=pid, template_id="bwGen" + hashlib.sha256(tag.encode()).hexdigest()[:16],
        revision=1, title="bw 06E " + tag, slots=[], nodes=nodes,
        parameters={}, metadata={"task_type": "data"})
    td = t.to_dict()
    svc.template_save(pid, td)
    _, prev = _http_json(base_url, f"{b}/plans/preview", {"bindings": {"template": td}, "overrides": {}}, expect_status=200)
    assert prev["preflight"]["state"] == "READY", prev["preflight"].get("issues")
    pdg, pfdg, plan_id = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
    _http_json(base_url, f"{b}/plans", {"bindings": {"template": td}, "overrides": {}, "preview_digest": pdg}, expect_status=200)
    _, cf = _http_json(base_url, f"{b}/plans/{plan_id}/confirm",
                       {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True, "request_key": f"bw-cf-{tag}"},
                       expect_status=200)
    _, sub = _http_json(base_url, f"{b}/plans/{plan_id}/runs",
                        {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                         "request_key": f"bw-rk-{tag}", "confirmation_id": cf["confirmation_id"]},
                        expect_status=202)
    _, disp = _http_json(base_url, f"{b}/plans/{plan_id}/runs/{sub['run_id']}/dispatch",
                         {"confirmed": True, "background": False}, expect_status=202)
    run_id = disp["run_id"]
    view = svc.supervise_dag_run(run_id, lease_ttl=30)
    assert view["state"] == "WAITING_EXTERNAL", view.get("detail")
    _, rview = _http_json(base_url, f"{b}/runs/{run_id}", expect_status=200)
    task = next(x for x in rview["tasks"] if x["task_id"] == "external_generate")
    dhid = task["handoff_id"]
    assert dhid
    _, dag_ho = _http_json(base_url, f"{b}/dag-handoffs/{dhid}", expect_status=200)
    contract = dag_ho["cursor"]["handoff_contract"]
    pi = contract["prompt_input"]
    _, pspec = _http_json(base_url, f"{b}/handoffs/prompts",
                          {"mode": "configure", "schema": pi["schema"], "direction": pi["direction"],
                           "task_description": pi["task_description"], "constraints": pi["constraints"],
                           "prompt_template": pi["prompt_template"]}, expect_status=200)
    return {"run_id": run_id, "dag_handoff_id": dhid, "task_id": "external_generate",
            "plan_id": plan_id, "prompt_spec": pspec, "direction": contract["direction"]}


SOURCE_FILES_FOR_HASH = [
    "src/xmodel_ext/api/__init__.py",
    "src/xmodel_ext/workflow/service.py",
    "src/xmodel_ext/workflow/data_factory.py",
    "src/xmodel_ext/workflow/recovery.py",
    "apps/web/src/App.tsx",
    "apps/web/src/RunWorkbench.tsx",
    "apps/web/src/models/ModelsPage.tsx",
    "apps/web/src/environments/resourceEta.ts",
    "apps/web/src/environments/resourceController.ts",
    "apps/web/src/environments/resourceClient.ts",
    "apps/web/src/environments/ResourceMonitorPanel.tsx",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=None)
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--widths", default="1280,390")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    TMP_PARENT.mkdir(parents=True, exist_ok=True)
    work = (args.work.resolve() if args.work else
            Path(tempfile.mkdtemp(prefix="integration-browser-", dir=str(TMP_PARENT))))
    work.mkdir(parents=True, exist_ok=True)
    ev = work / "evidence"
    (ev / "screenshots").mkdir(parents=True, exist_ok=True)

    dist_dir = work / "dist"
    build_info = None if (args.skip_build and (dist_dir / "index.html").is_file()) else _build_web_dist(dist_dir)
    state_root = work / "state"
    approved_root = work / "approved"
    approved_root.mkdir(parents=True, exist_ok=True)
    svc = ApplicationService(str(state_root), approved_roots=[str(approved_root)])

    # Production create_app ALREADY mounts candidate router and 07C resource routes.
    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="integration-bw-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_static(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir.resolve()):
            return FileResponse(str(candidate))
        return FileResponse(str(dist_dir / "index.html"))

    loop = None
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error",
                                           access_log=False, loop="asyncio"))
    port_box = []

    async def serve_runner():
        nonlocal loop
        import asyncio
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(server.serve())
        for _ in range(600):
            if server.started and getattr(server, "servers", None):
                break
            await asyncio.sleep(0.05)
        if not server.started:
            raise RuntimeError("uvicorn failed to start")
        port_box.append(server.servers[0].sockets[0].getsockname()[1])
        await task

    def thread_main():
        import asyncio
        loop_new = asyncio.new_event_loop()
        asyncio.set_event_loop(loop_new)
        loop_new.run_until_complete(serve_runner())

    th = threading.Thread(target=thread_main, daemon=True)
    th.start()
    deadline = time.monotonic() + 30.0
    while not port_box and time.monotonic() < deadline:
        time.sleep(0.05)
    if not port_box:
        raise RuntimeError("uvicorn port not bound")
    base_url = f"http://127.0.0.1:{port_box[0]}"

    report = {
        "schema": "xmodel.r6.unified-web-integration-browser.v1",
        "state": "FAIL",
        "base_url_host": "127.0.0.1",
        "work_dir": str(work),
        "dist_index_sha256": _sha256_file(dist_dir / "index.html"),
        "source_sha256": {rel: _sha256_file(REPO_ROOT / rel) for rel in SOURCE_FILES_FOR_HASH},
        "widths": {},
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "boundaries_not_proven": [
            "未运行 GPU 训练/推理、真实 COMET、真实 Drive/Gemini 网络回传（本地合成回传目录与 CPU 工程路径）",
            "本冒烟不跑 08B LoRA 合并与量化训练本身（由 08B 既有独立测试与浏览器旅程覆盖）；验证正式 create_app 挂载的候选面板/接口与项目隔离",
            "候选 UI 内部细节由 08B builder 负责，本冒烟验证入口挂载与真实 overview HTTP 200",
        ],
    }

    try:
        # Projects + real 02A model imports via HTTP.
        _, proj_a = _http_json(base_url, "/api/v1/projects",
                               {"name": "统一集成项目A", "domain": "translation"}, expect_status=201)
        _, proj_b = _http_json(base_url, "/api/v1/projects",
                               {"name": "统一集成项目B（隔离对照）", "domain": "translation"}, expect_status=201)
        p_a, p_b = proj_a["id"], proj_b["id"]
        report["project_a"] = p_a
        report["project_b"] = p_b
        m1 = import_model_http(base_url, p_a, approved_root, "bw-model-base")
        m2 = import_model_http(base_url, p_a, approved_root, "bw-model-cand")
        report["imported_models"] = [{"id": m1["id"], "revision": m1["revision"]},
                                     {"id": m2["id"], "revision": m2["revision"]}]

        # Real 07B queue jobs (seeded once via FakeInspector manager on same store).
        FakeInspector = _load_07c_inspector_cls()
        mgr = DeviceLeaseManager(svc.store, inspector=FakeInspector(), clock=time.time, server_timezone="UTC")
        mgr.enqueue("bw-07c-cold-a", p_a, kind="gpu", device_uuid=GPU_BW, confirmed=True,
                    metadata={"activity": "training"})
        mgr.enqueue("bw-07c-cold-b", p_b, kind="gpu", device_uuid=GPU_BW, confirmed=True,
                    metadata={"activity": "training"})

        chrome_exe = _find_chromium(args.chromium)
        widths = [int(w.strip()) for w in args.widths.split(",") if w.strip()]

        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=chrome_exe, headless=True, args=["--disable-gpu"])
            try:
                for width in widths:
                    height = 900 if width >= 1000 else 844
                    wreport = {"checks": [], "screenshots": [], "console_errors": [], "page_errors": [], "api_5xx": [], "http_errors": []}
                    expected_neg = set()
                    checks = wreport["checks"]

                    def check(name, cond, detail=None):
                        checks.append({"name": name, "pass": bool(cond), "detail": detail})
                        if not cond:
                            raise AssertionError(f"[{width}] check failed: {name}: {detail}")

                    ctx = browser.new_context(viewport={"width": width, "height": height})
                    page = ctx.new_page()
                    candidate_overview_bodies = []

                    def on_response(resp):
                        u = resp.url
                        if "/api/v1/" in u and resp.status >= 400:
                            path_only = u.split("/api/v1/", 1)[1].split("?", 1)[0]
                            wreport["http_errors"].append({"method": resp.request.method, "path": "/api/v1/" + path_only, "status": resp.status})
                        if "/api/v1/" in u and resp.status >= 500:
                            wreport["api_5xx"].append({"url": u, "status": resp.status})
                        if f"/api/v1/projects/{p_a}/candidate-models" in u and resp.request.method == "GET":
                            try:
                                candidate_overview_bodies.append((resp.status, resp.json().get("project_id")))
                            except Exception:
                                pass

                    page.on("response", on_response)
                    page.on("pageerror", lambda e: wreport["page_errors"].append(str(e)))
                    page.on("console", lambda m: wreport["console_errors"].append(m.text) if m.type == "error" else None)

                    def overflow(tag):
                        sw = page.evaluate("({doc: document.documentElement.scrollWidth, body: document.body.scrollWidth, win: window.innerWidth})")
                        check(f"{tag}_no_horizontal_overflow", sw["doc"] <= sw["win"] and sw["body"] <= sw["win"], json.dumps(sw))

                    def browser_fetch(method, path, body=None):
                        return page.evaluate(
                            """async ([method, path, body]) => {
                                const opts = {method, headers: {Accept: "application/json"}};
                                if (body !== undefined && body !== null) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
                                const r = await fetch(path, opts);
                                let j = null;
                                try { j = await r.json(); } catch (e) {}
                                return {status: r.status, body: j};
                            }""",
                            [method, path, body],
                        )

                    try:
                        # ---------------- 1. Modern model library: CandidateModelsPanel + 08A entry ----------------
                        page.goto(f"{base_url}/#/projects/{p_a}/models", wait_until="domcontentloaded", timeout=60000)
                        page.get_by_test_id("candidate-models-panel").wait_for(state="visible", timeout=30000)
                        page.get_by_test_id("candidate-empty-overview").wait_for(state="visible", timeout=30000)
                        check("candidate_panel_mounted_from_create_app", True)
                        deadline = time.monotonic() + 15
                        while time.monotonic() < deadline and not any(s == 200 and pid == p_a for s, pid in candidate_overview_bodies):
                            time.sleep(0.1)
                        check("candidate_overview_http_200_for_project_a", any(s == 200 and pid == p_a for s, pid in candidate_overview_bodies),
                              json.dumps(candidate_overview_bodies[-5:]))
                        overflow("models")

                        page.get_by_test_id("models-open-independent-eval").click()
                        page.get_by_test_id("indep-library-models-select").wait_for(state="visible", timeout=30000)
                        page.locator('[data-testid="indep-library-models-select"] .ant-select-selector').first.click()
                        opts = page.locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option')
                        expect(opts.first).to_be_visible(timeout=15000)
                        check("independent_eval_library_mode_real_model_options", opts.count() >= 2, f"option_count={opts.count()}")
                        page.keyboard.press("Escape")
                        p_shot = ev / "screenshots" / f"{width}-01-models-candidate-and-eval.png"
                        page.screenshot(path=str(p_shot), full_page=True)
                        wreport["screenshots"].append(str(p_shot))
                        cand_shot = ev / "screenshots" / f"{width}-01b-candidate-panel.png"
                        page.get_by_test_id("candidate-models-panel").screenshot(path=str(cand_shot))
                        wreport["screenshots"].append(str(cand_shot))

                        # ---------------- 2. Modern plans route -> RunWorkbench task detail ----------------
                        ext = seed_external_http(base_url, svc, p_a, f"bw-{width}", draft_ttl_seconds=3600)
                        page.goto(f"{base_url}/#/projects/{p_a}/plans", wait_until="domcontentloaded", timeout=60000)
                        page.get_by_test_id("dag-06b-panel").wait_for(state="visible", timeout=30000)
                        page.get_by_label("runId 输入").fill(ext["run_id"])
                        page.get_by_test_id("dag-load-run").click()
                        expect(page.get_by_test_id("dag-run-state")).to_contain_text("WAITING_EXTERNAL", timeout=30000)
                        page.get_by_test_id(f"dag-node-btn-{ext['task_id']}").click()
                        expect(page.get_by_test_id("dag-selected-task-id")).to_have_text(ext["task_id"], timeout=30000)
                        expect(page.get_by_test_id("dag-task-status")).to_contain_text("WAITING_EXTERNAL", timeout=30000)

                        # ResourceEtaPanel mounted in task detail with honest UNKNOWN (0 samples).
                        eta_mount = page.get_by_test_id("dag-resource-eta-mount")
                        eta_mount.scroll_into_view_if_needed(timeout=15000)
                        eta_mount.get_by_test_id("r07c-eta-panel").wait_for(state="visible", timeout=15000)
                        eta_mount.get_by_test_id("r07c-eta-unknown").wait_for(state="visible", timeout=15000)
                        check("task_detail_resource_eta_panel_unknown_no_samples", True)

                        # GenerationReturnPanel mounted for gemini_exchange handoff and loads real HTTP state.
                        gen_mount = page.locator(f'[data-testid="dag-generation-return-mount"][data-dag-handoff-id="{ext["dag_handoff_id"]}"]')
                        gen_mount.wait_for(state="visible", timeout=30000)
                        gen_mount.get_by_test_id("gen06e-panel").wait_for(state="visible", timeout=15000)
                        expect(gen_mount.get_by_test_id("gen06e-run-state")).to_have_text("WAITING_EXTERNAL", timeout=20000)
                        expect(gen_mount.get_by_test_id("gen06e-dag-handoff-state")).to_have_text("PENDING", timeout=20000)
                        check("gemini_exchange_generation_return_panel_real_http_state", True)
                        gen_shot = ev / "screenshots" / f"{width}-02-runworkbench-gen06e-eta.png"
                        page.screenshot(path=str(gen_shot), full_page=True)
                        wreport["screenshots"].append(str(gen_shot))
                        overflow("runworkbench_detail")

                        # 3 read-only 07C routes via real browser fetch.
                        r_eta = browser_fetch("GET", f"/api/v1/projects/{p_a}/jobs/bw-07c-cold-a/resource-eta")
                        check("http_job_resource_eta_200_unknown", r_eta["status"] == 200 and r_eta["body"]["eta"]["status"] == "UNKNOWN"
                              and r_eta["body"]["job"]["project_id"] == p_a and r_eta["body"]["training_authorized"] is False, str(r_eta)[:300])
                        r_xjob_path = f"/api/v1/projects/{p_a}/jobs/bw-07c-cold-b/resource-eta"
                        expected_neg.add(("GET", r_xjob_path, 404))
                        r_xjob = browser_fetch("GET", r_xjob_path)
                        check("http_job_resource_eta_cross_project_404", r_xjob["status"] == 404, str(r_xjob))
                        r_mon = browser_fetch("GET", f"/api/v1/projects/{p_a}/resource-devices/{GPU_BW}/monitor")
                        check("http_device_monitor_200", r_mon["status"] == 200 and r_mon["body"]["project_id"] == p_a
                              and r_mon["body"]["scope"] == "XMODEL_R6_07C_DEVICE_RESOURCE_MONITOR_V1", str(r_mon["status"]))
                        r_est = browser_fetch("POST", f"/api/v1/projects/{p_a}/resource-eta/estimate",
                                              {"now": time.time(), "job": {"state": "QUEUED"}, "context": {"activity": "training"}})
                        check("http_estimate_post_unknown", r_est["status"] == 200 and r_est["body"]["eta"]["status"] == "UNKNOWN", str(r_est)[:200])
                        expected_neg.add(("POST", f"/api/v1/projects/{p_a}/resource-eta/estimate", 400))
                        r_est_x = browser_fetch("POST", f"/api/v1/projects/{p_a}/resource-eta/estimate",
                                                {"job": {"state": "QUEUED", "project_id": p_b}})
                        check("http_estimate_cross_project_rejected", r_est_x["status"] == 400, str(r_est_x)[:200])

                        # Stock handoff accept server-side gate observed from browser fetch (forged 06E: tag -> 409).
                        b_path = f"/api/v1/projects/{p_a}"
                        _, bad_exp = _http_json(base_url, f"{b_path}/handoffs/export",
                                                {"prompt_spec": ext["prompt_spec"], "confirmed": True,
                                                 "request_key": f"bw-forge-tag-{width}", "name": "06E:nonexistent-dhid-forge",
                                                 "direction": ext["direction"]}, expect_status=200)
                        bad_ehid = bad_exp["handoff_id"]
                        from xmodel_ext.data.handoff import preview_return  # local real preview to make draft ready
                        ret_dir = work / f"bw-forge-ret-{width}"
                        # Write minimal Gemini return package via test fixture helper.
                        spec = importlib.util.spec_from_file_location("wff", REPO_ROOT / "tests" / "workflow" / "test_r6_generation_return.py")
                        wff = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(wff)
                        wff.write_return_dir(ret_dir, bad_ehid, p_a)
                        preview_return(p_a, bad_ehid, str(ret_dir), state_root=svc.root)
                        _, pre_detail = _http_json(base_url, f"{b_path}/handoffs/{bad_ehid}", expect_status=200)
                        ad = pre_detail["active_draft"]
                        expected_neg.add(("POST", f"{b_path}/handoffs/accept", 409))
                        acc_rej = browser_fetch("POST", f"{b_path}/handoffs/accept",
                                                {"handoff_id": bad_ehid, "manifest_digest": ad["manifest_digest"],
                                                 "mapping_revision": ad["mapping_revision"], "confirmed": True,
                                                 "request_key": f"bw-forge-acc-{width}"})
                        check("stock_accept_forged_06e_label_rejected_409_in_browser", acc_rej["status"] == 409
                              and acc_rej["body"].get("code") == "EXCHANGE_HANDOFF_TASK_MISMATCH", str(acc_rej)[:300])

                        # ---------------- 3. Plan node entry -> IndependentEvaluationPanel (node mode) ----------------
                        node_link = page.get_by_test_id("dag-node-open-independent-eval")
                        expect(node_link).to_be_visible()
                        node_link.click()
                        page.wait_for_url("**source=node**", timeout=30000)
                        expect(page.locator('input[aria-label="节点计划运行 run_id"]')).to_have_value(ext["run_id"], timeout=20000)
                        expect(page.locator('input[aria-label="节点 task_id 列表"]')).to_have_value(ext["task_id"], timeout=15000)
                        check("plan_node_entry_opens_independent_eval_with_run_and_task", True)
                        p_node = ev / "screenshots" / f"{width}-03-plan-node-independent-eval.png"
                        page.screenshot(path=str(p_node), full_page=True)
                        wreport["screenshots"].append(str(p_node))
                        overflow("node_independent_eval")

                        # ---------------- 4. Project B candidate isolation ----------------
                        page.goto(f"{base_url}/#/projects/{p_b}/models", wait_until="domcontentloaded", timeout=60000)
                        page.get_by_test_id("candidate-models-panel").wait_for(state="visible", timeout=30000)
                        page.get_by_test_id("candidate-empty-overview").wait_for(state="visible", timeout=30000)
                        rb_ov = browser_fetch("GET", f"/api/v1/projects/{p_b}/candidate-models")
                        check("project_b_candidate_overview_isolated", rb_ov["status"] == 200 and rb_ov["body"]["project_id"] == p_b
                              and len(rb_ov["body"]["items"]) == 0, str(rb_ov)[:200])
                        overflow("project_b_models")

                        check("zero_page_errors", len(wreport["page_errors"]) == 0, json.dumps(wreport["page_errors"][:5]))
                        check("zero_api_5xx_responses", len(wreport["api_5xx"]) == 0, json.dumps(wreport["api_5xx"][:5]))
                        observed_http_errs = {(e["method"], e["path"], e["status"]) for e in wreport["http_errors"]}
                        unexpected_http_errs = [e for e in wreport["http_errors"]
                                                if (e["method"], e["path"], e["status"]) not in expected_neg]
                        check("only_expected_negative_http_errors", len(unexpected_http_errs) == 0
                              and expected_neg.issubset(observed_http_errs),
                              json.dumps({"unexpected": unexpected_http_errs, "expected_neg": sorted(expected_neg)}, ensure_ascii=False))
                        # Chromium logs "Failed to load resource: ... status of ..." for expected negative fetch statuses.
                        non_network_console_errs = [c for c in wreport["console_errors"]
                                                    if not c.startswith("Failed to load resource: the server responded with a status of")]
                        check("zero_app_console_errors", len(non_network_console_errs) == 0,
                              json.dumps(non_network_console_errs[:5], ensure_ascii=False))
                    except Exception as exc:
                        wreport["failure"] = str(exc)
                        shot_err = ev / "screenshots" / f"{width}-FAIL.png"
                        try:
                            page.screenshot(path=str(shot_err), full_page=True)
                            wreport["screenshots"].append(str(shot_err))
                        except Exception:
                            pass
                        report["widths"][str(width)] = wreport
                        ctx.close()
                        raise
                    report["widths"][str(width)] = wreport
                    ctx.close()

            finally:
                browser.close()

        report["state"] = "PASS"
        report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    except Exception as exc:
        report["state"] = "FAIL"
        report["error"] = str(exc)
        raise
    finally:
        rep_path = ev / "r6-unified-web-browser-report.json"
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {rep_path}")
        try:
            server.should_exit = True
            th.join(timeout=15)
        except Exception:
            pass
        try:
            svc.stop_run_supervisor(timeout=10.0)
        except Exception:
            pass
        try:
            svc.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
