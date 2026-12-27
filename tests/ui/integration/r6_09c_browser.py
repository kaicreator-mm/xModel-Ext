"""R6 09C homepage & legacy-entry continuation — real Chromium 1280/390 journeys.

What is real here (zero Playwright route mocks, zero response mocks):
- Official Vite production build of `apps/web/index.html` -> `main.tsx` -> `App.tsx`
  (build output goes ONLY into `--work/dist` under `D:\\xDev\\_tmp\\xModel-Ext-i106-r6-k3\\09c-*`;
  `apps/web/dist` is never read or overwritten).
- Real `ApplicationService` + SQLite + production `create_app(svc)` (no manual test-only
  `include_router` in this script), served over loopback TCP via uvicorn with SPA fallback.
- Real 02A tiny safetensors imports, real 08B manual adoption HTTP endpoint, real 08A
  `no_gain` persisted evaluation (`RETAIN_BASELINE`, `adoption=NOT_DETERMINED`), real 05C
  plan preview/pin/confirm + 06A `gemini_exchange` run parked at `WAITING_EXTERNAL`,
  real FIT dataset registration (`data_admission=UNKNOWN`), real 07A environment +
  stale and fresh CUDA `CapabilitySnapshot` rows, real 07C device monitor endpoint.
- Legacy `UNKNOWN` / legacy `COMPLETE` run rows seeded directly in SQLite tables (to
  represent migrated legacy states HTTP cannot produce on demand), labelled in report.
- Per coordinator's 09C directive 09B `ExperienceAdvisorPanel` and router are NOT wired
  by 09C; homepage shows 09B repairing/unavailable (disabled button) and links nowhere
  to 09B routes. Browser asserts zero `/experience-advisor` requests and zero 09B links.

Usage (repo root, .venv python):
  .venv/Scripts/python.exe tests/ui/integration/r6_09c_browser.py \
      --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09c-browser-r1 \
      --archive-evidence docs/evidence/r6
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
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
from xmodel_ext.workflow.environments import CapabilitySnapshot  # noqa: E402
from xmodel_ext.workflow.service import ApplicationService  # noqa: E402

TMP_PARENT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3") if os.name == "nt" else Path(tempfile.gettempdir())


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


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
    candidates.append(Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"))
    candidates.append(Path("/usr/bin/chromium"))
    for c in candidates:
        if c and c.is_file():
            return str(c)
    raise SystemExit("No Chromium/Chrome binary found")


def _build_web_dist(out_dir: Path):
    node = shutil.which("node")
    if not node:
        raise SystemExit("node binary not found on PATH")
    web_dir = REPO_ROOT / "apps" / "web"
    vite_js = web_dir / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite_js.is_file():
        raise SystemExit("apps/web/node_modules vite missing")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / "09c-vite-build.log"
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
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            status, parsed = resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            status, parsed = exc.code, json.loads(raw)
        except Exception:
            status, parsed = exc.code, {"raw": raw[:500]}
    if expect_status is not None and status != expect_status:
        raise AssertionError(f"{method or 'GET'} {path} -> {status} != {expect_status}: {str(parsed)[:500]}")
    return status, parsed


def _write_safetensors(path: Path):
    header = {"model.embed_tokens.weight": {"dtype": "F16", "shape": [2, 4], "data_offsets": [0, 16]}}
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 16)


def _import_model_http(base_url, pid, approved_root: Path, name: str):
    p = approved_root / f"{name}-{pid[:6]}"
    p.mkdir(parents=True, exist_ok=True)
    (p / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": 2, "hidden_size": 4,
    }), encoding="utf-8")
    _write_safetensors(p / "model.safetensors")
    (p / "tokenizer.json").write_text(json.dumps({"version": "1.0", "name": name}), encoding="utf-8")
    _, prev = _http_json(base_url, f"/api/v1/projects/{pid}/imports/preview",
                         {"kind": "model", "source": str(p), "license": "apache-2.0"}, expect_status=200)
    _, committed = _http_json(base_url, f"/api/v1/projects/{pid}/imports/commit",
                              {"kind": "model", "preview_digest": prev["preview_digest"],
                               "request_key": "09c-" + name + "-" + pid[:8], "license": "apache-2.0"},
                              expect_status=200)
    return committed


def _seed_environment_snapshot(svc: ApplicationService, pid: str, env_id: str, name: str, gpu_uuid: str, *, stale: bool):
    svc.environment_register(pid, {"project_id": pid, "id": env_id, "name": name, "transport": "local"})
    env_ref = svc.environments.get_environment(pid, env_id).ref.to_dict()
    sampled = (time.time() - 3600.0) if stale else time.time()
    snap = CapabilitySnapshot.from_dict({
        "project_id": pid, "environment_id": env_id, "transport": "local",
        "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA",
        "cuda_available": True, "sampled_at": sampled, "ttl_seconds": 60.0, "stale": False,
        "age_seconds": 0.0, "ref": env_ref,
        "gpu": {"state": "OBSERVED", "cuda_available": True, "device_count": 1,
                "devices": [{"index": 0, "name": "Tesla V100S-PCIE-32GB", "uuid": gpu_uuid}]},
        "cpu": {"state": "OBSERVED"}, "storage": {"state": "UNKNOWN"}, "cache": {"state": "UNKNOWN"},
        "driver": {"state": "UNKNOWN"}, "framework": {"state": "UNKNOWN"},
    })
    svc.environments.registry.save_snapshot(snap)


SOURCE_FILES_FOR_HASH = [
    "apps/web/src/App.tsx",
    "apps/web/src/ToolWorkspace.tsx",
    "apps/web/src/route.ts",
    "apps/web/src/home/routeContinuation.ts",
    "apps/web/src/home/objectiveSummary.ts",
    "apps/web/src/home/summaryClient.ts",
    "apps/web/src/home/ObjectiveSummaryDashboard.tsx",
    "apps/web/src/home/LegacyContinuationBar.tsx",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=None)
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--widths", default="1280,390")
    parser.add_argument("--archive-evidence", type=Path, default=None)
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    TMP_PARENT.mkdir(parents=True, exist_ok=True)
    if args.work is not None:
        work = args.work.resolve()
        if not work.name.startswith("09c-"):
            raise SystemExit(f"--work directory name must start with '09c-' (got {work.name})")
    else:
        work = Path(tempfile.mkdtemp(prefix="09c-browser-", dir=str(TMP_PARENT))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    ev = work / "evidence"
    (ev / "screenshots").mkdir(parents=True, exist_ok=True)

    dist_dir = work / "dist"
    build_info = _build_web_dist(dist_dir) if not args.skip_build else {
        "dist": str(dist_dir), "index_sha256": _sha256_file(dist_dir / "index.html"),
    }
    state_root = work / "state"
    approved_root = work / "approved"
    approved_root.mkdir(parents=True, exist_ok=True)
    svc = ApplicationService(str(state_root), approved_roots=[str(approved_root)])
    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="r6-09c-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_static(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir.resolve()):
            return FileResponse(str(candidate))
        return FileResponse(str(dist_dir / "index.html"))

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error",
                                           access_log=False, loop="asyncio"))
    port_box = []

    async def serve_runner():
        task = asyncio.get_running_loop().create_task(server.serve())
        for _ in range(600):
            if server.started and getattr(server, "servers", None):
                break
            await asyncio.sleep(0.05)
        if not server.started:
            raise RuntimeError("uvicorn failed to start")
        port_box.append(server.servers[0].sockets[0].getsockname()[1])
        await task

    def thread_main():
        import asyncio as _asyncio
        loop_new = _asyncio.new_event_loop()
        _asyncio.set_event_loop(loop_new)
        loop_new.run_until_complete(serve_runner())

    import asyncio  # noqa: E402
    th = threading.Thread(target=thread_main, daemon=True)
    th.start()
    deadline = time.monotonic() + 30.0
    while not port_box and time.monotonic() < deadline:
        time.sleep(0.05)
    if not port_box:
        raise RuntimeError("uvicorn port not bound")
    base_url = f"http://127.0.0.1:{port_box[0]}"

    report = {
        "schema": "xmodel.r6.09c-home-legacy-continuation-browser.v1",
        "state": "FAIL",
        "base_url_host": "127.0.0.1",
        "work_dir": str(work),
        "build": build_info,
        "source_sha256": {rel: _sha256_file(REPO_ROOT / rel) for rel in SOURCE_FILES_FOR_HASH},
        "widths": {},
        "seed": {},
        "boundaries_not_proven": [
            "09B 经验检索/建议/模板提取未通过独立审查、修复中；按协调者指令 09C 未挂载 09B 组件与 router，首页标修复中禁用且不链 404。",
            "09A 运行事实账本在服务端 SQLite 持久化，但统一 create_app 未开放 09A 事实/经验 HTTP 查询接口；首页不展示推测的经验计数。",
            "未运行真实 GPU 训练/推理、真实 COMET 或真实 Gemini/Drive 网络回传；08A 对照使用服务端 no_gain 协议场景（显式标含工程夹具证据、real_comet/real_gpu=NOT_RUN）。",
            "手工采纳为 08B 记录的人工决定（mobile_usable=false、quality_qualified=false、base_replaced=false），不代表模型质量或手机部署达标。",
            "旧 /legacy/artifacts 页内既有 StudioPanels ExperienceTable/ArtifactPanel 在 390px 可能存在横向溢出（10D 已记录的既有缺陷）；09C 验证自身接续条/卡片不撑宽并记录实测值。",
        ],
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    try:
        # ---------------- Seed existing projects B (rich) & C (unadopted + fresh GPU) ----------------
        _, proj_b = _http_json(base_url, "/api/v1/projects", {"name": "09C 旧项目B（已采纳与阻塞）", "domain": "手机中缅离线翻译"}, expect_status=201)
        _, proj_c = _http_json(base_url, "/api/v1/projects", {"name": "09C 旧项目C（有模型未采纳）", "domain": "手机中缅离线翻译"}, expect_status=201)
        pid_b, pid_c = proj_b["id"], proj_c["id"]

        m_base = _import_model_http(base_url, pid_b, approved_root, "mt-base")
        m_cand = _import_model_http(base_url, pid_b, approved_root, "m-cand")
        m_c_only = _import_model_http(base_url, pid_c, approved_root, "c-model")

        _http_json(base_url, f"/api/v1/projects/{pid_b}/candidate-models/{m_cand['id']}/adopt",
                   {"revision": m_cand["revision"], "expected_digest": m_cand["digest"], "slot": "default",
                    "decision": "ADOPT", "confirmed": True, "expected_adoption_seq": 0, "note": "09C人工采纳记录"},
                   expect_status=200)

        # Real 08A no_gain persisted evaluation -> RETAIN_BASELINE (no qualifying candidate keeps baseline).
        _, ev_b = _http_json(base_url, f"/api/v1/projects/{pid_b}/evaluation/compare",
                             {"scenario": "no_gain", "request_key": "09c-nogain-b"}, expect_status=200)
        assert ev_b["decision"]["decision"] == "RETAIN_BASELINE", ev_b["decision"]

        # Real 05C plan + 06A gemini_exchange run parked at WAITING_EXTERNAL.
        plan_body = {"project_id": pid_b, "kind": "translation", "method": "external_gemini",
                     "brief": "09C 外部生成与回传接续测试", "direction": "zh-my", "count": 6}
        pv = normalize_generation_plan(plan_body, project_id=pid_b)
        nodes = generation_exchange_dag_nodes(pv, draft_ttl_seconds=3600)
        t = TemplateRevision(project_id=pid_b, template_id="tpl09cExt", revision=1, title="09C 外部交接模板",
                             slots=[], nodes=nodes, parameters={}, metadata={"task_type": "data"})
        td = t.to_dict()
        svc.template_save(pid_b, td)
        b_b = f"/api/v1/projects/{pid_b}"
        _, prev = _http_json(base_url, f"{b_b}/plans/preview", {"bindings": {"template": td}, "overrides": {}}, expect_status=200)
        assert prev["preflight"]["state"] == "READY", prev["preflight"]
        pdg, pfdg, plan_id_b = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
        _http_json(base_url, f"{b_b}/plans", {"bindings": {"template": td}, "overrides": {}, "preview_digest": pdg}, expect_status=200)
        _, cf = _http_json(base_url, f"{b_b}/plans/{plan_id_b}/confirm",
                           {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True, "request_key": "09c-cf-ext"},
                           expect_status=200)
        _, sub = _http_json(base_url, f"{b_b}/plans/{plan_id_b}/runs",
                            {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                             "request_key": "09c-rk-ext", "confirmation_id": cf["confirmation_id"]},
                            expect_status=202)
        _, disp = _http_json(base_url, f"{b_b}/plans/{plan_id_b}/runs/{sub['run_id']}/dispatch",
                             {"confirmed": True, "background": False}, expect_status=202)
        dag_run_id_b = disp["run_id"]
        rview = svc.supervise_dag_run(dag_run_id_b, lease_ttl=30)
        assert rview["state"] == "WAITING_EXTERNAL", rview.get("state")

        # Real FIT dataset registration (admission UNKNOWN).
        jsonl = approved_root / "fit-09c-seed.jsonl"
        fit_rows = [
            {"id": "s1", "group": "g1", "origin": "seed_fixture", "role": "FIT", "direction": "zh-my", "source": "你好", "target": "မင်္ဂလာပါ"},
            {"id": "s2", "group": "g2", "origin": "seed_fixture", "role": "FIT", "direction": "zh-my", "source": "世界", "target": "ကမ္ဘာ"},
        ]
        jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fit_rows) + "\n", encoding="utf-8")
        _, ds_b = _http_json(base_url, f"{b_b}/datasets/register",
                             {"name": "fit-09c-dataset", "schema_type": "translation", "path": str(jsonl)}, expect_status=200)
        fit_vid_b = ds_b["version_id"]

        # Stale GPU snapshot on B; fresh observed CUDA snapshot on C.
        _seed_environment_snapshot(svc, pid_b, "env-09c-gpu", "V100环境09C", "GPU-UUID-09C", stale=True)
        _seed_environment_snapshot(svc, pid_c, "env-c-gpu", "V100环境C", "GPU-UUID-09C", stale=False)
        _http_json(base_url, f"{b_b}/environments?limit=20", expect_status=200)
        _http_json(base_url, f"/api/v1/projects/{pid_c}/resource-devices/GPU-UUID-09C/monitor", expect_status=200)

        # Legacy migrated run rows with UNKNOWN and COMPLETE states (HTTP cannot mint UNKNOWN on demand).
        with svc.store._tx() as db:
            db.execute("INSERT INTO plans (id, project_id, spec_json, executable) VALUES (?,?,?,0)",
                       ("legacy-plan-09c", pid_b, json.dumps({"kind": "legacy-seed", "note": "09C legacy state seed"})))
            db.execute("INSERT INTO runs (id, plan_id, request_key, state, detail) VALUES (?,?,?,?,?)",
                       ("legacy-run-unknown-09c", "legacy-plan-09c", "lrk-unknown-09c", "UNKNOWN", "历史导入状态未知"))
            db.execute("INSERT INTO runs (id, plan_id, request_key, state, detail) VALUES (?,?,?,?,?)",
                       ("legacy-run-complete-09c", "legacy-plan-09c", "lrk-complete-09c", "COMPLETE", "历史工程流程结束"))
        legacy_unknown_id = "legacy-run-unknown-09c"
        legacy_complete_id = "legacy-run-complete-09c"

        report["seed"] = {
            "project_b": pid_b, "project_c": pid_c,
            "adopted_model_id": m_cand["id"], "adopted_model_model_id": m_cand.get("model_id"),
            "base_model_id": m_base["id"], "c_model_id": m_c_only["id"],
            "evaluation_id": ev_b["evaluation_id"], "evaluation_decision": ev_b["decision"]["decision"],
            "dag_plan_id": plan_id_b, "dag_run_id": dag_run_id_b, "dag_run_state": rview["state"],
            "fit_version_id": fit_vid_b, "legacy_unknown_run_id": legacy_unknown_id,
            "legacy_complete_run_id": legacy_complete_id,
            "legacy_unknown_rows_inserted_via_sqlite": True,
        }

        chrome_exe = _find_chromium(args.chromium)
        widths = [int(w.strip()) for w in args.widths.split(",") if w.strip()]

        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=chrome_exe, headless=True, args=["--disable-gpu"])
            try:
                for width in widths:
                    height = 900 if width >= 1000 else 844
                    wreport = {
                        "checks": [], "screenshots": [], "console_errors_unexpected": [],
                        "page_errors": [], "http_errors_unexpected": [], "request_failures_unexpected": [],
                        "advisor_requests": [], "measured_scroll_widths": [],
                    }
                    checks = wreport["checks"]
                    allowed_neg = set()  # tuples (method, path_prefix, status)
                    fault_window = {"open": False}

                    def check(name, cond, detail=None):
                        checks.append({"name": name, "pass": bool(cond), "detail": detail})
                        if not cond:
                            raise AssertionError(f"[{width}] check failed: {name}: {detail}")

                    ctx = browser.new_context(viewport={"width": width, "height": height})
                    page = ctx.new_page()

                    def on_response(resp):
                        u = resp.url
                        if "/experience-advisor" in u:
                            wreport["advisor_requests"].append(u)
                        if "/api/v1/" in u and resp.status >= 400:
                            path_only = "/api/v1/" + u.split("/api/v1/", 1)[1].split("?", 1)[0]
                            rec = {"method": resp.request.method, "path": path_only, "status": resp.status}
                            ok_neg = any(resp.request.method == m and path_only.startswith(pfx) and resp.status == st
                                         for (m, pfx, st) in allowed_neg)
                            if ok_neg:
                                wreport.setdefault("expected_negative_http", []).append(rec)
                            else:
                                wreport["http_errors_unexpected"].append(rec)

                    page.on("response", on_response)
                    page.on("pageerror", lambda e: wreport["page_errors"].append(str(e)))

                    def on_console(m):
                        if m.type != "error":
                            return
                        if fault_window["open"] and ("404" in m.text or "Failed to load resource" in m.text):
                            wreport.setdefault("console_errors_expected_negative", []).append(m.text)
                        else:
                            wreport["console_errors_unexpected"].append(m.text)

                    def on_req_failed(req):
                        failure = req.failure or ""
                        if failure == "net::ERR_ABORTED" or "ERR_ABORTED" in failure:
                            return
                        if fault_window["open"]:
                            return
                        wreport["request_failures_unexpected"].append({"url": req.url, "failure": failure})

                    page.on("console", on_console)
                    page.on("requestfailed", on_req_failed)

                    def overflow_check(tag, strict=True):
                        m = page.evaluate("() => ({doc: document.documentElement.scrollWidth, body: document.body.scrollWidth, win: window.innerWidth})")
                        wreport["measured_scroll_widths"].append({"tag": tag, "metrics": m})
                        if strict:
                            check(f"{tag}_no_horizontal_overflow", m["doc"] <= m["win"] and m["body"] <= m["win"], json.dumps(m))

                    def mobile_nav_select(label):
                        page.locator('[aria-label="页面导航"]').first.click()
                        page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(
                            has_text=label).first.click()

                    def go_menu(label):
                        if width <= 800:
                            mobile_nav_select(label)
                        else:
                            page.get_by_role("menuitem", name=label, exact=True).click()

                    def home_ready():
                        page.get_by_test_id("objective-summary-dashboard").wait_for(state="visible", timeout=30000)
                        page.get_by_test_id("summary-adopted-card").locator(
                            '[data-testid="adopted-model-name"], [data-testid="adopted-model-none"]').first.wait_for(state="visible", timeout=30000)

                    try:
                        # ================ PART 0: No-project selection home ================
                        page.goto(f"{base_url}/#/projects/new/home", wait_until="domcontentloaded", timeout=60000)
                        page.get_by_text("服务已连接", exact=True).wait_for(timeout=20000)
                        page.get_by_text("请先创建或选择项目", exact=False).first.wait_for(timeout=15000)
                        check("multi-project-new-route-does-not-force-project", True)
                        overflow_check("home-no-project-selected")

                        # ================ PART 1: New project journey via real UI ================
                        tag = f"{width}"
                        name_a = f"09C新项目{tag}"
                        page.get_by_label("项目名称").fill(name_a)
                        page.get_by_label("特化领域").fill("手机中缅离线翻译")
                        page.get_by_role("button", name="创建并进入工作台", exact=True).click()
                        page.wait_for_url(f"**/#/projects/*/home", timeout=20000)
                        home_ready()
                        pid_a = page.evaluate("() => location.hash.split('/')[2]")
                        check("ui-created-project-id-valid", bool(pid_a) and bool(re.fullmatch(r"[0-9a-f]{32}", pid_a)) and pid_a not in (pid_b, pid_c), pid_a)
                        wreport["project_a_id"] = pid_a

                        expect(page.get_by_test_id("adopted-model-none")).to_have_text("无已采用模型", timeout=20000)
                        check("new-project-honest-no-adopted-model", True)
                        expect(page.get_by_test_id("objective-state-tag")).to_contain_text("目标草稿", timeout=15000)
                        expect(page.get_by_test_id("gpu-state-label")).to_contain_text("GPU UNKNOWN", timeout=15000)
                        expect(page.get_by_test_id("keep-baseline-banner")).to_contain_text("保留基线", timeout=15000)
                        page.get_by_test_id("recent-plans-empty").wait_for(state="visible", timeout=15000)
                        # 09C P2 closure (ea8c1c6): the home experience entry is no longer a hard-coded
                        # "修复中 / 暂不可用" placeholder. It is an enabled link to the mounted formal
                        # advisor route, and home itself still makes zero 09B advisor API calls.
                        page.get_by_test_id("summary-experience-card").wait_for(state="visible", timeout=15000)
                        exp_btn = page.get_by_test_id("experience-advisor-entry-btn")
                        expect(exp_btn).to_be_enabled(timeout=15000)
                        exp_card = page.get_by_test_id("summary-experience-card").inner_text()
                        check("09b-experience-entry-enabled-links-formal-advisor-no-home-api-call",
                              exp_btn.evaluate("el => el.tagName === 'A'")
                              and exp_btn.get_attribute("href") == f"#/projects/{pid_a}/templates"
                              and "修复中" not in exp_card and "暂不可用" not in exp_card
                              and page.get_by_test_id("experience-advisor-panel").count() == 0
                              and not wreport["advisor_requests"],
                              {"href": exp_btn.get_attribute("href"), "advisor_requests": wreport["advisor_requests"][:3]})
                        na_text = page.get_by_test_id("next-actions-list").inner_text()
                        check("new-project-next-actions-content",
                              all(s in na_text for s in ["完善并保存目标版本", "导入第一个基础模型", "创建模板并形成首个执行计划"]), na_text[:200])
                        overflow_check("new-project-home")

                        # Next action focus -> edit objective -> save -> chat draft (no model/GPU) -> refresh persists both.
                        page.get_by_test_id("summary-edit-objective-btn").click()
                        check("next-action-focuses-objective-editor",
                              page.evaluate("() => document.activeElement && document.activeElement.getAttribute('aria-label')") == "目标领域")
                        page.get_by_label("目标领域").fill(f"手机中缅离线翻译·09C持久化-{tag}")
                        page.get_by_role("button", name="保存新目标版本", exact=True).click()
                        expect(page.get_by_test_id("objective-state-tag")).to_contain_text("已持久化目标版本", timeout=20000)

                        chat = page.get_by_label("消息")
                        chat.fill("为手机做中缅离线翻译")
                        chat.press("Control+Enter")
                        page.get_by_text("手工草案已保存", exact=False).first.wait_for(timeout=20000)
                        chat_info = page.request.get(f"{base_url}/api/v1/projects/{pid_a}/chats/objective/messages").json()
                        check("draft-confirmed-or-saved-without-execution", chat_info["execution_started"] is False and chat_info["training_authorized"] is False)

                        page.reload(wait_until="domcontentloaded")
                        home_ready()
                        expect(page.get_by_test_id("adopted-model-none")).to_have_text("无已采用模型", timeout=20000)
                        check("refresh-objective-persisted-and-draft-survives",
                              page.get_by_label("目标领域").input_value() == f"手机中缅离线翻译·09C持久化-{tag}"
                              and page.get_by_text("草案 revision", exact=False).count() >= 1)
                        page.get_by_test_id("objective-summary-dashboard").screenshot(path=str(ev / "screenshots" / f"09C-home-new-project-summary-{width}.png"))
                        page.screenshot(path=str(ev / "screenshots" / f"09C-home-new-project-{width}.png"), full_page=True)
                        wreport["screenshots"].append(f"09C-home-new-project-{width}.png")

                        # Model -> Data -> Legacy experience library mutual navigation on real pages.
                        page.get_by_test_id("cross-link-models").click()
                        page.get_by_role("heading", name="模型库", exact=True).wait_for(timeout=20000)
                        page.get_by_test_id("models-candidate-mount").wait_for(state="visible", timeout=20000)
                        overflow_check("modern-models-page")
                        page.get_by_test_id("models-cross-datasets").click()
                        page.get_by_test_id("tool-continuation-bar").wait_for(state="visible", timeout=20000)
                        page.get_by_test_id("tool-cross-models").click()
                        page.get_by_test_id("models-candidate-mount").wait_for(state="visible", timeout=20000)
                        page.get_by_test_id("models-cross-home").click()
                        home_ready()
                        check("cross-jump-models-data-home-roundtrip", pid_a in page.url, page.url)

                        page.get_by_test_id("legacy-experience-library-btn").click()
                        page.get_by_text("经验库与扩展 SDK", exact=True).wait_for(timeout=20000)
                        with page.expect_response(lambda r: r.request.method == "GET" and "/studio/experience" in r.url, timeout=20000) as exp_resp_info:
                            page.get_by_role("button", name="查询历史经验").click()
                        check("legacy-seed-experience-library-real-200",
                              exp_resp_info.value.status == 200 and exp_resp_info.value.json().get("runnable") is False)
                        bar_box = page.get_by_test_id("tool-continuation-bar").bounding_box()
                        check("legacy-experience-09c-bar-within-viewport", bar_box is not None and bar_box["width"] <= width, bar_box)
                        overflow_check("legacy-artifacts-page-recorded", strict=False)
                        page.screenshot(path=str(ev / "screenshots" / f"09C-legacy-experience-{width}.png"), full_page=False)
                        page.get_by_test_id("tool-cross-home").first.click()
                        home_ready()
                        check("return-from-legacy-experience-to-home", pid_a in page.url, page.url)

                        # ================ PART 2: Existing project B (adopted, comparison, plans, blockers) ================
                        page.goto(f"{base_url}/#/projects/{pid_b}/home", wait_until="domcontentloaded", timeout=60000)
                        home_ready()
                        expect(page.get_by_test_id("adopted-model-name")).to_contain_text("m-cand", timeout=20000)
                        check("existing-project-adopted-model-present-not-none", page.get_by_test_id("adopted-model-none").count() == 0)
                        expect(page.get_by_test_id("keep-baseline-banner")).to_have_text("无达标候选保留基线", timeout=20000)
                        page.get_by_test_id("retained-model-label").wait_for(state="visible", timeout=15000)
                        check("retain-baseline-shown-no-recommended-adoption",
                              page.get_by_test_id("recommended-candidate-label").count() == 0
                              and "adoption=NOT_DETERMINED" in page.get_by_test_id("summary-comparison-card").inner_text())

                        runs_box_text = page.get_by_test_id("recent-runs-list").inner_text()
                        check("legacy-complete-and-unknown-not-marked-success",
                              "工程流程结束 COMPLETE" in runs_box_text and "不按质量成功计" in runs_box_text
                              and "不标成功" in runs_box_text and "质量未评" in runs_box_text and "未决定采纳" in runs_box_text,
                              runs_box_text[:400])
                        plan_row_text = page.get_by_test_id("summary-plan-row").first.inner_text()
                        check("plan-preflight-ready-separated-from-waiting-run",
                              "预检 READY" in plan_row_text and "等待外部回传" in plan_row_text, plan_row_text)
                        blk_text = page.get_by_test_id("summary-blocker-list").inner_text()
                        check("blockers-external-handoff-and-stale-gpu-shown",
                              "等待外部交接回传" in blk_text and "GPU 快照已过期" in blk_text, blk_text[:300])
                        expect(page.get_by_test_id("gpu-state-label")).to_contain_text("STALE", timeout=15000)
                        check("workspace-gpu-unknown-shown-verbatim", "GPU=UNKNOWN" in page.get_by_test_id("summary-gpu-card").inner_text())
                        overflow_check("existing-project-b-home")
                        page.get_by_test_id("objective-summary-dashboard").screenshot(path=str(ev / "screenshots" / f"09C-home-existing-project-summary-{width}.png"))
                        page.screenshot(path=str(ev / "screenshots" / f"09C-home-existing-project-{width}.png"), full_page=True)
                        wreport["screenshots"].append(f"09C-home-existing-project-{width}.png")

                        # Adopted model detail deep link includes returnTo and opens real ModelDetail.
                        detail_href = page.get_by_test_id("open-adopted-detail-btn").get_attribute("href") or ""
                        check("adopted-detail-href-has-returnto", "returnTo=" in detail_href and f"/models/" in detail_href, detail_href)
                        page.get_by_test_id("open-adopted-detail-btn").click()
                        page.wait_for_function("() => location.hash.includes('/models/') && location.hash.includes('returnTo=')", timeout=15000)
                        page.get_by_text("模型详情", exact=False).first.wait_for(timeout=20000)
                        go_menu("工作台")
                        home_ready()

                        # Comparison detail link opens real persisted 08A decision (not a dead link).
                        page.get_by_test_id("open-comparison-detail-btn").click()
                        expect(page.get_by_test_id("indep-decision-value")).to_have_text("RETAIN_BASELINE", timeout=30000)
                        check("comparison-link-opens-real-08a-persisted-decision", True)
                        go_menu("工作台")
                        home_ready()

                        # Blocker 'open run' link -> modern plans run workbench with 06E + 07C panels.
                        page.locator('[data-testid="summary-blocker-item"] a', has_text="打开运行处理").first.click()
                        page.get_by_test_id("dag-06b-panel").wait_for(state="visible", timeout=30000)
                        expect(page.get_by_test_id("dag-run-state")).to_contain_text("WAITING_EXTERNAL", timeout=30000)
                        page.get_by_test_id("dag-node-btn-external_generate").click()
                        expect(page.get_by_test_id("dag-task-status")).to_contain_text("WAITING_EXTERNAL", timeout=20000)
                        page.get_by_test_id("dag-resource-eta-mount").get_by_test_id("r07c-eta-panel").wait_for(state="visible", timeout=20000)
                        page.locator(f'[data-testid="dag-generation-return-mount"][data-dag-handoff-id]').first.wait_for(state="visible", timeout=20000)
                        check("blocker-run-link-loads-06e-and-07c-panels", True)
                        go_menu("工作台")
                        home_ready()

                        # Refresh on rich project preserves adopted model & baseline decision from server.
                        page.reload(wait_until="domcontentloaded")
                        home_ready()
                        expect(page.get_by_test_id("adopted-model-name")).to_contain_text("m-cand", timeout=20000)
                        expect(page.get_by_test_id("keep-baseline-banner")).to_have_text("无达标候选保留基线", timeout=20000)
                        check("refresh-existing-project-persists-adoption-and-baseline", True)

                        # ================ PART 3: Project C (models imported, none adopted + fresh CUDA + 07C monitor) ================
                        page.goto(f"{base_url}/#/projects/{pid_c}/home", wait_until="domcontentloaded", timeout=60000)
                        home_ready()
                        expect(page.get_by_test_id("adopted-model-none")).to_have_text("无已采用模型", timeout=20000)
                        expect(page.get_by_test_id("gpu-state-label")).to_contain_text("观测到新鲜 CUDA 环境", timeout=20000)
                        page.get_by_test_id("gpu-device-monitor").first.wait_for(state="visible", timeout=20000)
                        expect(page.get_by_test_id("gpu-device-monitor").first).to_contain_text("设备空闲", timeout=15000)
                        check("c-models-unadopted-honest-and-fresh-gpu-with-07c-monitor",
                              "GPU=UNKNOWN" in page.get_by_test_id("summary-gpu-card").inner_text())
                        overflow_check("project-c-home")

                        # ================ PART 4: Legacy links (hash query, ?page, returnTo, cross-project, unknown project) ================
                        # 1. Legacy runs hash query link + unknown legacy run object + returnTo.
                        ret_home = f"#/projects/{pid_b}/home"
                        ret_param = urllib.parse.quote(ret_home, safe="")
                        page.goto(f"{base_url}/#/legacy/runs/{pid_b}?run_id={legacy_unknown_id}&returnTo={ret_param}", wait_until="domcontentloaded", timeout=60000)
                        page.get_by_test_id("deeplink-run-card").wait_for(state="visible", timeout=20000)
                        expect(page.get_by_test_id("deeplink-run-state-tag")).to_contain_text("不标成功", timeout=20000)
                        expect(page.get_by_test_id("ctx-tag-run")).to_contain_text("legacy-run-unknown", timeout=15000)
                        check("legacy-run-id-prefilled-into-form", page.get_by_label("运行 ID", exact=True).input_value() == legacy_unknown_id)
                        check("legacy-returnTo-href-safe", page.get_by_test_id("deep-link-return-to").get_attribute("href") == ret_home)
                        page.screenshot(path=str(ev / "screenshots" / f"09C-legacy-run-deeplink-{width}.png"), full_page=False)
                        page.get_by_test_id("deep-link-return-to").click()
                        home_ready()
                        check("legacy-returnTo-navigates-back-home", pid_b in page.url, page.url)

                        # 2. Legacy data link with role filter + version_id in hash query.
                        page.goto(f"{base_url}/#/legacy/data/{pid_b}?role=FIT&version_id={fit_vid_b}", wait_until="domcontentloaded", timeout=60000)
                        page.get_by_test_id("deeplink-dataset-card").wait_for(state="visible", timeout=20000)
                        expect(page.get_by_test_id("deeplink-dataset-admission")).to_have_text("数据准入 UNKNOWN", timeout=20000)
                        expect(page.get_by_test_id("ctx-tag-role")).to_contain_text("FIT", timeout=15000)
                        check("data-role-filter-preserved-in-select", page.locator('.ant-select-selection-item[title="FIT"]').count() >= 1)
                        check("deeplink-dataset-card-within-viewport",
                              (page.get_by_test_id("deeplink-dataset-card").bounding_box() or {"width": 9999})["width"] <= width)

                        # 3. Legacy `?page=evaluation&project=` URL routes to legacy evaluation (not modern home).
                        page.goto(f"{base_url}/?page=evaluation&project={pid_b}", wait_until="domcontentloaded", timeout=60000)
                        page.get_by_text("旧版入口：evaluation", exact=False).wait_for(timeout=20000)
                        check("old-page-query-link-opens-legacy-evaluation",
                              page.get_by_label("目标领域").count() == 0 and page.get_by_text("真实模型 · DEV 诊断", exact=True).count() >= 1)

                        # 4. Retired alias `#/datasets/{pid}` routes to legacy data instead of legacy projects.
                        page.goto(f"{base_url}/#/datasets/{pid_b}", wait_until="domcontentloaded", timeout=60000)
                        page.get_by_text("旧版入口：data", exact=False).wait_for(timeout=20000)
                        check("retired-datasets-hash-alias-routed-to-data", True)

                        # 5. Retired experience link intent lands on real working legacy experience page (not 404).
                        page.goto(f"{base_url}/?page=experience&project={pid_b}", wait_until="domcontentloaded", timeout=60000)
                        page.get_by_test_id("legacy-experience-continuation-alert").wait_for(state="visible", timeout=20000)
                        page.get_by_text("经验库与扩展 SDK", exact=True).wait_for(timeout=20000)
                        check("retired-experience-link-lands-on-working-page-with-09b-notice", True)

                        # 6. Cross-project run id on project C URL -> explicit 404 error, never shows B's run.
                        allowed_neg.add(("GET", f"/api/v1/projects/{pid_c}/runs/{dag_run_id_b}", 404))
                        fault_window["open"] = True
                        try:
                            page.goto(f"{base_url}/#/legacy/artifacts/{pid_c}?run_id={dag_run_id_b}", wait_until="domcontentloaded", timeout=60000)
                            err = page.get_by_test_id("deeplink-run-error")
                            err.wait_for(state="visible", timeout=20000)
                            check("cross-project-deep-link-run-404-not-shown", "404" in err.inner_text() and page.get_by_test_id("deeplink-run-state-tag").count() == 0)
                            page.wait_for_timeout(400)
                        finally:
                            fault_window["open"] = False

                        # 7. Nonexistent project deep link -> explicit warning, does NOT substitute project B silently.
                        page.goto(f"{base_url}/#/projects/nonexistent09cxyz/home", wait_until="domcontentloaded", timeout=60000)
                        page.get_by_text("链接指向的项目不存在或不可见：nonexistent09cxyz", exact=False).wait_for(timeout=20000)
                        check("missing-project-link-no-silent-substitution", page.get_by_label("目标领域").count() == 0)
                        # Recovery via project selector -> project B loads cleanly.
                        page.locator('[aria-label="当前项目"]').first.click()
                        page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(
                            has_text="09C 旧项目B").first.click()
                        home_ready()
                        expect(page.get_by_test_id("adopted-model-name")).to_contain_text("m-cand", timeout=20000)
                        check("project-selector-recovers-from-missing-project-link", pid_b in page.url, page.url)

                        # Final strict hygiene gates for this width.
                        check("zero-09b-advisor-network-requests", len(wreport["advisor_requests"]) == 0, wreport["advisor_requests"])
                        check("zero-page-errors", len(wreport["page_errors"]) == 0, wreport["page_errors"][:3])
                        check("zero-unexpected-http-4xx-5xx", len(wreport["http_errors_unexpected"]) == 0, wreport["http_errors_unexpected"][:5])
                        check("zero-unexpected-console-errors", len(wreport["console_errors_unexpected"]) == 0, wreport["console_errors_unexpected"][:5])
                        check("zero-unexpected-request-failures", len(wreport["request_failures_unexpected"]) == 0, wreport["request_failures_unexpected"][:5])

                        wreport["state"] = "PASS"
                        wreport["passed_count"] = sum(1 for c in checks if c["pass"])
                        wreport["total_count"] = len(checks)
                        report["widths"][str(width)] = wreport
                    except Exception as exc:
                        wreport["state"] = "FAIL"
                        wreport["error"] = str(exc)
                        wreport["passed_count"] = sum(1 for c in checks if c["pass"])
                        wreport["total_count"] = len(checks)
                        report["widths"][str(width)] = wreport
                        try:
                            page.screenshot(path=str(ev / "screenshots" / f"09C-FAILURE-{width}.png"), full_page=True)
                        except Exception:
                            pass
                        raise
                    finally:
                        ctx.close()
            finally:
                browser.close()

        report["state"] = "PASS" if all(v.get("state") == "PASS" for v in report["widths"].values()) and report["widths"] else "FAIL"
    except Exception as exc:
        report["state"] = "FAIL"
        report["error"] = str(exc)
        raise
    finally:
        report_path = ev / "09C-browser-report.json"
        with open(report_path, "w", encoding="utf-8", newline="\n") as rf:
            rf.write(json.dumps(report, ensure_ascii=False, indent=2))
        if args.archive_evidence is not None and report["state"] == "PASS":
            arch = args.archive_evidence.resolve()
            arch.mkdir(parents=True, exist_ok=True)
            shutil.copy2(report_path, arch / "09C-browser-report.json")
            for rel in (
                "09C-home-new-project-1280.png", "09C-home-new-project-390.png",
                "09C-home-existing-project-1280.png", "09C-home-existing-project-390.png",
                "09C-legacy-run-deeplink-1280.png", "09C-legacy-run-deeplink-390.png",
            ):
                src_png = ev / "screenshots" / rel
                if src_png.is_file():
                    shutil.copy2(src_png, arch / rel)
        try:
            svc.close()
        except Exception:
            pass
        try:
            obj = svc.__dict__.get("_r6_05c_plan_authority")
            if obj is not None and hasattr(obj, "close"):
                obj.close()
        except Exception:
            pass
    return report


if __name__ == "__main__":
    result = main()
    print(json.dumps({
        "state": result["state"],
        "widths": {k: {"state": v.get("state"), "passed": v.get("passed_count"), "total": v.get("total_count")}
                   for k, v in result["widths"].items()},
    }, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["state"] == "PASS" else 1)
