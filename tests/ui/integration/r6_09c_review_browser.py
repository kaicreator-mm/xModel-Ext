"""R6 09C independent-review P1/P2 reproduction journeys in real Chromium (1280 / 390).

This script complements `r6_09c_browser.py` (which remains 100% mock-free 88-check smoke).
Here targeted Playwright route handlers are used ONLY for deterministic timing/fault
injection required to reproduce review scenarios (`fault_injection_declared` in report):
  - Slow objective GET race: A's objective GET sleeps 2s BEFORE `route.continue_()` so the
    response body/status come 100% from the real backend, only delivery is delayed.
  - Read-failure catch path: B's objective GET returns HTTP 500 inside an explicit
    `fault_window` (console/network errors in that window are whitelisted separately).
All other API requests are unmodified real production `create_app` responses over loopback TCP.
Bundle is Vite production build into `--work/dist` (never reads or overwrites `apps/web/dist`).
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
import subprocess
import sys
import tempfile
import time
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

import uvicorn  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from playwright.async_api import async_playwright, expect  # noqa: E402

from xmodel_ext.api import create_app  # noqa: E402
from xmodel_ext.contracts.template_graph import TemplateRevision  # noqa: E402
from xmodel_ext.workflow.service import ApplicationService  # noqa: E402

TMP_PARENT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3") if os.name == "nt" else Path(tempfile.gettempdir())
A_DOMAIN = "A项目目标领域-DO-NOT-LEAK-A"
B_DOMAIN = "B项目目标领域-B-ONLY"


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
            candidates += [folder / "chrome-win64" / "chrome.exe", folder / "chrome-win" / "chrome.exe"]
    candidates.append(Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"))
    candidates.append(Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"))
    for c in candidates:
        if c and c.is_file():
            return str(c)
    raise SystemExit("No Chromium binary found")


def _build_web_dist(out_dir: Path):
    node = shutil.which("node")
    web_dir = REPO_ROOT / "apps" / "web"
    vite_js = web_dir / "node_modules" / "vite" / "bin" / "vite.js"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / "09c-review-vite.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run([node, str(vite_js), "build", "--outDir", str(out_dir), "--emptyOutDir"],
                              cwd=str(web_dir), stdout=lf, stderr=subprocess.STDOUT, timeout=300)
    if proc.returncode != 0 or not (out_dir / "index.html").is_file():
        raise SystemExit(f"vite build failed; see {log_path}\n{log_path.read_text(encoding='utf-8')[-3000:]}")
    return {"dist": str(out_dir), "index_sha256": _sha256_file(out_dir / "index.html")}


async def run_journeys(args) -> dict:
    TMP_PARENT.mkdir(parents=True, exist_ok=True)
    if args.work is not None:
        work = args.work.resolve()
        if not work.name.startswith("09c-"):
            raise SystemExit("--work dir name must start with '09c-'")
    else:
        work = Path(tempfile.mkdtemp(prefix="09c-review-browser-", dir=str(TMP_PARENT))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    ev = work / "evidence"
    (ev / "screenshots").mkdir(parents=True, exist_ok=True)
    dist_dir = work / "dist"
    build_info = _build_web_dist(dist_dir)

    state_root = work / "state"
    approved_root = work / "approved"
    approved_root.mkdir(parents=True, exist_ok=True)
    svc = ApplicationService(str(state_root), approved_roots=[str(approved_root)])
    app = create_app(svc, allowed_hosts=("127.0.0.1", "localhost", "[::1]"))
    if (dist_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(dist_dir / "assets")), name="09c-review-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_static(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir.resolve()):
            return FileResponse(str(candidate))
        return FileResponse(str(dist_dir / "index.html"))

    report = {
        "schema": "xmodel.r6.09c-review-fix-repro-browser.v1",
        "state": "FAIL",
        "work_dir": str(work),
        "build": build_info,
        "fault_injection_declared": [
            "A 项目 objective GET 延迟 2s（route.continue_ 转发真实后端响应，不修改 body/status），用于慢响应竞态复现",
            "B 项目 objective GET 在显式 fault_window 内返回 HTTP 500（用于 catch 清空/禁保存复现），窗口内 console 错误单独白名单",
        ],
        "source_sha256": {rel: _sha256_file(REPO_ROOT / rel) for rel in [
            "apps/web/src/App.tsx",
            "apps/web/src/ToolWorkspace.tsx",
            "apps/web/src/home/routeContinuation.ts",
            "apps/web/src/home/objectiveSummary.ts",
            "apps/web/src/home/summaryClient.ts",
            "apps/web/src/home/ObjectiveSummaryDashboard.tsx",
            "apps/web/src/home/LegacyContinuationBar.tsx",
            "tests/ui/integration/r6-home-summary-09c-review.test.tsx",
        ]},
        "widths": {},
        "seed": {},
    }

    try:
        # Real HTTP seeding through ASGI stack before server loop starts.
        tc = TestClient(app, base_url="http://127.0.0.1")

        def post(path, body, want=(200, 201, 202)):
            r = tc.post(path, json=body)
            assert r.status_code in want, f"POST {path} -> {r.status_code}: {r.text[:400]}"
            return r.json()

        pa = post("/api/v1/projects", {"name": "09C审查A项目", "domain": "手机中缅离线翻译"})["id"]
        pb = post("/api/v1/projects", {"name": "09C审查B项目", "domain": "手机中缅离线翻译"})["id"]
        for pid, dom in ((pa, A_DOMAIN), (pb, B_DOMAIN)):
            r = tc.put(f"/api/v1/projects/{pid}/objectives/default", json={
                "languages": ["zh", "my"], "domain": dom, "deployment": "offline-mobile",
                "quality_priorities": ["quality"],
            })
            assert r.status_code == 200, r.text
        # Initial chat draft on B (revision 1) for global-refresh draft test.
        post(f"/api/v1/projects/{pb}/chats/objective/messages",
             {"intent": "objective", "text": "B初始草案", "request_key": "review-chat-b-init", "refs": []})

        # Real 08A no_gain evaluation on B (RETAIN_BASELINE).
        ev_b = post(f"/api/v1/projects/{pb}/evaluation/compare", {"scenario": "no_gain", "request_key": "review-nogain-b"})
        assert ev_b["decision"]["decision"] == "RETAIN_BASELINE"

        # Real 05C pinned plan + real 06A DAG run to COMPLETE on B.
        td = {
            "project_id": pb, "template_id": "tplReviewCpu", "revision": 1, "title": "09C审查CPU计划",
            "slots": [{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
            "nodes": [{
                "id": "n-emit", "kind": "capability", "capability": "engineering.cpu_scripted",
                "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
                "output_ports": {"out": {"type": "DatasetRevision"}},
                "inputs": {}, "parameters": {"emit": {"review_ok": True}}, "depends_on": [],
            }],
            "parameters": {}, "metadata": {"task_type": "data"},
        }
        trev = TemplateRevision(**{k: v for k, v in td.items() if k in TemplateRevision.__dataclass_fields__})
        td_clean = trev.to_dict()
        svc.template_save(pb, td_clean)
        prev = post(f"/api/v1/projects/{pb}/plans/preview", {"bindings": {"template": td_clean}, "overrides": {}})
        assert prev["preflight"]["state"] == "READY", prev["preflight"].get("blockers")
        pdg, pfdg, plan_id_b = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
        post(f"/api/v1/projects/{pb}/plans", {"bindings": {"template": td_clean}, "overrides": {}, "preview_digest": pdg})
        cf = post(f"/api/v1/projects/{pb}/plans/{plan_id_b}/confirm",
                  {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True, "request_key": "cf-review-cpu"})
        sub = post(f"/api/v1/projects/{pb}/plans/{plan_id_b}/runs",
                   {"plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True,
                    "request_key": "rk-review-cpu", "confirmation_id": cf["confirmation_id"]}, want=(202,))
        post(f"/api/v1/projects/{pb}/plans/{plan_id_b}/runs/{sub['run_id']}/dispatch",
             {"confirmed": True, "background": False}, want=(202,))
        rview = await asyncio.to_thread(svc.supervise_dag_run, sub["run_id"], lease_ttl=30)
        assert rview["state"] == "COMPLETE", rview.get("state")
        dag_run_id_b = sub["run_id"]

        # Seed 65 legacy COMPLETE runs AFTER the DAG run (higher rowid in global /runs), plus one UNKNOWN.
        with svc.store._tx() as db:
            db.execute("INSERT INTO plans (id, project_id, spec_json, executable) VALUES (?,?,?,0)",
                       ("legacy-plan-review-b", pb, json.dumps({"kind": "legacy-review-seed"})))
            for i in range(65):
                db.execute("INSERT INTO runs (id, plan_id, request_key, state, detail) VALUES (?,?,?,?,?)",
                           (f"legacy-bulk-{i:03d}", "legacy-plan-review-b", f"lrk-bulk-{i}", "COMPLETE", "旧工程流程结束批量种子"))
            db.execute("INSERT INTO runs (id, plan_id, request_key, state, detail) VALUES (?,?,?,?,?)",
                       ("legacy-review-unknown-b", "legacy-plan-review-b", "lrk-review-unknown", "UNKNOWN", "旧状态未知种子"))
        legacy_path_run_id = "legacy-bulk-007"

        # Real FIT dataset on B.
        jsonl = approved_root / "fit-review.jsonl"
        rows = [
            {"id": "s1", "group": "g1", "origin": "seed_fixture", "role": "FIT", "direction": "zh-my", "source": "你好", "target": "မင်္ဂလာပါ"},
        ]
        jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        ds = post(f"/api/v1/projects/{pb}/datasets/register",
                  {"name": "fit-review-dataset", "schema_type": "translation", "path": str(jsonl)})
        fit_vid_b = ds["version_id"]

        report["seed"] = {
            "pid_a": pa, "pid_b": pb, "plan_id_b": plan_id_b, "dag_plan_digest": pdg,
            "dag_run_id_b": dag_run_id_b, "fit_vid_b": fit_vid_b, "legacy_path_run_id": legacy_path_run_id,
            "bulk_legacy_run_count": 65,
        }

        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error",
                                               access_log=False, loop="asyncio"))
        serve_task = asyncio.create_task(server.serve())
        for _ in range(600):
            if server.started and getattr(server, "servers", None):
                break
            await asyncio.sleep(0.05)
        port = server.servers[0].sockets[0].getsockname()[1]
        base_url = f"http://127.0.0.1:{port}"

        chrome = _find_chromium(args.chromium)
        widths = [int(w.strip()) for w in args.widths.split(",") if w.strip()]

        try:
            async with async_playwright() as pw:
                browser = await pw.chromium.launch(executable_path=chrome, headless=True, args=["--disable-gpu"])
                try:
                    for width in widths:
                        height = 900 if width >= 1000 else 844
                        wreport = {
                            "checks": [], "page_errors": [], "console_errors_unexpected": [],
                            "screenshots": [], "fault_windows": 0,
                        }
                        checks = wreport["checks"]
                        fault_window = {"open": False}
                        put_urls: list[str] = []

                        def check(name, cond, detail=None):
                            checks.append({"name": name, "pass": bool(cond), "detail": detail})
                            if not cond:
                                raise AssertionError(f"[{width}] review check failed: {name}: {str(detail)[:600]}")

                        ctx = await browser.new_context(viewport={"width": width, "height": height})
                        page = await ctx.new_page()
                        page.on("pageerror", lambda e: wreport["page_errors"].append(str(e)))

                        def on_console(m):
                            if m.type != "error":
                                return
                            if fault_window["open"] and ("500" in m.text or "Failed to load resource" in m.text):
                                wreport.setdefault("console_errors_expected_fault", []).append(m.text)
                            else:
                                wreport["console_errors_unexpected"].append(m.text)

                        def on_request(req):
                            if req.method == "PUT" and "/objectives/" in req.url:
                                put_urls.append(req.url)

                        page.on("console", on_console)
                        page.on("request", on_request)

                        async def go_menu(label):
                            if width <= 800:
                                await page.locator('[aria-label="页面导航"]').first.click()
                                await page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(has_text=label).first.click()
                            else:
                                await page.get_by_role("menuitem", name=label, exact=True).click()

                        async def select_project(name):
                            await page.locator('[aria-label="当前项目"]').first.click()
                            await page.locator(".ant-select-dropdown:not(.ant-select-dropdown-hidden) .ant-select-item-option").filter(has_text=name).first.click()

                        async def home_ready():
                            await page.get_by_test_id("objective-summary-dashboard").wait_for(state="visible", timeout=30000)

                        async def click_global_refresh():
                            # AntD auto-inserts space in 2-CJK-char buttons ("刷 新") -> regex match.
                            await page.locator(".topbar button").filter(has_text=re.compile(r"刷\s*新")).first.click()

                        async def overflow(tag):
                            m = await page.evaluate("() => ({doc: document.documentElement.scrollWidth, win: window.innerWidth})")
                            check(f"{tag}_no_overflow", m["doc"] <= m["win"], m)

                        try:
                            # ============ 1. P1-1 slow response race + clear on switch ============
                            await page.goto(f"{base_url}/#/projects/{pa}/home", wait_until="domcontentloaded")
                            await expect(page.get_by_label("目标领域")).to_have_value(A_DOMAIN, timeout=20000)
                            await page.get_by_test_id("summary-objective-card").wait_for(state="visible")
                            await expect(page.get_by_test_id("objective-state-tag")).to_contain_text("已持久化目标版本")

                            delay_pattern = re.compile(rf"/api/v1/projects/{re.escape(pa)}/objectives/default")

                            async def delay_a(route):
                                await asyncio.sleep(2.0)
                                await route.continue_()  # real backend response, delivery delayed

                            await page.route(delay_pattern, delay_a)
                            # Switch to A (objective GET delayed 2s) then quickly to B before A resolves.
                            await select_project("09C审查B项目")
                            await expect(page.get_by_label("目标领域")).to_have_value(B_DOMAIN, timeout=20000)
                            await select_project("09C审查A项目")
                            # Immediately after selecting A, stale A objective must NOT remain rendered while loading.
                            await page.wait_for_timeout(120)
                            check("switch-to-A-loading-input-cleared", await page.get_by_label("目标领域").count() == 0)
                            await select_project("09C审查B项目")
                            await page.wait_for_timeout(2600)  # late A response arrives inside this window
                            await expect(page.get_by_label("目标领域")).to_have_value(B_DOMAIN, timeout=10000)
                            editor_html = await page.locator("#home-objective-editor").inner_html()
                            check("late-A-slow-response-never-overwrites-B",
                                  A_DOMAIN not in editor_html and pidB_not_in_obj(editor_html, pa))
                            await page.unroute(delay_pattern, delay_a)

                            # Also B -> A delayed load: B's objective must clear immediately (not display B under A).
                            await page.route(delay_pattern, delay_a)
                            await select_project("09C审查A项目")
                            await page.wait_for_timeout(150)
                            check("B-to-A-switch-clears-B-objective-immediately",
                                  await page.get_by_label("目标领域").count() == 0
                                  and B_DOMAIN not in await page.locator("#home-objective-editor").inner_text())
                            check("objective-save-disabled-while-loading", await page.get_by_test_id("objective-save-btn").is_disabled())
                            await expect(page.get_by_label("目标领域")).to_have_value(A_DOMAIN, timeout=10000)
                            await page.unroute(delay_pattern, delay_a)

                            # ============ 2. P1-1 catch clear + unknown + no PUT ============
                            fault_pattern = re.compile(rf"/api/v1/projects/{re.escape(pb)}/objectives/default")

                            async def fail_b(route):
                                await route.fulfill(status=500, content_type="application/json",
                                                    body=json.dumps({"detail": "injected review objective 500"}))

                            await page.route(fault_pattern, fail_b)
                            fault_window["open"] = True
                            wreport["fault_windows"] += 1
                            try:
                                # We are on A; switch to B triggers load (will 500).
                                await select_project("09C审查B项目")
                                await page.get_by_test_id("objective-editor-error").wait_for(state="visible", timeout=15000)
                                check("objective-catch-clears-old-B-value-and-shows-unknown",
                                      await page.get_by_label("目标领域").count() == 0
                                      and "目标读取失败" in await page.get_by_test_id("objective-editor-error").inner_text())
                                check("objective-save-disabled-on-read-error", await page.get_by_test_id("objective-save-btn").is_disabled())
                                await expect(page.get_by_test_id("objective-state-tag")).to_contain_text("目标读取失败（未知）")
                                await page.get_by_test_id("summary-objective-error").wait_for(state="visible")
                                check("summary-no-save-next-action-on-unknown-objective",
                                      await page.get_by_test_id("next-action-act-save-objective").count() == 0
                                      and await page.get_by_test_id("next-action-act-retry-objective").count() >= 1)

                                # Programmatic click on disabled save button -> zero PUT requests.
                                put_before = len(put_urls)
                                await page.evaluate("""() => {
                                    const b = document.querySelector('[data-testid="objective-save-btn"]');
                                    if (b) b.click();
                                }""")
                                await page.wait_for_timeout(400)
                                check("no-PUT-on-disabled-unknown-objective-save", len(put_urls) == put_before, put_urls)

                                # Chat send while objective unknown must not attach stale/foreign objective refs.
                                chat_input = page.get_by_label("消息")
                                await chat_input.fill("目标未知时refs隔离测试")
                                await chat_input.press("Control+Enter")
                                await page.get_by_text("手工草案已保存", exact=False).first.wait_for(timeout=20000)
                                chat_j = (await (await page.request.get(f"{base_url}/api/v1/projects/{pb}/chats/objective/messages")).json())
                                drefs = (chat_j.get("draft") or {}).get("refs") or []
                                check("chat-refs-empty-when-objective-unknown", len(drefs) == 0, drefs)
                            finally:
                                fault_window["open"] = False
                                await page.unroute(fault_pattern, fail_b)

                            # Global refresh recovery -> real B objective reloads.
                            await click_global_refresh()
                            await expect(page.get_by_label("目标领域")).to_have_value(B_DOMAIN, timeout=15000)
                            await expect(page.get_by_test_id("objective-save-btn")).to_be_enabled()

                            # Positive refs binding control: send chat when B objective loaded -> refs only B's objective.
                            chat_input = page.get_by_label("消息")
                            await chat_input.fill("B目标正常refs绑定测试")
                            await chat_input.press("Control+Enter")
                            await page.get_by_text("B目标正常refs绑定测试", exact=True).first.wait_for(timeout=20000)
                            chat_j2 = await (await page.request.get(f"{base_url}/api/v1/projects/{pb}/chats/objective/messages")).json()
                            drefs2 = (chat_j2.get("draft") or {}).get("refs") or []
                            check("chat-refs-bind-current-B-objective-only",
                                  len(drefs2) >= 1 and all(r.get("project_id") == pb and r.get("kind") == "objective" for r in drefs2), drefs2)
                            # Server-side objective records untouched for A (no cross overwrite).
                            a_obj_srv = await (await page.request.get(f"{base_url}/api/v1/projects/{pa}/objectives/default")).json()
                            check("A-objective-on-server-untouched-by-B-session", a_obj_srv["revision"] == 1 and a_obj_srv["objective"]["domain"] == A_DOMAIN)

                            # ============ 3. P1-2 ?page=experience 落地规范化与链接跳转 URL+页面一致 ============
                            await page.goto(f"{base_url}/?page=experience&project={pa}", wait_until="domcontentloaded")
                            await page.get_by_text("经验库与扩展 SDK", exact=True).wait_for(timeout=20000)
                            await page.wait_for_function(
                                "() => location.hash.includes('/legacy/artifacts/') && new URLSearchParams(location.search).get('page') === null",
                                timeout=15000,
                            )
                            check("experience-query-landing-normalized-hash-and-search", True, page.url)
                            await page.get_by_test_id("legacy-experience-continuation-alert").wait_for(state="visible", timeout=10000)

                            # Direct URL with BOTH ?page=experience and explicit hash -> explicit hash wins immediately.
                            await page.goto(f"{base_url}/?page=experience&project={pa}#/projects/{pa}/models", wait_until="domcontentloaded")
                            await page.locator("h2").filter(has_text="模型库").first.wait_for(timeout=20000)
                            check("explicit-hash-models-wins-over-page-experience", "/models" in page.url and "/legacy/" not in page.url, page.url)

                            # Click home / models / datasets links -> URL and rendered page consistent.
                            await go_menu("工作台")
                            await home_ready()
                            await expect(page.locator("h2").first).to_have_text("工作台")
                            check("click-home-hash-and-page-consistent", "/home" in page.url and "/legacy/" not in page.url, page.url)
                            await page.get_by_test_id("cross-link-models").click()
                            await page.locator("h2").filter(has_text="模型库").first.wait_for(timeout=20000)
                            check("click-models-link-url-page-consistent", f"#/projects/{pa}/models" in page.url and "/legacy/" not in page.url, page.url)
                            await page.get_by_test_id("models-cross-datasets").click()
                            await page.locator("h2").filter(has_text="数据集").first.wait_for(timeout=20000)
                            check("click-datasets-link-url-page-consistent", f"#/projects/{pa}/datasets" in page.url, page.url)
                            await overflow("modern-datasets-page")

                            # navigate() preserves search params & Back history works.
                            await page.goto(f"{base_url}/?keep_param=persistMe#/projects/{pa}/home", wait_until="domcontentloaded")
                            await home_ready()
                            await go_menu("模型库")
                            await page.locator("h2").filter(has_text="模型库").first.wait_for(timeout=20000)
                            search_after_nav = await page.evaluate("() => location.search")
                            check("navigate-preserves-history-search-params", "keep_param=persistMe" in search_after_nav, search_after_nav)
                            await go_menu("数据集")
                            await page.locator("h2").filter(has_text="数据集").first.wait_for(timeout=20000)
                            await page.go_back(wait_until="domcontentloaded")
                            await page.locator("h2").filter(has_text="模型库").first.wait_for(timeout=20000)
                            check("history-back-restores-models-url-and-page", "/models" in page.url and "keep_param=persistMe" in page.url, page.url)

                            # ============ 4. P2 legacy run training label, >50 runs, plan key/href ============
                            await page.goto(f"{base_url}/#/projects/{pb}/home", wait_until="domcontentloaded")
                            await home_ready()
                            await expect(page.get_by_test_id("keep-baseline-banner")).to_have_text("无达标候选保留基线", timeout=20000)
                            runs_txt = await page.get_by_test_id("recent-runs-list").inner_text()
                            check("legacy-training-label-never-implies-training",
                                  "训练执行" not in runs_txt and "training_status=COMPLETE（不推断实训）" in runs_txt, runs_txt[:500])

                            plan_rows = page.get_by_test_id("summary-plan-row")
                            await expect(plan_rows.first).to_contain_text("最近运行", timeout=20000)
                            row0_txt = await plan_rows.first.inner_text()
                            check("gt50-global-runs-plan-row-not-falsely-unexecuted",
                                  "尚未派发" not in row0_txt and "未确认" not in row0_txt, row0_txt)
                            plan_link_href = await plan_rows.first.locator("a").first.get_attribute("href") or ""
                            digests_attr = await plan_rows.evaluate_all("els => els.map(e => e.getAttribute('data-plan-digest'))")
                            check("plan-row-has-digest-key-and-revision-href",
                                  "revision=" in plan_link_href and "plan_digest=" in plan_link_href
                                  and len(digests_attr) == len(set(digests_attr)) and all(digests_attr),
                                  {"href": plan_link_href, "digests": digests_attr})
                            await overflow("review-B-home")

                            # ============ 5. P2 path runId extraction + non-home missing project ============
                            await page.goto(f"{base_url}/#/legacy/runs/{pb}/{legacy_path_run_id}", wait_until="domcontentloaded")
                            await page.get_by_test_id("deeplink-run-card").wait_for(state="visible", timeout=20000)
                            await expect(page.get_by_test_id("deeplink-run-state-tag")).to_contain_text("COMPLETE", timeout=20000)
                            check("legacy-path-runId-extracted-and-loaded-target-run",
                                  legacy_path_run_id in await page.get_by_test_id("deeplink-run-card").inner_text(), page.url)
                            await page.wait_for_timeout(500)
                            cur_u = page.url
                            check("legacy-path-runId-preserved-in-url-and-page-hash-matches",
                                  legacy_path_run_id in cur_u and "/legacy/runs/" in cur_u, cur_u)

                            # Modern /projects/{pid}/runs/{dagRunId} path -> canonical plans run link loads DAG run.
                            await page.goto(f"{base_url}/#/projects/{pb}/runs/{dag_run_id_b}", wait_until="domcontentloaded")
                            await page.get_by_test_id("dag-06b-panel").wait_for(state="visible", timeout=30000)
                            await page.wait_for_function(f"() => location.hash.includes('runs/{dag_run_id_b}')", timeout=15000)
                            await expect(page.get_by_test_id("dag-run-state")).to_contain_text("COMPLETE", timeout=20000)
                            check("modern-path-runId-canonicalizes-to-plans-and-loads-run",
                                  f"runs/{dag_run_id_b}" in page.url and "#/projects/" in page.url and "/plans" in page.url, page.url)

                            # Missing project on NON-home pages shows explicit project warning.
                            await page.goto(f"{base_url}/#/projects/nonexistentReview999/datasets", wait_until="domcontentloaded")
                            await page.get_by_test_id("missing-route-project-alert").wait_for(state="visible", timeout=20000)
                            miss_txt = await page.get_by_test_id("missing-route-project-alert").inner_text()
                            check("non-home-missing-project-explicit-warning-datasets",
                                  "nonexistentReview999" in miss_txt and "数据集" in miss_txt
                                  and await page.locator("h2").filter(has_text="数据集").count() >= 1
                                  and await page.get_by_test_id("tool-continuation-bar").count() == 0, miss_txt[:250])

                            await page.goto(f"{base_url}/#/legacy/runs/nonexistentReview999", wait_until="domcontentloaded")
                            await page.get_by_test_id("missing-route-project-alert").wait_for(state="visible", timeout=20000)
                            check("non-home-missing-project-explicit-warning-legacy",
                                  "nonexistentReview999" in await page.get_by_test_id("missing-route-project-alert").inner_text()
                                  and await page.get_by_test_id("tool-continuation-bar").count() == 0)

                            # ============ 6. P2 legacy mobile label & global refresh chat draft ============
                            await page.goto(f"{base_url}/#/legacy/runs/{pb}", wait_until="domcontentloaded")
                            await page.get_by_test_id("tool-continuation-bar").wait_for(state="visible", timeout=20000)
                            if width <= 800:
                                mob = page.locator(".mobile-nav")
                                await expect(mob).to_be_visible()
                                mob_label = await mob.locator(".ant-select-selection-item").inner_text()
                                check("legacy-mobile-nav-shows-Chinese-label", "旧版工具" in mob_label and mob_label.strip() != "legacy", mob_label)
                                await mob.screenshot(path=str(ev / "screenshots" / f"09C-review-legacy-mobile-nav-{width}.png"))
                            else:
                                mob_label = await page.locator(".mobile-nav").inner_text()
                                check("desktop-legacy-mobile-select-label-prop", "旧版工具" in mob_label, mob_label)

                            # Global refresh chat draft: external edit advances server draft; UI reloads via 刷新.
                            await page.goto(f"{base_url}/#/projects/{pb}/home", wait_until="domcontentloaded")
                            await home_ready()
                            await page.locator(".draft-editor").wait_for(state="visible", timeout=20000)
                            chat_before = await (await page.request.get(f"{base_url}/api/v1/projects/{pb}/chats/objective/messages")).json()
                            rev_before = chat_before["draft"]["revision"]
                            marker = f"EXT_REFRESH_MARKER_{width}"
                            new_prop = {**chat_before["draft"]["proposal"], "review_external_marker": marker}
                            edit_r = await page.request.post(f"{base_url}/api/v1/projects/{pb}/drafts/objective/edit",
                                                             data=json.dumps({"expected_revision": rev_before, "proposal": new_prop}),
                                                             headers={"Content-Type": "application/json"})
                            check("external-draft-edit-http-200", edit_r.status == 200, await edit_r.text())
                            chat_after_http = await edit_r.json()
                            rev_after = chat_after_http["draft"]["revision"]
                            await click_global_refresh()
                            await page.wait_for_function(
                                f"() => {{ const t = document.querySelector('[aria-label=\"草案 JSON\"]'); return t && t.value.includes('{marker}'); }}",
                                timeout=15000,
                            )
                            check("global-refresh-refreshes-chat-draft-without-reload",
                                  rev_after > rev_before and marker in await page.get_by_label("草案 JSON").input_value(),
                                  {"rev_before": rev_before, "rev_after": rev_after})

                            # Dataset admission real backend field displayed with provenance note.
                            await page.goto(f"{base_url}/#/legacy/data/{pb}?version_id={fit_vid_b}", wait_until="domcontentloaded")
                            await expect(page.get_by_test_id("deeplink-dataset-admission")).to_have_text("数据准入 UNKNOWN", timeout=20000)
                            check("dataset-admission-from-backend-field-note",
                                  "来自后端返回原值" in await page.get_by_test_id("deeplink-dataset-card").inner_text())

                            check("zero-page-errors", len(wreport["page_errors"]) == 0, wreport["page_errors"][:3])
                            check("zero-unexpected-console-errors", len(wreport["console_errors_unexpected"]) == 0, wreport["console_errors_unexpected"][:5])

                            await page.goto(f"{base_url}/#/projects/{pb}/home", wait_until="domcontentloaded")
                            await home_ready()
                            await page.screenshot(path=str(ev / "screenshots" / f"09C-review-home-{width}.png"), full_page=True)
                            wreport["screenshots"].append(f"09C-review-home-{width}.png")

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
                                await page.screenshot(path=str(ev / "screenshots" / f"09C-review-FAILURE-{width}.png"), full_page=True)
                            except Exception:
                                pass
                            raise
                        finally:
                            await ctx.close()
                finally:
                    await browser.close()
        finally:
            server.should_exit = True
            try:
                await asyncio.wait_for(serve_task, timeout=10)
            except Exception:
                pass

        report["state"] = "PASS" if report["widths"] and all(v["state"] == "PASS" for v in report["widths"].values()) else "FAIL"
    except Exception as exc:
        report["state"] = "FAIL"
        report["error"] = str(exc)
        raise
    finally:
        report_path = ev / "09C-review-browser-report.json"
        with open(report_path, "w", encoding="utf-8", newline="\n") as rf:
            rf.write(json.dumps(report, ensure_ascii=False, indent=2))
        if args.archive_evidence is not None and report["state"] == "PASS":
            arch = args.archive_evidence.resolve()
            arch.mkdir(parents=True, exist_ok=True)
            shutil.copy2(report_path, arch / "09C-review-browser-report.json")
            for rel in ("09C-review-home-1280.png", "09C-review-home-390.png", "09C-review-legacy-mobile-nav-390.png"):
                p = ev / "screenshots" / rel
                if p.is_file():
                    shutil.copy2(p, arch / rel)
        try:
            svc.close()
        except Exception:
            pass
    return report


def pidB_not_in_obj(html: str, pa: str) -> bool:
    return pa not in html


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=None)
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--widths", default="1280,390")
    parser.add_argument("--archive-evidence", type=Path, default=None)
    args = parser.parse_args()
    report = asyncio.run(run_journeys(args))
    print(json.dumps({"state": report["state"], "widths": {
        k: {"state": v["state"], "passed": v["passed_count"], "total": v["total_count"]}
        for k, v in report["widths"].items()
    }}, ensure_ascii=False, indent=2))
    return 0 if report["state"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
